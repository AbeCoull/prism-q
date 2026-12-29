//! Runtime expression lowering, angle emitter, and classical leaf resolution.

use super::super::*;
use crate::circuit::dynamic::{
    self as dynamic, BinaryOp, ClassicalExpr, ClassicalType as RuntimeType, ClassicalValue,
    DynamicProgramBuilder, ExternCall, ExternFunction, RotationKind, UnaryOp, VarId,
};
use crate::circuit::openqasm::syntax::ast::{AssignOp, Condition, Operand};
use crate::circuit::openqasm::syntax::expr::{self as syntax_expr, Expr};
use crate::circuit::openqasm::syntax::stream::with_stack;

use super::*;

/// Lower `expr`, folding every subtree with no runtime leaf through `fold`. A
/// call `function` names lowers to an `extern` call.
pub(in crate::circuit::openqasm) fn lower(
    expr: &Expr,
    line: usize,
    leaf: &impl Fn(&Expr) -> Result<Option<ClassicalExpr>>,
    fold: &impl Fn(&Expr) -> Result<ClassicalValue>,
    function: &impl Fn(&str) -> Option<Arc<ExternFunction>>,
) -> Result<ClassicalExpr> {
    with_stack(|| {
        if !reads_leaf(expr, leaf)? {
            return Ok(ClassicalExpr::Const(fold(expr)?));
        }
        let recurse = |inner: &Expr| lower(inner, line, leaf, fold, function);
        Ok(match expr {
            Expr::Ident(_) | Expr::Element(_) | Expr::Runtime(_) => match leaf(expr)? {
                Some(lowered) => lowered,
                None => {
                    return Err(unsupported(
                        line,
                        format!("`{expr}`, an array indexed by a runtime value"),
                    ));
                }
            },
            Expr::Negate(inner) => ClassicalExpr::unary(UnaryOp::Neg, recurse(inner)?),
            Expr::Not(inner) => ClassicalExpr::unary(UnaryOp::Not, recurse(inner)?),
            Expr::BitNot(inner) => ClassicalExpr::unary(UnaryOp::BitNot, recurse(inner)?),
            Expr::Binary { op, left, right } => {
                ClassicalExpr::binary(*op, recurse(left)?, recurse(right)?)
            }
            Expr::Call(call) => {
                let Some(function) = function(call.name) else {
                    if let Some(op) = runtime_unary_builtin(call.name) {
                        let [arg] = call.args.as_slice() else {
                            return Err(parse_error(
                                line,
                                format!(
                                    "`{}` takes 1 argument(s), got {}",
                                    call.name,
                                    call.args.len()
                                ),
                            ));
                        };
                        return Ok(ClassicalExpr::unary(op, recurse(arg)?));
                    }
                    if call.name == "pow" {
                        let [base, exp] = call.args.as_slice() else {
                            return Err(parse_error(
                                line,
                                format!("`pow` takes 2 argument(s), got {}", call.args.len()),
                            ));
                        };
                        return Ok(ClassicalExpr::binary(
                            BinaryOp::Pow,
                            recurse(base)?,
                            recurse(exp)?,
                        ));
                    }
                    return Err(unsupported(
                        line,
                        format!(
                            "builtin `{}` over a runtime value; only operators, math builtins, \
                             `popcount` and `extern` calls run at runtime",
                            call.name
                        ),
                    ));
                };
                Parser::check_extern_arity(&function, call.args.len(), line)?;
                let args = call.args.iter().map(recurse).collect::<Result<_>>()?;
                ClassicalExpr::Extern(Box::new(ExternCall::bound(function, args)))
            }
            Expr::Cast(cast) if cast.ty == syntax_expr::CastType::Complex => {
                return Err(runtime_complex(line));
            }
            Expr::Cast(cast) => {
                let width = match &cast.width {
                    Some(width) => Some(cast.ty.width(fold(width)?, line)?),
                    None => None,
                };
                if cast.ty == syntax_expr::CastType::Angle && width.is_some() {
                    return Err(unsupported(line, "a fixed-width runtime angle cast"));
                }
                ClassicalExpr::cast(cast.ty.runtime(width), recurse(&cast.value)?)
            }
            Expr::Range(_) | Expr::Concat(_) | Expr::Set(_) => {
                return Err(unsupported(
                    line,
                    format!("`{expr}`, a slice or array join over a runtime value"),
                ));
            }
            Expr::Number(_) | Expr::Complex(_) | Expr::Duration(_) | Expr::DurationOf(_) => {
                unreachable!("a literal reads no runtime leaf")
            }
        })
    })
}

/// `(param_count, qubit_arity, budget_units)` for standard gates lowered with
/// runtime angles.
pub(in crate::circuit::openqasm) fn runtime_gate_shape(
    name: &str,
) -> Option<(usize, usize, usize)> {
    Some(match name {
        "rx" | "ry" | "rz" | "p" | "phase" | "phaseshift" | "u1" => (1, 1, 1),
        "rzz" | "zz" => (1, 2, 1),
        "u2" | "r" | "prx" => (2, 1, 3),
        "u3" | "u" => (3, 1, 3),
        "U" => (3, 1, 7),
        "cp" | "cphase" | "cphaseshift" | "cu1" => (1, 2, 3),
        "crz" => (1, 2, 2),
        "crx" => (1, 2, 4),
        "cry" => (1, 2, 6),
        "rxx" | "xx" => (1, 2, 5),
        "ryy" | "yy" => (1, 2, 9),
        "cu" => (4, 2, 8),
        "cu3" => (3, 2, 8),
        _ => return None,
    })
}

pub(in crate::circuit::openqasm) struct RuntimeEmitter<'b> {
    pub(in crate::circuit::openqasm) builder: &'b mut DynamicProgramBuilder,
}

impl AngleEmitter for RuntimeEmitter<'_> {
    type Angle = ClassicalExpr;

    fn zero(&self) -> ClassicalExpr {
        ClassicalExpr::from(0.0)
    }

    fn constant(&self, value: f64) -> ClassicalExpr {
        ClassicalExpr::from(value)
    }

    fn linear(&self, terms: &[(f64, &ClassicalExpr)]) -> ClassicalExpr {
        let mut iter = terms.iter();
        let Some(&(first_coeff, first_angle)) = iter.next() else {
            return ClassicalExpr::from(0.0);
        };
        let scale_term = |coeff: f64, angle: &ClassicalExpr| {
            if coeff == 1.0 {
                angle.clone()
            } else if coeff == -1.0 {
                expr_neg(angle.clone())
            } else {
                expr_scale(angle.clone(), coeff)
            }
        };
        let mut acc = scale_term(first_coeff, first_angle);
        for &(coeff, angle) in iter {
            if coeff < 0.0 {
                acc = expr_sub(acc, scale_term(-coeff, angle));
            } else {
                acc = expr_add(acc, scale_term(coeff, angle));
            }
        }
        acc
    }

    fn emit_gate(&mut self, gate: Gate, targets: &[usize]) {
        self.builder.add_gate(gate, targets);
    }

    fn emit_rotation_nonzero(
        &mut self,
        kind: RotationKind,
        targets: &[usize],
        angle: ClassicalExpr,
    ) {
        if !matches!(&angle, ClassicalExpr::Const(v) if v.to_float() == 0.0) {
            self.builder.add_rotation(kind, targets, angle);
        }
    }
}

pub(in crate::circuit::openqasm) fn expr_neg(expr: ClassicalExpr) -> ClassicalExpr {
    ClassicalExpr::unary(UnaryOp::Neg, expr)
}

pub(in crate::circuit::openqasm) fn expr_scale(expr: ClassicalExpr, factor: f64) -> ClassicalExpr {
    ClassicalExpr::binary(BinaryOp::Mul, expr, ClassicalExpr::from(factor))
}

pub(in crate::circuit::openqasm) fn expr_add(
    lhs: ClassicalExpr,
    rhs: ClassicalExpr,
) -> ClassicalExpr {
    ClassicalExpr::binary(BinaryOp::Add, lhs, rhs)
}

pub(in crate::circuit::openqasm) fn expr_sub(
    lhs: ClassicalExpr,
    rhs: ClassicalExpr,
) -> ClassicalExpr {
    ClassicalExpr::binary(BinaryOp::Sub, lhs, rhs)
}

/// The decline for a complex value a measurement or a loop decides, which the
/// runtime value set has no type for.
pub(in crate::circuit::openqasm) fn runtime_complex(line: usize) -> PrismError {
    unsupported(
        line,
        "a `complex` value that a measurement or a loop decides",
    )
}

/// The expression a static condition form spells, for a condition over
/// variables rather than bits.
pub(in crate::circuit::openqasm) fn condition_expr<'a>(
    condition: &Condition<'a>,
) -> Result<Expr<'a>> {
    let binary = |op, left, right| Expr::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
    };
    let compare = |op: ast::CmpOp| match op {
        ast::CmpOp::Equal => BinaryOp::Eq,
        ast::CmpOp::NotEqual => BinaryOp::Ne,
    };
    Ok(match condition {
        Condition::Expr(expr) => expr.clone(),
        Condition::Truthy(operand) => operand_expr(operand)?,
        Condition::Negated(operand) => Expr::Not(Box::new(operand_expr(operand)?)),
        Condition::Compare { lhs, op, rhs } => {
            binary(compare(*op), operand_expr(lhs)?, rhs.clone())
        }
        Condition::Parity {
            bits,
            compare: test,
        } => {
            let mut parity = None;
            for bit in bits {
                let next = operand_expr(bit)?;
                parity = Some(match parity {
                    None => next,
                    Some(acc) => binary(BinaryOp::BitXor, acc, next),
                });
            }
            let parity = parity.expect("a parity names at least two bits");
            match test {
                None => binary(BinaryOp::Eq, parity, Expr::Number(ClassicalValue::Int(1))),
                Some((op, rhs)) => binary(compare(*op), parity, rhs.clone()),
            }
        }
    })
}

/// An operand standing where a value belongs: a name, or one element of it.
pub(in crate::circuit::openqasm) fn operand_expr<'a>(operand: &Operand<'a>) -> Result<Expr<'a>> {
    let Some(name) = operand.register() else {
        return Err(parse_error(
            operand.line,
            format!("`{}` is a qubit where a value belongs", operand.describe()),
        ));
    };
    Ok(match &operand.index {
        None => Expr::Ident(name),
        Some(ast::Index::Single(index)) => Expr::Element(Box::new(syntax_expr::Element {
            array: name,
            indices: vec![index.clone()],
        })),
        Some(_) => {
            return Err(unsupported(
                operand.line,
                format!("`{}`, a slice read as a runtime value", operand.describe()),
            ));
        }
    })
}

impl<'a> Parser<'a> {
    /// A classical bit or bits a name stands for, read as a value.
    pub(in crate::circuit::openqasm) fn bit_leaf(
        &self,
        name: &str,
        line: usize,
    ) -> Result<Option<ClassicalExpr>> {
        if let Some(alias) = self.params.get(name) {
            return Self::alias_bit_leaf(name, alias, line);
        }
        if let Some(register) = self.cregs.get(name) {
            return register_read(register.offset, register.size, line).map(Some);
        }
        match self.aliases.get(name) {
            Some(alias) => Self::alias_bit_leaf(name, alias, line),
            None => Ok(None),
        }
    }

    pub(in crate::circuit::openqasm) fn alias_bit_leaf(
        name: &str,
        alias: &Alias,
        line: usize,
    ) -> Result<Option<ClassicalExpr>> {
        if alias.kind != ast::RegisterKind::Classical {
            return Ok(None);
        }
        let contiguous = alias.indices.windows(2).all(|pair| pair[1] == pair[0] + 1);
        if !contiguous {
            return Err(unsupported(
                line,
                format!("alias `{name}` read as a value; its bits do not run in order"),
            ));
        }
        register_read(alias.indices[0], alias.indices.len(), line).map(Some)
    }

    pub(in crate::circuit::openqasm) fn declare_for_runtime_var(
        &mut self,
        name: &'a str,
        ty: RuntimeType,
        bit_value: bool,
        line: usize,
    ) -> Result<VarId> {
        self.require_streaming("a runtime loop variable", line)?;
        let var = self
            .state()
            .builder
            .declare(name, ty, ClassicalValue::Int(0));
        self.state().vars.insert(name, var);
        if bit_value {
            self.state().bit_values.insert(name, 1);
        }
        Ok(var)
    }

    pub(in crate::circuit::openqasm) fn assign_for_runtime_var(
        &mut self,
        var: VarId,
        value: ClassicalExpr,
    ) {
        self.state().builder.assign(var, value);
    }

    /// The runtime value an identifier or an element stands for, `None` when
    /// it folds at parse time.
    pub(in crate::circuit::openqasm) fn runtime_leaf(
        &self,
        expr: &Expr,
        line: usize,
    ) -> Result<Option<ClassicalExpr>> {
        match expr {
            Expr::Runtime(var) => Ok(Some(ClassicalExpr::Var(*var))),
            Expr::Ident(name) => {
                if let Some(var) = self.runtime_var(name) {
                    return Ok(Some(ClassicalExpr::Var(var)));
                }
                self.bit_leaf(name, line)
            }
            Expr::Element(element) => {
                if let Some(var) = self.runtime_var(element.array) {
                    if self
                        .dynamic
                        .as_ref()
                        .is_some_and(|state| state.bit_values.contains_key(element.array))
                    {
                        let argument = ast::Argument::Value(expr.clone());
                        return Ok(self
                            .runtime_bit_argument(&argument, line)?
                            .map(|(_, value)| value));
                    }
                    let Some(at) = self.int_bit(element, line)? else {
                        return Ok(None);
                    };
                    let shifted = ClassicalExpr::binary(
                        dynamic::BinaryOp::Shr,
                        ClassicalExpr::Var(var),
                        ClassicalExpr::Const(ClassicalValue::Int(at.into())),
                    );
                    return Ok(Some(ClassicalExpr::binary(
                        dynamic::BinaryOp::BitAnd,
                        shifted,
                        ClassicalExpr::Const(ClassicalValue::Int(1)),
                    )));
                }
                if !self.is_bit_name(element.array) {
                    return Ok(None);
                }
                let operand = Operand {
                    name: ast::OperandName::Register(element.array),
                    index: match element.indices.as_slice() {
                        [index] => Some(subscript(index)),
                        _ => {
                            return Err(parse_error(
                                line,
                                format!("`{expr}` indexes a bit register more than once"),
                            ));
                        }
                    },
                    line,
                };
                bits_read(&self.bits_of(&operand)?, line).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// Whether `expr` reads a runtime variable or a classical bit, which is
    /// what keeps it from folding at parse time.
    pub(in crate::circuit::openqasm) fn reads_runtime(&self, expr: &Expr) -> bool {
        if self.dynamic.is_none() {
            return false;
        }
        reads_leaf(expr, &|leaf| self.runtime_leaf(leaf, 0)).unwrap_or(true)
    }

    /// Reject a runtime value where a parse-time constant belongs.
    pub(in crate::circuit::openqasm) fn reject_runtime(
        &self,
        expr: &Expr,
        line: usize,
    ) -> Result<()> {
        if self.reads_runtime(expr) {
            return Err(unsupported(
                line,
                format!("`{expr}` reads a runtime value where a parse-time constant belongs"),
            ));
        }
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn lower_expr(
        &self,
        expr: &Expr,
        line: usize,
    ) -> Result<ClassicalExpr> {
        lower(
            expr,
            line,
            &|leaf| self.runtime_leaf(leaf, line),
            &|folded| self.typed_of(folded, line),
            &|name| self.externs.get(name).cloned(),
        )
    }

    pub(in crate::circuit::openqasm) fn lower_condition(
        &self,
        condition: &Condition,
        line: usize,
    ) -> Result<ClassicalExpr> {
        self.lower_expr(&condition_expr(condition)?, line)
    }

    pub(in crate::circuit::openqasm) fn decided(&self, condition: &Condition) -> Decided {
        let general = matches!(condition, Condition::Expr(_));
        let Ok(expr) = condition_expr(condition) else {
            return Decided::Bits;
        };
        let runtime = Cell::new(false);
        let bits = Cell::new(false);
        let _ = reads_leaf(&expr, &|leaf: &Expr| {
            match self.runtime_leaf(leaf, 0) {
                Ok(Some(ClassicalExpr::Var(_))) => runtime.set(true),
                Ok(Some(_)) | Err(_) => bits.set(true),
                Ok(None) => {}
            }
            Ok(None)
        });
        Decided::classify(runtime.get(), bits.get(), general)
    }

    // ---------------------------------------------------------- declarations

    /// The parse-time type of a `float[n]` or `angle[n]` declaration.
    pub(in crate::circuit::openqasm) fn real_type(
        &self,
        ty: &str,
        width: Option<&Expr>,
        line: usize,
    ) -> Result<ClassicalType> {
        let float = ty != "angle";
        let bits = width
            .map(|width| {
                let bits = self.integer_of(width, line)?;
                let fits = if float {
                    matches!(bits, 16 | 32 | 64 | 128)
                } else {
                    (1..=64).contains(&bits)
                };
                let range = if float {
                    "16, 32, 64 or 128"
                } else {
                    "1 to 64"
                };
                fits.then_some(bits as u32)
                    .ok_or_else(|| parse_error(line, format!("`{ty}[{bits}]` needs {range} bits")))
            })
            .transpose()?;
        Ok(if float {
            ClassicalType::Float(bits.unwrap_or(64))
        } else {
            ClassicalType::Angle(bits)
        })
    }

    pub(in crate::circuit::openqasm) fn runtime_type(
        &self,
        ty: &str,
        width: Option<&Expr>,
        line: usize,
    ) -> Result<RuntimeType> {
        if matches!(ty, "float" | "angle") {
            return Ok(match self.real_type(ty, width, line)? {
                ClassicalType::Float(width) => RuntimeType::Float { width },
                ClassicalType::Angle(Some(_)) => {
                    return Err(unsupported(line, "a fixed-width runtime angle"));
                }
                _ => RuntimeType::Angle,
            });
        }
        let bits = match width {
            None => 64,
            Some(width) => {
                let bits = self.integer_of(width, line)?;
                u32::try_from(bits)
                    .ok()
                    .filter(|bits| (1..=64).contains(bits))
                    .ok_or_else(|| {
                        parse_error(line, format!("`{ty}[{bits}]` needs 1 to 64 bits"))
                    })?
            }
        };
        Ok(match ty {
            "int" => RuntimeType::Int { width: bits },
            "uint" => RuntimeType::Uint { width: bits },
            "bool" => RuntimeType::Bool,
            other => {
                return Err(unsupported(
                    line,
                    format!("a `{other}` whose value a measurement or a loop decides"),
                ));
            }
        })
    }

    /// Declare a variable that lives at runtime.
    pub(in crate::circuit::openqasm) fn declare_runtime(
        &mut self,
        constant: bool,
        ty: &str,
        width: Option<&Expr<'a>>,
        name: &'a str,
        value: Option<&Expr<'a>>,
        line: usize,
    ) -> Result<()> {
        if constant {
            return Err(unsupported(
                line,
                format!("`const {name}` initializer needs a parse-time constant"),
            ));
        }
        let runtime_type = self.runtime_type(ty, width, line)?;
        self.reject_redeclaration(name, line)?;
        let value = match value {
            Some(value) => self.lower_expr(value, line)?,
            None => ClassicalExpr::Const(ClassicalValue::Int(0)),
        };
        let once = self.dynamic.as_ref().is_some_and(|state| state.repeat == 0);
        let var = match (&value, once) {
            (ClassicalExpr::Const(initial), true) => {
                self.state().builder.declare(name, runtime_type, *initial)
            }
            _ => {
                self.require_streaming("a runtime declaration", line)?;
                let builder = &mut self.state().builder;
                let var = builder.declare(name, runtime_type, ClassicalValue::Int(0));
                builder.assign(var, value);
                var
            }
        };
        let kind = match runtime_type {
            RuntimeType::Bool => ClassicalType::Bool,
            RuntimeType::Float { width } => ClassicalType::Float(width),
            RuntimeType::Angle => ClassicalType::Angle(None),
            integer => ClassicalType::Int(integer),
        };
        let decl = ClassicalDecl {
            ty: kind,
            constant: false,
            value: None,
        };
        if Rc::make_mut(&mut self.classical)
            .insert(name, decl)
            .is_none()
        {
            self.declared.push(name);
        }
        self.state().vars.insert(name, var);
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn assign_runtime(
        &mut self,
        var: VarId,
        op: Option<AssignOp>,
        value: &Expr<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("a runtime assignment", line)?;
        let mut value = self.lower_expr(value, line)?;
        if let Some(op) = op {
            value = ClassicalExpr::binary(op.binary(), ClassicalExpr::Var(var), value);
        }
        self.state().builder.assign(var, value);
        Ok(())
    }

    // ------------------------------------------------------------- rotations

    /// Whether a gate argument reads a runtime value.
    pub(in crate::circuit::openqasm) fn argument_is_runtime(
        &self,
        argument: &ast::Argument,
    ) -> bool {
        match argument {
            ast::Argument::Value(expr) => self.reads_runtime(expr),
            ast::Argument::Operand(operand) => {
                operand_expr(operand).is_ok_and(|expr| self.reads_runtime(&expr))
            }
        }
    }

    /// A gate whose angle or angles are computed at runtime.
    pub(in crate::circuit::openqasm) fn exec_runtime_rotation(
        &mut self,
        modifiers: &[ast::Modifier],
        name: &str,
        params: &[ast::Argument],
        operands: &[Operand],
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if self.def_defs.contains_key(name) {
            return Err(unsupported(
                line,
                format!("a runtime value as an argument to def `{name}`"),
            ));
        }
        let shape = if modifiers.is_empty() && !self.gate_defs.contains_key(name) {
            runtime_gate_shape(name)
        } else {
            None
        };
        let Some((expected_params, arity, ops_per_site)) = shape else {
            return Err(unsupported(
                line,
                format!(
                    "a runtime angle on `{name}`; only unmodified standard rotations and \
                     controlled rotations take runtime angles"
                ),
            ));
        };
        if params.len() != expected_params {
            return Err(parse_error(
                line,
                format!(
                    "`{name}` takes {expected_params} angle(s), got {}",
                    params.len()
                ),
            ));
        }
        let angles: SmallVec<[ClassicalExpr; 4]> = params
            .iter()
            .map(|param| match param {
                ast::Argument::Value(expr) => self.lower_expr(expr, line),
                ast::Argument::Operand(operand) => self.lower_expr(&operand_expr(operand)?, line),
            })
            .collect::<Result<_>>()?;
        self.require_streaming("a runtime angle", line)?;
        let resolved: SmallVec<[SmallVec<[usize; 4]>; 4]> = operands
            .iter()
            .map(|operand| self.qubits_of(operand))
            .collect::<Result<_>>()?;
        let width = self.broadcast_length(&resolved, name, line)?;
        self.charge(width.saturating_mul(ops_per_site), line)?;
        self.flush(std::mem::take(out));
        for at in 0..width {
            let qubits: SmallVec<[usize; 4]> = resolved
                .iter()
                .map(|entry| {
                    if entry.len() == 1 {
                        entry[0]
                    } else {
                        entry[at]
                    }
                })
                .collect();
            if qubits.len() != arity {
                return Err(PrismError::GateArity {
                    gate: name.to_string(),
                    expected: arity,
                    got: qubits.len(),
                });
            }
            Self::check_distinct_qubits(name, &qubits, 0, line)?;
            self.emit_runtime_gate(name, &angles, &qubits);
        }
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn emit_runtime_gate(
        &mut self,
        name: &str,
        angles: &[ClassicalExpr],
        qubits: &[usize],
    ) {
        match name {
            "rx" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Rx, qubits, angles[0].clone());
            }
            "ry" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Ry, qubits, angles[0].clone());
            }
            "rz" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Rz, qubits, angles[0].clone());
            }
            "p" | "phase" | "phaseshift" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Phase, qubits, angles[0].clone());
            }
            "rzz" | "zz" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Rzz, qubits, angles[0].clone());
            }
            "rxx" | "xx" => {
                let (q0, q1) = (qubits[0], qubits[1]);
                self.state()
                    .builder
                    .add_gate(Gate::H, &[q0])
                    .add_gate(Gate::H, &[q1]);
                self.state()
                    .builder
                    .add_rotation(RotationKind::Rzz, &[q0, q1], angles[0].clone());
                self.state()
                    .builder
                    .add_gate(Gate::H, &[q0])
                    .add_gate(Gate::H, &[q1]);
            }
            "ryy" | "yy" => {
                let (q0, q1) = (qubits[0], qubits[1]);
                self.state()
                    .builder
                    .add_gate(Gate::Sdg, &[q0])
                    .add_gate(Gate::H, &[q0])
                    .add_gate(Gate::Sdg, &[q1])
                    .add_gate(Gate::H, &[q1]);
                self.state()
                    .builder
                    .add_rotation(RotationKind::Rzz, &[q0, q1], angles[0].clone());
                self.state()
                    .builder
                    .add_gate(Gate::H, &[q0])
                    .add_gate(Gate::S, &[q0])
                    .add_gate(Gate::H, &[q1])
                    .add_gate(Gate::S, &[q1]);
            }
            _ => {
                let mut emitter = RuntimeEmitter {
                    builder: &mut self.state().builder,
                };
                if !emitter.emit_decomposed(name, angles, qubits) {
                    unreachable!("checked by runtime_gate_shape");
                }
            }
        }
    }
}
