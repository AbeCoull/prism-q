//! Lowering a program with runtime control flow into a [`DynamicProgram`].
//!
//! A pass over the tree first decides which classical variables live at
//! runtime: one written under a loop or a measured condition its declaration
//! sits outside, or assigned from a measured bit or another runtime variable.
//! Every other variable folds at parse time exactly as [`parse`] folds it, so a
//! program with no runtime control flow lowers to the circuit `parse` returns.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use super::runtime_analysis::RuntimeAnalysis;
use super::*;
use crate::circuit::dynamic::{
    self as dynamic, BinaryOp, ClassicalExpr, ClassicalType as RuntimeType, ClassicalValue,
    DynamicProgram, DynamicProgramBuilder, ExternCall, ExternFunction, RotationKind, UnaryOp,
    VarId,
};
use crate::circuit::openqasm::syntax::ast::{AssignOp, Block, Condition, Operand, Stmt};
use crate::circuit::openqasm::syntax::expr::{self as syntax_expr, Expr};
use crate::circuit::openqasm::syntax::stream::{Stream, with_stack};
use crate::circuit::openqasm::syntax::{lexer, parser as syntax};

/// Budget units a block of an unrolled loop costs, sized so a pass of blocks
/// holds about the memory per unit of an ordinary unrolled pass.
const BLOCK_UNITS: usize = 2;

/// What the evaluator carries while lowering into a control-flow graph.
pub(super) struct DynamicState<'a> {
    builder: DynamicProgramBuilder,
    analysis: RuntimeAnalysis,
    /// Runtime variables in scope, by name.
    pub(super) vars: HashMap<&'a str, VarId>,
    pub(super) bit_values: HashMap<&'a str, usize>,
    /// Nesting of guarded regions being collected into one instruction, where
    /// nothing may open a block.
    collecting: usize,
    /// Constructs a declaration may run under other than once per shot: loop
    /// bodies and branches decided at runtime.
    repeat: usize,
    /// Blocks the passes of unrolled loops have charged to the budget.
    charged_blocks: usize,
}

/// Statement keys: the address of the statement in the tree, which every pass
/// over one body sees unchanged.
pub(super) fn key(stmt: &Stmt) -> usize {
    stmt as *const Stmt as usize
}

fn scalar_runtime_type(kind: ClassicalType, line: usize) -> Result<RuntimeType> {
    Ok(match kind {
        ClassicalType::Int(ty) => ty,
        ClassicalType::Float(width) => RuntimeType::Float { width },
        ClassicalType::Bool => RuntimeType::Bool,
        ClassicalType::Angle(None) => RuntimeType::Angle,
        ClassicalType::Complex(_) => return Err(runtime_complex(line)),
        ClassicalType::Angle(Some(_)) | ClassicalType::Duration | ClassicalType::Stretch => {
            return Err(unsupported(
                line,
                "a runtime duration or fixed-width angle in a subroutine",
            ));
        }
    })
}

/// Parse an OpenQASM 3.0 program that may need runtime control flow into a
/// [`DynamicProgram`].
///
/// Reads everything [`parse`] reads, plus `while` loops, `break`, `continue` and
/// `end` under a measured branch, conditions and assignments over the full
/// classical operator set (`&&`, `||`, `!`, comparisons, `&`, `|`, `^`, `~`,
/// shifts), runtime math builtins (`sin`, `cos`, `tan`, `arcsin`/`asin`,
/// `arccos`/`acos`, `arctan`/`atan`, `exp`, `sqrt`, `log`/`ln`, `abs`, `floor`,
/// `ceiling`/`ceil`, `pow`, `popcount`), classical bits and registers read as
/// values, writes to a variable under a measured `if`, runtime angles on
/// standard rotations and controlled rotations (`rx`, `ry`, `rz`, `p`/`phase`/
/// `u1`, `u2`, `u3`/`u`/`U`, `r`/`prx`, `rzz`/`rxx`/`ryy`, `cp`/`cphase`/`cu1`,
/// `crx`, `cry`, `crz`, `cu`, `cu3`), and runtime arguments and return values
/// in `def` calls. A variable written only where its value is known at parse
/// time still folds there, so a program `parse` accepts lowers to one block
/// holding the same circuit.
///
/// An `input` needs a value from [`parse_dynamic_with_inputs`]: a program
/// holds no slot to bind, so an unsupplied `float` or `angle` input returns
/// [`PrismError::UnsupportedConstruct`].
///
/// Declined, each with [`PrismError::UnsupportedConstruct`]: a register or
/// array whose contents a loop or measurement decides, a runtime value where a
/// parse-time constant belongs (an index, a loop bound, a gate angle outside
/// the standard rotations above), a runtime argument to a `def` written as a
/// gate application rather than a call, a builtin without a runtime form, and a
/// measurement into a variable rather than a bit.
///
/// # Errors
///
/// Returns [`PrismError`] for any parse failure or unsupported construct.
///
/// # Examples
///
/// ```
/// use prism_q::circuit::openqasm;
/// use prism_q::simulate_program;
///
/// let program = openqasm::parse_dynamic(
///     "OPENQASM 3.0;
///      qubit[1] q;
///      bit[1] c;
///      h q[0];
///      c[0] = measure q[0];
///      while (c[0]) { reset q[0]; h q[0]; c[0] = measure q[0]; }",
/// )?;
/// let shots = simulate_program(&program).seed(42).shots(100)?;
/// assert!(shots.shots.iter().all(|shot| !shot[0]));
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn parse_dynamic(input: &str) -> Result<DynamicProgram> {
    parse_dynamic_with_inputs(input, &[])
}

/// [`parse_dynamic`] with values for the program's `input` declarations, by
/// name, each folded as a declaration of its type initialized to the value.
///
/// # Errors
///
/// Same conditions as [`parse_dynamic`], plus [`PrismError::InvalidParameter`]
/// for a name supplied twice or matching no `input`, and for an unsupplied
/// `input` of a type other than `float` and `angle`.
pub fn parse_dynamic_with_inputs(
    input: &str,
    inputs: &[(&str, ClassicalValue)],
) -> Result<DynamicProgram> {
    with_stack(|| parse_dynamic_within(input, inputs, None, MAX_EXPANSION))
}

/// [`parse_dynamic_with_inputs`] with functions for the program's `extern`
/// declarations.
///
/// A call over a measured bit or a runtime variable lowers to
/// [`ClassicalExpr::Extern`] and runs when a shot evaluates it, so its value
/// may feed a condition, an assignment, a bit write or a runtime rotation
/// angle. A call whose arguments fold at parse time runs once, there.
///
/// # Errors
///
/// Same conditions as [`parse_dynamic_with_inputs`], plus those [`Externs`]
/// lists.
pub fn parse_dynamic_with_externs(
    input: &str,
    inputs: &[(&str, ClassicalValue)],
    externs: &Externs,
) -> Result<DynamicProgram> {
    with_stack(|| parse_dynamic_within(input, inputs, Some(externs), MAX_EXPANSION))
}

/// [`parse_dynamic_with_externs`] with `budget` units of expansion in place of
/// the default.
pub(super) fn parse_dynamic_within(
    input: &str,
    inputs: &[(&str, ClassicalValue)],
    externs: Option<&Externs>,
    budget: usize,
) -> Result<DynamicProgram> {
    let tokens = lexer::tokenize(input)?;
    let program = syntax::parse_dynamic_program(&tokens)?;
    let mut parser = Parser::new_with(input, Dialect::Native);
    parser.supply(inputs)?;
    if let Some(externs) = externs {
        parser.link_externs(externs);
    }
    parser.expansion_left.set(budget);
    parser.private_bits = Some(Rc::default());
    parser.dynamic = Some(Box::new(DynamicState {
        builder: DynamicProgramBuilder::new(0, 0),
        analysis: RuntimeAnalysis::of(&program),
        vars: HashMap::new(),
        bit_values: HashMap::new(),
        collecting: 0,
        repeat: 0,
        charged_blocks: 0,
    }));
    if let Some(width) = super::eval::physical_width(&program)? {
        parser.physical = true;
        parser.total_qubits = width;
    }
    let tail = parser.execute(&program)?;
    parser.check_supplied()?;
    parser.flush(tail);
    let state = parser.dynamic.take().expect("installed above");
    let mut builder = state.builder;
    let private = parser.private_bits.as_ref().map_or(0, |taken| taken.get());
    if private > 0 {
        builder.move_bits(PRIVATE_BITS, parser.total_cbits);
    }
    builder.resize(parser.total_qubits, parser.total_cbits + private);
    Ok(builder.build()?.with_private_bits(private))
}

/// Lower `text` against a builder's variables and its bits, which read as the
/// register `c`.
pub(crate) fn builder_expr(text: &str, builder: &DynamicProgramBuilder) -> Result<ClassicalExpr> {
    let tokens = lexer::tokenize(text)?;
    let mut stream = Stream::dynamic(&tokens);
    let expr = syntax_expr::parse(&mut stream)?;
    if !stream.at_end() {
        return Err(stream.expected("the end of the expression"));
    }
    let bits = builder.num_classical_bits();
    lower(
        &expr,
        1,
        &|leaf: &Expr| {
            Ok(match leaf {
                Expr::Ident(name) => match builder.variable(name) {
                    Some(var) => Some(ClassicalExpr::Var(var)),
                    None if *name == "c" => Some(register_read(0, bits, 1)?),
                    None => None,
                },
                Expr::Element(element) if element.array == "c" => {
                    let [index] = element.indices.as_slice() else {
                        return Err(parse_error(1, "`c` takes one index"));
                    };
                    match syntax_expr::eval(index, 1, None)? {
                        ClassicalValue::Int(at) if at >= 0 => Some(ClassicalExpr::Bit(at as usize)),
                        at => {
                            let at = at.to_float();
                            return Err(parse_error(1, format!("`c[{at}]` is not a bit")));
                        }
                    }
                }
                _ => None,
            })
        },
        &|folded: &Expr| syntax_expr::eval(folded, 1, None),
        &|_| None,
    )
}

/// `bits[offset..offset + size]` as an unsigned value, or one bit.
/// One subscript of a bit register read in an expression, where a range or a
/// set parses as a value.
fn subscript<'e>(index: &Expr<'e>) -> ast::Index<'e> {
    match index {
        Expr::Range(range) => ast::Index::Range(range.clone()),
        Expr::Set(entries) => ast::Index::Set(entries.clone()),
        single => ast::Index::Single(single.clone()),
    }
}

/// `bits` read as one unsigned value, the first bit lowest.
fn bits_read(bits: &[usize], line: usize) -> Result<ClassicalExpr> {
    if bits.is_empty() {
        return Err(parse_error(line, "a bit register read selects no bits"));
    }
    let contiguous = bits.windows(2).all(|pair| pair[1] == pair[0] + 1);
    if contiguous || bits.len() > 64 {
        return register_read(bits[0], bits.len(), line);
    }
    let mut value = ClassicalExpr::Register {
        offset: bits[0],
        size: 1,
    };
    for (position, &bit) in bits.iter().enumerate().skip(1) {
        value = ClassicalExpr::binary(
            dynamic::BinaryOp::BitOr,
            value,
            ClassicalExpr::binary(
                dynamic::BinaryOp::Shl,
                ClassicalExpr::Register {
                    offset: bit,
                    size: 1,
                },
                ClassicalExpr::Const(ClassicalValue::Int(position as i128)),
            ),
        );
    }
    Ok(value)
}

fn register_read(offset: usize, size: usize, line: usize) -> Result<ClassicalExpr> {
    match size {
        1 => Ok(ClassicalExpr::Bit(offset)),
        2..=64 => Ok(ClassicalExpr::Register { offset, size }),
        _ => Err(unsupported(
            line,
            format!("a {size}-bit register read as a value, past the 64 a value holds"),
        )),
    }
}

pub(super) fn bits_value(bits: &[usize], line: usize) -> Result<ClassicalExpr> {
    if bits.is_empty() || bits.len() > 64 {
        return Err(unsupported(
            line,
            "a subroutine bit value wider than 64 bits",
        ));
    }
    if bits.windows(2).all(|pair| pair[1] == pair[0] + 1) {
        return register_read(bits[0], bits.len(), line);
    }
    let mut value = ClassicalExpr::Bit(bits[0]);
    for (at, &bit) in bits.iter().enumerate().skip(1) {
        value = ClassicalExpr::binary(
            dynamic::BinaryOp::BitOr,
            value,
            ClassicalExpr::binary(
                dynamic::BinaryOp::Shl,
                ClassicalExpr::Bit(bit),
                ClassicalExpr::Const(ClassicalValue::Int(at as i128)),
            ),
        );
    }
    Ok(value)
}

/// Whether some leaf of `expr` is a runtime value according to `leaf`.
pub(super) fn reads_leaf(
    expr: &Expr,
    leaf: &impl Fn(&Expr) -> Result<Option<ClassicalExpr>>,
) -> Result<bool> {
    with_stack(|| {
        Ok(match expr {
            Expr::Number(_) | Expr::Complex(_) | Expr::Duration(_) | Expr::DurationOf(_) => false,
            Expr::Ident(_) | Expr::Runtime(_) => leaf(expr)?.is_some(),
            Expr::Element(element) => {
                leaf(expr)?.is_some()
                    || element.indices.iter().try_fold(false, |seen, index| {
                        Ok::<_, PrismError>(seen || reads_leaf(index, leaf)?)
                    })?
            }
            Expr::Negate(inner) | Expr::Not(inner) | Expr::BitNot(inner) => {
                reads_leaf(inner, leaf)?
            }
            Expr::Binary { left, right, .. } => reads_leaf(left, leaf)? || reads_leaf(right, leaf)?,
            Expr::Call(call) => call.args.iter().try_fold(false, |seen, arg| {
                Ok::<_, PrismError>(seen || reads_leaf(arg, leaf)?)
            })?,
            Expr::Cast(cast) => reads_leaf(&cast.value, leaf)?,
            Expr::Range(range) => range.bounds().try_fold(false, |seen, bound| {
                Ok::<_, PrismError>(seen || reads_leaf(bound, leaf)?)
            })?,
            Expr::Concat(parts) | Expr::Set(parts) => {
                parts.iter().try_fold(false, |seen, part| {
                    Ok::<_, PrismError>(seen || reads_leaf(part, leaf)?)
                })?
            }
        })
    })
}

fn runtime_unary_builtin(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "popcount" => UnaryOp::Popcount,
        "sin" => UnaryOp::Sin,
        "cos" => UnaryOp::Cos,
        "tan" => UnaryOp::Tan,
        "arcsin" | "asin" => UnaryOp::Asin,
        "arccos" | "acos" => UnaryOp::Acos,
        "arctan" | "atan" => UnaryOp::Atan,
        "exp" => UnaryOp::Exp,
        "sqrt" => UnaryOp::Sqrt,
        "log" | "ln" => UnaryOp::Ln,
        "abs" => UnaryOp::Abs,
        "floor" => UnaryOp::Floor,
        "ceiling" | "ceil" => UnaryOp::Ceil,
        _ => return None,
    })
}

/// Lower `expr`, folding every subtree with no runtime leaf through `fold`. A
/// call `function` names lowers to an `extern` call.
fn lower(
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
fn runtime_gate_shape(name: &str) -> Option<(usize, usize, usize)> {
    Some(match name {
        "rx" | "ry" | "rz" | "p" | "phase" | "phaseshift" | "u1" => (1, 1, 1),
        "rzz" | "zz" => (1, 2, 1),
        "u2" | "r" | "prx" => (2, 1, 3),
        "u3" | "u" | "U" => (3, 1, 3),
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

fn expr_neg(expr: ClassicalExpr) -> ClassicalExpr {
    ClassicalExpr::unary(UnaryOp::Neg, expr)
}

fn expr_scale(expr: ClassicalExpr, factor: f64) -> ClassicalExpr {
    ClassicalExpr::binary(BinaryOp::Mul, expr, ClassicalExpr::from(factor))
}

fn expr_add(lhs: ClassicalExpr, rhs: ClassicalExpr) -> ClassicalExpr {
    ClassicalExpr::binary(BinaryOp::Add, lhs, rhs)
}

fn expr_sub(lhs: ClassicalExpr, rhs: ClassicalExpr) -> ClassicalExpr {
    ClassicalExpr::binary(BinaryOp::Sub, lhs, rhs)
}

/// The decline for a complex value a measurement or a loop decides, which the
/// runtime value set has no type for.
pub(super) fn runtime_complex(line: usize) -> PrismError {
    unsupported(
        line,
        "a `complex` value that a measurement or a loop decides",
    )
}

/// The expression a static condition form spells, for a condition over
/// variables rather than bits.
pub(super) fn condition_expr<'a>(condition: &Condition<'a>) -> Result<Expr<'a>> {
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
pub(super) fn operand_expr<'a>(operand: &Operand<'a>) -> Result<Expr<'a>> {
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

/// How a condition is decided.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Decided {
    /// At parse time: it reads neither a bit nor a runtime variable.
    Static,
    /// By a guard on measured bits, in one of the forms the instruction list
    /// has a condition for.
    Bits,
    /// By evaluating an expression when the program runs.
    Runtime,
}

impl Decided {
    /// Decide from whether the condition reads a runtime variable or a measured
    /// bit, and whether it is a general expression rather than a bit test.
    pub(super) fn classify(runtime: bool, bits: bool, general: bool) -> Decided {
        match (runtime, bits) {
            (true, _) => Decided::Runtime,
            (false, true) if general => Decided::Runtime,
            (false, true) => Decided::Bits,
            (false, false) => Decided::Static,
        }
    }
}

impl<'a> Parser<'a> {
    pub(super) fn resolve_short_circuit(
        &mut self,
        op: BinaryOp,
        left: &Expr<'a>,
        right: &Expr<'a>,
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<Expr<'a>> {
        self.require_streaming("a subroutine call under short-circuit evaluation", line)?;
        self.flush(std::mem::take(out));
        let left = self.lower_expr(left, line)?;
        let var = self.state().builder.declare(
            "short-circuit result",
            RuntimeType::Bool,
            ClassicalValue::Bool(false),
        );
        self.state()
            .builder
            .assign(var, ClassicalExpr::cast(RuntimeType::Bool, left.clone()));
        let condition = if op == BinaryOp::And {
            left
        } else {
            ClassicalExpr::unary(UnaryOp::Not, left)
        };
        self.state().builder.begin_if(condition);
        let right = self.resolve_calls(right, line, out)?;
        self.flush(std::mem::take(out));
        let value = self.lower_expr(&right, line)?;
        self.state()
            .builder
            .assign(var, ClassicalExpr::cast(RuntimeType::Bool, value));
        self.state().builder.end()?;
        Ok(Expr::Runtime(var))
    }
    pub(super) fn exec_runtime_return(
        &mut self,
        value: Option<&ast::ReturnValue<'a>>,
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        let frame = self.def_result.as_ref().expect("runtime call frame");
        let var = frame.result_var;
        let bits = frame.bits.clone();
        match (value, var) {
            (Some(ast::ReturnValue::Value(value)), Some(var)) => {
                let value = self.resolve_calls(value, line, out)?;
                let value = self.lower_expr(&value, line)?;
                self.flush(std::mem::take(out));
                self.state().builder.assign(var, value);
            }
            (Some(ast::ReturnValue::Measure(source)), None) => {
                out.extend(Self::build_measurements(
                    self.qubits_of(source)?,
                    bits,
                    line,
                )?);
            }
            (Some(ast::ReturnValue::Value(value)), None) if !bits.is_empty() => {
                let value = self.resolve_calls(value, line, out)?;
                let value = self.lower_expr(&value, line)?;
                if matches!(value, ClassicalExpr::Const(ClassicalValue::Float(_))) {
                    return Err(parse_error(line, "a bit result needs an integer or bool"));
                }
                self.flush(std::mem::take(out));
                self.write_classical_bits(&bits, value, line)?;
            }
            (Some(ast::ReturnValue::Measure(_)), Some(_)) => {
                return Err(unsupported(
                    line,
                    "a measurement returned as a classical scalar",
                ));
            }
            _ => {}
        }
        self.flush(std::mem::take(out));
        self.state().builder.return_from_call()?;
        self.def_result
            .as_mut()
            .expect("runtime call frame")
            .returned = true;
        Ok(())
    }

    pub(super) fn assign_bit_parameter(
        &mut self,
        assign: &ast::ElementAssign<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("a write to a copied bit parameter", line)?;
        let width = self.state().bit_values[assign.array];
        let [index] = assign.indices.as_slice() else {
            return Err(parse_error(line, "a bit parameter takes one index"));
        };
        let operand = Operand {
            name: ast::OperandName::Register(assign.array),
            index: Some(ast::Index::Single(index.clone())),
            line,
        };
        let picks = self.pick_indices(
            width,
            operand.index.as_ref().expect("bit index"),
            ast::RegisterKind::Classical,
            &operand,
        )?;
        let index = picks[0];
        let var = self
            .runtime_var(assign.array)
            .expect("copied bit parameter");
        let word = ClassicalExpr::Var(var);
        let bit = ClassicalExpr::binary(
            dynamic::BinaryOp::BitAnd,
            ClassicalExpr::binary(
                dynamic::BinaryOp::Shr,
                word.clone(),
                ClassicalExpr::Const(ClassicalValue::Int(index as i128)),
            ),
            ClassicalExpr::Const(ClassicalValue::Int(1)),
        );
        let mut value = self.lower_expr(&assign.value, line)?;
        if let Some(op) = assign.op {
            value = ClassicalExpr::binary(op.binary(), bit, value);
        }
        let value = ClassicalExpr::binary(
            dynamic::BinaryOp::BitAnd,
            value,
            ClassicalExpr::Const(ClassicalValue::Int(1)),
        );
        let value = ClassicalExpr::binary(
            dynamic::BinaryOp::Shl,
            value,
            ClassicalExpr::Const(ClassicalValue::Int(index as i128)),
        );
        let cleared = ClassicalExpr::binary(
            dynamic::BinaryOp::BitAnd,
            word,
            ClassicalExpr::Const(ClassicalValue::Int(!(1i128 << index))),
        );
        self.state().builder.assign(
            var,
            ClassicalExpr::binary(dynamic::BinaryOp::BitOr, cleared, value),
        );
        Ok(())
    }
    pub(super) fn def_is_runtime(
        &self,
        name: &str,
        params: &[ast::DefParam],
        args: &[ast::Argument],
    ) -> bool {
        self.dynamic.as_ref().is_some_and(|state| {
            state.analysis.runtime_defs.contains(name)
                || params.iter().zip(args).any(|(param, arg)| {
                    matches!(param, ast::DefParam::Value { .. }) && self.argument_is_runtime(arg)
                })
                || args.iter().any(|arg| {
                    match arg {
                        ast::Argument::Operand(operand) => operand.register(),
                        ast::Argument::Value(Expr::Ident(name)) => Some(*name),
                        ast::Argument::Value(Expr::Element(element)) => Some(element.array),
                        _ => None,
                    }
                    .is_some_and(|name| state.bit_values.contains_key(name))
                })
        })
    }

    pub(super) fn runtime_bit_argument(
        &self,
        argument: &ast::Argument,
        line: usize,
    ) -> Result<Option<(usize, ClassicalExpr)>> {
        let operand = match argument {
            ast::Argument::Operand(operand) => std::borrow::Cow::Borrowed(operand),
            ast::Argument::Value(Expr::Ident(name)) => std::borrow::Cow::Owned(Operand {
                name: ast::OperandName::Register(name),
                index: None,
                line,
            }),
            ast::Argument::Value(Expr::Element(element)) if element.indices.len() == 1 => {
                std::borrow::Cow::Owned(Operand {
                    name: ast::OperandName::Register(element.array),
                    index: Some(subscript(&element.indices[0])),
                    line,
                })
            }
            _ => return Ok(None),
        };
        let Some((name, width)) = operand.register().and_then(|name| {
            self.dynamic
                .as_ref()
                .and_then(|state| state.bit_values.get(name).map(|width| (name, *width)))
        }) else {
            return Ok(None);
        };
        let value = ClassicalExpr::Var(self.runtime_var(name).expect("bit parameter binding"));
        let Some(index) = &operand.index else {
            return Ok(Some((width, value)));
        };
        let picks = self.pick_indices(width, index, ast::RegisterKind::Classical, &operand)?;
        if picks.is_empty() || picks.len() > 64 {
            return Err(unsupported(
                line,
                "a subroutine bit value wider than 64 bits",
            ));
        }
        let bit = |index: usize| {
            ClassicalExpr::binary(
                dynamic::BinaryOp::BitAnd,
                ClassicalExpr::binary(
                    dynamic::BinaryOp::Shr,
                    value.clone(),
                    ClassicalExpr::Const(ClassicalValue::Int(index as i128)),
                ),
                ClassicalExpr::Const(ClassicalValue::Int(1)),
            )
        };
        let mut selected = bit(picks[0]);
        for (position, &index) in picks.iter().enumerate().skip(1) {
            selected = ClassicalExpr::binary(
                dynamic::BinaryOp::BitOr,
                selected,
                ClassicalExpr::binary(
                    dynamic::BinaryOp::Shl,
                    bit(index),
                    ClassicalExpr::Const(ClassicalValue::Int(position as i128)),
                ),
            );
        }
        Ok(Some((picks.len(), selected)))
    }

    pub(super) fn execute_runtime_def(
        &mut self,
        name: &str,
        def: &DefDefinition<'a>,
        mut sub: Parser<'a>,
        args: Vec<(&'a str, ClassicalType, ClassicalExpr)>,
        line: usize,
    ) -> Result<Option<Expr<'a>>> {
        self.require_streaming("a runtime subroutine call", line)?;
        self.charge(args.len() + 1, line)?;
        let runtime_params = args
            .iter()
            .filter_map(|(name, _, value)| {
                (!matches!(value, ClassicalExpr::Const(_))).then_some(*name)
            })
            .collect::<Vec<_>>();
        let state = self.dynamic.as_mut().expect("runtime call");
        let analysis = RuntimeAnalysis::for_def(
            &def.body,
            &def.args,
            def.result.as_ref().is_some_and(|result| result.ty != "bit"),
            Rc::clone(&state.analysis.runtime_defs),
            &runtime_params,
        );
        let mut state = self.dynamic.take().expect("runtime call");
        let caller_analysis = std::mem::replace(&mut state.analysis, analysis);
        let caller_vars = std::mem::take(&mut state.vars);
        let caller_bits = std::mem::take(&mut state.bit_values);
        let caller_repeat = state.repeat;
        state.repeat += 1;
        sub.dynamic = Some(state);
        let mut ended = false;
        let result = (|| {
            let result_var =
                if let Some(result) = def.result.as_ref().filter(|result| result.ty != "bit") {
                    let kind = sub.classical_type(result.ty, result.width.as_ref(), line)?;
                    let ty = scalar_runtime_type(kind, line)?;
                    Some(sub.state().builder.declare(
                        format!("result of {name}"),
                        ty,
                        ClassicalValue::Int(0),
                    ))
                } else {
                    None
                };
            let frame = sub.def_result.as_mut().expect("call frame");
            frame.runtime = true;
            frame.result_var = result_var;
            sub.state().builder.begin_call();
            let mutable = def
                .args
                .iter()
                .filter_map(|param| match param {
                    ast::DefParam::Value { name, .. }
                        if sub
                            .state()
                            .analysis
                            .runtime
                            .contains(&(param as *const ast::DefParam as usize)) =>
                    {
                        Some(*name)
                    }
                    _ => None,
                })
                .collect::<HashSet<_>>();
            let bit_params = def
                .args
                .iter()
                .filter_map(|param| match param {
                    ast::DefParam::Bit { name, .. } => Some(*name),
                    _ => None,
                })
                .collect::<HashSet<_>>();
            for (name, kind, value) in args {
                Rc::make_mut(&mut sub.cregs).remove(name);
                Rc::make_mut(&mut sub.aliases).remove(name);
                sub.params.remove(name);
                Rc::make_mut(&mut sub.classical).insert(
                    name,
                    ClassicalDecl {
                        ty: kind,
                        constant: false,
                        value: None,
                    },
                );
                match value {
                    ClassicalExpr::Const(value) if !mutable.contains(name) => {
                        sub.param_vars
                            .as_mut()
                            .expect("callee bindings")
                            .insert(name, kind.store(value));
                    }
                    value => {
                        let ty = scalar_runtime_type(kind, line)?;
                        let var = sub
                            .state()
                            .builder
                            .declare(name, ty, ClassicalValue::Int(0));
                        sub.state().builder.assign(var, value);
                        sub.state().vars.insert(name, var);
                        if bit_params.contains(name) {
                            let RuntimeType::Uint { width } = ty else {
                                unreachable!("bit argument type")
                            };
                            sub.state().bit_values.insert(name, width as usize);
                        }
                        sub.param_vars
                            .as_mut()
                            .expect("callee bindings")
                            .remove(name);
                    }
                }
            }
            let instructions = sub.execute(&def.body)?;
            sub.flush(instructions);
            ended = sub.exit == Some(Exit::End);
            let fallthrough = sub.state().builder.end_call()?;
            if def.result.is_some() && fallthrough {
                return Err(parse_error(
                    line,
                    format!("def `{name}` reaches its end without a result"),
                ));
            }
            Ok(result_var.map(Expr::Runtime))
        })();
        let mut state = sub.dynamic.take().expect("callee state");
        state.analysis = caller_analysis;
        state.vars = caller_vars;
        state.bit_values = caller_bits;
        state.repeat = caller_repeat;
        self.dynamic = Some(state);
        if ended {
            self.exit = Some(Exit::End);
        }
        result
    }
    pub(super) fn streaming(&self) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.collecting == 0)
    }

    fn state(&mut self) -> &mut DynamicState<'a> {
        self.dynamic.as_mut().expect("dynamic lowering only")
    }

    /// Move instructions a statement produced into the block being built.
    pub(super) fn flush(&mut self, instructions: Vec<Instruction>) {
        if instructions.is_empty() {
            return;
        }
        let builder = &mut self.state().builder;
        for instruction in instructions {
            builder.add_instruction(instruction);
        }
    }

    fn require_streaming(&self, what: &str, line: usize) -> Result<()> {
        if self.streaming() {
            return Ok(());
        }
        Err(unsupported(
            line,
            format!(
                "{what} inside a guarded region, which lowers to one instruction; \
                 give the region a condition over a runtime value to make it a branch"
            ),
        ))
    }

    /// `target = value` or `target op= value` where `target` names classical
    /// bits, which only a dynamic program can write.
    pub(super) fn assign_bits(
        &mut self,
        target: &Operand<'a>,
        op: Option<AssignOp>,
        value: &Expr<'a>,
        line: usize,
    ) -> Result<()> {
        if self.dynamic.is_none() {
            return Err(unsupported(
                line,
                format!(
                    "a write to classical bits `{}`; the instruction list has no classical \
                     write, and `openqasm::parse_dynamic` carries one",
                    target.describe()
                ),
            ));
        }
        let bits = self.bits_of(target)?;
        let mut lowered = self.lower_expr(value, line)?;
        if let Some(op) = op {
            let current = self.lower_expr(&operand_expr(target)?, line)?;
            lowered = ClassicalExpr::binary(op.binary(), current, lowered);
        }
        match lowered {
            ClassicalExpr::Const(ClassicalValue::Float(_)) => Err(parse_error(
                line,
                format!(
                    "`{}` holds bits and takes an integer or a bool, not `{value}`",
                    target.describe()
                ),
            )),
            ClassicalExpr::Const(value) if bits.len() > 64 => {
                let word = value.to_int();
                let values: Vec<bool> = (0..bits.len())
                    .map(|at| {
                        if at < 128 {
                            (word >> at) & 1 == 1
                        } else {
                            word < 0
                        }
                    })
                    .collect();
                self.write_constant_bits(&bits, &values, line)
            }
            lowered => self.write_classical_bits(&bits, lowered, line),
        }
    }

    /// Write the low bits of `value` to `bits`, least significant first.
    pub(super) fn write_classical_bits(
        &mut self,
        bits: &[usize],
        value: ClassicalExpr,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("a write to a classical bit", line)?;
        if bits.len() > 64 {
            return Err(unsupported(
                line,
                format!(
                    "a write of {} bits from a runtime value, past the 64 a value holds",
                    bits.len()
                ),
            ));
        }
        self.charge(1, line)?;
        self.state().builder.write_bits(bits, value);
        Ok(())
    }

    /// Write `values` to `bits`, one write per 64 bits.
    pub(super) fn write_constant_bits(
        &mut self,
        bits: &[usize],
        values: &[bool],
        line: usize,
    ) -> Result<()> {
        for (bits, values) in bits.chunks(64).zip(values.chunks(64)) {
            let word = values
                .iter()
                .rev()
                .fold(0u64, |acc, &bit| (acc << 1) | u64::from(bit));
            let value = ClassicalExpr::Const(ClassicalValue::Int(word.into()));
            self.write_classical_bits(bits, value, line)?;
        }
        Ok(())
    }

    pub(super) fn is_runtime_decl(&self, stmt: &Stmt) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.analysis.runtime.contains(&key(stmt)))
    }

    pub(super) fn runtime_var(&self, name: &str) -> Option<VarId> {
        self.dynamic.as_ref()?.vars.get(name).copied()
    }

    pub(super) fn forget_runtime(&mut self, name: &str) {
        if let Some(state) = self.dynamic.as_mut() {
            state.vars.remove(name);
        }
    }

    pub(super) fn enter_collecting(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.collecting += 1;
        }
    }

    pub(super) fn leave_collecting(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.collecting -= 1;
        }
    }

    /// Enter a `for` body, which runs its declarations once per pass.
    pub(super) fn enter_static_loop(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.repeat += 1;
        }
    }

    pub(super) fn leave_static_loop(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.repeat -= 1;
        }
    }

    pub(super) fn in_while(&self) -> bool {
        self.loops.contains(&Loop::While)
    }

    /// Whether a `for` needs its passes as blocks of the graph, because a
    /// measurement decides whether one of them breaks or continues.
    pub(super) fn unrolls_into_graph(&self, stmt: &Stmt) -> bool {
        self.streaming()
            && self
                .dynamic
                .as_ref()
                .is_some_and(|state| state.analysis.unrolled.contains(&key(stmt)))
    }

    pub(super) fn graph_depth(&self) -> usize {
        self.dynamic
            .as_ref()
            .map_or(0, |state| state.builder.depth())
    }

    pub(super) fn begin_unrolled(&mut self) {
        self.state().builder.begin_unrolled();
    }

    pub(super) fn next_pass(&mut self) -> Result<()> {
        self.state().builder.next_pass()
    }

    pub(super) fn end_unrolled(&mut self) -> Result<()> {
        self.state().builder.end()
    }

    /// Whether a runtime `continue` has jumped from the pass being built to the
    /// next one, so a parse-time exit cannot stop the unrolling.
    pub(super) fn pass_continued(&self) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.builder.pass_continued())
    }

    /// Whether a runtime `break` has jumped out of the innermost unrolled loop,
    /// so its exit is reached even where a parse-time `return` ended a pass.
    pub(super) fn loop_broke(&self) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.builder.loop_broke())
    }

    pub(super) fn break_unrolled(&mut self) -> Result<()> {
        self.state().builder.break_loop()
    }

    /// The block count and the blocks charged so far, read at the start of a pass.
    pub(super) fn pass_mark(&self) -> (usize, usize) {
        self.dynamic.as_ref().map_or((0, 0), |state| {
            (state.builder.block_count(), state.charged_blocks)
        })
    }

    /// Charge the blocks created since `mark` that an inner pass has not charged.
    pub(super) fn charge_pass_blocks(&mut self, mark: (usize, usize), line: usize) -> Result<()> {
        let state = self.state();
        let created = state.builder.block_count() - mark.0;
        let own = created - (state.charged_blocks - mark.1);
        state.charged_blocks += own;
        self.charge(own * BLOCK_UNITS, line)
    }

    pub(super) fn is_bit_name(&self, name: &str) -> bool {
        self.cregs.contains_key(name)
            || self
                .alias(name)
                .is_some_and(|alias| alias.kind == ast::RegisterKind::Classical)
    }

    /// A classical bit or bits a name stands for, read as a value.
    fn bit_leaf(&self, name: &str, line: usize) -> Result<Option<ClassicalExpr>> {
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

    fn alias_bit_leaf(name: &str, alias: &Alias, line: usize) -> Result<Option<ClassicalExpr>> {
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

    pub(super) fn declare_for_runtime_var(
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

    pub(super) fn assign_for_runtime_var(&mut self, var: VarId, value: ClassicalExpr) {
        self.state().builder.assign(var, value);
    }

    /// The runtime value an identifier or an element stands for, `None` when
    /// it folds at parse time.
    fn runtime_leaf(&self, expr: &Expr, line: usize) -> Result<Option<ClassicalExpr>> {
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
    pub(super) fn reads_runtime(&self, expr: &Expr) -> bool {
        if self.dynamic.is_none() {
            return false;
        }
        reads_leaf(expr, &|leaf| self.runtime_leaf(leaf, 0)).unwrap_or(true)
    }

    /// Reject a runtime value where a parse-time constant belongs.
    pub(super) fn reject_runtime(&self, expr: &Expr, line: usize) -> Result<()> {
        if self.reads_runtime(expr) {
            return Err(unsupported(
                line,
                format!("`{expr}` reads a runtime value where a parse-time constant belongs"),
            ));
        }
        Ok(())
    }

    pub(super) fn lower_expr(&self, expr: &Expr, line: usize) -> Result<ClassicalExpr> {
        lower(
            expr,
            line,
            &|leaf| self.runtime_leaf(leaf, line),
            &|folded| self.typed_of(folded, line),
            &|name| self.externs.get(name).cloned(),
        )
    }

    fn lower_condition(&self, condition: &Condition, line: usize) -> Result<ClassicalExpr> {
        self.lower_expr(&condition_expr(condition)?, line)
    }

    fn decided(&self, condition: &Condition) -> Decided {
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
    pub(super) fn real_type(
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

    pub(super) fn runtime_type(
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
    pub(super) fn declare_runtime(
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

    pub(super) fn assign_runtime(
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
    pub(super) fn argument_is_runtime(&self, argument: &ast::Argument) -> bool {
        match argument {
            ast::Argument::Value(expr) => self.reads_runtime(expr),
            ast::Argument::Operand(operand) => {
                operand_expr(operand).is_ok_and(|expr| self.reads_runtime(&expr))
            }
        }
    }

    /// A gate whose angle or angles are computed at runtime.
    pub(super) fn exec_runtime_rotation(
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

    fn emit_runtime_rot(&mut self, kind: RotationKind, targets: &[usize], angle: ClassicalExpr) {
        if !matches!(&angle, ClassicalExpr::Const(v) if v.to_float() == 0.0) {
            self.state().builder.add_rotation(kind, targets, angle);
        }
    }

    fn emit_runtime_euler(
        &mut self,
        theta: ClassicalExpr,
        phi: ClassicalExpr,
        lam: ClassicalExpr,
        qubit: usize,
    ) {
        self.emit_runtime_rot(RotationKind::Phase, &[qubit], lam);
        self.emit_runtime_rot(RotationKind::Ry, &[qubit], theta);
        self.emit_runtime_rot(RotationKind::Phase, &[qubit], phi);
    }

    fn emit_runtime_crz(&mut self, theta: &ClassicalExpr, control: usize, target: usize) {
        let half = expr_scale(theta.clone(), 0.5);
        let neg_half = expr_scale(theta.clone(), -0.5);
        self.emit_runtime_rot(RotationKind::Rz, &[target], half);
        self.emit_runtime_rot(RotationKind::Rzz, &[control, target], neg_half);
    }

    fn emit_runtime_cu(
        &mut self,
        theta: &ClassicalExpr,
        phi: &ClassicalExpr,
        lam: &ClassicalExpr,
        gamma: Option<&ClassicalExpr>,
        control: usize,
        target: usize,
    ) {
        let half_lam = expr_scale(lam.clone(), 0.5);
        let half_phi = expr_scale(phi.clone(), 0.5);
        let sum_half = expr_add(half_lam.clone(), half_phi.clone());
        let on_control = match gamma {
            Some(gamma) => expr_add(gamma.clone(), sum_half.clone()),
            None => sum_half.clone(),
        };
        let on_target = expr_sub(half_lam, half_phi);
        let neg_sum_half = expr_neg(sum_half);
        let neg_half_theta = expr_scale(theta.clone(), -0.5);
        let half_theta = expr_scale(theta.clone(), 0.5);
        self.emit_runtime_rot(RotationKind::Phase, &[control], on_control);
        self.emit_runtime_rot(RotationKind::Phase, &[target], on_target);
        self.state().builder.add_gate(Gate::Cx, &[control, target]);
        self.emit_runtime_euler(
            neg_half_theta,
            ClassicalExpr::from(0.0),
            neg_sum_half,
            target,
        );
        self.state().builder.add_gate(Gate::Cx, &[control, target]);
        self.emit_runtime_euler(half_theta, phi.clone(), ClassicalExpr::from(0.0), target);
    }

    fn emit_runtime_gate(&mut self, name: &str, angles: &[ClassicalExpr], qubits: &[usize]) {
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
            "p" | "phase" | "phaseshift" | "u1" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Phase, qubits, angles[0].clone());
            }
            "rzz" | "zz" => {
                self.state()
                    .builder
                    .add_rotation(RotationKind::Rzz, qubits, angles[0].clone());
            }
            "u2" => {
                self.emit_runtime_euler(
                    ClassicalExpr::from(std::f64::consts::FRAC_PI_2),
                    angles[0].clone(),
                    angles[1].clone(),
                    qubits[0],
                );
            }
            "u3" | "u" | "U" => {
                self.emit_runtime_euler(
                    angles[0].clone(),
                    angles[1].clone(),
                    angles[2].clone(),
                    qubits[0],
                );
            }
            "r" | "prx" => {
                self.emit_runtime_rot(RotationKind::Rz, qubits, expr_neg(angles[1].clone()));
                self.emit_runtime_rot(RotationKind::Rx, qubits, angles[0].clone());
                self.emit_runtime_rot(RotationKind::Rz, qubits, angles[1].clone());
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
            "cp" | "cphase" | "cphaseshift" | "cu1" => {
                let half = expr_scale(angles[0].clone(), 0.5);
                let neg_half = expr_scale(angles[0].clone(), -0.5);
                self.emit_runtime_rot(RotationKind::Phase, &qubits[..1], half.clone());
                self.emit_runtime_rot(RotationKind::Rz, &qubits[1..], half);
                self.emit_runtime_rot(RotationKind::Rzz, qubits, neg_half);
            }
            "crz" => {
                self.emit_runtime_crz(&angles[0], qubits[0], qubits[1]);
            }
            "crx" => {
                let (c, t) = (qubits[0], qubits[1]);
                self.state().builder.add_gate(Gate::H, &[t]);
                self.emit_runtime_crz(&angles[0], c, t);
                self.state().builder.add_gate(Gate::H, &[t]);
            }
            "cry" => {
                let (c, t) = (qubits[0], qubits[1]);
                self.state()
                    .builder
                    .add_gate(Gate::Sdg, &[t])
                    .add_gate(Gate::H, &[t]);
                self.emit_runtime_crz(&angles[0], c, t);
                self.state()
                    .builder
                    .add_gate(Gate::H, &[t])
                    .add_gate(Gate::S, &[t]);
            }
            "cu" => {
                self.emit_runtime_cu(
                    &angles[0],
                    &angles[1],
                    &angles[2],
                    Some(&angles[3]),
                    qubits[0],
                    qubits[1],
                );
            }
            "cu3" => {
                self.emit_runtime_cu(
                    &angles[0], &angles[1], &angles[2], None, qubits[0], qubits[1],
                );
            }
            _ => unreachable!("checked by runtime_gate_shape"),
        }
    }

    // ---------------------------------------------------------- control flow

    /// Run a block whose execution the program decides at runtime, straight
    /// into the graph, in a scope of its own.
    fn branch_body(&mut self, block: &Block<'a>) -> Result<()> {
        let scope = self.open_scope();
        let was_nested = std::mem::replace(&mut self.nested, true);
        self.state().repeat += 1;
        let returned = self.def_result.as_ref().is_some_and(|frame| frame.returned);
        let result = self.execute(block);
        if let Some(frame) = self.def_result.as_mut().filter(|frame| frame.runtime) {
            frame.returned = returned;
        }
        self.state().repeat -= 1;
        self.nested = was_nested;
        self.close_scope(scope);
        let leftover = result?;
        self.flush(leftover);
        Ok(())
    }

    pub(super) fn exec_while(
        &mut self,
        condition: &Condition<'a>,
        body: &Block<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("`while`", line)?;
        if let Ok(expr) = condition_expr(condition)
            && expr
                .finds_call(&|name| self.def_defs.contains_key(name))
                .is_some()
        {
            self.state()
                .builder
                .begin_while_test(format!("while at line {line}"));
            let mut instructions = Vec::new();
            let value = self.resolve_calls(&expr, line, &mut instructions)?;
            self.flush(instructions);
            let value = self.lower_expr(&value, line)?;
            self.state().builder.finish_while_test(value)?;
        } else {
            let condition = self.lower_condition(condition, line)?;
            self.state()
                .builder
                .begin_while(format!("while at line {line}"), condition);
        }
        self.loops.push(Loop::While);
        let result = self.branch_body(body);
        self.loops.pop();
        result?;
        self.state().builder.end()
    }

    /// A `break` or `continue`. One every path through the innermost `for`
    /// reaches stops the unrolling there; one under a measured branch jumps in
    /// the graph.
    pub(super) fn exec_loop_exit(&mut self, exit: Exit, line: usize) -> Result<()> {
        let word = if exit == Exit::Break {
            "break"
        } else {
            "continue"
        };
        let Some(&innermost) = self.loops.last() else {
            return Err(parse_error(line, format!("`{word}` outside a loop")));
        };
        if let Loop::For {
            region_depth,
            frames,
            graph,
        } = innermost
        {
            if region_depth == self.region_depth && frames == self.graph_depth() {
                self.exit = Some(exit);
                return Ok(());
            }
            if !graph {
                return Err(self.decided_by_measurement(word, line));
            }
        }
        self.require_streaming(&format!("`{word}`"), line)?;
        let builder = &mut self.state().builder;
        if exit == Exit::Break {
            builder.break_loop()
        } else {
            builder.continue_loop()
        }
    }

    /// `end`: the program stops at parse time when every path reaches it, and
    /// at a halting block of the graph when a measurement decides that.
    pub(super) fn exec_end(&mut self, line: usize) -> Result<()> {
        if self.dynamic.is_none() {
            if self.region_depth > 0 {
                return Err(self.decided_by_measurement("end", line));
            }
            self.exit = Some(Exit::End);
            return Ok(());
        }
        self.require_streaming("`end`", line)?;
        if self.graph_depth() > 0 {
            // An `end` every path reaches, inside calls and unrolled passes no
            // path has left, stops the parse there as it does at the top level.
            if self.state().builder.on_every_path() {
                self.exit = Some(Exit::End);
            }
            self.state().builder.halt();
        } else if self.region_depth > 0 {
            return Err(self.decided_by_measurement("end", line));
        } else {
            self.exit = Some(Exit::End);
        }
        Ok(())
    }

    fn decided_by_measurement(&self, word: &str, line: usize) -> PrismError {
        let remedy = if self.dynamic.is_none() {
            "parse the program with `openqasm::parse_dynamic` to lower it into the graph"
        } else {
            "give the branch a condition over a runtime value to make it a branch"
        };
        unsupported(
            line,
            format!("`{word}` under a measurement-dependent branch; {remedy}"),
        )
    }

    /// An `if` under dynamic lowering: folded when it reads nothing measured, a
    /// guarded region when the instruction list can say its condition and its
    /// bodies open no block, and a branch in the graph otherwise.
    pub(super) fn exec_if_dynamic(
        &mut self,
        stmt: &Stmt<'a>,
        conditional: &ast::Conditional<'a>,
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if let Ok(expr) = condition_expr(&conditional.condition)
            && expr
                .finds_call(&|name| self.def_defs.contains_key(name))
                .is_some()
        {
            let value = self.resolve_calls(&expr, line, out)?;
            let value = self.lower_expr(&value, line)?;
            if let ClassicalExpr::Const(value) = value {
                let body = if value.truthy() {
                    Some(&conditional.then_body)
                } else {
                    conditional.else_body.as_ref()
                };
                if let Some(body) = body {
                    out.extend(self.exec_box(body)?);
                }
                return Ok(());
            }
            return self.branch_on(value, conditional, line);
        }
        let decided = self.decided(&conditional.condition);
        let needs_graph = self
            .dynamic
            .as_ref()
            .is_some_and(|state| state.analysis.branches.contains(&key(stmt)));
        if decided == Decided::Static {
            let value = self.resolve_calls(&condition_expr(&conditional.condition)?, line, out)?;
            let taken = self.value_of(&value, line)? != 0.0;
            let body = if taken {
                Some(&conditional.then_body)
            } else {
                conditional.else_body.as_ref()
            };
            if let Some(body) = body {
                out.extend(self.exec_box(body)?);
            }
            return Ok(());
        }
        let guard = if decided == Decided::Bits && !needs_graph {
            self.condition_of(&conditional.condition, line).ok()
        } else {
            None
        };
        let Some(guard) = guard else {
            return self.branch_if(conditional, line);
        };
        let then_instrs = self.region(&conditional.then_body)?;
        let Some(else_body) = &conditional.else_body else {
            out.extend(guarded(guard, then_instrs));
            return Ok(());
        };
        if !crate::circuit::body_writes_condition_bits(&then_instrs, &guard) {
            let else_instrs = self.region(else_body)?;
            out.extend(guarded(guard.clone(), then_instrs));
            out.extend(guarded(guard.negate(), else_instrs));
            return Ok(());
        }
        // The guard pair would re-read bits the `then` body overwrites, and a
        // branch reads them once.
        self.require_streaming("an `else` whose `if` body measures its own condition", line)?;
        let condition = self.lower_condition(&conditional.condition, line)?;
        self.flush(std::mem::take(out));
        self.state().builder.begin_if(condition);
        self.flush(then_instrs);
        self.state().builder.begin_else()?;
        self.branch_body(else_body)?;
        self.state().builder.end()
    }

    fn branch_if(&mut self, conditional: &ast::Conditional<'a>, line: usize) -> Result<()> {
        let condition = self.lower_condition(&conditional.condition, line)?;
        self.branch_on(condition, conditional, line)
    }

    fn branch_on(
        &mut self,
        condition: ClassicalExpr,
        conditional: &ast::Conditional<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("an `if` over a runtime value", line)?;
        self.state().builder.begin_if(condition);
        self.branch_body(&conditional.then_body)?;
        if let Some(else_body) = &conditional.else_body {
            self.state().builder.begin_else()?;
            self.branch_body(else_body)?;
        }
        self.state().builder.end()
    }

    /// Whether a `switch` lowers to branches in the graph rather than guards.
    pub(super) fn switch_needs_graph(&self, stmt: &Stmt, target: &Expr) -> bool {
        let Some(state) = self.dynamic.as_ref() else {
            return false;
        };
        let runtime_var = |leaf: &Expr| {
            Ok(match leaf {
                Expr::Ident(name) => self.runtime_var(name),
                Expr::Element(element) => self.runtime_var(element.array),
                _ => None,
            }
            .map(ClassicalExpr::Var))
        };
        let lowered = self.lower_expr(target, 0);
        // A target known at parse time selects its arm the way a folded `if`
        // takes its body, whatever runtime work that arm holds.
        if matches!(lowered, Ok(ClassicalExpr::Const(_)))
            && target
                .finds_call(&|name| self.def_defs.contains_key(name))
                .is_none()
        {
            return false;
        }
        state.analysis.branches.contains(&key(stmt))
            || reads_leaf(target, &runtime_var).unwrap_or(true)
            || lowered.is_ok_and(|lowered| {
                !matches!(lowered, ClassicalExpr::Const(_))
                    && super::eval::register_value(&lowered).is_none()
            })
    }

    /// A `switch` as a chain of branches, one per arm, the `default` in the
    /// last `else`.
    pub(super) fn exec_switch_branches(
        &mut self,
        target: &Expr<'a>,
        arms: &[ast::SwitchArm<'a>],
        line: usize,
    ) -> Result<()> {
        self.require_streaming("a `switch` over a runtime value", line)?;
        let value = self.lower_expr(target, line)?;
        let mut seen: Vec<i64> = Vec::new();
        let mut default = None;
        let mut cases = Vec::new();
        for arm in arms {
            let Some(labels) = &arm.labels else {
                if default.replace(&arm.body).is_some() {
                    return Err(parse_error(
                        arm.line,
                        "`switch` has more than one `default` arm",
                    ));
                }
                continue;
            };
            let mut test: Option<ClassicalExpr> = None;
            for label in labels {
                let label = self.integer_of(label, arm.line)?;
                if seen.contains(&label) {
                    return Err(parse_error(
                        arm.line,
                        format!("`switch` case label {label} appears twice"),
                    ));
                }
                seen.push(label);
                let equal = ClassicalExpr::binary(
                    dynamic::BinaryOp::Eq,
                    value.clone(),
                    ClassicalExpr::from(label),
                );
                test = Some(match test {
                    None => equal,
                    Some(test) => ClassicalExpr::binary(dynamic::BinaryOp::Or, test, equal),
                });
            }
            cases.push((test.expect("a case names a label"), &arm.body));
        }
        for (test, body) in &cases {
            self.state().builder.begin_if(test.clone());
            self.branch_body(body)?;
            self.state().builder.begin_else()?;
        }
        if let Some(body) = default {
            self.branch_body(body)?;
        }
        for _ in &cases {
            self.state().builder.end()?;
        }
        Ok(())
    }
}
