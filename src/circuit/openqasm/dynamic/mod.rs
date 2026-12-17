//! Lowering a program with runtime control flow into a [`DynamicProgram`].
//!
//! A pass over the tree first decides which classical variables live at
//! runtime: one written under a loop or a measured condition its declaration
//! sits outside, or assigned from a measured bit or another runtime variable.
//! Every other variable folds at parse time exactly as [`parse`] folds it, so a
//! program with no runtime control flow lowers to the circuit `parse` returns.

mod control;
mod expr;

use std::collections::HashMap;

use super::runtime_analysis::RuntimeAnalysis;
use super::*;
use crate::circuit::dynamic::{
    self as dynamic, ClassicalExpr, ClassicalType as RuntimeType, ClassicalValue, DynamicProgram,
    DynamicProgramBuilder, UnaryOp, VarId,
};
use crate::circuit::openqasm::syntax::ast::Stmt;
use crate::circuit::openqasm::syntax::expr::{self as syntax_expr, Expr};
use crate::circuit::openqasm::syntax::stream::{Stream, with_stack};
use crate::circuit::openqasm::syntax::{lexer, parser as syntax};

use expr::*;
pub(super) use expr::{condition_expr, operand_expr, runtime_complex};

/// Budget units a block of an unrolled loop costs, sized so a pass of blocks
/// holds about the memory per unit of an ordinary unrolled pass.
pub(super) const BLOCK_UNITS: usize = 2;

/// What the evaluator carries while lowering into a control-flow graph.
pub(super) struct DynamicState<'a> {
    pub(in crate::circuit::openqasm) builder: DynamicProgramBuilder,
    pub(in crate::circuit::openqasm) analysis: RuntimeAnalysis,
    /// Runtime variables in scope, by name.
    pub(super) vars: HashMap<&'a str, VarId>,
    pub(super) bit_values: HashMap<&'a str, usize>,
    /// Nesting of guarded regions being collected into one instruction, where
    /// nothing may open a block.
    pub(in crate::circuit::openqasm) collecting: usize,
    /// Constructs a declaration may run under other than once per shot: loop
    /// bodies and branches decided at runtime.
    pub(in crate::circuit::openqasm) repeat: usize,
    /// Blocks the passes of unrolled loops have charged to the budget.
    pub(in crate::circuit::openqasm) charged_blocks: usize,
}

/// Statement keys: the address of the statement in the tree, which every pass
/// over one body sees unchanged.
pub(super) fn key(stmt: &Stmt) -> usize {
    stmt as *const Stmt as usize
}

pub(super) fn scalar_runtime_type(kind: ClassicalType, line: usize) -> Result<RuntimeType> {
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
pub(super) fn subscript<'e>(index: &Expr<'e>) -> ast::Index<'e> {
    match index {
        Expr::Range(range) => ast::Index::Range(range.clone()),
        Expr::Set(entries) => ast::Index::Set(entries.clone()),
        single => ast::Index::Single(single.clone()),
    }
}

pub(super) fn pack_bit_exprs(
    indices: &[usize],
    mut read_bit: impl FnMut(usize) -> ClassicalExpr,
) -> ClassicalExpr {
    let mut value = read_bit(indices[0]);
    for (position, &index) in indices.iter().enumerate().skip(1) {
        value = ClassicalExpr::binary(
            dynamic::BinaryOp::BitOr,
            value,
            ClassicalExpr::binary(
                dynamic::BinaryOp::Shl,
                read_bit(index),
                ClassicalExpr::Const(ClassicalValue::Int(position as i128)),
            ),
        );
    }
    value
}

/// `bits` read as one unsigned value, the first bit lowest.
pub(super) fn bits_read(bits: &[usize], line: usize) -> Result<ClassicalExpr> {
    if bits.is_empty() {
        return Err(parse_error(line, "a bit register read selects no bits"));
    }
    let contiguous = bits.windows(2).all(|pair| pair[1] == pair[0] + 1);
    if contiguous || bits.len() > 64 {
        return register_read(bits[0], bits.len(), line);
    }
    Ok(pack_bit_exprs(bits, |bit| ClassicalExpr::Register {
        offset: bit,
        size: 1,
    }))
}

pub(super) fn register_read(offset: usize, size: usize, line: usize) -> Result<ClassicalExpr> {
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
    Ok(pack_bit_exprs(bits, ClassicalExpr::Bit))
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

pub(super) fn runtime_unary_builtin(name: &str) -> Option<UnaryOp> {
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
