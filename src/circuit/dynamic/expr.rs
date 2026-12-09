//! Runtime classical values, variable types, and the expressions a dynamic
//! program evaluates once per shot.

use std::fmt;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::Arc;

use smallvec::SmallVec;

use crate::error::{PrismError, Result};

/// Index of a runtime classical variable in a [`DynamicProgram`](super::DynamicProgram).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(u32);

impl VarId {
    /// # Panics
    ///
    /// Panics when `index` does not fit in 32 bits.
    pub fn new(index: usize) -> Self {
        Self(u32::try_from(index).expect("variable index fits in 32 bits"))
    }

    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Declared type of a runtime classical variable, which decides how a stored
/// value is wrapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ClassicalType {
    Bool,
    /// Two's complement over `width` bits, 1 to 64, wrapping on overflow.
    Int {
        width: u32,
    },
    /// Unsigned over `width` bits, 1 to 64, wrapping on overflow.
    Uint {
        width: u32,
    },
    /// An IEEE 754 float of `width` bits, 16, 32, 64 or 128. A 16- or 32-bit
    /// float rounds each value it holds to half or single precision; 64 and
    /// 128 bits hold a double.
    Float {
        width: u32,
    },
    /// A float held modulo `2 pi`, in `[0, 2 pi)`.
    Angle,
}

impl ClassicalType {
    pub(crate) fn kind(self) -> ValueKind {
        match self {
            ClassicalType::Bool => ValueKind::Bool,
            ClassicalType::Int { .. } | ClassicalType::Uint { .. } => ValueKind::Int,
            ClassicalType::Float { .. } | ClassicalType::Angle => ValueKind::Float,
        }
    }

    pub(crate) fn check(self) -> Result<()> {
        match self {
            ClassicalType::Int { width } | ClassicalType::Uint { width }
                if !(1..=64).contains(&width) =>
            {
                Err(PrismError::InvalidParameter {
                    message: format!("integer width {width} is outside 1 to 64"),
                })
            }
            ClassicalType::Float { width } if !matches!(width, 16 | 32 | 64 | 128) => {
                Err(PrismError::InvalidParameter {
                    message: format!("float width {width} is not 16, 32, 64 or 128"),
                })
            }
            _ => Ok(()),
        }
    }

    /// `value` converted to this type: truthiness for `bool`, truncation
    /// toward zero and then wraparound for the integers, and the reduction
    /// into `[0, 2 pi)` for `angle`.
    pub(crate) fn store(self, value: ClassicalValue) -> ClassicalValue {
        match self {
            ClassicalType::Bool => ClassicalValue::Bool(value.truthy()),
            ClassicalType::Int { width } => {
                let modulus = 1i128 << width;
                let wrapped = value.to_int().rem_euclid(modulus);
                ClassicalValue::Int(if wrapped >= modulus / 2 {
                    wrapped - modulus
                } else {
                    wrapped
                })
            }
            ClassicalType::Uint { width } => {
                ClassicalValue::Int(value.to_int().rem_euclid(1i128 << width))
            }
            ClassicalType::Float { width } => ClassicalValue::Float(real(value.to_float(), width)),
            ClassicalType::Angle => {
                ClassicalValue::Float(value.to_float().rem_euclid(std::f64::consts::TAU))
            }
        }
    }
}

/// A runtime classical value. Integers carry 128 bits, so every 64-bit `int`
/// and `uint` is exact before its declared width wraps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClassicalValue {
    Bool(bool),
    Int(i128),
    Float(f64),
}

impl ClassicalValue {
    /// A nonzero number or `true`.
    pub fn truthy(self) -> bool {
        match self {
            ClassicalValue::Bool(value) => value,
            ClassicalValue::Int(value) => value != 0,
            ClassicalValue::Float(value) => value != 0.0,
        }
    }

    /// `true` reads as `1.0`.
    pub fn to_float(self) -> f64 {
        match self {
            ClassicalValue::Bool(value) => f64::from(u8::from(value)),
            ClassicalValue::Int(value) => value as f64,
            ClassicalValue::Float(value) => value,
        }
    }

    /// Truncated toward zero; a NaN reads as zero and an infinity saturates.
    pub fn to_int(self) -> i128 {
        match self {
            ClassicalValue::Bool(value) => i128::from(value),
            ClassicalValue::Int(value) => value,
            ClassicalValue::Float(value) => value as i128,
        }
    }

    pub(crate) fn kind(self) -> ValueKind {
        match self {
            ClassicalValue::Bool(_) => ValueKind::Bool,
            ClassicalValue::Int(_) => ValueKind::Int,
            ClassicalValue::Float(_) => ValueKind::Float,
        }
    }
}

impl From<bool> for ClassicalValue {
    fn from(value: bool) -> Self {
        ClassicalValue::Bool(value)
    }
}

impl From<i64> for ClassicalValue {
    fn from(value: i64) -> Self {
        ClassicalValue::Int(i128::from(value))
    }
}

impl From<f64> for ClassicalValue {
    fn from(value: f64) -> Self {
        ClassicalValue::Float(value)
    }
}

/// What an expression evaluates to, for the checks made at construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValueKind {
    Bool,
    Int,
    Float,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnaryOp {
    Neg,
    /// Logical negation of the operand's truthiness.
    Not,
    /// Bitwise complement of an integer.
    BitNot,
    /// Set bits of a non-negative integer, as OpenQASM `popcount` counts them.
    Popcount,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Exp,
    Sqrt,
    /// Natural logarithm (`log` / `ln`).
    Ln,
    Abs,
    Floor,
    Ceil,
}

/// Binary operators. Arithmetic on two integers stays integral, with `/`
/// truncating toward zero; a float on either side makes it a float.
/// Comparisons and the logical pair return a `bool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinaryOp {
    fn is_bitwise(self) -> bool {
        matches!(
            self,
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor
        )
    }
}

/// A classical expression over runtime variables and measured bits.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ClassicalExpr {
    Const(ClassicalValue),
    Var(VarId),
    /// Classical bit `index`, read as a `bool`.
    Bit(usize),
    /// Bits `offset..offset + size` read as an unsigned integer, bit
    /// `offset + i` weighted `1 << i`. At most 64 bits.
    Register {
        offset: usize,
        size: usize,
    },
    Unary {
        op: UnaryOp,
        operand: Box<ClassicalExpr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<ClassicalExpr>,
        rhs: Box<ClassicalExpr>,
    },
    /// `operand` converted to `ty`, as storing it in a variable of that type
    /// would convert it.
    Cast {
        ty: ClassicalType,
        operand: Box<ClassicalExpr>,
    },
    /// A call to an OpenQASM `extern` function, made each time the expression
    /// is evaluated.
    Extern(Box<ExternCall>),
}

/// A caller's function bound to an `extern` declaration.
pub(crate) type Callback = Arc<dyn Fn(&[ClassicalValue]) -> Result<ClassicalValue> + Send + Sync>;

/// An `extern` declaration's signature and the function registered for it.
pub(crate) struct ExternFunction {
    pub(crate) name: String,
    pub(crate) params: Vec<ClassicalType>,
    pub(crate) result: ClassicalType,
    pub(crate) callback: Callback,
}

// Keeps `ClassicalExpr`, and every program holding one, unwind safe. A
// panicking callback unwinds through an evaluation that holds no state across
// the call.
impl UnwindSafe for ExternFunction {}
impl RefUnwindSafe for ExternFunction {}

impl ExternFunction {
    /// Call with `args` stored through the declared parameter types, and return
    /// the result stored through the declared result type. An integer result
    /// for a `float` or `angle` is promoted first.
    pub(crate) fn call(&self, args: &[ClassicalValue]) -> Result<ClassicalValue> {
        let args: SmallVec<[ClassicalValue; 4]> = self
            .params
            .iter()
            .zip(args)
            .map(|(ty, value)| ty.store(*value))
            .collect();
        let value = match (self.callback)(&args)? {
            ClassicalValue::Int(int) if self.result.kind() == ValueKind::Float => {
                ClassicalValue::Float(int as f64)
            }
            value => value,
        };
        if value.kind() != self.result.kind() {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "extern `{}` returned {value:?}, which is not the declared `{}`",
                    self.name,
                    spelling(self.result)
                ),
            });
        }
        Ok(self.result.store(value))
    }
}

/// The OpenQASM spelling of a runtime type.
fn spelling(ty: ClassicalType) -> String {
    match ty {
        ClassicalType::Bool => "bool".to_string(),
        ClassicalType::Int { width } => format!("int[{width}]"),
        ClassicalType::Uint { width } => format!("uint[{width}]"),
        ClassicalType::Float { width } => format!("float[{width}]"),
        ClassicalType::Angle => "angle".to_string(),
    }
}

/// A runtime call to a registered `extern` function. Each argument is stored
/// through its declared parameter type before the call, and the result is
/// checked against the declared result type and stored through it.
#[derive(Clone)]
pub struct ExternCall {
    function: Arc<ExternFunction>,
    args: Vec<ClassicalExpr>,
}

impl ExternCall {
    /// A call to `function`, declared as `name` taking `params` and returning
    /// `result`, over `args`. The call compares equal only to its clones.
    /// [`build`](super::DynamicProgramBuilder::build) returns
    /// [`PrismError::InvalidParameter`] when `args` and `params` differ in
    /// length or a type's width is out of range.
    pub fn new(
        name: impl Into<String>,
        params: Vec<ClassicalType>,
        result: ClassicalType,
        function: impl Fn(&[ClassicalValue]) -> Result<ClassicalValue> + Send + Sync + 'static,
        args: Vec<ClassicalExpr>,
    ) -> Self {
        Self::bound(
            Arc::new(ExternFunction {
                name: name.into(),
                params,
                result,
                callback: Arc::new(function),
            }),
            args,
        )
    }

    pub(crate) fn bound(function: Arc<ExternFunction>, args: Vec<ClassicalExpr>) -> Self {
        Self { function, args }
    }

    /// The name the `extern` declaration gave the function.
    pub fn name(&self) -> &str {
        &self.function.name
    }

    pub fn args(&self) -> &[ClassicalExpr] {
        &self.args
    }
}

impl PartialEq for ExternCall {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.function, &other.function) && self.args == other.args
    }
}

impl fmt::Debug for ExternCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternCall")
            .field("name", &self.function.name)
            .field("args", &self.args)
            .finish()
    }
}

impl ClassicalExpr {
    pub fn unary(op: UnaryOp, operand: ClassicalExpr) -> Self {
        ClassicalExpr::Unary {
            op,
            operand: Box::new(operand),
        }
    }

    pub fn binary(op: BinaryOp, lhs: ClassicalExpr, rhs: ClassicalExpr) -> Self {
        ClassicalExpr::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn cast(ty: ClassicalType, operand: ClassicalExpr) -> Self {
        ClassicalExpr::Cast {
            ty,
            operand: Box::new(operand),
        }
    }

    /// Relabel each classical bit the expression reads through `bit`, which must
    /// keep the bits of a register read in one run.
    pub(crate) fn remap_bits(&mut self, bit: &impl Fn(usize) -> usize) {
        match self {
            ClassicalExpr::Const(_) | ClassicalExpr::Var(_) => {}
            ClassicalExpr::Bit(index) => *index = bit(*index),
            ClassicalExpr::Register { offset, .. } => *offset = bit(*offset),
            ClassicalExpr::Unary { operand, .. } | ClassicalExpr::Cast { operand, .. } => {
                operand.remap_bits(bit);
            }
            ClassicalExpr::Binary { lhs, rhs, .. } => {
                lhs.remap_bits(bit);
                rhs.remap_bits(bit);
            }
            ClassicalExpr::Extern(call) => {
                for arg in &mut call.args {
                    arg.remap_bits(bit);
                }
            }
        }
    }

    /// Check every reference against the program's widths and return the kind
    /// of value the expression produces.
    pub(crate) fn check(
        &self,
        variables: &[ClassicalType],
        num_classical_bits: usize,
    ) -> Result<ValueKind> {
        match self {
            ClassicalExpr::Const(value) => Ok(value.kind()),
            ClassicalExpr::Var(var) => {
                variables
                    .get(var.index())
                    .map(|ty| ty.kind())
                    .ok_or_else(|| PrismError::InvalidParameter {
                        message: format!(
                            "expression reads variable {} of {} declared",
                            var.index(),
                            variables.len()
                        ),
                    })
            }
            ClassicalExpr::Bit(bit) => {
                check_bit(*bit, num_classical_bits)?;
                Ok(ValueKind::Bool)
            }
            ClassicalExpr::Register { offset, size } => {
                if *size == 0 || *size > 64 {
                    return Err(PrismError::InvalidParameter {
                        message: format!("a register read spans {size} bits, outside 1 to 64"),
                    });
                }
                check_bit(offset + size - 1, num_classical_bits)?;
                Ok(ValueKind::Int)
            }
            ClassicalExpr::Unary { op, operand } => {
                let kind = operand.check(variables, num_classical_bits)?;
                match op {
                    UnaryOp::Not => Ok(ValueKind::Bool),
                    UnaryOp::Neg if kind == ValueKind::Float => Ok(ValueKind::Float),
                    UnaryOp::Neg => Ok(ValueKind::Int),
                    UnaryOp::BitNot if kind == ValueKind::Float => Err(float_operand("~")),
                    UnaryOp::BitNot => Ok(ValueKind::Int),
                    UnaryOp::Popcount if kind == ValueKind::Float => Err(float_operand("popcount")),
                    UnaryOp::Popcount => Ok(ValueKind::Int),
                    UnaryOp::Sin
                    | UnaryOp::Cos
                    | UnaryOp::Tan
                    | UnaryOp::Asin
                    | UnaryOp::Acos
                    | UnaryOp::Atan
                    | UnaryOp::Exp
                    | UnaryOp::Sqrt
                    | UnaryOp::Ln
                    | UnaryOp::Abs
                    | UnaryOp::Floor
                    | UnaryOp::Ceil => Ok(ValueKind::Float),
                }
            }
            ClassicalExpr::Binary { op, lhs, rhs } => {
                let left = lhs.check(variables, num_classical_bits)?;
                let right = rhs.check(variables, num_classical_bits)?;
                let float = left == ValueKind::Float || right == ValueKind::Float;
                Ok(match op {
                    op if (op.is_bitwise() || *op == BinaryOp::Rem) && float => {
                        return Err(float_operand(&format!("{op:?}")));
                    }
                    op if op.is_bitwise() => ValueKind::Int,
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::Pow => {
                        if float {
                            ValueKind::Float
                        } else {
                            ValueKind::Int
                        }
                    }
                    _ => ValueKind::Bool,
                })
            }
            ClassicalExpr::Cast { ty, operand } => {
                ty.check()?;
                operand.check(variables, num_classical_bits)?;
                Ok(ty.kind())
            }
            ClassicalExpr::Extern(call) => {
                let function = &call.function;
                if call.args.len() != function.params.len() {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "extern `{}` takes {} argument(s), got {}",
                            function.name,
                            function.params.len(),
                            call.args.len()
                        ),
                    });
                }
                for ty in function.params.iter().chain([&function.result]) {
                    ty.check()?;
                }
                for arg in &call.args {
                    arg.check(variables, num_classical_bits)?;
                }
                Ok(function.result.kind())
            }
        }
    }

    /// Evaluate against one shot's classical bits and variables.
    pub(crate) fn eval(&self, bits: &[bool], vars: &[ClassicalValue]) -> Result<ClassicalValue> {
        Ok(match self {
            ClassicalExpr::Const(value) => *value,
            ClassicalExpr::Var(var) => vars[var.index()],
            ClassicalExpr::Bit(bit) => ClassicalValue::Bool(bits[*bit]),
            ClassicalExpr::Register { offset, size } => ClassicalValue::Int(
                bits[*offset..offset + size]
                    .iter()
                    .rev()
                    .fold(0i128, |acc, &bit| (acc << 1) | i128::from(bit)),
            ),
            ClassicalExpr::Unary { op, operand } => unary(*op, operand.eval(bits, vars)?)?,
            ClassicalExpr::Binary { op, lhs, rhs } => {
                let left = lhs.eval(bits, vars)?;
                match op {
                    BinaryOp::And if !left.truthy() => return Ok(ClassicalValue::Bool(false)),
                    BinaryOp::Or if left.truthy() => return Ok(ClassicalValue::Bool(true)),
                    BinaryOp::And | BinaryOp::Or => {
                        return Ok(ClassicalValue::Bool(rhs.eval(bits, vars)?.truthy()));
                    }
                    _ => {}
                }
                binary(*op, left, rhs.eval(bits, vars)?)?
            }
            ClassicalExpr::Cast { ty, operand } => ty.store(operand.eval(bits, vars)?),
            ClassicalExpr::Extern(call) => {
                let args = call
                    .args
                    .iter()
                    .map(|arg| arg.eval(bits, vars))
                    .collect::<Result<SmallVec<[ClassicalValue; 4]>>>()?;
                call.function.call(&args)?
            }
        })
    }
}

impl From<VarId> for ClassicalExpr {
    fn from(var: VarId) -> Self {
        ClassicalExpr::Var(var)
    }
}

impl From<bool> for ClassicalExpr {
    fn from(value: bool) -> Self {
        ClassicalExpr::Const(ClassicalValue::Bool(value))
    }
}

impl From<i64> for ClassicalExpr {
    fn from(value: i64) -> Self {
        ClassicalExpr::Const(value.into())
    }
}

impl From<f64> for ClassicalExpr {
    fn from(value: f64) -> Self {
        ClassicalExpr::Const(ClassicalValue::Float(value))
    }
}

pub(crate) fn check_bit(bit: usize, num_classical_bits: usize) -> Result<()> {
    if bit >= num_classical_bits {
        return Err(PrismError::InvalidClassicalBit {
            index: bit,
            register_size: num_classical_bits,
        });
    }
    Ok(())
}

fn float_operand(op: &str) -> PrismError {
    PrismError::InvalidParameter {
        message: format!("`{op}` on a float, which takes integers"),
    }
}

/// `value` as a `float[width]` holds it: rounded to half precision at 16 bits
/// and single precision at 32, ties to even, and unchanged at any other width.
pub(crate) fn real(value: f64, width: u32) -> f64 {
    match width {
        16 => half(value),
        32 => f64::from(value as f32),
        _ => value,
    }
}

/// The nearest IEEE 754 half-precision value, past 65504 an infinity.
fn half(value: f64) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let exponent = (((value.abs().to_bits() >> 52) as i32) - 1023).max(-14);
    let step = 2f64.powi(exponent - 10);
    let rounded = (value / step).round_ties_even() * step;
    if rounded.abs() > 65504.0 {
        f64::INFINITY.copysign(value)
    } else {
        rounded
    }
}

pub(crate) fn unary(op: UnaryOp, value: ClassicalValue) -> Result<ClassicalValue> {
    Ok(match (op, value) {
        (UnaryOp::Not, value) => ClassicalValue::Bool(!value.truthy()),
        (UnaryOp::Neg, ClassicalValue::Float(value)) => ClassicalValue::Float(-value),
        (UnaryOp::Neg, value) => ClassicalValue::Int(value.to_int().wrapping_neg()),
        (UnaryOp::BitNot, ClassicalValue::Float(_)) => return Err(float_operand("~")),
        (UnaryOp::BitNot, value) => ClassicalValue::Int(!value.to_int()),
        (UnaryOp::Popcount, ClassicalValue::Float(_)) => return Err(float_operand("popcount")),
        (UnaryOp::Popcount, value) => {
            let value =
                u128::try_from(value.to_int()).map_err(|_| PrismError::InvalidParameter {
                    message: format!("`popcount` of the negative value {}", value.to_int()),
                })?;
            ClassicalValue::Int(i128::from(value.count_ones()))
        }
        (UnaryOp::Sin, value) => ClassicalValue::Float(value.to_float().sin()),
        (UnaryOp::Cos, value) => ClassicalValue::Float(value.to_float().cos()),
        (UnaryOp::Tan, value) => ClassicalValue::Float(value.to_float().tan()),
        (UnaryOp::Asin, value) => ClassicalValue::Float(value.to_float().asin()),
        (UnaryOp::Acos, value) => ClassicalValue::Float(value.to_float().acos()),
        (UnaryOp::Atan, value) => ClassicalValue::Float(value.to_float().atan()),
        (UnaryOp::Exp, value) => ClassicalValue::Float(value.to_float().exp()),
        (UnaryOp::Sqrt, value) => ClassicalValue::Float(value.to_float().sqrt()),
        (UnaryOp::Ln, value) => ClassicalValue::Float(value.to_float().ln()),
        (UnaryOp::Abs, value) => ClassicalValue::Float(value.to_float().abs()),
        (UnaryOp::Floor, value) => ClassicalValue::Float(value.to_float().floor()),
        (UnaryOp::Ceil, value) => ClassicalValue::Float(value.to_float().ceil()),
    })
}

fn finite_pow(base: f64, exponent: f64) -> Result<f64> {
    let value = base.powf(exponent);
    if !value.is_finite() {
        return Err(PrismError::InvalidParameter {
            message: format!("`**` produced a non-finite value ({value})"),
        });
    }
    Ok(value)
}

/// `op` over two values, `&&` and `||` excepted: [`ClassicalExpr::eval`] short-circuits
/// those before reaching here.
pub(crate) fn binary(
    op: BinaryOp,
    left: ClassicalValue,
    right: ClassicalValue,
) -> Result<ClassicalValue> {
    use ClassicalValue::{Bool, Float, Int};
    let float = matches!(left, Float(_)) || matches!(right, Float(_));
    if op.is_bitwise() {
        if float {
            return Err(float_operand(&format!("{op:?}")));
        }
        let (a, b) = (left.to_int(), right.to_int());
        let shift = b.clamp(0, 127) as u32;
        return Ok(Int(match op {
            BinaryOp::Shl if b > 127 => 0,
            BinaryOp::Shl => a << shift,
            BinaryOp::Shr => a >> shift,
            BinaryOp::BitAnd => a & b,
            BinaryOp::BitOr => a | b,
            _ => a ^ b,
        }));
    }
    let compare = |ordering: Option<std::cmp::Ordering>| -> Result<ClassicalValue> {
        use std::cmp::Ordering::{Equal, Greater, Less};
        Ok(Bool(match (op, ordering) {
            (BinaryOp::Ne, None) => true,
            (_, None) => false,
            (BinaryOp::Eq, Some(o)) => o == Equal,
            (BinaryOp::Ne, Some(o)) => o != Equal,
            (BinaryOp::Lt, Some(o)) => o == Less,
            (BinaryOp::Le, Some(o)) => o != Greater,
            (BinaryOp::Gt, Some(o)) => o == Greater,
            (_, Some(o)) => o != Less,
        }))
    };
    if matches!(
        op,
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
    ) {
        return if float {
            compare(left.to_float().partial_cmp(&right.to_float()))
        } else {
            compare(Some(left.to_int().cmp(&right.to_int())))
        };
    }
    if float {
        let (a, b) = (left.to_float(), right.to_float());
        return Ok(Float(match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            BinaryOp::Rem => a % b,
            _ => finite_pow(a, b)?,
        }));
    }
    let (a, b) = (left.to_int(), right.to_int());
    let zero_divisor = || PrismError::InvalidParameter {
        message: format!("integer {op:?} by zero in a dynamic program"),
    };
    Ok(match op {
        BinaryOp::Add => Int(a.wrapping_add(b)),
        BinaryOp::Sub => Int(a.wrapping_sub(b)),
        BinaryOp::Mul => Int(a.wrapping_mul(b)),
        BinaryOp::Div => Int(a.checked_div(b).ok_or_else(zero_divisor)?),
        BinaryOp::Rem => Int(a.checked_rem(b).ok_or_else(zero_divisor)?),
        _ => match u32::try_from(b) {
            Ok(exponent) => Int(a.wrapping_pow(exponent)),
            Err(_) if b < 0 => Float(finite_pow(a as f64, b as f64)?),
            Err(_) => Int(a.wrapping_pow(u32::MAX)),
        },
    })
}
