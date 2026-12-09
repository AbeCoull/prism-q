//! Syntax tree for an OpenQASM program.
//!
//! Names borrow the source text. Statements and operands carry their source line,
//! so a diagnostic from inside an expanded `for` or `gate` body points at the source.

use std::fmt;

use smallvec::SmallVec;

use super::expr::Expr;
use crate::circuit::dynamic::BinaryOp;

pub(crate) type Block<'a> = Vec<Stmt<'a>>;

#[derive(Clone, Debug)]
pub(crate) struct Stmt<'a> {
    pub line: usize,
    pub kind: StmtKind<'a>,
}

#[derive(Clone, Debug)]
pub(crate) enum StmtKind<'a> {
    Version(&'a str),
    /// The gates a program may include are built in, so the path is dropped.
    Include,
    /// `qubit[n] q;`, `bit[n] c;`, and the `qreg`/`creg` spellings, which
    /// differ only in where the size is written.
    RegisterDecl {
        kind: RegisterKind,
        name: &'a str,
        size: Option<Expr<'a>>,
        /// `bit[2] c = "00";` or `bit c = 0;`. A `measure` initializer parses as
        /// the declaration followed by the measurement instead.
        init: Option<Box<BitInit<'a>>>,
    },
    InputDecl {
        ty: &'a str,
        name: &'a str,
        size: Option<Expr<'a>>,
    },
    /// `output bit[3] c;`, which declares a classical register of that width.
    OutputDecl {
        ty: &'a str,
        name: &'a str,
        size: Option<Expr<'a>>,
    },
    ClassicalDecl {
        constant: bool,
        ty: &'a str,
        /// `n` in `int[n]`; only a runtime variable wraps to it.
        width: Option<Expr<'a>>,
        name: &'a str,
        value: Option<Expr<'a>>,
    },
    Assign {
        target: &'a str,
        op: Option<AssignOp>,
        value: Expr<'a>,
    },
    Alias {
        name: &'a str,
        sources: Vec<Operand<'a>>,
    },
    /// A gate application, a `def` call, or `gphase`, which share a spelling
    /// and are told apart by what is declared rather than by syntax.
    Call {
        modifiers: Vec<Modifier<'a>>,
        name: &'a str,
        params: SmallVec<[Argument<'a>; 1]>,
        operands: SmallVec<[Operand<'a>; 2]>,
    },
    /// Boxed because two operands would otherwise set the width of every
    /// statement in the tree.
    Measure(Box<Measure<'a>>),
    /// A lone `;`.
    Empty,
    /// `a == b;`, an expression whose value is discarded.
    Expr(Expr<'a>),
    Reset {
        targets: Vec<Operand<'a>>,
    },
    Barrier {
        /// Empty for a bare `barrier;`, which spans every qubit declared so far.
        targets: Vec<Operand<'a>>,
    },
    /// `delay[d] q;`. Empty targets mean every qubit.
    Delay {
        duration: Expr<'a>,
        targets: Vec<Operand<'a>>,
    },
    /// `nop q;`, which names qubits and does nothing to them.
    Nop {
        targets: Vec<Operand<'a>>,
    },
    If(Box<Conditional<'a>>),
    /// `for ty[width] variable in range`; a loop with no type reads as `int`.
    For {
        ty: &'a str,
        width: Option<Expr<'a>>,
        variable: &'a str,
        range: ForRange<'a>,
        body: Block<'a>,
    },
    Switch {
        target: Expr<'a>,
        arms: Vec<SwitchArm<'a>>,
    },
    /// `while (cond) { ... }`, read only by `parse_dynamic`.
    While {
        condition: Condition<'a>,
        body: Block<'a>,
    },
    Break,
    Continue,
    End,
    GateDef {
        name: &'a str,
        params: Vec<&'a str>,
        qubits: Vec<&'a str>,
        body: Block<'a>,
    },
    DefDef {
        name: &'a str,
        args: Vec<DefParam<'a>>,
        result: Option<DefType<'a>>,
        body: Block<'a>,
    },
    /// `extern f(int[32], float) -> bool;`, typed only: an extern argument has
    /// no name.
    ExternDecl {
        name: &'a str,
        params: Vec<DefType<'a>>,
        result: Option<DefType<'a>>,
    },
    /// `return;`, `return measure q;` or `return r;`.
    Return(Option<ReturnValue<'a>>),
    /// `array[int[32], 2, 3] a = {{1, 2, 3}, {4, 5, 6}};`. Boxed for the same
    /// reason as `CallAssign`.
    ArrayDecl(Box<ArrayDecl<'a>>),
    /// `a[1] = 5;` and `a[0, 2] += 1;`.
    ElementAssign(Box<ElementAssign<'a>>),
    /// `c[0] = f(q[0]);`, a call whose result is assigned. Boxed because the
    /// target and the arguments would otherwise set the width of every
    /// statement in the tree.
    CallAssign(Box<CallAssign<'a>>),
    /// `box { ... }` or `box[100ns] { ... }`.
    Box {
        duration: Option<Expr<'a>>,
        body: Block<'a>,
    },
    /// A `#pragma` line, text included.
    Pragma(&'a str),
}

#[derive(Clone, Debug)]
pub(crate) struct ArrayDecl<'a> {
    pub constant: bool,
    pub ty: &'a str,
    /// `n` in `array[int[n], ...]`.
    pub width: Option<Expr<'a>>,
    pub dims: Vec<Expr<'a>>,
    pub name: &'a str,
    pub init: Option<ArrayInit<'a>>,
}

/// An array initializer: a value, or a braced list with one entry per index of
/// the dimension it stands at.
#[derive(Clone, Debug)]
pub(crate) enum ArrayInit<'a> {
    Value(Expr<'a>),
    List(Vec<ArrayInit<'a>>),
}

#[derive(Clone, Debug)]
pub(crate) struct ElementAssign<'a> {
    pub array: &'a str,
    pub indices: Vec<Expr<'a>>,
    pub op: Option<AssignOp>,
    pub value: Expr<'a>,
}

#[derive(Clone, Debug)]
pub(crate) struct CallAssign<'a> {
    pub target: Operand<'a>,
    pub name: &'a str,
    pub args: SmallVec<[Argument<'a>; 1]>,
}

#[derive(Clone, Debug)]
pub(crate) struct DefType<'a> {
    pub ty: &'a str,
    pub width: Option<Expr<'a>>,
}

#[derive(Clone, Debug)]
pub(crate) enum ReturnValue<'a> {
    Measure(Operand<'a>),
    Value(Expr<'a>),
}

#[derive(Clone, Debug)]
pub(crate) enum BitInit<'a> {
    /// A bit-string literal, its characters as written with `_` separators.
    Bits(&'a str),
    Value(Expr<'a>),
}

#[derive(Clone, Debug)]
pub(crate) struct Measure<'a> {
    pub source: Operand<'a>,
    pub target: Operand<'a>,
}

#[derive(Clone, Debug)]
pub(crate) struct Conditional<'a> {
    pub condition: Condition<'a>,
    pub then_body: Block<'a>,
    pub else_body: Option<Block<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RegisterKind {
    Qubit,
    Classical,
}

impl RegisterKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            RegisterKind::Qubit => "qubit",
            RegisterKind::Classical => "bit",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AssignOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

impl AssignOp {
    pub(crate) fn binary(self) -> BinaryOp {
        match self {
            AssignOp::Add => BinaryOp::Add,
            AssignOp::Sub => BinaryOp::Sub,
            AssignOp::Mul => BinaryOp::Mul,
            AssignOp::Div => BinaryOp::Div,
            AssignOp::Rem => BinaryOp::Rem,
            AssignOp::Pow => BinaryOp::Pow,
            AssignOp::BitAnd => BinaryOp::BitAnd,
            AssignOp::BitOr => BinaryOp::BitOr,
            AssignOp::BitXor => BinaryOp::BitXor,
            AssignOp::Shl => BinaryOp::Shl,
            AssignOp::Shr => BinaryOp::Shr,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Modifier<'a> {
    Inv,
    /// `pow(k)`. Real, so a fractional power reaches the matrix path.
    Pow(Expr<'a>),
    /// `ctrl` and `negctrl`, which differ only in the control polarity.
    /// `ctrl(n)` is `n` of them, so `count` is `None` for the bare form.
    Ctrl {
        negated: bool,
        count: Option<Expr<'a>>,
    },
}

/// One entry inside a call's parentheses. A gate takes angles; a `def` takes
/// qubits beside them, and only the declaration says which is which.
#[derive(Clone, Debug)]
pub(crate) enum Argument<'a> {
    Operand(Operand<'a>),
    Value(Expr<'a>),
}

/// A qubit or classical-bit reference: a register name or a physical index,
/// with an optional subscript.
#[derive(Clone, Debug)]
pub(crate) struct Operand<'a> {
    pub name: OperandName<'a>,
    pub index: Option<Index<'a>>,
    pub line: usize,
}

impl<'a> Operand<'a> {
    /// How the reference reads back in a diagnostic, subscript included.
    pub(crate) fn describe(&self) -> String {
        let base = match self.name {
            OperandName::Register(name) => name.to_string(),
            OperandName::Physical(index) => format!("${index}"),
        };
        match &self.index {
            Some(index) => format!("{base}[{index}]"),
            None => base,
        }
    }

    pub(crate) fn register(&self) -> Option<&'a str> {
        match self.name {
            OperandName::Register(name) => Some(name),
            OperandName::Physical(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum OperandName<'a> {
    Register(&'a str),
    Physical(usize),
}

#[derive(Clone, Debug)]
pub(crate) enum Index<'a> {
    Single(Expr<'a>),
    /// `start:stop` or `start:step:stop`, inclusive at both ends, with either
    /// bound open. Boxed because a range is rare and three bounds would
    /// otherwise set the width of every subscript.
    Range(Box<Range<'a>>),
    /// `{a, b, c}`, an explicit list in the order written.
    Set(Vec<Expr<'a>>),
}

impl fmt::Display for Index<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Index::Single(expr) => write!(f, "{expr}"),
            Index::Set(entries) => {
                f.write_str("{")?;
                for (at, entry) in entries.iter().enumerate() {
                    if at > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{entry}")?;
                }
                f.write_str("}")
            }
            Index::Range(range) => write!(f, "{range}"),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Range<'a> {
    pub start: Option<Expr<'a>>,
    pub step: Option<Expr<'a>>,
    pub stop: Option<Expr<'a>>,
}

impl<'a> Range<'a> {
    pub(crate) fn bounds(&self) -> impl Iterator<Item = &Expr<'a>> {
        [&self.start, &self.step, &self.stop].into_iter().flatten()
    }
}

impl fmt::Display for Range<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(start) = &self.start {
            write!(f, "{start}")?;
        }
        f.write_str(":")?;
        if let Some(step) = &self.step {
            write!(f, "{step}:")?;
        }
        match &self.stop {
            Some(stop) => write!(f, "{stop}"),
            None => Ok(()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CmpOp {
    Equal,
    NotEqual,
}

#[derive(Clone, Debug)]
pub(crate) enum Condition<'a> {
    /// `if (c[0])`, true when the bit is set.
    Truthy(Operand<'a>),
    /// `if (!c[0])`, true when it is clear.
    Negated(Operand<'a>),
    /// `if (c == 1)` over a register, or over one bit.
    Compare {
        lhs: Operand<'a>,
        op: CmpOp,
        rhs: Expr<'a>,
    },
    /// `if (c[0] ^ c[2])`, optionally compared against `0` or `1`.
    Parity {
        bits: Vec<Operand<'a>>,
        compare: Option<(CmpOp, Expr<'a>)>,
    },
    /// Any other expression, which only a dynamic parse reads.
    Expr(Expr<'a>),
}

#[derive(Clone, Debug)]
pub(crate) enum ForRange<'a> {
    /// `[start:stop]` or `[start:step:stop]`, inclusive at both ends.
    Range {
        start: Expr<'a>,
        step: Option<Expr<'a>>,
        stop: Expr<'a>,
    },
    /// `{a, b, c}`.
    Set(Vec<Expr<'a>>),
    /// A named array, array slice or classical bit register.
    Iterable(Expr<'a>),
}

#[derive(Clone, Debug)]
pub(crate) struct SwitchArm<'a> {
    /// `None` for the `default` arm.
    pub labels: Option<Vec<Expr<'a>>>,
    pub body: Block<'a>,
    pub line: usize,
}

#[derive(Clone, Debug)]
pub(crate) enum DefParam<'a> {
    Qubit {
        name: &'a str,
        width: Option<Expr<'a>>,
    },
    Value {
        name: &'a str,
        ty: &'a str,
        width: Option<Expr<'a>>,
    },
    /// A `duration` or `stretch` parameter.
    Duration(&'a str),
    /// `bit` or `bit[n]`, passed by value.
    Bit {
        name: &'a str,
        width: Option<Expr<'a>>,
    },
    /// `readonly array[int[8], 2, 3] a` or `mutable array[float, #dim = 2] a`,
    /// passed by reference.
    Array {
        name: &'a str,
        mutable: bool,
        ty: &'a str,
        width: Option<Expr<'a>>,
        shape: ArrayShape<'a>,
    },
}

/// The dimensions an array parameter declares: one size each, or only how many.
#[derive(Clone, Debug)]
pub(crate) enum ArrayShape<'a> {
    Sized(Vec<Expr<'a>>),
    /// `#dim = n`.
    Rank(Expr<'a>),
}
