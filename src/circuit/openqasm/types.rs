//! Angle emitters, classical value types, register aliases, and tag helpers.

use num_complex::Complex64;

use crate::circuit::dynamic::{ClassicalType as RuntimeType, ClassicalValue, RotationKind};
use crate::circuit::gate_library::ig;
use crate::circuit::openqasm::syntax::ast::{self, DefParam};
use crate::circuit::openqasm::syntax::expr::{self as syntax_expr, Timed};
use crate::circuit::parameter::angle_of;
use crate::circuit::{ClassicalCondition, Instruction, MAX_REGION_DEPTH, SmallVec, guarded};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::pauli::PauliAxis;
use std::collections::HashMap;
use std::rc::Rc;

use super::*;

pub(super) fn rotation_gate_ctor(kind: RotationKind) -> fn(f64) -> Gate {
    match kind {
        RotationKind::Rx => Gate::Rx,
        RotationKind::Ry => Gate::Ry,
        RotationKind::Rz => Gate::Rz,
        RotationKind::Phase => Gate::P,
        RotationKind::Rzz => Gate::Rzz,
    }
}

/// Static decomposition emitter shared between tagged (`input`) lowering and
/// runtime dynamic-angle lowering.
pub(super) trait AngleEmitter {
    type Angle: Clone;

    fn zero(&self) -> Self::Angle;
    fn constant(&self, value: f64) -> Self::Angle;
    fn linear(&self, terms: &[(f64, &Self::Angle)]) -> Self::Angle;
    fn emit_gate(&mut self, gate: Gate, targets: &[usize]);
    fn emit_rotation_nonzero(&mut self, kind: RotationKind, targets: &[usize], angle: Self::Angle);

    fn emit_euler(&mut self, theta: Self::Angle, phi: Self::Angle, lam: Self::Angle, qubit: usize) {
        self.emit_rotation_nonzero(RotationKind::Phase, &[qubit], lam);
        self.emit_rotation_nonzero(RotationKind::Ry, &[qubit], theta);
        self.emit_rotation_nonzero(RotationKind::Phase, &[qubit], phi);
    }

    fn emit_controlled_rz(&mut self, theta: &Self::Angle, control: usize, target: usize) {
        let half = self.linear(&[(0.5, theta)]);
        let neg_half = self.linear(&[(-0.5, theta)]);
        self.emit_rotation_nonzero(RotationKind::Rz, &[target], half);
        self.emit_rotation_nonzero(RotationKind::Rzz, &[control, target], neg_half);
    }

    fn emit_cu(
        &mut self,
        theta: &Self::Angle,
        phi: &Self::Angle,
        lam: &Self::Angle,
        gamma: Option<&Self::Angle>,
        control: usize,
        target: usize,
    ) {
        let on_control = match gamma {
            Some(gamma) => self.linear(&[(1.0, gamma), (0.5, lam), (0.5, phi)]),
            None => self.linear(&[(0.5, lam), (0.5, phi)]),
        };
        let on_target = self.linear(&[(0.5, lam), (-0.5, phi)]);
        let neg_sum_half = self.linear(&[(-0.5, phi), (-0.5, lam)]);
        let neg_half_theta = self.linear(&[(-0.5, theta)]);
        let half_theta = self.linear(&[(0.5, theta)]);
        self.emit_rotation_nonzero(RotationKind::Phase, &[control], on_control);
        self.emit_rotation_nonzero(RotationKind::Phase, &[target], on_target);
        self.emit_gate(Gate::Cx, &[control, target]);
        self.emit_euler(neg_half_theta, self.zero(), neg_sum_half, target);
        self.emit_gate(Gate::Cx, &[control, target]);
        self.emit_euler(half_theta, phi.clone(), self.zero(), target);
    }

    fn emit_decomposed(
        &mut self,
        gate_name: &str,
        angles: &[Self::Angle],
        qubits: &[usize],
    ) -> bool {
        match gate_name {
            "u1" => {
                self.emit_rotation_nonzero(RotationKind::Phase, qubits, angles[0].clone());
            }
            "u2" => {
                let quarter = self.constant(std::f64::consts::FRAC_PI_2);
                self.emit_euler(quarter, angles[0].clone(), angles[1].clone(), qubits[0]);
            }
            // `h p(theta) h` is `e^(i theta/2) rx(theta)`, and `s`, `sdg` turn the
            // x axis into y, so the factor `U` carries needs no rotation of its own.
            "U" => {
                self.emit_rotation_nonzero(RotationKind::Phase, qubits, angles[2].clone());
                self.emit_gate(Gate::Sdg, qubits);
                self.emit_gate(Gate::H, qubits);
                self.emit_rotation_nonzero(RotationKind::Phase, qubits, angles[0].clone());
                self.emit_gate(Gate::H, qubits);
                self.emit_gate(Gate::S, qubits);
                self.emit_rotation_nonzero(RotationKind::Phase, qubits, angles[1].clone());
            }
            "u3" | "u" => {
                self.emit_euler(
                    angles[0].clone(),
                    angles[1].clone(),
                    angles[2].clone(),
                    qubits[0],
                );
            }
            "r" | "prx" => {
                let back = self.linear(&[(-1.0, &angles[1])]);
                self.emit_rotation_nonzero(RotationKind::Rz, qubits, back);
                self.emit_rotation_nonzero(RotationKind::Rx, qubits, angles[0].clone());
                self.emit_rotation_nonzero(RotationKind::Rz, qubits, angles[1].clone());
            }
            "cp" | "cphase" | "cphaseshift" | "cu1" => {
                let half = self.linear(&[(0.5, &angles[0])]);
                let neg_half = self.linear(&[(-0.5, &angles[0])]);
                self.emit_rotation_nonzero(RotationKind::Phase, &qubits[..1], half.clone());
                self.emit_rotation_nonzero(RotationKind::Rz, &qubits[1..], half);
                self.emit_rotation_nonzero(RotationKind::Rzz, qubits, neg_half);
            }
            "crz" => {
                self.emit_controlled_rz(&angles[0], qubits[0], qubits[1]);
            }
            "crx" => {
                let (c, t) = (qubits[0], qubits[1]);
                self.emit_gate(Gate::H, &[t]);
                self.emit_controlled_rz(&angles[0], c, t);
                self.emit_gate(Gate::H, &[t]);
            }
            "cry" => {
                let (c, t) = (qubits[0], qubits[1]);
                self.emit_gate(Gate::Sdg, &[t]);
                self.emit_gate(Gate::H, &[t]);
                self.emit_controlled_rz(&angles[0], c, t);
                self.emit_gate(Gate::H, &[t]);
                self.emit_gate(Gate::S, &[t]);
            }
            "cu" => {
                self.emit_cu(
                    &angles[0],
                    &angles[1],
                    &angles[2],
                    Some(&angles[3]),
                    qubits[0],
                    qubits[1],
                );
            }
            "cu3" => {
                self.emit_cu(
                    &angles[0], &angles[1], &angles[2], None, qubits[0], qubits[1],
                );
            }
            _ => return false,
        }
        true
    }
}

pub(super) struct TaggedEmitter<'e, 'a, 'o> {
    pub(super) eval: &'e Parser<'a>,
    pub(super) out: &'o mut Vec<Instruction>,
}

impl AngleEmitter for TaggedEmitter<'_, '_, '_> {
    type Angle = f64;

    fn zero(&self) -> f64 {
        0.0
    }

    fn constant(&self, value: f64) -> f64 {
        value
    }

    fn linear(&self, terms: &[(f64, &f64)]) -> f64 {
        let mut copied = SmallVec::<[(f64, f64); 4]>::with_capacity(terms.len());
        for &(coeff, &angle) in terms {
            copied.push((coeff, angle));
        }
        self.eval.mix(&copied, 0.0)
    }

    fn emit_gate(&mut self, gate: Gate, targets: &[usize]) {
        self.out.push(ig(gate, targets));
    }

    fn emit_rotation_nonzero(&mut self, kind: RotationKind, targets: &[usize], angle: f64) {
        self.eval
            .rotation(rotation_gate_ctor(kind), angle, targets, self.out);
    }
}

pub(crate) fn parse_error(line: usize, message: impl Into<String>) -> PrismError {
    PrismError::Parse {
        line,
        message: message.into(),
    }
}

pub(super) fn global_phase_gate(angle: f64, qubit: usize) -> Instruction {
    let scale = Complex64::from_polar(1.0, angle);
    let zero = Complex64::new(0.0, 0.0);
    ig(
        Gate::Fused(Box::new([[scale, zero], [zero, scale]])),
        &[qubit],
    )
}

pub(crate) fn unsupported(line: usize, construct: impl Into<String>) -> PrismError {
    PrismError::UnsupportedConstruct {
        construct: construct.into(),
        line,
    }
}

#[derive(Clone, Copy)]
pub(super) enum Modifier {
    Inv,
    /// `pow(k)`. A real exponent, so a fractional power of a single-qubit gate
    /// reaches [`Gate::matrix_power_real`].
    Pow(f64),
    /// `ctrl` and `negctrl`, which differ only in the control polarity.
    Ctrl {
        negated: bool,
    },
}

impl Modifier {
    /// Control polarity when this is a control modifier, `None` otherwise.
    pub(super) fn control(&self) -> Option<bool> {
        match self {
            Modifier::Ctrl { negated } => Some(*negated),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(super) struct Register {
    pub(super) offset: usize,
    pub(super) size: usize,
}

#[derive(Clone)]
pub(super) struct GateDefinition<'a> {
    pub(super) params: Vec<&'a str>,
    pub(super) qubits: Vec<&'a str>,
    pub(super) body: ast::Block<'a>,
}

#[derive(Clone)]
pub(super) struct DefDefinition<'a> {
    pub(super) args: Vec<DefParam<'a>>,
    pub(super) result: Option<ast::DefType<'a>>,
    pub(super) constants: Rc<HashMap<&'a str, ClassicalDecl>>,
    pub(super) arrays: HashMap<&'a str, Rc<ClassicalArray>>,
    /// The bit the body declares and returns, when it returns one by name.
    pub(super) local: Option<&'a str>,
    pub(super) body: ast::Block<'a>,
}

/// Result bindings and the folded value of the `def` being expanded.
pub(super) struct DefResult<'a> {
    pub(super) bits: SmallVec<[usize; 4]>,
    pub(super) local: Option<&'a str>,
    pub(super) ty: Option<ClassicalType>,
    pub(super) value: Option<syntax_expr::Expr<'a>>,
    pub(super) returned: bool,
    pub(super) runtime: bool,
    pub(super) result_var: Option<crate::circuit::dynamic::VarId>,
}

/// A loop the statement being run sits in.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Loop {
    While,
    /// A `for` unrolled at parse time, with the guarded-region depth and the count
    /// of open graph constructs at its entry. An exit reached at the same depths
    /// is taken at parse time; one reached deeper is decided at runtime, and
    /// `graph` says the passes are blocks it can jump between.
    For {
        region_depth: usize,
        frames: usize,
        graph: bool,
    },
}

/// A `break`, `continue` or `end` taken at parse time, which stops the blocks
/// running until the construct it leaves takes it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Exit {
    Break,
    Continue,
    End,
}

/// A `let` alias: the qubits or bits it names, in the order it named them.
#[derive(Clone)]
pub(super) struct Alias {
    pub(super) kind: ast::RegisterKind,
    pub(super) indices: Vec<usize>,
}

/// Type of a classical variable, which decides how its value is read back.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ClassicalType {
    /// `int` or `uint`, with the width a stored value wraps to.
    Int(RuntimeType),
    Bool,
    /// `float[n]`, which rounds what it holds to half or single precision at
    /// 16 or 32 bits and holds a double at 64 and 128.
    Float(u32),
    /// `angle[n]`, a multiple of `2 pi / 2^n` in `[0, 2 pi)`. With no width the
    /// value wraps into that range unrounded.
    Angle(Option<u32>),
    /// `complex[float[n]]`, each component held as a `float[n]` holds it. The
    /// value sits in `Parser::complex`, since a scalar slot holds one real.
    Complex(u32),
    Duration,
    Stretch,
}

impl ClassicalType {
    /// `value` as this type holds it: truncation toward zero and wraparound for
    /// the integers, truthiness for `bool`, and for an `angle[n]` the nearest
    /// multiple of `2 pi / 2^n`, ties to even, taken modulo `2 pi`.
    pub(super) fn store(self, value: ClassicalValue) -> ClassicalValue {
        match self {
            ClassicalType::Int(integer) => integer.store(value),
            ClassicalType::Bool => ClassicalValue::Bool(value.truthy()),
            ClassicalType::Float(width) => {
                ClassicalValue::Float(crate::circuit::dynamic::real(value.to_float(), width))
            }
            ClassicalType::Angle(width) => {
                ClassicalValue::Float(syntax_expr::angle(value.to_float(), width))
            }
            ClassicalType::Complex(_) | ClassicalType::Duration | ClassicalType::Stretch => value,
        }
    }
}

#[derive(Clone)]
pub(super) struct ClassicalDecl {
    pub(super) ty: ClassicalType,
    pub(super) constant: bool,
    pub(super) value: Option<ConstValue>,
}

#[derive(Clone, Copy)]
pub(super) enum ConstValue {
    Number(ClassicalValue),
    Complex(Complex64),
    Duration(Timed),
}

/// A classical array, its elements folded at parse time like any classical
/// value and stored row-major.
#[derive(Clone)]
pub(super) struct ClassicalArray {
    pub(super) ty: ClassicalType,
    pub(super) constant: bool,
    pub(super) dims: Vec<usize>,
    pub(super) values: Vec<ClassicalValue>,
}

/// Most elements an array may hold, which bounds the allocation a declared
/// size makes.
pub(super) const MAX_ARRAY_ELEMENTS: usize = 1 << 20;

/// The error an out-of-range subscript raises, on the side of the register
/// wall the reference sits on.
pub(super) fn invalid_index(
    kind: ast::RegisterKind,
    index: usize,
    register_size: usize,
) -> PrismError {
    match kind {
        ast::RegisterKind::Qubit => PrismError::InvalidQubit {
            index,
            register_size,
        },
        ast::RegisterKind::Classical => PrismError::InvalidClassicalBit {
            index,
            register_size,
        },
    }
}

/// `sum(scale * slot) + offset` over `input` slots, a constant when `terms` is
/// empty. No term has a scale of zero.
#[derive(Clone)]
pub(super) struct Linear {
    pub(super) terms: SmallVec<[(usize, f64); 2]>,
    pub(super) offset: f64,
}

impl Linear {
    pub(super) fn constant(offset: f64) -> Self {
        Self {
            terms: SmallVec::new(),
            offset,
        }
    }

    pub(super) fn scaled(mut self, by: f64) -> Self {
        for term in &mut self.terms {
            term.1 *= by;
        }
        self.terms.retain(|term| term.1 != 0.0);
        self.offset *= by;
        self
    }

    /// `self + sign * other`, merging the terms that read one slot.
    pub(super) fn plus(mut self, other: &Linear, sign: f64) -> Self {
        for &(slot, scale) in &other.terms {
            match self.terms.iter_mut().find(|term| term.0 == slot) {
                Some(term) => term.1 += sign * scale,
                None => self.terms.push((slot, sign * scale)),
            }
        }
        self.terms.retain(|term| term.1 != 0.0);
        self.offset += sign * other.offset;
        self
    }
}

/// High word of the quiet NaN that stands for an angle reading an `input`; the
/// low word indexes `Parser::tags`. A tag reaches no arithmetic: every read of
/// a tagged name outside a gate angle is declined before it is evaluated.
pub(super) const TAG: u64 = 0x7FFC_0000_0000_0000;
pub(super) const TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;

/// Stand-in for a tagged angle while a call resolves.
pub(super) const PROBE: f64 = 0.618_033_988_749_894_8;

pub(super) fn tag_id(value: f64) -> Option<usize> {
    let bits = value.to_bits();
    (bits & TAG_MASK == TAG).then_some((bits & !TAG_MASK) as usize)
}

/// Angle of a bindable gate, `None` for any other instruction.
pub(super) fn gate_angle(instr: &Instruction) -> Option<f64> {
    match instr {
        Instruction::Gate { gate, .. } if gate.pauli_generator().is_some() => Some(angle_of(instr)),
        _ => None,
    }
}

pub(super) const MAX_GATE_EXPANSION_DEPTH: usize = 32;

/// Most units of work one parse may expand to: an instruction emitted, or a
/// statement or loop pass that emits none. Gate calls and loops multiply, so
/// each per-construct bound alone still admits an exponential program.
pub(super) const MAX_EXPANSION: usize = 1 << 24;
/// Most qubits, and separately most classical bits, a program may declare,
/// which bounds what a later run allocates for them.
pub(super) const MAX_DECLARED_WIDTH: usize = 1 << 24;
/// First index of the bits a `def` keeps to itself while a dynamic parse runs,
/// past every declared bit; the parse moves them to follow the declared bits.
pub(super) const PRIVATE_BITS: usize = MAX_DECLARED_WIDTH;
pub(super) const MAX_FOR_ITERATIONS: i64 = 1_000_000;

/// Largest whole-number `pow(k)` exponent, which bounds both the repetition of
/// an expansion and the matrix product a single-qubit gate takes. Without it a
/// literal exponent aborts the process rather than returning an error.
pub(super) const MAX_POW_REPEATS: i64 = 1_000_000;

/// Pauli letters of an `r<letters>` name with at least two letters, or `None`.
///
/// One rule covers `rxx`, `ryy`, `rzz` and the wider strings OpenQASM does not
/// spell; `pauli_rotation_gate` still lowers `rzz` to `Gate::Rzz`. `rccx` does
/// not match, `c` being no Pauli letter.
pub(super) fn pauli_rotation_axes(name: &str) -> Option<Vec<PauliAxis>> {
    let letters = name.strip_prefix('r')?;
    if letters.len() < 2 {
        return None;
    }
    letters.chars().map(PauliAxis::from_letter).collect()
}

/// The `r`-prefixed spelling of a two-qubit Pauli rotation Braket writes bare.
///
/// Exact names only: `xy` is Braket's XY interaction, not `rxy`.
pub(super) fn bare_pauli_rotation(name: &str) -> Option<&'static str> {
    match name {
        "xx" => Some("rxx"),
        "yy" => Some("ryy"),
        "zz" => Some("rzz"),
        _ => None,
    }
}

/// Wrap `body` in one negated-equality region per case label, which is how a
/// conjunction is spelled in a condition language that has no `and`.
pub(super) fn nest_default_arm(
    offset: usize,
    size: usize,
    labels: &[u64],
    body: Vec<Instruction>,
    region_depth: usize,
    line_num: usize,
) -> Result<Vec<Instruction>> {
    // The nesting the default costs is on top of wherever the `switch` sits, so
    // the bound is the sum rather than the label count alone.
    if region_depth + labels.len() > MAX_REGION_DEPTH {
        return Err(parse_error(
            line_num,
            format!(
                "`switch` with a `default` nests one region per case label and would \
                 pass the depth bound of {MAX_REGION_DEPTH} at {} labels",
                labels.len()
            ),
        ));
    }
    let mut current = body;
    for &value in labels.iter().rev() {
        let condition = ClassicalCondition::RegisterNotEquals {
            offset,
            size,
            value,
        };
        current = guarded(condition, current).into_iter().collect();
    }
    Ok(current)
}
