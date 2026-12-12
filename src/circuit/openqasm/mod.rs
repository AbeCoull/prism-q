//! OpenQASM 3.0 parser, v0 subset.
//!
//! The `qasm` module lexes and parses source into a syntax tree, and this module
//! walks the tree into a [`Circuit`]. Newlines carry no meaning.
//!
//! # Supported constructs
//!
//! | Construct | Example | Notes |
//! |-----------|---------|-------|
//! | Header | `OPENQASM 3.0;` | 2.0 also accepted for compat; a later major version is rejected rather than read as 3 |
//! | Include | `include "stdgates.inc";` | Accepted, ignored (gates built-in) |
//! | Qubit declaration | `qubit[4] q;` | OQ3 syntax (primary) |
//! | Bit declaration | `bit[4] c;` `bit b = measure q[0];` `bit[2] f = "00";` | OQ3 syntax (primary). An initializer is a measurement, or a bit string (most significant bit first) or value of all zeros |
//! | Legacy qreg/creg | `qreg q[4]; creg c[4];` | OQ2 compat |
//! | Input parameter | `input float[64] theta;` `rx(-theta / 2) q[0];` | One named slot; [`parse_parametric`] returns them. An angle may be affine in several inputs, on any gate with a lowering to rotations (`U`, `cp`, `crz`), and an input may reach a gate or `def` body as an argument |
//! | Input value | `input int[8] n;` | [`parse_parametric_with_inputs`] folds a supplied value as a declaration of that type would; a supplied `float` or `angle` is a constant rather than a slot |
//! | Output declaration | `output bit[4] c;` | Declares the register; every bit is reported anyway |
//! | 1-qubit gates | `h q[0]; x q[1];` | id/i, x, y, z, h, s, sdg/si, t, tdg/ti, sx/v, sxdg/vi, p/phase/phaseshift, r/prx, gpi, gpi2, u0, u/U forms |
//! | Parametric gates | `rx(pi/4) q[0];` | rx, ry, rz, cu, ms, arithmetic expressions with `pi`, math functions |
//! | 2-qubit gates | `cx q[0], q[1];` | cx/cnot, cy, cz, ch, cs, csdg, cp/cphase/cphaseshift, cu1, cu3, cphaseshift00/01/10, crx, cry, crz, csx/cv, swap, pswap, xy, xx_plus_yy, xx_minus_yy, ecr, iswap, dcx, syc, sqrt_iswap |
//! | Pauli rotation | `rzz(t) q[0], q[1];` `rxyz(t) q[0], q[1], q[2];` | `r` plus the Pauli letters, one per qubit argument; `rxx`, `ryy`, `rzz` are the two-letter cases, also spelled `xx`, `yy`, `zz` |
//! | Multi-qubit gates | `ccx q[0], q[1], q[2];` | ccx/toffoli/ccnot, ccz, cswap/fredkin, c3x, c3sqrtx, c4x, mcx, rccx, rc3x/rcccx |
//! | Gate modifiers | `inv @ h q[0];` | `inv @`, `ctrl @` and `negctrl @` (chainable), `ctrl(n) @` and `negctrl(n) @` for `n` of them, `pow(k) @` for any real k. A control applies to whatever the gate expanded to, so it reaches a user `gate` and a lowered gate as well as a direct one; a fractional `pow` is the principal power of what the call expanded to |
//! | Global phase | `gphase(pi/2);` `ctrl @ gphase(pi/2) q[0];` | Carried rather than dropped: it is observable through a `state_vector` result and under a control |
//! | Classical declaration | `int n = 3;` `const float t = pi/4;` | `int`, `uint`, `bool`, `float`, `angle`, with an optional width. Folded at parse time, so the value reads as an index, a loop bound, a gate angle or a condition operand. An integer is exact and wraps at its width, 64 bits by default; a float is 16, 32, 64 or 128 bits, `float[16]` and `float[32]` rounding to half and single precision; `angle[n]` holds the nearest multiple of `2 pi / 2^n`, modulo `2 pi` |
//! | Classical assignment | `n = n + 1;` `n += 1;` `n <<= 2;` | Plain and compound forms, `+=` through `>>=`, on a declared, non-`const` name; declined under a runtime `if` or `switch` for a name declared outside it |
//! | Cast | `int[8](x)` `uint[2](c)` `bool(c)` `angle[3](t)` | Converts to the named scalar type; `bit[n](x)` reads as a `uint[n]` |
//! | Integer bit read | `a[i]` on `uint[4] a` | One bit of the integer; a negative index counts from the top bit |
//! | Expression statement | `a == 2;` | Evaluated and discarded |
//! | Classical array | `array[int, 2, 2] a = {{1, 2}, {3, 4}};` `a[0, 1] = 5;` `h q[a[1][0]];` | `int`, `uint`, `float`, `angle` or `bool` elements, any number of dimensions, folded at parse time like a scalar; a `def` reads `const` arrays and its array parameters |
//! | Array slice | `b = a[1:2];` `a[0] = row;` `c = a ++ b;` `sizeof(a, 1)` | A range keeps its dimension and an index drops one; shapes must match on assignment; `++` joins along the first dimension |
//! | Array parameter | `def f(readonly array[int[8], 2, 3] a)` `def g(mutable array[float, #dim = 1] b)` | Passed by reference; a `mutable` parameter writes back to the caller's array or slice |
//! | Complex | `complex[float[64]] z = 1.0 + 2.0im;` `rz(arg(z)) q;` | Folded at parse time; `+ - * / **`, `==`, `exp`, `sqrt`; `real`, `imag`, `abs` and `arg` read one as a real |
//! | Duration | `duration d = 2 * 50ns;` `stretch s;` | Units `dt`, `ns`, `us`/`µs`, `ms`, `s`, attached or after spaces. Folded at parse time; a ratio of two durations, `d / 1ns`, reads as a number, and a comparison as a `bool`. `dt` stays its own unit: a mix with SI units folds only where the answer holds for any sample period |
//! | Durationof | `delay[durationof({ x q[0]; delay[20ns] q[0]; })] q[1];` | Every gate takes no time, so the length is the longest qubit timeline the block's delays and fixed-length boxes build; the block does not run |
//! | Stretch resolution | `stretch s; box[90ns] { delay[s] q; x q; delay[2 * s] q; }` | A fixed-length `box` fixes the stretches its alignment determines, here `s = 30ns`; a stretch nothing fixes keeps no value |
//! | Delay | `delay[d] q[0];` `delay[s];` | The identity on its qubits, all of them when none is named; emits nothing |
//! | No-op | `nop q[0];` | Names its qubits and emits nothing |
//! | Gate length | `x[100ns] q[0];` | The designator is dropped, since an ideal simulation has no clock |
//! | Box | `box { ... }` `box[100ns] { ... }` | The body runs in place with no barrier at its edges; names it declares go out of scope with it |
//! | Register slice | `h q[0:2];` `h q[0:2:6];` `h q[{0, 3}];` | Inclusive range with an optional step in the middle, or an explicit index set. Broadcasts like a whole register. A negative index counts from the end |
//! | Register alias | `let a = q[0:1];` `let a = q[2] ++ q[0];` | Names qubits or bits in the order written; an alias is itself sliceable |
//! | Physical qubits | `h $0;` `cx $0, $1;` | Absolute indices with no declaration; the register is as wide as the highest one named, and a declared register alongside is rejected |
//! | Block comments | `/* ... */` | Skipped by the lexer; they do not nest |
//! | Measurement (OQ3) | `c[0] = measure q[0];` | Assignment syntax (primary) |
//! | Measurement (OQ2) | `measure q[0] -> c[0];` | Arrow syntax (compat) |
//! | Register broadcast | `h q;` / `cx q, r;` | Applies gate to all qubits in register |
//! | Conditional (OQ2) | `if(c==1) x q[0];` | Classical register equality |
//! | Conditional (OQ3) | `if (c[0]) x q[0];` | Single classical bit test |
//! | Conditional inequality | `if (c != 0) x q[0];` | Register or bit `!=` |
//! | Conditional bit literal | `if (c[0] == 1) x q[0];` | Bit equality vs `0` / `1` |
//! | Conditional negation | `if (!c[0]) x q[0];` | Negated bit truthy test |
//! | Guarded region | `if (c[0]) { x q[0]; measure q[1] -> c[1]; }` | Braced body, any statement, nestable; names it declares go out of scope with it |
//! | Conditional parity | `if (c[0] ^ c[2]) x q[0];` | Parity over bits, optionally `(...) == 0` |
//! | General condition | `if (int[4](c) == -1) ...` `if (n > 2) ...` | One that reads no classical bit keeps the arm it takes at parse time; otherwise it lowers to the bit or register guard it spells, and one that spells none declines |
//! | Else arm | `if (c[0]) { ... } else { ... }` | Lowers to a second guard on the negated condition |
//! | Else-if chain | `if (c[0]) { ... } else if (c[1]) { ... }` | Nests under the negated arm |
//! | Switch | `switch (c) { case 0 { ... } default { ... } }` `switch (uint[2](c))` | Lowers to one guard per case label; a target that reads no classical bit keeps one arm at parse time |
//! | Hex / binary literals | `if (c == 0xff) ...` | `0x`, `0b`, `0o` integer prefixes with optional `_` separators |
//! | Boolean literals | `rx(true * pi) ...` | `true` / `false` evaluate to `1.0` / `0.0` |
//! | Gate definition | `gate rxx(t) a,b { ... }` | User-defined gates |
//! | Subroutine definition | `def myg(qubit[2] a, float t) { ... }` | Inlined at the call site. Takes qubits or fixed-width qubit registers and classical values by value, with declared-width coercion. `parse_dynamic` permits classical writes to copied bit parameters |
//! | Subroutine result | `def mx(qubit a) -> bit { h a; return measure a; }` then `c[0] = mx(q[0]);` | A `bit` or `bit[n]` result lands on the assigned bits. Return a measurement or a local bit; `parse_dynamic` also accepts computed bit values, a dropped result, and local bits the body measures into without returning, none of which a shot reports |
//! | Scalar subroutine result | `def f(int n) -> int[8] { if (n > 0) return n; return 0; }` | Results fold at parse time when known; `parse_dynamic` supports runtime numerical results and early returns. Calls may appear in expressions, branches and loop tests. Durations remain static |
//! | Extern function | `extern f(int[8], float) -> bool;` | Bound by name to a function in [`Externs`]. A call on constants runs at parse time; [`parse_dynamic_with_externs`] also lowers one over a measured value into the program |
//! | Static for loop | `for int i in [0:n] { ... }` `for float[64] t in a { ... }` `for bit b in c { ... }` | Inclusive ranges, optional step, typed sets `{a,b,c}`, 1D arrays, and classical registers |
//! | Barrier | `barrier q[0], q[1];` | |
//! | Line comments | `// comment` | |
//! | Names | `qubit γ;` `gate rr(θ) a { ... }` | Any Unicode letter may open or continue a name |
//! | Pragmas and annotations | `pragma ns.option on` `@ns.tag ...` | Ignored, as the language asks of a pass that does not read them; `braket` pragmas are read below |
//! | Calibration | `defcalgrammar "openpulse";` `cal { ... }` `defcal x $0 { ... }` | Skipped: a calibration says how a gate is pulsed, not what it does |
//! | Expression operators | `rx(2 ** 3 % 5)` | `+ - * / %`, the comparisons, `&& \|\| !` and `& \| ^ ~ << >>`, with C precedence. `**` is right associative and binds tighter than unary minus. `/` and `%` on two integers truncate toward zero |
//! | Expression builtins | `rx(mod(7, 3))` | `arcsin`, `arccos`, `arctan`, `ceiling`, `cos`, `exp`, `floor`, `log`, `mod`, `popcount`, `pow`, `sin`, `sqrt`, `tan`, plus the shorter C spellings |
//! | Angle dialect | [`parse_with`] | `gpi`, `gpi2`, `ms` take turns under [`Dialect::Native`] and radians under [`Dialect::Braket`] |
//! | Result pragma | `#pragma braket result expectation z(q[0])` | [`Dialect::Braket`] only; reaches the caller through [`parse_braket`] |
//! | Noise pragma | `#pragma braket noise bit_flip(0.1) q[0]` | Builds a [`NoiseModel`] event after the preceding instruction |
//! | Inline unitary | `#pragma braket unitary([[0, 1], [1, 0]]) q[0]` | Up to four targets |
//! | Verbatim box | `#pragma braket verbatim` then `box { ... }` | The body runs as written, as any `box` does |
//!
//! # Unsupported constructs (return `PrismError::UnsupportedConstruct`)
//!
//! - `opaque`, and `return` outside a `def`
//! - `extern` under an entry point that takes no [`Externs`]; under
//!   [`parse_with_externs`] and its peers, an `extern` with no result type, or
//!   taking or returning a type other than `bool`, `bit`, `bit[n]` up to 64
//!   bits, `int[n]`, `uint[n]`, `float[n]` and `angle`. An `extern` with no registered function returns
//!   [`PrismError::InvalidParameter`]
//! - a call to a gate only a `defcal` names, which has no unitary to run
//! - a `bit` initializer with a set bit, and any assignment to classical bits:
//!   nothing in the instruction list writes a classical bit, and
//!   [`parse_dynamic`] writes them
//! - a classical bit read as a value outside a guard, `int x = c[0] + c[1];`,
//!   which [`parse_dynamic`] evaluates at runtime
//! - `while`, which [`parse_dynamic`] reads into a control-flow graph, and a
//!   `break` or `continue` under a measurement-dependent branch, which it
//!   lowers into the graph
//! - a measurement-dependent scalar `def` result or early `return` under
//!   `parse`; `parse_dynamic` lowers these into the graph
//! - under `parse`, a dropped `bit` result; under both, a runtime `complex` value, a runtime duration in a
//!   subroutine, a fixed-width runtime angle, and modifiers on a runtime call
//! - a `def` body that measures into anything but the bit it returns, or
//!   declares a `bit` it does not return; [`parse_dynamic`] takes bits the body
//!   declares, but not a measurement into a bit parameter
//! - `ctrl @` on a `def` call: a subroutine is not a gate and the language
//!   gives it no controlled form
//! - a fractional `pow(k) @` on a call spanning more than four qubits: it
//!   reduces the call to a dense matrix first, and that matrix is where the
//!   width bound sits
//! - `ctrl @` on a body that measures, resets or branches, or that holds a gate
//!   with no controlled form. The control applies to each instruction the call
//!   expanded to, so the width of the call sets no bound
//! - a `qubit` or `qreg` declaration in a program that also names physical
//!   qubits (`$0`)
//! - a condition or `switch` target over classical bits that no bit or
//!   register guard spells, such as `c[0] && c[1]`, which [`parse_dynamic`]
//!   evaluates at runtime
//! - an `array` of `bit`, `complex`, `duration` or any other non-numeric element
//!   type, and a compound assignment to an array slice
//! - a ratio or comparison over a `stretch` no fixed-length `box` has resolved,
//!   and a ratio or comparison mixing `dt` with SI units whose answer depends on
//!   the sample period
//! - `durationof` over a block holding anything but gate calls, `measure`,
//!   `reset`, `barrier`, `delay`, `nop` and `box`, or over timelines mixing `dt`
//!   with SI units
//! - `output` of any type but `bit`
//! - an unsupplied `input` anywhere but in a gate angle affine in it: an angle
//!   not affine in its inputs, a gate built as one matrix with no lowering to
//!   rotations (`xx_plus_yy`, `ms`), any modifier but one control on a rotation
//!   or on `gphase`, a guarded region, and any classical value all reject. An
//!   unsupplied input of any type but `float` and `angle` returns
//!   [`PrismError::InvalidParameter`]
//!
//! # Error behaviour
//!
//! Parse failures return `PrismError::Parse` or `PrismError::UnsupportedConstruct`
//! with the source line number. The parser never panics on user input. An `else`
//! whose `if` body measures into a bit the condition reads, and a `switch` whose
//! arm measures into the switched register, return `Parse`: both lowerings re-read
//! the bits after an earlier body ran. Under `parse`, an `if` comparing a bit
//! against anything but `0` or `1`, or a bit or register against a negative
//! integer, returns `Parse`; [`parse_dynamic`] evaluates both at runtime. A
//! `switch` with a `default` and more case labels than the region depth bound
//! returns `Parse` under both.
//!
//! A gate application that names one qubit twice, `cx q[1], q[1];` or through
//! register broadcast `cx q, q;`, returns `Parse` naming the gate and the qubit.
//! So does a `def` call with qubits written after it as on a gate, `f(q[0]) q[1];`
//! or `f q;`: a subroutine takes its qubits as arguments.
//!
//! The reverse direction is [`qasm_export`](super::qasm_export).

use num_complex::Complex64;

use super::braket::{self, NoiseSpec, ResultSpec};
use crate::circuit::dynamic::{
    Callback, ClassicalType as RuntimeType, ClassicalValue, ExternFunction, RotationKind,
};
use crate::circuit::gate_library::{self, ig};
use crate::circuit::noise::{NoiseEvent, NoiseModel};
use crate::circuit::openqasm::syntax::ast::{self, DefParam};
use crate::circuit::openqasm::syntax::expr::{self as syntax_expr, Timed};
use crate::circuit::openqasm::syntax::stream::with_stack;
use crate::circuit::parameter::{angle_mut, angle_of};
use crate::circuit::synthesis;
use crate::circuit::{
    Circuit, ClassicalCondition, Instruction, MAX_REGION_DEPTH, ParamLink, Parameters, SmallVec,
    guarded, pauli_rotation_gate, smallvec,
};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, spectral};
use crate::pauli::{PauliAxis, PauliTerm};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

fn rotation_gate_ctor(kind: RotationKind) -> fn(f64) -> Gate {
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
            "u3" | "u" | "U" => {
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

struct TaggedEmitter<'e, 'a, 'o> {
    eval: &'e Parser<'a>,
    out: &'o mut Vec<Instruction>,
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

fn parse_error(line: usize, message: impl Into<String>) -> PrismError {
    PrismError::Parse {
        line,
        message: message.into(),
    }
}

fn global_phase_gate(angle: f64, qubit: usize) -> Instruction {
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

/// Angle convention a program is read under.
///
/// Vendors disagree on the units of the hardware-native family (`gpi`, `gpi2`,
/// `ms`): IonQ's transpiler emits turns, Amazon Braket emits radians, and the
/// gate names are the same either way. Every other gate takes radians under
/// both.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Dialect {
    /// IonQ's reading: `gpi`, `gpi2`, and `ms` take turns.
    #[default]
    Native,
    /// Amazon Braket's reading: `gpi`, `gpi2`, and `ms` take radians.
    Braket,
}

impl Dialect {
    /// Convert a source angle for the hardware-native family into turns, the
    /// unit [`gate_library::ms_matrix`] and its peers take.
    pub(crate) fn native_turns(self, angle: f64) -> f64 {
        match self {
            Dialect::Native => angle,
            Dialect::Braket => angle / std::f64::consts::TAU,
        }
    }
}

/// Parse an OpenQASM 3.0 string into a [`Circuit`] under [`Dialect::Native`].
///
/// # Errors
///
/// Returns [`PrismError`] for any parse failure or unsupported construct, and
/// [`PrismError::InvalidParameter`] when the program declares an `input`, which
/// needs [`parse_parametric`].
pub fn parse(input: &str) -> Result<Circuit> {
    parse_with(input, Dialect::Native)
}

/// Parse an OpenQASM 3.0 string under an explicit [`Dialect`].
///
/// # Errors
///
/// Same conditions as [`parse`].
pub fn parse_with(input: &str, dialect: Dialect) -> Result<Circuit> {
    let (circuit, params) = parse_parametric_with(input, dialect)?;
    without_slots(circuit, &params)
}

/// [`parse`] with functions for the program's `extern` declarations.
///
/// A call whose arguments fold at parse time runs there and leaves its value,
/// so `rx(f(2)) q[0];` takes whatever `f` returns.
///
/// # Errors
///
/// Same conditions as [`parse`], plus those [`Externs`] lists.
pub fn parse_with_externs(input: &str, externs: &Externs) -> Result<Circuit> {
    let (circuit, params) = parse_parametric_with_externs(input, &[], externs)?;
    without_slots(circuit, &params)
}

fn without_slots(circuit: Circuit, params: &Parameters) -> Result<Circuit> {
    if params.num_slots() > 0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "program declares {} `input` parameter(s); parse it with `parse_parametric` and bind them",
                params.num_slots()
            ),
        });
    }
    Ok(circuit)
}

/// Parse an OpenQASM 3.0 string into a [`Circuit`] plus the [`Parameters`] its
/// `input` declarations name.
///
/// Slots are ordered by declaration and carry the declared names, so
/// [`Parameters::slot_of`] resolves an angle by the name the source used. The
/// returned circuit is a template holding each linked angle at an input value of
/// zero; bind it before running, since dispatch reads the angles it is given.
///
/// A gate angle may be affine in `float` or `angle` inputs, `-theta / 2` or
/// `2 * theta + phi`. Each link still reads one slot with a scale and offset:
/// a rotation over several inputs is emitted as one rotation per input, and a
/// gate with no angle of its own (`U`, `u2`, `r`, `cp`, `crx`, `cry`, `crz`,
/// `cu`, `gphase`, one `ctrl` on a rotation) as the rotations it equals, so the
/// template can hold more gates than the source names. The input may reach the
/// angle through a `for` body or as an argument to a `gate` or `def`.
///
/// An angle not affine in its inputs, a gate built as one matrix with no such
/// lowering, any other modifier, a guarded region, and a classical value read
/// from an input all return [`PrismError::UnsupportedConstruct`]. An `input` of
/// any other type needs a value from [`parse_parametric_with_inputs`].
///
/// # Errors
///
/// Same conditions as [`parse`], less the `input` rejection.
pub fn parse_parametric(input: &str) -> Result<(Circuit, Parameters)> {
    parse_parametric_with(input, Dialect::Native)
}

/// [`parse_parametric`] with values for some `input` declarations, by name.
///
/// A supplied input folds as a declaration of its type initialized to the
/// value would, so an `int`, `uint`, `bool` or `bit[n]` input reads as an index,
/// a loop bound or a condition operand. A supplied `float` or `angle` input is
/// a constant and takes no slot; the unsupplied ones keep theirs.
///
/// # Errors
///
/// Same conditions as [`parse_parametric`], plus
/// [`PrismError::InvalidParameter`] for a name supplied twice or matching no
/// `input`, and for an unsupplied `input` of a type other than `float` and
/// `angle`.
pub fn parse_parametric_with_inputs(
    input: &str,
    inputs: &[(&str, ClassicalValue)],
) -> Result<(Circuit, Parameters)> {
    parse_parametric_linked(input, inputs, None)
}

/// [`parse_parametric_with_inputs`] with functions for the program's `extern`
/// declarations. An `extern` call reading an unsupplied `input` returns
/// [`PrismError::UnsupportedConstruct`], as any function of one does.
///
/// # Errors
///
/// Same conditions as [`parse_parametric_with_inputs`], plus those [`Externs`]
/// lists.
pub fn parse_parametric_with_externs(
    input: &str,
    inputs: &[(&str, ClassicalValue)],
    externs: &Externs,
) -> Result<(Circuit, Parameters)> {
    parse_parametric_linked(input, inputs, Some(externs))
}

fn parse_parametric_linked(
    input: &str,
    inputs: &[(&str, ClassicalValue)],
    externs: Option<&Externs>,
) -> Result<(Circuit, Parameters)> {
    with_stack(|| {
        let mut parser = Parser::new_with(input, Dialect::Native);
        parser.supply(inputs)?;
        if let Some(externs) = externs {
            parser.link_externs(externs);
        }
        parser.parse()
    })
}

/// Functions that OpenQASM `extern` declarations bind to, by name.
///
/// A program declares each one with its types, `extern f(int[8], float) -> bool;`.
/// A function receives the call's arguments, each stored through its declared
/// type, and returns a value of the declared result's kind: a `Bool` for `bool`
/// and `bit`, an `Int` for `int[n]` and `uint[n]`, a `Float` for `float[n]` and
/// `angle`, where an `Int` is also accepted and promoted. The result is stored
/// through that type, so an integer wraps to its width.
///
/// A call whose arguments fold at parse time runs once, at parse time. One over
/// a measured value, under [`parse_dynamic_with_externs`], runs each time a shot
/// evaluates it, on whichever thread runs the shot. A call nothing reads may not
/// run at all, so a function should be pure.
///
/// # Errors
///
/// The entry points without `_with_externs` decline every `extern` declaration
/// with [`PrismError::UnsupportedConstruct`]. The `_with_externs` ones return
/// [`PrismError::InvalidParameter`] for
/// an `extern` declaration with no function registered under its name, for a
/// result of the wrong kind, and for any error the function itself returns.
/// A declaration with no result type, or with a parameter or result of a type
/// other than `bool`, `bit`, `int[n]`, `uint[n]`, `float[n]` and `angle`,
/// returns [`PrismError::UnsupportedConstruct`].
///
/// # Examples
///
/// ```
/// use prism_q::circuit::dynamic::ClassicalValue;
/// use prism_q::circuit::openqasm::{self, Externs};
///
/// let mut externs = Externs::new();
/// externs.register("half", |args| Ok(ClassicalValue::Float(args[0].to_float() / 2.0)));
/// let circuit = openqasm::parse_with_externs(
///     "OPENQASM 3.0; extern half(float) -> float; qubit[1] q; rx(half(pi)) q[0];",
///     &externs,
/// )?;
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Clone, Default)]
pub struct Externs {
    functions: HashMap<String, Callback>,
}

impl Externs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `function` under `name`, replacing any registered there before.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        function: impl Fn(&[ClassicalValue]) -> Result<ClassicalValue> + Send + Sync + 'static,
    ) -> &mut Self {
        self.functions.insert(name.into(), Arc::new(function));
        self
    }
}

impl fmt::Debug for Externs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names: Vec<&str> = self.functions.keys().map(String::as_str).collect();
        names.sort_unstable();
        f.debug_struct("Externs").field("names", &names).finish()
    }
}

/// Parse an OpenQASM 3.0 string plus its `input` [`Parameters`] under an
/// explicit [`Dialect`].
///
/// # Errors
///
/// Same conditions as [`parse_parametric`].
pub fn parse_parametric_with(input: &str, dialect: Dialect) -> Result<(Circuit, Parameters)> {
    with_stack(|| Parser::new_with(input, dialect).parse())
}

/// A Braket program: the circuit, its free parameters, and everything the
/// `#pragma braket` lines declared beside it.
#[derive(Debug, Clone)]
pub struct BraketProgram {
    pub circuit: Circuit,
    pub parameters: Parameters,
    /// `#pragma braket result` requests in declaration order, empty when the
    /// program measures instead.
    pub results: Vec<ResultSpec>,
    /// The model `#pragma braket noise` lines built, `None` when there were
    /// none.
    pub noise: Option<NoiseModel>,
}

/// Parse an OpenQASM 3.0 string under [`Dialect::Braket`], keeping what the
/// pragmas declare.
///
/// [`parse`] and [`parse_parametric`] read [`Dialect::Native`], where a pragma
/// is an unsupported construct, and [`parse_with`] under [`Dialect::Braket`]
/// reads the pragmas but drops what they declared.
///
/// # Errors
///
/// Same conditions as [`parse_parametric`], plus a malformed pragma and a
/// noise pragma with no preceding instruction to follow.
pub fn parse_braket(input: &str) -> Result<BraketProgram> {
    let (circuit, parameters, results, noise) =
        with_stack(|| Parser::new_with(input, Dialect::Braket).parse_program())?;
    Ok(BraketProgram {
        circuit,
        parameters,
        results,
        noise,
    })
}

#[derive(Clone, Copy)]
enum Modifier {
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
    fn control(&self) -> Option<bool> {
        match self {
            Modifier::Ctrl { negated } => Some(*negated),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct Register {
    offset: usize,
    size: usize,
}

#[derive(Clone)]
struct GateDefinition<'a> {
    params: Vec<&'a str>,
    qubits: Vec<&'a str>,
    body: ast::Block<'a>,
}

#[derive(Clone)]
struct DefDefinition<'a> {
    args: Vec<DefParam<'a>>,
    result: Option<ast::DefType<'a>>,
    constants: Rc<HashMap<&'a str, ClassicalDecl>>,
    arrays: HashMap<&'a str, Rc<ClassicalArray>>,
    /// The bit the body declares and returns, when it returns one by name.
    local: Option<&'a str>,
    body: ast::Block<'a>,
}

/// Result bindings and the folded value of the `def` being expanded.
struct DefResult<'a> {
    bits: SmallVec<[usize; 4]>,
    local: Option<&'a str>,
    ty: Option<ClassicalType>,
    value: Option<syntax_expr::Expr<'a>>,
    returned: bool,
    runtime: bool,
    result_var: Option<crate::circuit::dynamic::VarId>,
}

/// A loop the statement being run sits in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Loop {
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
enum Exit {
    Break,
    Continue,
    End,
}

/// A `let` alias: the qubits or bits it names, in the order it named them.
#[derive(Clone)]
struct Alias {
    kind: ast::RegisterKind,
    indices: Vec<usize>,
}

/// Type of a classical variable, which decides how its value is read back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassicalType {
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
    fn store(self, value: ClassicalValue) -> ClassicalValue {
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
struct ClassicalDecl {
    ty: ClassicalType,
    constant: bool,
    value: Option<ConstValue>,
}

#[derive(Clone, Copy)]
enum ConstValue {
    Number(ClassicalValue),
    Complex(Complex64),
    Duration(Timed),
}

/// A classical array, its elements folded at parse time like any classical
/// value and stored row-major.
#[derive(Clone)]
struct ClassicalArray {
    ty: ClassicalType,
    constant: bool,
    dims: Vec<usize>,
    values: Vec<ClassicalValue>,
}

/// Most elements an array may hold, which bounds the allocation a declared
/// size makes.
const MAX_ARRAY_ELEMENTS: usize = 1 << 20;

/// The error an out-of-range subscript raises, on the side of the register
/// wall the reference sits on.
fn invalid_index(kind: ast::RegisterKind, index: usize, register_size: usize) -> PrismError {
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
struct Linear {
    terms: SmallVec<[(usize, f64); 2]>,
    offset: f64,
}

impl Linear {
    fn constant(offset: f64) -> Self {
        Self {
            terms: SmallVec::new(),
            offset,
        }
    }

    fn scaled(mut self, by: f64) -> Self {
        for term in &mut self.terms {
            term.1 *= by;
        }
        self.terms.retain(|term| term.1 != 0.0);
        self.offset *= by;
        self
    }

    /// `self + sign * other`, merging the terms that read one slot.
    fn plus(mut self, other: &Linear, sign: f64) -> Self {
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
const TAG: u64 = 0x7FFC_0000_0000_0000;
const TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;

/// Stand-in for a tagged angle while a call resolves.
const PROBE: f64 = 0.618_033_988_749_894_8;

fn tag_id(value: f64) -> Option<usize> {
    let bits = value.to_bits();
    (bits & TAG_MASK == TAG).then_some((bits & !TAG_MASK) as usize)
}

/// Angle of a bindable gate, `None` for any other instruction.
fn gate_angle(instr: &Instruction) -> Option<f64> {
    match instr {
        Instruction::Gate { gate, .. } if gate.pauli_generator().is_some() => Some(angle_of(instr)),
        _ => None,
    }
}

pub(crate) struct Parser<'a> {
    input: &'a str,
    /// Shared with the expansion parsers below this one, like `gate_defs`.
    qregs: Rc<HashMap<&'a str, Register>>,
    cregs: Rc<HashMap<&'a str, Register>>,
    /// Shared with every expansion parser below this one; a definition
    /// statement copies the map only while an expansion still holds it.
    gate_defs: Rc<HashMap<&'a str, GateDefinition<'a>>>,
    def_defs: Rc<HashMap<&'a str, DefDefinition<'a>>>,
    /// Declared `extern` functions, bound to the callers' callbacks.
    externs: Rc<HashMap<&'a str, Arc<ExternFunction>>>,
    /// Callbacks by name, which an `extern` declaration binds when it runs;
    /// `None` under an entry point that takes no [`Externs`].
    registry: Option<Rc<HashMap<String, Callback>>>,
    total_qubits: usize,
    total_cbits: usize,
    gate_expansion_depth: usize,
    region_depth: usize,
    /// Blocks being executed, gate and `def` bodies included, so nesting that
    /// each body keeps inside the parse limit cannot add up past it.
    exec_depth: usize,
    param_vars: Option<HashMap<&'a str, ClassicalValue>>,
    /// `input` slot per declared name, and the names in slot order.
    inputs: HashMap<&'a str, usize>,
    input_names: Vec<String>,
    /// The affine form each tagged angle stands for, indexed by the tag and
    /// shared with every expansion parser below this one.
    tags: Rc<RefCell<Vec<Linear>>>,
    /// Names that may hold a tagged angle: the unsupplied inputs, or the gate
    /// and `def` parameters an expansion bound to one.
    symbolic: Vec<&'a str>,
    /// Caller-supplied `input` values, each taken when its declaration runs.
    supplied: Vec<(String, Option<ClassicalValue>)>,
    /// True while parsing a block body, whose instruction indices are local to
    /// that body.
    nested: bool,
    dialect: Dialect,
    /// `#pragma braket result` requests, in declaration order.
    results: Vec<ResultSpec>,
    /// `#pragma braket noise` events, each paired with the top-level
    /// instruction index it follows.
    noise_specs: Vec<(usize, NoiseSpec)>,
    /// Noise the statement just run declared, handed up to the block walk,
    /// which is the only place that knows the instruction index it follows.
    pending_noise: Option<NoiseSpec>,
    /// True once a verbatim pragma has been seen and before its `box` opens.
    verbatim_pending: bool,
    /// The program names physical qubits (`$0`) instead of declaring registers.
    physical: bool,
    /// `let` aliases by name; the values live beside the registers they index.
    aliases: Rc<HashMap<&'a str, Alias>>,
    /// Qubit and bit parameters bound for the body being expanded, read before
    /// `aliases`, so a call binds them without copying the shared table.
    params: HashMap<&'a str, Alias>,
    /// Declared classical variables. The values sit in `param_vars`, which is
    /// where every expression already reads them, or in `durations`.
    classical: Rc<HashMap<&'a str, ClassicalDecl>>,
    /// `duration` and `stretch` values, which no numeric expression reads
    /// directly.
    durations: HashMap<&'a str, Timed>,
    /// `complex` values, which an expression reads once they are substituted
    /// into it.
    complex: HashMap<&'a str, Complex64>,
    arrays: HashMap<&'a str, Rc<ClassicalArray>>,
    /// Names added to `classical` and `arrays`, oldest first. A scope opens at a
    /// length of this log and closes by dropping the names past it.
    declared: Vec<&'a str>,
    /// The `def` body being expanded; `None` outside one.
    def_result: Option<DefResult<'a>>,
    /// Enclosing loops of the body being run, innermost last.
    loops: Vec<Loop>,
    exit: Option<Exit>,
    /// Length of `declared` where the innermost runtime guard opened. Its body
    /// may write only the names declared past it; `None` outside a guard.
    guard: Option<usize>,
    /// Lowering into a control-flow graph, for [`parse_dynamic`]; `None` for
    /// every other entry point.
    dynamic: Option<Box<dynamic::DynamicState<'a>>>,
    /// Work left of [`MAX_EXPANSION`], shared with every expansion parser this
    /// one spawns.
    expansion_left: Rc<Cell<usize>>,
    /// Bits taken from [`PRIVATE_BITS`] on, shared with every expansion parser;
    /// `None` outside [`parse_dynamic`], which alone can hold them.
    private_bits: Option<Rc<Cell<usize>>>,
    /// An enclosing parser runs this expansion inside a `while` body, whose
    /// passes would share any bit it allocates.
    in_outer_while: bool,
    /// Qubit a bare `gphase` carries its phase on: qubit 0 at the top level, a
    /// gate's first qubit inside its body, so a control on the gate never
    /// lands on the carrier.
    phase_qubit: usize,
    /// Next stretch id, shared with every expansion parser so ids stay distinct.
    stretch_ids: Rc<Cell<u32>>,
}

const MAX_GATE_EXPANSION_DEPTH: usize = 32;

/// Most units of work one parse may expand to: an instruction emitted, or a
/// statement or loop pass that emits none. Gate calls and loops multiply, so
/// each per-construct bound alone still admits an exponential program.
const MAX_EXPANSION: usize = 1 << 24;
/// Most qubits, and separately most classical bits, a program may declare,
/// which bounds what a later run allocates for them.
const MAX_DECLARED_WIDTH: usize = 1 << 24;
/// First index of the bits a `def` keeps to itself while a dynamic parse runs,
/// past every declared bit; the parse moves them to follow the declared bits.
const PRIVATE_BITS: usize = MAX_DECLARED_WIDTH;
const MAX_FOR_ITERATIONS: i64 = 1_000_000;

/// Largest whole-number `pow(k)` exponent, which bounds both the repetition of
/// an expansion and the matrix product a single-qubit gate takes. Without it a
/// literal exponent aborts the process rather than returning an error.
const MAX_POW_REPEATS: i64 = 1_000_000;

/// Pauli letters of an `r<letters>` name with at least two letters, or `None`.
///
/// One rule covers `rxx`, `ryy`, `rzz` and the wider strings OpenQASM does not
/// spell; `pauli_rotation_gate` still lowers `rzz` to `Gate::Rzz`. `rccx` does
/// not match, `c` being no Pauli letter.
fn pauli_rotation_axes(name: &str) -> Option<Vec<PauliAxis>> {
    let letters = name.strip_prefix('r')?;
    if letters.len() < 2 {
        return None;
    }
    letters.chars().map(PauliAxis::from_letter).collect()
}

/// The `r`-prefixed spelling of a two-qubit Pauli rotation Braket writes bare.
///
/// Exact names only: `xy` is Braket's XY interaction, not `rxy`.
fn bare_pauli_rotation(name: &str) -> Option<&'static str> {
    match name {
        "xx" => Some("rxx"),
        "yy" => Some("ryy"),
        "zz" => Some("rzz"),
        _ => None,
    }
}

/// Wrap `body` in one negated-equality region per case label, which is how a
/// conjunction is spelled in a condition language that has no `and`.
fn nest_default_arm(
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

impl<'a> Parser<'a> {
    fn new_with(input: &'a str, dialect: Dialect) -> Self {
        Self {
            dialect,
            input,
            qregs: Rc::default(),
            cregs: Rc::default(),
            gate_defs: Rc::default(),
            def_defs: Rc::default(),
            externs: Rc::default(),
            registry: None,
            total_qubits: 0,
            total_cbits: 0,
            gate_expansion_depth: 0,
            region_depth: 0,
            exec_depth: 0,
            param_vars: None,
            inputs: HashMap::new(),
            input_names: Vec::new(),
            tags: Rc::default(),
            symbolic: Vec::new(),
            supplied: Vec::new(),
            nested: false,
            results: Vec::new(),
            noise_specs: Vec::new(),
            pending_noise: None,
            verbatim_pending: false,
            physical: false,
            aliases: Rc::default(),
            params: HashMap::new(),
            classical: Rc::default(),
            durations: HashMap::new(),
            complex: HashMap::new(),
            arrays: HashMap::new(),
            declared: Vec::new(),
            def_result: None,
            loops: Vec::new(),
            exit: None,
            guard: None,
            dynamic: None,
            expansion_left: Rc::new(Cell::new(MAX_EXPANSION)),
            private_bits: None,
            in_outer_while: false,
            phase_qubit: 0,
            stretch_ids: Rc::default(),
        }
    }

    fn parse(mut self) -> Result<(Circuit, Parameters)> {
        let (circuit, params, _, _) = self.parse_program()?;
        Ok((circuit, params))
    }

    fn build_noise_model(&mut self, circuit: &Circuit) -> Result<Option<NoiseModel>> {
        if self.noise_specs.is_empty() {
            return Ok(None);
        }
        let mut model = NoiseModel::noiseless_for(circuit);
        for (index, spec) in std::mem::take(&mut self.noise_specs) {
            model.after_gate[index].push(NoiseEvent {
                channel: spec.channel,
                qubits: spec.qubits.into_iter().collect(),
            });
        }
        model.validate_for(circuit)?;
        Ok(Some(model))
    }

    fn alias(&self, name: &str) -> Option<&Alias> {
        self.params.get(name).or_else(|| self.aliases.get(name))
    }

    /// Bind `name` to `value` as `ty` holds it.
    fn bind_classical(
        &mut self,
        name: &'a str,
        ty: ClassicalType,
        value: ClassicalValue,
        constant: bool,
    ) {
        let value = ty.store(value);
        let decl = ClassicalDecl {
            ty,
            constant,
            value: constant.then_some(ConstValue::Number(value)),
        };
        if Rc::make_mut(&mut self.classical)
            .insert(name, decl)
            .is_none()
        {
            self.declared.push(name);
        }
        self.param_vars
            .get_or_insert_with(HashMap::new)
            .insert(name, value);
    }

    fn reject_redeclaration(&self, name: &str, line_num: usize) -> Result<()> {
        let builtin = match name {
            "true" | "false" => true,
            "pi" | "\u{3c0}" | "tau" | "\u{3c4}" | "euler" | "\u{2107}" => !self.nested,
            _ => false,
        };
        if builtin {
            return Err(parse_error(
                line_num,
                format!("`{name}` is a built-in name and cannot be declared in the global scope"),
            ));
        }
        let clash = if self.classical.contains_key(name) {
            "a classical variable"
        } else if self.arrays.contains_key(name) {
            "an array"
        } else if self.alias(name).is_some() {
            "an alias"
        } else if self.qregs.contains_key(name) || self.cregs.contains_key(name) {
            "a register"
        } else if self.inputs.contains_key(name) {
            "an input"
        } else {
            return Ok(());
        };
        Err(parse_error(
            line_num,
            format!("`{name}` is already {clash}"),
        ))
    }

    /// A physical qubit is an absolute index and a declared one is an offset
    /// into a register, so a program using both has two meanings for `0`.
    fn reject_mixed_addressing(&self, line_num: usize) -> Result<()> {
        if self.physical {
            return Err(unsupported(
                line_num,
                "a qubit register beside physical qubits (`$0`), which address the same hardware two ways",
            ));
        }
        Ok(())
    }

    fn build_measurements(
        qubits: SmallVec<[usize; 4]>,
        cbits: SmallVec<[usize; 4]>,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        if qubits.len() != cbits.len() {
            return Err(parse_error(
                line_num,
                format!(
                    "register size mismatch in measure: {} qubits vs {} classical bits",
                    qubits.len(),
                    cbits.len()
                ),
            ));
        }
        Ok(qubits
            .into_iter()
            .zip(cbits)
            .map(|(qubit, classical_bit)| Instruction::Measure {
                qubit,
                classical_bit,
            })
            .collect())
    }

    fn angle_is_valid(&self, angle: f64) -> bool {
        match tag_id(angle) {
            Some(id) => {
                let tags = self.tags.borrow();
                let form = &tags[id];
                form.offset.is_finite() && form.terms.iter().all(|&(_, scale)| scale.is_finite())
            }
            None => angle.is_finite(),
        }
    }

    /// `gphase(theta)` multiplies the state by `e^(i theta)`.
    ///
    /// A global phase is observable through a `state_vector` result and under a
    /// control, where `ctrl(e^(i theta) I)` is a phase gate on the control, so
    /// it is carried rather than dropped. With controls it becomes exactly that
    /// phase; without, an identity scaled by the phase on `phase_qubit`, which
    /// is the same operator wherever it is placed.
    fn resolve_global_phase(
        &self,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &[usize],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        gate_library::expect_param_count("gphase", params, 1, line_num)?;
        let controls: Vec<bool> = modifiers.iter().filter_map(Modifier::control).collect();
        if qubits.len() != controls.len() {
            return Err(PrismError::GateArity {
                gate: "gphase".to_string(),
                expected: controls.len(),
                got: qubits.len(),
            });
        }
        let mut angle = params[0];
        if !self.angle_is_valid(angle) {
            return Err(parse_error(line_num, "global phase angle is not finite"));
        }
        for modifier in modifiers.iter().rev() {
            match modifier {
                Modifier::Inv if tag_id(angle).is_some() => angle = self.mix(&[(-1.0, angle)], 0.0),
                Modifier::Pow(k) if tag_id(angle).is_some() => {
                    if !k.is_finite() {
                        return Err(parse_error(
                            line_num,
                            format!("pow({k}) exponent is not finite"),
                        ));
                    }
                    angle = self.mix(&[(*k, angle)], 0.0);
                }
                Modifier::Inv => angle = -angle,
                Modifier::Pow(k) => {
                    if !k.is_finite() {
                        return Err(parse_error(
                            line_num,
                            format!("pow({k}) exponent is not finite"),
                        ));
                    }
                    if k.fract() != 0.0 {
                        angle = crate::gates::principal_angle(angle) * k;
                    } else {
                        angle *= k;
                    }
                }
                Modifier::Ctrl { .. } => {}
            }
            if !self.angle_is_valid(angle) {
                return Err(parse_error(
                    line_num,
                    "global phase angle overflowed or became non-finite",
                ));
            }
        }
        if tag_id(angle).is_some() {
            return self.tagged_global_phase(angle, qubits, &controls, line_num);
        }

        if controls.is_empty() {
            if self.total_qubits == 0 {
                return Err(parse_error(
                    line_num,
                    "`gphase` needs a qubit to carry the phase, and none is declared",
                ));
            }
            return Ok(vec![global_phase_gate(angle, self.phase_qubit)]);
        }

        let negated: Vec<usize> = qubits
            .iter()
            .zip(&controls)
            .filter(|&(_, &negated)| negated)
            .map(|(&qubit, _)| qubit)
            .collect();
        let mut out: Vec<Instruction> = negated.iter().map(|&q| ig(Gate::X, &[q])).collect();
        let phase = Gate::P(angle);
        out.push(match qubits.split_last() {
            Some((&last, [])) => ig(phase, &[last]),
            Some((_, rest)) => ig(Gate::mcu(phase.matrix_2x2(), rest.len() as u8), qubits),
            None => unreachable!("the control-free case returned above"),
        });
        out.extend(negated.iter().map(|&q| ig(Gate::X, &[q])));
        Ok(out)
    }

    /// Build the instruction an `r<letters>` application names, checking the
    /// arity and distinctness `pauli_rotation_gate` would otherwise panic on.
    fn resolve_pauli_rotation(
        gate_name: &str,
        axes: &[PauliAxis],
        params: &[f64],
        qubits: &SmallVec<[usize; 4]>,
        line_num: usize,
    ) -> Result<Instruction> {
        gate_library::expect_param_count(gate_name, params, 1, line_num)?;
        if qubits.len() != axes.len() {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected: axes.len(),
                got: qubits.len(),
            });
        }
        let mut seen: SmallVec<[usize; 4]> = qubits.clone();
        seen.sort_unstable();
        if let Some(pair) = seen.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(parse_error(
                line_num,
                format!("Pauli rotation `{gate_name}` names qubit {} twice", pair[0]),
            ));
        }
        let factors: Vec<PauliTerm> = qubits
            .iter()
            .zip(axes)
            .map(|(&qubit, &axis)| PauliTerm::new(qubit, axis))
            .collect();
        let (gate, targets) = pauli_rotation_gate(params[0], &factors);
        Ok(Instruction::Gate { gate, targets })
    }

    /// `gphase` over an `input`, as phase gates that carry the angle:
    /// `X P(theta) X P(theta)` is `e^(i theta) I`, and under one control the
    /// phase is `P(theta)` on that control.
    fn tagged_global_phase(
        &self,
        angle: f64,
        qubits: &[usize],
        controls: &[bool],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let mut out = Vec::new();
        match (qubits, controls) {
            ([], []) => {
                if self.total_qubits == 0 {
                    return Err(parse_error(
                        line_num,
                        "`gphase` needs a qubit to carry the phase, and none is declared",
                    ));
                }
                let qubit = [self.phase_qubit];
                for _ in 0..2 {
                    self.rotation(Gate::P, angle, &qubit, &mut out);
                    out.push(ig(Gate::X, &qubit));
                }
            }
            (&[qubit], &[negated]) => {
                self.rotation(Gate::P, angle, &[qubit], &mut out);
                out = Self::conjugate_negations(out, &[qubit], &[negated]);
            }
            _ => {
                return Err(unsupported(
                    line_num,
                    "`gphase` reading an `input` under more than one control",
                ));
            }
        }
        Ok(out)
    }

    /// Push `gate(angle)`, once per slot a tagged angle reads. A constant
    /// angle of zero pushes nothing.
    fn rotation(
        &self,
        gate: fn(f64) -> Gate,
        angle: f64,
        targets: &[usize],
        out: &mut Vec<Instruction>,
    ) {
        if angle == 0.0 {
            return;
        }
        out.extend(
            self.slot_angles(angle)
                .into_iter()
                .map(|part| ig(gate(part), targets)),
        );
    }

    /// Lower a call reading an `input` to gates that each carry one angle, or
    /// `Ok(None)` for a name with no such lowering. Each sequence equals the
    /// gate it stands for exactly, global phase included.
    fn lower_tagged(
        &self,
        gate_name: &str,
        params: &[f64],
        qubits: &[usize],
        line_num: usize,
    ) -> Result<Option<Vec<Instruction>>> {
        let (expected_params, expected_qubits) = match gate_name {
            "u1" => (1, 1),
            "u2" | "r" | "prx" => (2, 1),
            "u3" | "u" | "U" => (3, 1),
            "cp" | "cphase" | "cphaseshift" | "cu1" | "crz" | "crx" | "cry" => (1, 2),
            "cu3" => (3, 2),
            "cu" => (4, 2),
            _ => return Ok(None),
        };
        gate_library::expect_param_count(gate_name, params, expected_params, line_num)?;
        gate_library::check_arity(gate_name, qubits, expected_qubits)?;
        let mut out = Vec::new();
        let mut emitter = TaggedEmitter {
            eval: self,
            out: &mut out,
        };
        let handled = emitter.emit_decomposed(gate_name, params, qubits);
        debug_assert!(handled);
        Ok(Some(out))
    }

    /// One control on a rotation reading an `input` is the controlled gate of
    /// that rotation, which lowers to gates carrying the angle. Any other
    /// modifier would act on the stand-in for the angle and is declined.
    fn resolve_controlled_tagged(
        &self,
        gate_name: &str,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &[usize],
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        let controlled = match gate_name {
            "rx" => Some("crx"),
            "ry" => Some("cry"),
            "rz" => Some("crz"),
            "p" | "phase" | "phaseshift" | "u1" => Some("cp"),
            "u3" | "u" | "U" => Some("cu"),
            _ => None,
        };
        let (Some(controlled), &[Modifier::Ctrl { negated }], false) = (
            controlled,
            modifiers,
            self.gate_defs.contains_key(gate_name),
        ) else {
            return Err(unsupported(
                line_num,
                format!("modifier on `{gate_name}` reading an `input`"),
            ));
        };
        let mut angles: SmallVec<[f64; 4]> = SmallVec::from_slice(params);
        if controlled == "cu" {
            gate_library::expect_param_count(gate_name, params, 3, line_num)?;
            angles.push(0.0);
        } else {
            gate_library::expect_param_count(gate_name, params, 1, line_num)?;
        }
        if qubits.len() != 2 {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected: 2,
                got: qubits.len(),
            });
        }
        if qubits[0] == qubits[1] {
            return Err(parse_error(
                line_num,
                format!("qubit {} is both a control and a target", qubits[0]),
            ));
        }
        let body = self
            .lower_tagged(controlled, &angles, qubits, line_num)?
            .expect("a controlled rotation has a lowering");
        out.extend(Self::conjugate_negations(body, &qubits[..1], &[negated]));
        Ok(())
    }

    /// Resolve a call whose one tagged angle has to land unchanged on a single
    /// bindable gate, then put the tag on that gate, once per slot it reads.
    ///
    /// The call resolves with [`PROBE`] in place of the tag, so a gate that
    /// derives its stored angle from the argument reads back something else.
    fn resolve_tagged(
        &self,
        gate_name: &str,
        params: &[f64],
        qubits: &SmallVec<[usize; 4]>,
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        let mut tagged = (0..params.len()).filter(|&at| tag_id(params[at]).is_some());
        let at = tagged.next().expect("the caller saw a tag");
        if tagged.next().is_some() {
            return Err(unsupported(
                line_num,
                format!("two `input` parameters on `{gate_name}`, which has no gate to carry each"),
            ));
        }
        let mut probed = params.to_vec();
        probed[at] = PROBE;
        let start = out.len();
        self.resolve_gate_body(gate_name, &probed, &[], qubits, false, line_num, out)?;
        let bindable = out.len() == start + 1
            && gate_angle(&out[start]).is_some_and(|angle| angle.to_bits() == PROBE.to_bits());
        if !bindable {
            return Err(unsupported(
                line_num,
                format!("`input` on `{gate_name}`, which carries no rotation angle to bind"),
            ));
        }
        let gate = out.pop().expect("one instruction was resolved");
        for angle in self.slot_angles(params[at]) {
            let mut part = gate.clone();
            *angle_mut(&mut part) = angle;
            out.push(part);
        }
        Ok(())
    }

    /// Build what one gate call names, splitting off the control qubits a
    /// `ctrl` or `negctrl` chain consumes.
    ///
    /// The arity a controlled call spells includes those qubits, so the body is
    /// resolved on what is left and the controls are added to whatever it
    /// expanded to. `inv` and `pow` commute with a control, so they apply to
    /// the body first and the result is the same either way.
    #[allow(clippy::too_many_arguments)]
    fn resolve_gate_application_once(
        &self,
        gate_name: &str,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &SmallVec<[usize; 4]>,
        has_input: bool,
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if has_input && !modifiers.is_empty() {
            return self
                .resolve_controlled_tagged(gate_name, params, modifiers, qubits, line_num, out);
        }
        let polarity: Vec<bool> = modifiers.iter().filter_map(Modifier::control).collect();
        if polarity.is_empty() {
            return self.resolve_gate_body(
                gate_name, params, modifiers, qubits, has_input, line_num, out,
            );
        }
        if qubits.len() <= polarity.len() {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected: polarity.len() + 1,
                got: qubits.len(),
            });
        }
        let (controls, rest) = qubits.split_at(polarity.len());
        let unitary: Vec<Modifier> = modifiers
            .iter()
            .filter(|m| m.control().is_none())
            .copied()
            .collect();
        let mut body = Vec::new();
        self.resolve_gate_body(
            gate_name,
            params,
            &unitary,
            &rest.iter().copied().collect(),
            has_input,
            line_num,
            &mut body,
        )?;
        let controlled = Self::control_expansion(body, controls, line_num)?;
        out.extend(Self::conjugate_negations(controlled, controls, &polarity));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_gate_body(
        &self,
        gate_name: &str,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &SmallVec<[usize; 4]>,
        has_input: bool,
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if let Some(instrs) = self.expand_user_gate(gate_name, params, qubits, line_num)? {
            out.extend(Self::modify_expansion(
                instrs, modifiers, gate_name, line_num,
            )?);
            return Ok(());
        }

        if let Some(instrs) =
            gate_library::resolve_decomposed_gate(gate_name, params, qubits, line_num)?
        {
            // A library lowering folds the angle into its own arithmetic, so
            // binding a slot afterwards would write the raw value over a derived
            // one. Only a lowering that keeps each angle on a gate binds.
            if has_input {
                let lowered = self
                    .lower_tagged(gate_name, params, qubits, line_num)?
                    .ok_or_else(|| {
                        unsupported(
                            line_num,
                            format!("`input` on `{gate_name}`, which lowers to a gate sequence"),
                        )
                    })?;
                out.extend(lowered);
                return Ok(());
            }
            out.extend(Self::modify_expansion(
                instrs, modifiers, gate_name, line_num,
            )?);
            return Ok(());
        }
        if has_input {
            if let Some(lowered) = self.lower_tagged(gate_name, params, qubits, line_num)? {
                out.extend(lowered);
                return Ok(());
            }
            return self.resolve_tagged(gate_name, params, qubits, line_num, out);
        }

        if let Some(axes) = pauli_rotation_axes(bare_pauli_rotation(gate_name).unwrap_or(gate_name))
        {
            let instr = Self::resolve_pauli_rotation(gate_name, &axes, params, qubits, line_num)?;
            out.extend(Self::modify_expansion(
                vec![instr],
                modifiers,
                gate_name,
                line_num,
            )?);
            return Ok(());
        }

        let mut gate = gate_library::resolve_gate(gate_name, params, self.dialect, line_num)?;
        let expected = gate.num_qubits();
        if qubits.len() != expected {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected,
                got: qubits.len(),
            });
        }
        // A matrix power needs a matrix, which only the single-qubit gates
        // carry. Wider gates take a whole-number power as repetition.
        let foldable = expected == 1 || modifiers.iter().all(|m| !matches!(m, Modifier::Pow(_)));
        if !foldable {
            let single = vec![Instruction::Gate {
                gate,
                targets: qubits.clone(),
            }];
            out.extend(Self::modify_expansion(
                single, modifiers, gate_name, line_num,
            )?);
            return Ok(());
        }
        for modifier in modifiers.iter().rev() {
            gate = Self::apply_modifier(gate, modifier);
        }
        out.push(Instruction::Gate {
            gate,
            targets: qubits.clone(),
        });
        Ok(())
    }

    /// Broadcast length of the resolved qubit arguments. Multi-element arguments
    /// must agree in length; single-element ones broadcast.
    fn broadcast_length(
        &self,
        resolved: &[SmallVec<[usize; 4]>],
        gate_name: &str,
        line_num: usize,
    ) -> Result<usize> {
        let mut broadcast_len = 1usize;
        for arg in resolved {
            if arg.len() > 1 {
                if broadcast_len == 1 {
                    broadcast_len = arg.len();
                } else if arg.len() != broadcast_len {
                    return Err(parse_error(
                        line_num,
                        format!(
                            "register size mismatch in `{gate_name}`: \
                             expected {broadcast_len} qubits but got {}",
                            arg.len()
                        ),
                    ));
                }
            }
        }
        Ok(broadcast_len)
    }

    /// Refuse one gate application that names a qubit twice, which no kernel
    /// can apply. The first `controls` qubits are those a modifier consumes.
    fn check_distinct_qubits(
        gate_name: &str,
        qubits: &[usize],
        controls: usize,
        line_num: usize,
    ) -> Result<()> {
        for (at, &qubit) in qubits.iter().enumerate() {
            let Some(offset) = qubits[at + 1..].iter().position(|&other| other == qubit) else {
                continue;
            };
            let message = if at < controls && at + 1 + offset >= controls {
                format!("qubit {qubit} is both a control and a target of `{gate_name}`")
            } else {
                format!("`{gate_name}` names qubit {qubit} more than once")
            };
            return Err(parse_error(line_num, message));
        }
        Ok(())
    }

    /// Accept the OpenQASM versions this parser implements, and name the one it
    /// was handed otherwise.
    ///
    /// A 2.0 program is read as the compatible subset. Anything past 3 is
    /// rejected rather than read as 3 and silently misparsed where the
    /// languages differ.
    fn check_version_number(version: &str, line_num: usize) -> Result<()> {
        let major = version
            .split_once('.')
            .map_or(version, |(major, _)| major)
            .trim();
        match major.parse::<u32>() {
            Ok(2) | Ok(3) => Ok(()),
            Ok(_) => Err(unsupported(
                line_num,
                format!("OPENQASM {version}, where this parser reads 2 and 3"),
            )),
            Err(_) => Err(parse_error(
                line_num,
                format!("`{version}` is not an OpenQASM version"),
            )),
        }
    }

    fn ctrl_on_expansion_error(name: &str, line_num: usize) -> PrismError {
        unsupported(
            line_num,
            format!(
                "ctrl @ `{name}`, a subroutine rather than a gate, so it has no controlled form"
            ),
        )
    }

    /// Repeat an expansion `k` times, inverting it first for a negative `k`.
    ///
    /// A whole-number exponent is repetition whatever the gate's width, which
    /// is why a multi-qubit `pow` needs no matrix power.
    fn repeat_expansion(
        instrs: Vec<Instruction>,
        k: f64,
        name: &str,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        if instrs.is_empty() {
            return Ok(Vec::new());
        }
        if k.fract() != 0.0 {
            if let [Instruction::Gate { gate, targets }] = instrs.as_slice()
                && let Some((powered, gphase)) = gate.power_real_direct(k)
            {
                let mut out: Vec<Instruction> =
                    powered.into_iter().map(|g| ig(g, targets)).collect();
                if (Complex64::from_polar(1.0, gphase) - Complex64::new(1.0, 0.0)).norm() > 1e-12 {
                    out.push(global_phase_gate(gphase, targets[0]));
                }
                return Ok(out);
            }
            // A fraction is a matrix power rather than a repetition, so the
            // whole expansion is composed into one matrix first, whether it
            // is a single gate or a lowering of several.
            let Some((span, matrix)) = synthesis::expansion_matrix(&instrs) else {
                return Err(unsupported(
                    line_num,
                    format!(
                        "pow({k}) @ `{name}`, whose lowering spans more than {} qubits or \
                         carries an instruction with no matrix",
                        synthesis::MAX_COMPOSED_QUBITS
                    ),
                ));
            };
            let dim = 1usize << span.len();
            let powered = spectral::unitary_power(&synthesis::transpose(&matrix, dim), dim, k);
            return Ok(synthesis::dense_unitary(
                &synthesis::transpose(&powered, dim),
                &span,
            ));
        }
        let base = if k < 0.0 {
            Self::invert_expansion(instrs, name, line_num)?
        } else {
            instrs
        };
        let repeats = k.abs() as usize;
        if base.len().saturating_mul(repeats) > MAX_EXPANSION {
            return Err(Self::expansion_exhausted(line_num));
        }
        let mut powered = Vec::with_capacity(base.len() * repeats);
        for _ in 0..repeats {
            powered.extend(base.iter().cloned());
        }
        Ok(powered)
    }

    /// Add `controls` to every instruction of an expansion.
    ///
    /// `ctrl(U1 U2 ... Un) = ctrl(U1) ctrl(U2) ... ctrl(Un)`, so a gate with no
    /// controlled form of its own still has one wherever its lowering does.
    fn control_expansion(
        instrs: Vec<Instruction>,
        controls: &[usize],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let mut out = Vec::with_capacity(instrs.len());
        for instr in instrs {
            let shared = match &instr {
                Instruction::Gate { targets, .. } => targets
                    .iter()
                    .find(|target| controls.contains(target))
                    .copied(),
                _ => None,
            };
            if let Some(shared) = shared {
                return Err(parse_error(
                    line_num,
                    format!("qubit {shared} is both a control and a target"),
                ));
            }
            out.extend(Self::control_instruction(instr, controls, line_num)?);
        }
        Ok(out)
    }

    /// One instruction under `controls`, as one or more instructions.
    fn control_instruction(
        instr: Instruction,
        controls: &[usize],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let Instruction::Gate { gate, targets } = instr else {
            return Err(unsupported(
                line_num,
                "ctrl @ a body that measures, resets, or branches",
            ));
        };
        let extra = controls.len();
        let prefixed = |rest: &[usize]| -> SmallVec<[usize; 4]> {
            controls
                .iter()
                .copied()
                .chain(rest.iter().copied())
                .collect()
        };
        let widen = |num_controls: usize| -> Result<u8> {
            num_controls
                .checked_add(extra)
                .and_then(|total| u8::try_from(total).ok())
                .ok_or_else(|| {
                    unsupported(line_num, format!("ctrl @ chain past {} controls", u8::MAX))
                })
        };
        let controlled = match &gate {
            g if g.num_qubits() == 1 => {
                let mat = gate.matrix_2x2();
                // `ctrl(e^(i theta) I)` acts on the controls alone, as a phase
                // on the last of them under the rest; a bare `gphase` in a gate
                // body lowers to exactly that identity.
                if mat[0][1] == Complex64::ZERO
                    && mat[1][0] == Complex64::ZERO
                    && mat[0][0] == mat[1][1]
                {
                    let (&last, rest) = controls.split_last().expect("a control is present");
                    let phase = Gate::P(mat[0][0].arg());
                    return Ok(vec![match rest {
                        [] => ig(phase, &[last]),
                        _ => ig(Gate::mcu(phase.matrix_2x2(), rest.len() as u8), controls),
                    }]);
                }
                vec![ig(
                    Self::controlled_unitary(mat, widen(0)?),
                    &prefixed(&targets),
                )]
            }
            Gate::Cx => vec![ig(
                Self::controlled_unitary(Gate::X.matrix_2x2(), widen(1)?),
                &prefixed(&targets),
            )],
            Gate::Cz => vec![ig(
                Self::controlled_unitary(Gate::Z.matrix_2x2(), widen(1)?),
                &prefixed(&targets),
            )],
            Gate::Cu(mat) => vec![ig(
                Self::controlled_unitary(**mat, widen(1)?),
                &prefixed(&targets),
            )],
            Gate::Mcu(data) => vec![ig(
                Self::controlled_unitary(data.mat, widen(data.num_controls as usize)?),
                &prefixed(&targets),
            )],
            // Fredkin: conjugating by a CNOT turns the swap into one extra
            // control on a Toffoli rather than three controlled CNOTs.
            Gate::Swap => {
                let (a, b) = (targets[0], targets[1]);
                vec![
                    ig(Gate::Cx, &[b, a]),
                    ig(
                        Self::controlled_unitary(Gate::X.matrix_2x2(), widen(1)?),
                        &prefixed(&[a, b]),
                    ),
                    ig(Gate::Cx, &[b, a]),
                ]
            }
            // `Rzz` is `Rz` conjugated by a CNOT pair, and the conjugation
            // needs no control of its own: with the control low the pair
            // cancels.
            Gate::Rzz(theta) => {
                let (a, b) = (targets[0], targets[1]);
                vec![
                    ig(Gate::Cx, &[a, b]),
                    ig(
                        Self::controlled_unitary(Gate::Rz(*theta).matrix_2x2(), widen(0)?),
                        &prefixed(&[b]),
                    ),
                    ig(Gate::Cx, &[a, b]),
                ]
            }
            // Everything else two-qubit is carried as a matrix, and a
            // controlled one has no gate variant wide enough to hold it.
            // `ctrl(V D V*) = V ctrl(D) V*` reaches it through the variants
            // that do exist, at a cost independent of the control count.
            other if other.num_qubits() == 2 => {
                let mat = other.matrix_4x4();
                let flat: Vec<Complex64> = mat.iter().flat_map(|row| row.iter().copied()).collect();
                synthesis::controlled_dense(&flat, controls, &targets)
            }
            // A wider Pauli rotation has no matrix accessor, but its CNOT
            // ladder is an expansion like any other, so the same rule applies
            // one level down.
            Gate::PauliRot(data) => {
                let mut ladder = Vec::new();
                crate::circuit::pauli_rotation_lowering(
                    data.theta(),
                    &targets,
                    data.axes(),
                    |gate, wires| ladder.push(ig(gate, wires)),
                );
                Self::control_expansion(ladder, controls, line_num)?
            }
            other => {
                return Err(unsupported(
                    line_num,
                    format!(
                        "ctrl @ {}, which has no controlled form and no lowering to control",
                        other.name()
                    ),
                ));
            }
        };
        Ok(controlled)
    }

    /// A unitary under `num_controls` controls, taking the named two-qubit
    /// variant where one exists.
    fn controlled_unitary(mat: [[num_complex::Complex64; 2]; 2], num_controls: u8) -> Gate {
        if num_controls == 1 {
            Self::resolve_controlled(mat)
        } else {
            Gate::mcu(mat, num_controls)
        }
    }

    /// Wrap `instrs` in `X` on each negated control, which is what turns a
    /// `ctrl` into a `negctrl`: the gate fires on `|0>` instead of `|1>`.
    fn conjugate_negations(
        instrs: Vec<Instruction>,
        controls: &[usize],
        polarity: &[bool],
    ) -> Vec<Instruction> {
        let negated: Vec<usize> = polarity
            .iter()
            .zip(controls)
            .filter(|(negated, _)| **negated)
            .map(|(_, &qubit)| qubit)
            .collect();
        if negated.is_empty() {
            return instrs;
        }
        let flips = || negated.iter().map(|&qubit| ig(Gate::X, &[qubit]));
        flips().chain(instrs).chain(flips()).collect()
    }

    /// Apply modifiers to the instruction sequence a `gate` or `def` body
    /// expanded to, innermost modifier first.
    fn modify_expansion(
        instrs: Vec<Instruction>,
        modifiers: &[Modifier],
        name: &str,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let mut instrs = instrs;
        for modifier in modifiers.iter().rev() {
            instrs = match modifier {
                Modifier::Inv => Self::invert_expansion(instrs, name, line_num)?,
                Modifier::Pow(k) => Self::repeat_expansion(instrs, *k, name, line_num)?,
                Modifier::Ctrl { .. } => return Err(Self::ctrl_on_expansion_error(name, line_num)),
            };
        }
        Ok(instrs)
    }

    fn invert_expansion(
        instrs: Vec<Instruction>,
        name: &str,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        instrs
            .into_iter()
            .rev()
            .map(|instr| match instr {
                Instruction::Gate { gate, targets } => Ok(Instruction::Gate {
                    gate: gate.inverse(),
                    targets,
                }),
                _ => Err(unsupported(
                    line_num,
                    format!("inv @ `{name}`, whose body is not a gate sequence"),
                )),
            })
            .collect()
    }

    fn apply_modifier(gate: Gate, modifier: &Modifier) -> Gate {
        match modifier {
            Modifier::Inv => gate.inverse(),
            Modifier::Pow(k) => gate.matrix_power_real(*k),
            Modifier::Ctrl { .. } => unreachable!("controls are applied to the expansion"),
        }
    }

    fn resolve_controlled(mat: [[num_complex::Complex64; 2]; 2]) -> Gate {
        use num_complex::Complex64;
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        let eps = 1e-12;

        // CX: mat = X = [[0,1],[1,0]]
        if (mat[0][0] - zero).norm() < eps
            && (mat[0][1] - one).norm() < eps
            && (mat[1][0] - one).norm() < eps
            && (mat[1][1] - zero).norm() < eps
        {
            return Gate::Cx;
        }
        // CZ: mat = Z = [[1,0],[0,-1]]
        if (mat[0][0] - one).norm() < eps
            && (mat[0][1] - zero).norm() < eps
            && (mat[1][0] - zero).norm() < eps
            && (mat[1][1] + one).norm() < eps
        {
            return Gate::Cz;
        }
        Gate::cu(mat)
    }
}

mod dynamic;
mod eval;
pub(crate) mod export;
mod runtime_analysis;
pub(crate) mod syntax;
mod timing;

pub(crate) use dynamic::builder_expr;
pub use dynamic::{parse_dynamic, parse_dynamic_with_externs, parse_dynamic_with_inputs};

#[cfg(test)]
mod tests;
