//! OpenQASM 3.0 parser, v0 subset.
//!
//! The `qasm` module lexes and parses source into a syntax tree, and this module
//! walks the tree into a [`Circuit`]. Newlines carry no meaning.
//!
//! # Supported constructs
//!
//! | Construct | Example | Notes |
//! |-----------|---------|-------|
//! | Header | `OPENQASM 3.0;` | 2.0 also accepted for compat, with its own reading of gate angles: every number is a real and `^` is a power. A later major version is rejected rather than read as 3 |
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
    Callback, ClassicalType as RuntimeType, ClassicalValue, ExternFunction,
};
use crate::circuit::noise::NoiseModel;
use crate::circuit::openqasm::syntax::ast::{self};
use crate::circuit::openqasm::syntax::expr::Timed;
use crate::circuit::openqasm::syntax::stream::with_stack;
use crate::circuit::parameter::angle_mut;
use crate::circuit::{
    Circuit, ClassicalCondition, Instruction, MAX_REGION_DEPTH, ParamLink, Parameters, SmallVec,
    guarded, smallvec,
};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

mod lower;
mod types;

pub(super) use types::unsupported;
use types::*;

/// Vendor convention a program is read under.
///
/// Vendors disagree on the units of the hardware-native family (`gpi`, `gpi2`,
/// `ms`): IonQ's transpiler emits turns, Amazon Braket emits radians, and the
/// gate names are the same either way. Every other gate takes radians under
/// both.
///
/// The built-in `U` also differs. OpenQASM 3 defines it as `u3` times
/// `e^(i theta/2)`, which a control or an amplitude shows, and Amazon Braket
/// leaves that factor out.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Dialect {
    /// IonQ's reading: `gpi`, `gpi2`, and `ms` take turns. `U` is the
    /// specification's.
    #[default]
    Native,
    /// Amazon Braket's reading: `gpi`, `gpi2`, and `ms` take radians, and `U`
    /// is `u3`.
    Braket,
}

impl Dialect {
    /// The gate-library name a built-in gate resolves under.
    pub(crate) fn library_name(self, name: &str) -> &str {
        match (self, name) {
            (Dialect::Braket, "U") => "u",
            _ => name,
        }
    }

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

mod dynamic;
mod eval;
pub(crate) mod export;
mod runtime_analysis;
pub(crate) mod syntax;
mod timing;

pub(crate) use dynamic::builder_expr;
pub use dynamic::{parse_dynamic, parse_dynamic_with_externs, parse_dynamic_with_inputs};

#[cfg(test)]
use crate::circuit::{gate_library, pauli_rotation_gate};
#[cfg(test)]
use crate::pauli::{PauliAxis, PauliTerm};

#[cfg(test)]
mod tests;
