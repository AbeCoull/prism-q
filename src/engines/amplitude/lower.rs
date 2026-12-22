//! Gate lowering into the few operations a ray understands.

use std::ops::Range;

use num_complex::Complex64;
use smallvec::{SmallVec, smallvec};

use crate::circuit::{Instruction, QftTextbookStep, qft_textbook_steps};
use crate::gates::{DiagEntry, Gate, is_diagonal_4x4};
use crate::pauli::PauliAxis;

/// Magnitude below which a matrix entry is rounding residue of an exact zero, such as
/// `cos(pi / 2)`.
const ZERO_EPS: f64 = 1e-15;

const ONE: Complex64 = Complex64::new(1.0, 0.0);

pub(super) type Matrix2 = [[Complex64; 2]; 2];
pub(super) type Wires = SmallVec<[usize; 3]>;

pub(super) fn is_zero(z: Complex64) -> bool {
    z.norm_sqr() < ZERO_EPS * ZERO_EPS
}

/// How a phase or a split reads one bit from several wires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Read {
    And,
    Parity,
}

/// One operation of the lowered circuit. Lists hold them in circuit order.
#[derive(Debug, Clone)]
pub(super) enum Op {
    /// Flip `target` where every control is set.
    Flip {
        target: usize,
        controls: Wires,
    },
    Swap(usize, usize),
    /// Multiply by `factors[bit]`, the bit read from `wires`.
    Phase {
        wires: Wires,
        read: Read,
        factors: [Complex64; 2],
    },
    Split(Box<Split>),
    Dense(Box<Dense>),
}

impl Op {
    /// Rename every wire `q` to `wires[q]`.
    pub(super) fn relabel(&mut self, wires: &[usize]) {
        let rename = |list: &mut Wires| list.iter_mut().for_each(|q| *q = wires[*q]);
        match self {
            Op::Flip { target, controls } => {
                *target = wires[*target];
                rename(controls);
            }
            Op::Swap(a, b) => (*a, *b) = (wires[*a], wires[*b]),
            Op::Phase { wires: read, .. } => rename(read),
            Op::Split(split) => {
                rename(&mut split.controls);
                rename(&mut split.flips);
                rename(&mut split.selector);
            }
            Op::Dense(dense) => rename(&mut dense.targets),
        }
    }
}

/// Where every control is set, a row `x` whose `selector` parity is `r` goes to itself
/// with weight `stay[r]` and to `x` with `flips` inverted with weight `hop[r]`.
#[derive(Debug, Clone)]
pub(super) struct Split {
    pub(super) controls: Wires,
    pub(super) flips: Wires,
    pub(super) selector: Wires,
    pub(super) stay: [Complex64; 2],
    pub(super) hop: [Complex64; 2],
}

impl Split {
    /// The 2x2 matrix on the single flipped wire, `None` for a wider or controlled split.
    pub(super) fn matrix(&self) -> Option<Matrix2> {
        (self.controls.is_empty() && self.flips.len() == 1 && self.selector == self.flips)
            .then_some([[self.stay[0], self.hop[0]], [self.hop[1], self.stay[1]]])
    }
}

/// Dense matrix over `targets`, `targets[0]` the most significant index bit.
#[derive(Debug, Clone)]
pub(super) struct Dense {
    pub(super) targets: Wires,
    pub(super) matrix: Vec<Complex64>,
    /// Differences between row and column index that any nonzero entry uses.
    pub(super) hops: Vec<usize>,
    /// Most nonzero entries in one row.
    pub(super) row_width: usize,
}

impl Dense {
    fn new(targets: &[usize], matrix: Vec<Complex64>) -> Self {
        let dim = 1usize << targets.len();
        let occupied = |row: usize, col: usize| !is_zero(matrix[row * dim + col]);
        let hops = (0..dim)
            .filter(|&hop| (0..dim).any(|row| occupied(row, row ^ hop)))
            .collect();
        let row_width = (0..dim)
            .map(|row| (0..dim).filter(|&col| occupied(row, col)).count())
            .max()
            .unwrap_or(0);
        Self {
            targets: targets.into(),
            matrix,
            hops,
            row_width,
        }
    }
}

fn phase(wires: Wires, factors: [Complex64; 2]) -> Op {
    Op::Phase {
        wires,
        read: Read::And,
        factors,
    }
}

fn parity(wires: Wires, factors: [Complex64; 2]) -> Op {
    Op::Phase {
        wires,
        read: Read::Parity,
        factors,
    }
}

fn with(controls: &[usize], target: usize) -> Wires {
    controls.iter().copied().chain([target]).collect()
}

fn lower_diagonal_2x2(
    d0: Complex64,
    d1: Complex64,
    controls: &[usize],
    t: usize,
    out: &mut Vec<Op>,
) {
    if controls.is_empty() {
        out.push(phase(smallvec![t], [d0, d1]));
        return;
    }
    out.push(phase(with(controls, t), [ONE, d1]));
    if d0 != ONE {
        let flip = Op::Flip {
            target: t,
            controls: Wires::new(),
        };
        out.push(flip.clone());
        out.push(phase(with(controls, t), [ONE, d0]));
        out.push(flip);
    }
}

fn lower_2x2(m: &Matrix2, controls: &[usize], t: usize, out: &mut Vec<Op>) {
    if is_zero(m[0][1]) && is_zero(m[1][0]) {
        lower_diagonal_2x2(m[0][0], m[1][1], controls, t, out);
    } else if is_zero(m[0][0]) && is_zero(m[1][1]) {
        out.push(Op::Flip {
            target: t,
            controls: controls.into(),
        });
        if m[0][1] != ONE || m[1][0] != ONE {
            lower_diagonal_2x2(m[0][1], m[1][0], controls, t, out);
        }
    } else {
        out.push(Op::Split(Box::new(Split {
            controls: controls.into(),
            flips: smallvec![t],
            selector: smallvec![t],
            stay: [m[0][0], m[1][1]],
            hop: [m[0][1], m[1][0]],
        })));
    }
}

fn lower_4x4(m: &[[Complex64; 4]; 4], q0: usize, q1: usize, out: &mut Vec<Op>) {
    out.push(Op::Dense(Box::new(Dense::new(
        &[q0, q1],
        m.as_flattened().to_vec(),
    ))));
}

fn lower_diag_entry(entry: &DiagEntry, out: &mut Vec<Op>) {
    out.push(match *entry {
        DiagEntry::Phase1q { qubit, d0, d1 } => phase(smallvec![qubit], [d0, d1]),
        DiagEntry::Phase2q { q0, q1, phase: p } => phase(smallvec![q0, q1], [ONE, p]),
        DiagEntry::Parity2q { q0, q1, same, diff } => parity(smallvec![q0, q1], [same, diff]),
    });
}

/// `exp(-i theta P / 2)`: row `x` keeps `cos(theta / 2)` and reaches `x` with the X and Y
/// wires flipped with weight `-i sin(theta / 2) <x|P|y>`.
fn lower_pauli_rotation(theta: f64, targets: &[usize], axes: &[PauliAxis], out: &mut Vec<Op>) {
    let (sin, cos) = (0.5 * theta).sin_cos();
    let mut flips = Wires::new();
    let mut selector = Wires::new();
    let mut weight = Complex64::new(0.0, -sin);
    for (&q, axis) in targets.iter().zip(axes) {
        match axis {
            PauliAxis::X => flips.push(q),
            PauliAxis::Z => selector.push(q),
            PauliAxis::Y => {
                flips.push(q);
                selector.push(q);
                weight *= Complex64::new(0.0, -1.0);
            }
        }
    }
    if flips.is_empty() {
        out.push(parity(
            selector,
            [Complex64::new(cos, -sin), Complex64::new(cos, sin)],
        ));
        return;
    }
    let (stay, hop) = ([Complex64::new(cos, 0.0); 2], [weight, -weight]);
    if is_zero(weight) {
        out.push(parity(Wires::new(), stay));
    } else if is_zero(stay[0]) {
        out.extend(flips.into_iter().map(|target| Op::Flip {
            target,
            controls: Wires::new(),
        }));
        out.push(parity(selector, hop));
    } else {
        out.push(Op::Split(Box::new(Split {
            controls: Wires::new(),
            flips,
            selector,
            stay,
            hop,
        })));
    }
}

fn lower_qft_step(step: QftTextbookStep, out: &mut Vec<Op>) {
    match step {
        QftTextbookStep::Hadamard(q) => lower_gate(&Gate::H, &[q], out),
        QftTextbookStep::CPhase {
            control,
            target,
            theta,
        } => out.push(phase(
            smallvec![control, target],
            [ONE, Complex64::from_polar(1.0, theta)],
        )),
        QftTextbookStep::Swap(a, b) => out.push(Op::Swap(a, b)),
    }
}

/// Lowers gates last operation first. A QFT block holds quadratically many steps, so it
/// is expanded only as far as the walk gets.
#[derive(Default)]
pub(super) struct Backward {
    ops: Vec<Op>,
    block: Option<Box<dyn Iterator<Item = QftTextbookStep>>>,
}

impl Backward {
    /// Queue `gate` without the first `done` steps of a QFT block.
    pub(super) fn load(&mut self, gate: &Gate, targets: &[usize], done: usize) {
        if let Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } = *gate
        {
            let (start, num) = (start as usize, num as usize);
            let steps = num * (num + 1) / 2 + if swaps { num / 2 } else { 0 };
            let adjoint = qft_textbook_steps(start, num, !inverse, swaps, big_endian);
            let left = adjoint.take(steps - done);
            self.block = Some(Box::new(left.map(QftTextbookStep::adjoint)));
        } else {
            lower_gate(gate, targets, &mut self.ops);
        }
    }

    pub(super) fn next(&mut self) -> Option<Op> {
        if self.ops.is_empty()
            && let Some(step) = self.block.as_mut().and_then(Iterator::next)
        {
            lower_qft_step(step, &mut self.ops);
        }
        self.ops.pop()
    }
}

/// Whether `gate` is of a kind that lowers to phases alone.
pub(super) fn only_phases(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Z
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cz
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
    )
}

/// Append the operations of `gate` in circuit order.
pub(super) fn lower_gate(gate: &Gate, targets: &[usize], out: &mut Vec<Op>) {
    match gate {
        Gate::Id => {}
        Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Fused(_) => lower_2x2(&gate.matrix_2x2(), &[], targets[0], out),
        Gate::Rzz(theta) => {
            let (sin, cos) = (0.5 * theta).sin_cos();
            out.push(parity(
                targets.into(),
                [Complex64::new(cos, -sin), Complex64::new(cos, sin)],
            ));
        }
        Gate::Cx => out.push(Op::Flip {
            target: targets[1],
            controls: smallvec![targets[0]],
        }),
        Gate::Cz => out.push(phase(targets.into(), [ONE, -ONE])),
        Gate::Swap => out.push(Op::Swap(targets[0], targets[1])),
        Gate::Cu(mat) => lower_2x2(mat, &targets[..1], targets[1], out),
        Gate::Mcu(data) => {
            let k = data.num_controls() as usize;
            lower_2x2(data.mat(), &targets[..k], targets[k], out);
        }
        Gate::BatchPhase(data) => out.extend(
            data.phases
                .iter()
                .map(|&(q, p)| phase(smallvec![targets[0], q], [ONE, p])),
        ),
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in &data.edges {
                lower_gate(&Gate::Rzz(theta), &[q0, q1], out);
            }
        }
        Gate::DiagonalBatch(data) => {
            for entry in &data.entries {
                lower_diag_entry(entry, out);
            }
        }
        Gate::MultiFused(data) => {
            for (q, mat) in &data.gates {
                lower_2x2(mat, &[], *q, out);
            }
        }
        Gate::Fused2q(mat) if is_diagonal_4x4(mat) => {
            let mut entries = Vec::new();
            gate.push_diag_entries(targets, &mut entries);
            for entry in &entries {
                lower_diag_entry(entry, out);
            }
        }
        Gate::Fused2q(mat) => lower_4x4(mat, targets[0], targets[1], out),
        Gate::Multi2q(data) => {
            for (q0, q1, mat) in &data.gates {
                lower_4x4(mat, *q0, *q1, out);
            }
        }
        Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } => {
            let steps = qft_textbook_steps(
                *start as usize,
                *num as usize,
                *inverse,
                *swaps,
                *big_endian,
            );
            for step in steps {
                lower_qft_step(step, out);
            }
        }
        Gate::PauliRot(data) => lower_pauli_rotation(data.theta(), targets, data.axes(), out),
        Gate::MultiPauliRot(data) => data.for_each_rotation(|theta, targets, axes| {
            lower_pauli_rotation(theta, targets, axes, out);
        }),
        Gate::Unitary(data) => out.push(Op::Dense(Box::new(Dense::new(
            targets,
            data.matrix().to_vec(),
        )))),
    }
}

/// A qubit no entangling operation has reached yet.
#[derive(Debug, Clone, Copy)]
enum Local {
    Basis(bool),
    Product([Complex64; 2]),
    /// Entangled, or handed over to the ray walk.
    Live,
}

/// What the ket contributes to a ray at one qubit, read when the walk has passed every
/// operation on it.
#[derive(Debug, Clone, Copy)]
pub(super) enum Ket {
    Pin(usize, bool),
    Weight(usize, [Complex64; 2]),
}

/// Forward item: instructions left whole because every target is live, an operation
/// simplified against known qubits, or the point where a qubit goes live.
#[derive(Debug)]
pub(super) enum Item {
    /// Instructions by index, not validated yet.
    Run(Range<usize>),
    /// The QFT block at `index` without its first `done` steps.
    Tail {
        index: usize,
        done: usize,
    },
    Op(Op),
    Ket(Ket),
}

/// Tracks the product prefix of a circuit on `|0^n>` so gates on qubits still in a
/// product state cost the walk nothing.
pub(super) struct Prefix {
    locals: Vec<Local>,
    /// Qubits that are not live.
    pending: usize,
    pub(super) items: Vec<Item>,
    pub(super) scalar: Complex64,
    scratch: Vec<Op>,
}

impl Prefix {
    pub(super) fn new(num_qubits: usize) -> Self {
        Self {
            locals: vec![Local::Basis(false); num_qubits],
            pending: num_qubits,
            items: Vec::new(),
            scalar: ONE,
            scratch: Vec::new(),
        }
    }

    pub(super) fn push_gate(&mut self, index: usize, gate: &Gate, targets: &[usize]) {
        let superposed = |&q: &usize| !matches!(self.locals[q], Local::Basis(_));
        if targets.len() > 1 && only_phases(gate) && targets.iter().all(superposed) {
            for &q in targets {
                self.enliven(q);
            }
            self.push_run(index..index + 1);
            return;
        }
        let mut ops = std::mem::take(&mut self.scratch);
        if let Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } = *gate
        {
            let (start, num) = (start as usize, num as usize);
            let steps = qft_textbook_steps(start, num, inverse, swaps, big_endian);
            for (done, step) in steps.enumerate() {
                if self.all_live() {
                    self.items.push(Item::Tail { index, done });
                    break;
                }
                lower_qft_step(step, &mut ops);
                ops.drain(..).for_each(|op| self.push_op(op));
            }
        } else {
            lower_gate(gate, targets, &mut ops);
        }
        for op in ops.drain(..) {
            self.push_op(op);
        }
        self.scratch = ops;
    }

    pub(super) fn push_run(&mut self, run: Range<usize>) {
        if !run.is_empty() {
            self.items.push(Item::Run(run));
        }
    }

    /// Whether `instruction` is a barrier or a gate on live qubits alone, which nothing
    /// known about the other qubits can simplify.
    pub(super) fn leaves_whole(&self, instruction: &Instruction) -> bool {
        let live = |&q: &usize| matches!(self.locals.get(q), Some(Local::Live));
        match instruction {
            Instruction::Gate { targets, .. } => targets.iter().all(live),
            Instruction::Barrier { .. } => true,
            _ => false,
        }
    }

    /// True once no later gate can be simplified.
    pub(super) fn all_live(&self) -> bool {
        self.pending == 0
    }

    /// Hand every remaining product qubit to the walk.
    pub(super) fn finish(&mut self) {
        for q in 0..self.locals.len() {
            self.enliven(q);
        }
    }

    fn enliven(&mut self, q: usize) {
        let ket = match std::mem::replace(&mut self.locals[q], Local::Live) {
            Local::Basis(bit) => Ket::Pin(q, bit),
            Local::Product(v) => Ket::Weight(q, v),
            Local::Live => return,
        };
        self.pending -= 1;
        self.items.push(Item::Ket(ket));
    }

    fn set_product(&mut self, q: usize, v: [Complex64; 2]) {
        self.locals[q] = if is_zero(v[1]) {
            self.scalar *= v[0];
            Local::Basis(false)
        } else if is_zero(v[0]) {
            self.scalar *= v[1];
            Local::Basis(true)
        } else {
            Local::Product(v)
        };
    }

    /// Drop controls known to be set; `false` when one is known to be clear.
    fn trim_controls(&self, controls: &mut Wires) -> bool {
        let mut open = true;
        controls.retain(|q| match self.locals[*q] {
            Local::Basis(bit) => {
                open &= bit;
                !bit
            }
            Local::Product(_) | Local::Live => true,
        });
        open
    }

    fn push_live(&mut self, op: Op, wires: &[usize]) {
        for &q in wires {
            self.enliven(q);
        }
        self.items.push(Item::Op(op));
    }

    fn push_op(&mut self, op: Op) {
        match op {
            Op::Flip {
                target,
                mut controls,
            } => {
                if !self.trim_controls(&mut controls) {
                    return;
                }
                if controls.is_empty() {
                    match &mut self.locals[target] {
                        Local::Basis(bit) => {
                            *bit = !*bit;
                            return;
                        }
                        Local::Product(v) => {
                            v.swap(0, 1);
                            return;
                        }
                        Local::Live => {}
                    }
                }
                let wires = with(&controls, target);
                self.push_live(Op::Flip { target, controls }, &wires);
            }
            Op::Swap(a, b) => {
                if matches!(self.locals[a], Local::Live) || matches!(self.locals[b], Local::Live) {
                    self.push_live(op, &[a, b]);
                } else {
                    self.locals.swap(a, b);
                }
            }
            Op::Phase {
                mut wires,
                read,
                mut factors,
            } => {
                match read {
                    Read::And => {
                        if !self.trim_controls(&mut wires) {
                            self.scalar *= factors[0];
                            return;
                        }
                        if wires.is_empty() {
                            self.scalar *= factors[1];
                            return;
                        }
                    }
                    Read::Parity => {
                        let locals = &self.locals;
                        wires.retain(|q| match locals[*q] {
                            Local::Basis(bit) => {
                                if bit {
                                    factors.swap(0, 1);
                                }
                                false
                            }
                            Local::Product(_) | Local::Live => true,
                        });
                        if wires.is_empty() {
                            self.scalar *= factors[0];
                            return;
                        }
                    }
                }
                if let [q] = wires[..]
                    && let Local::Product(v) = &mut self.locals[q]
                {
                    v[0] *= factors[0];
                    v[1] *= factors[1];
                    return;
                }
                let touched = wires.clone();
                self.push_live(
                    Op::Phase {
                        wires,
                        read,
                        factors,
                    },
                    &touched,
                );
            }
            Op::Split(mut split) => {
                if !self.trim_controls(&mut split.controls) {
                    return;
                }
                if let Some(m) = split.matrix() {
                    let q = split.flips[0];
                    let v = match self.locals[q] {
                        Local::Basis(bit) => Some([m[0][bit as usize], m[1][bit as usize]]),
                        Local::Product(v) => Some([
                            m[0][0] * v[0] + m[0][1] * v[1],
                            m[1][0] * v[0] + m[1][1] * v[1],
                        ]),
                        Local::Live => None,
                    };
                    if let Some(v) = v {
                        self.set_product(q, v);
                        return;
                    }
                }
                let touched: Wires = [&split.controls, &split.flips, &split.selector]
                    .into_iter()
                    .flatten()
                    .copied()
                    .collect();
                self.push_live(Op::Split(split), &touched);
            }
            Op::Dense(dense) => {
                let touched = dense.targets.clone();
                self.push_live(Op::Dense(dense), &touched);
            }
        }
    }
}
