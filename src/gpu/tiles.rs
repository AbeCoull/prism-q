//! Device lowering for [`FusionProfile::Device`](crate::circuit::fusion::FusionProfile):
//! a window of gates becomes [`TileOp`]s, and [`plan`] schedules them into shared-memory
//! tiles, each applying many ops in one pass over the state.

use std::ops::Range;

use num_complex::Complex64;

use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::{
    Block2x2Pairing, DiagEntry, Gate, Matrix4Structure, classify_4x4_structure,
    is_antidiagonal_2x2, is_diagonal_2x2,
};
use crate::gpu::GpuState;
use crate::gpu::kernels::dense::{self as k, Route2q, route_2q};
use crate::gpu::kernels::{check_pair, check_qubit};

/// Narrowest state the unconditional device lowering runs on. Below this width, pure
/// diagonal two-qubit workloads such as three-layer QAOA stay faster on host batched
/// kernels than tiled.
pub(crate) const MIN_QUBITS: usize = 18;

/// Narrowest state that enters the gated tiled lowering when the stream holds enough
/// launches to amortize tile planning and shared-memory passes.
const GATED_MIN_QUBITS: usize = 14;
const GATED_MIN_LAUNCHES: usize = 24;

/// Whether an `n`-qubit device state requests [`FusionProfile::Device`].
///
/// Below [`MIN_QUBITS`], fusion keeps host batching for circuits without non-diagonal
/// two-qubit gates so QAOA and similar diagonal workloads stay on batched kernels.
pub(crate) fn enabled(n: usize) -> bool {
    n >= GATED_MIN_QUBITS
}

fn worth_tiling_stream(instructions: &[Instruction]) -> bool {
    let mut launches = 0usize;
    for inst in instructions {
        if let Instruction::Gate { gate, .. } = inst {
            launches += if let Gate::Multi2q(data) = gate {
                data.gates().len()
            } else {
                1
            };
            if launches >= GATED_MIN_LAUNCHES {
                return true;
            }
        }
    }
    false
}

/// Whether an `n`-qubit device state takes the tiled lowering for `instructions`.
pub(crate) fn enabled_for_stream(n: usize, instructions: &[Instruction]) -> bool {
    n >= MIN_QUBITS || (n >= GATED_MIN_QUBITS && worth_tiling_stream(instructions))
}

/// One gate of a lowered window, on global qubits.
#[derive(Clone, Copy, Debug)]
pub(crate) enum TileOp<'a> {
    /// A 2x2 matrix that is neither diagonal nor antidiagonal.
    Mat1 {
        q: usize,
        m: [[Complex64; 2]; 2],
    },
    /// `diag(d[0], d[1])`.
    Diag1 {
        q: usize,
        d: [Complex64; 2],
    },
    /// `[[0, d[0]], [d[1], 0]]`.
    Anti1 {
        q: usize,
        d: [Complex64; 2],
    },
    Cx {
        control: usize,
        target: usize,
    },
    Swap {
        a: usize,
        b: usize,
    },
    /// Diagonal on two qubits, `d[2 * bit(a) + bit(b)]`.
    Diag2 {
        a: usize,
        b: usize,
        d: [Complex64; 4],
    },
    /// Monomial 4x4 (permutation + per-row scale) in the `(hi, lo)` basis.
    Mono2q {
        hi: usize,
        lo: usize,
        src: [u8; 4],
        scale: [Complex64; 4],
    },
    /// Block-diagonal 2x2x2 matrix in the `(hi, lo)` basis (`Low`, `High`, or `Fsim`).
    Block2q {
        hi: usize,
        lo: usize,
        pairing: Block2x2Pairing,
        b0: [[Complex64; 2]; 2],
        b1: [[Complex64; 2]; 2],
    },
    /// A 4x4 in the `apply_fused_2q` basis (`hi` the high bit).
    Dense2q {
        hi: usize,
        lo: usize,
        m: &'a [[Complex64; 4]; 4],
    },
    /// Multi-qubit Pauli rotation `exp(-i theta / 2 * P)` on global bit masks.
    PauliRot {
        xmask: u64,
        zmask: u64,
        theta: f64,
    },
    /// A gate no tile carries, dispatched as the per-gate path would.
    Gate {
        gate: &'a Gate,
        targets: &'a [usize],
    },
}

const ONE: Complex64 = Complex64::new(1.0, 0.0);
const AXIS_TOL: f64 = 1e-14;

pub(crate) const MIX_FORM_REAL: u32 = 1;
pub(crate) const MIX_FORM_RX: u32 = 2;
pub(crate) const MIX_FORM_COL_IMAG: u32 = 3;
pub(crate) const MIX_FORM_ROW_IMAG: u32 = 4;
pub(crate) const MIX_FORM_ROW0_IMAG: u32 = 5;
pub(crate) const MIX_FORM_COL0_IMAG: u32 = 6;
pub(crate) const MIX_FORM_IMAG: u32 = 7;
pub(crate) const MIX_FORM_ANTI_RX: u32 = 8;

/// Classify a 2x2 matrix into one of the eight forms whose entries are each purely real
/// or purely imaginary, returning `0` when general complex multiplication is needed.
pub(crate) fn mat1_form(m: &[[Complex64; 2]; 2]) -> u32 {
    let r00 = m[0][0].im.abs() <= AXIS_TOL;
    let r01 = m[0][1].im.abs() <= AXIS_TOL;
    let r10 = m[1][0].im.abs() <= AXIS_TOL;
    let r11 = m[1][1].im.abs() <= AXIS_TOL;
    let i00 = m[0][0].re.abs() <= AXIS_TOL;
    let i01 = m[0][1].re.abs() <= AXIS_TOL;
    let i10 = m[1][0].re.abs() <= AXIS_TOL;
    let i11 = m[1][1].re.abs() <= AXIS_TOL;
    if r00 && r01 && r10 && r11 {
        MIX_FORM_REAL
    } else if r00 && i01 && i10 && r11 {
        MIX_FORM_RX
    } else if r00 && i01 && r10 && i11 {
        MIX_FORM_COL_IMAG
    } else if r00 && r01 && i10 && i11 {
        MIX_FORM_ROW_IMAG
    } else if i00 && i01 && r10 && r11 {
        MIX_FORM_ROW0_IMAG
    } else if i00 && r01 && i10 && r11 {
        MIX_FORM_COL0_IMAG
    } else if i00 && i01 && i10 && i11 {
        MIX_FORM_IMAG
    } else if i00 && r01 && r10 && i11 {
        MIX_FORM_ANTI_RX
    } else {
        0
    }
}

fn unit_axis_code(v: Complex64) -> Option<u32> {
    if (v.re - 1.0).abs() <= AXIS_TOL && v.im.abs() <= AXIS_TOL {
        Some(0)
    } else if (v.re + 1.0).abs() <= AXIS_TOL && v.im.abs() <= AXIS_TOL {
        Some(1)
    } else if v.re.abs() <= AXIS_TOL && (v.im - 1.0).abs() <= AXIS_TOL {
        Some(2)
    } else if v.re.abs() <= AXIS_TOL && (v.im + 1.0).abs() <= AXIS_TOL {
        Some(3)
    } else {
        None
    }
}

/// Encode `[d[0], d[1]]` as `(0=+1, 1=-1, 2=+i, 3=-i)` when both are cardinal Clifford
/// phases, `None` otherwise.
pub(crate) fn unit_axis_pair(d: [Complex64; 2]) -> Option<(u32, u32)> {
    Some((unit_axis_code(d[0])?, unit_axis_code(d[1])?))
}

fn extract_real_pair(a: Complex64, b: Complex64) -> Option<(Complex64, f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let n_a = a.norm_sqr();
    let n_b = b.norm_sqr();
    let scale = n_a.max(n_b);
    if scale == 0.0 {
        return Some((ONE, 0.0, 0.0));
    }
    let cross = a.re * b.im - a.im * b.re;
    let cross_limit = AXIS_TOL * scale;
    if !cross.is_finite() || !cross_limit.is_finite() || cross.abs() > cross_limit {
        return None;
    }
    let p = if a.im.abs() <= AXIS_TOL && b.im.abs() <= AXIS_TOL {
        ONE
    } else {
        let pick = if n_a >= n_b { a } else { b };
        pick / pick.norm()
    };
    let ra = (a * p.conj()).re;
    let rb = (b * p.conj()).re;
    let err_tol = AXIS_TOL * AXIS_TOL * scale;
    let e0 = (p * ra - a).norm_sqr();
    let e1 = (p * rb - b).norm_sqr();
    if !e0.is_finite() || !e1.is_finite() || e0 > err_tol || e1 > err_tol {
        return None;
    }
    Some((p, ra, rb))
}

/// Factor `m = diag(d[0], d[1]) * r` with `r` purely real (`Rz * Ry`, `T * H`, ...).
fn factor_diag_real(m: &[[Complex64; 2]; 2]) -> Option<([Complex64; 2], [[Complex64; 2]; 2])> {
    let (p0, r00, r01) = extract_real_pair(m[0][0], m[0][1])?;
    let (p1, r10, r11) = extract_real_pair(m[1][0], m[1][1])?;
    let r = [
        [Complex64::new(r00, 0.0), Complex64::new(r01, 0.0)],
        [Complex64::new(r10, 0.0), Complex64::new(r11, 0.0)],
    ];
    Some(([p0, p1], r))
}

/// Factor `m = r * diag(d[0], d[1])` with `r` purely real (`Ry * Rz`, `H * T`, ...).
fn factor_real_diag(m: &[[Complex64; 2]; 2]) -> Option<([[Complex64; 2]; 2], [Complex64; 2])> {
    let (p0, r00, r10) = extract_real_pair(m[0][0], m[1][0])?;
    let (p1, r01, r11) = extract_real_pair(m[0][1], m[1][1])?;
    let r = [
        [Complex64::new(r00, 0.0), Complex64::new(r01, 0.0)],
        [Complex64::new(r10, 0.0), Complex64::new(r11, 0.0)],
    ];
    Some((r, [p0, p1]))
}

type ZyzFactors = ([Complex64; 2], [[Complex64; 2]; 2], [Complex64; 2]);

/// Factor unitary `m = diag(dl[0], dl[1]) * r * diag(1, q1)` with `r` purely real (`Rz * Ry * Rz`).
fn factor_zyz(m: &[[Complex64; 2]; 2]) -> Option<ZyzFactors> {
    let (a, b, c, d) = (m[0][0], m[0][1], m[1][0], m[1][1]);
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return None;
    }
    let na = a.norm();
    let nb = b.norm();
    let nc = c.norm();
    let scale = na.max(nb).max(nc).max(d.norm());
    if scale == 0.0 || na <= AXIS_TOL * scale || nb <= AXIS_TOL * scale || nc <= AXIS_TOL * scale {
        return None;
    }
    let p0 = a / na;
    let b_rot = b * p0.conj();
    let q1 = b_rot / b_rot.norm();
    let p1 = c / nc;
    let d_rot = d * p1.conj() * q1.conj();
    if !d_rot.is_finite() || d_rot.im.abs() > AXIS_TOL * scale {
        return None;
    }
    let r11 = d_rot.re;
    let err_tol = 4.0 * AXIS_TOL * AXIS_TOL * scale * scale;
    let err = (p0 * na - a).norm_sqr()
        + (p0 * q1 * nb - b).norm_sqr()
        + (p1 * nc - c).norm_sqr()
        + (p1 * q1 * r11 - d).norm_sqr();
    if !err.is_finite() || err > err_tol {
        return None;
    }
    let r = [
        [Complex64::new(na, 0.0), Complex64::new(nb, 0.0)],
        [Complex64::new(nc, 0.0), Complex64::new(r11, 0.0)],
    ];
    Some(([p0, p1], r, [ONE, q1]))
}

fn push_diag1<'a>(ops: &mut Vec<TileOp<'a>>, q: usize, d: [Complex64; 2]) {
    if let Some(TileOp::Diag1 {
        q: prev_q,
        d: prev_d,
    }) = ops.last_mut()
        && *prev_q == q
    {
        prev_d[0] *= d[0];
        prev_d[1] *= d[1];
        return;
    }
    ops.push(TileOp::Diag1 { q, d });
}

impl TileOp<'_> {
    /// Qubits the op reads or writes, and the subset it moves between basis states.
    pub(crate) fn masks(&self) -> (u64, u64) {
        let bit = |q: usize| 1u64 << q;
        match *self {
            TileOp::Mat1 { q, .. } | TileOp::Anti1 { q, .. } => (bit(q), bit(q)),
            TileOp::Diag1 { q, .. } => (bit(q), 0),
            TileOp::Cx { control, target } => (bit(control) | bit(target), bit(target)),
            TileOp::Swap { a, b } => (bit(a) | bit(b), bit(a) | bit(b)),
            TileOp::Diag2 { a, b, .. } => (bit(a) | bit(b), 0),
            TileOp::Mono2q { hi, lo, .. }
            | TileOp::Block2q { hi, lo, .. }
            | TileOp::Dense2q { hi, lo, .. } => (bit(hi) | bit(lo), bit(hi) | bit(lo)),
            TileOp::PauliRot { xmask, zmask, .. } => (xmask | zmask, xmask),
            TileOp::Gate { targets, .. } => {
                let all = targets.iter().fold(0, |m, &q| m | bit(q));
                (all, all)
            }
        }
    }

    /// The qubit checks the per-gate launchers make, so a tile never indexes past the
    /// state; [`TileOp::Gate`] is left to its own launcher.
    fn check(&self, n: usize) -> Result<()> {
        match *self {
            TileOp::Mat1 { q, .. } | TileOp::Diag1 { q, .. } | TileOp::Anti1 { q, .. } => {
                check_qubit(n, q)
            }
            TileOp::Cx {
                control: a,
                target: b,
            }
            | TileOp::Swap { a, b }
            | TileOp::Diag2 { a, b, .. }
            | TileOp::Mono2q { hi: a, lo: b, .. }
            | TileOp::Block2q { hi: a, lo: b, .. }
            | TileOp::Dense2q { hi: a, lo: b, .. } => check_pair(n, a, b),
            TileOp::PauliRot { xmask, zmask, .. } => {
                let support = xmask | zmask;
                if n < 64 && (support >> n) != 0 {
                    check_qubit(n, 63 - support.leading_zeros() as usize)
                } else {
                    Ok(())
                }
            }
            TileOp::Gate { .. } => Ok(()),
        }
    }

    /// Kernel parameter doubles the op takes in a tile, `None` when no tile carries it.
    fn coefs(&self) -> Option<usize> {
        match self {
            TileOp::Mat1 { m, .. } => Some(if mat1_form(m) != 0 { 4 } else { 8 }),
            TileOp::Diag2 { .. } => Some(8),
            TileOp::Diag1 { d, .. } | TileOp::Anti1 { d, .. } => {
                Some(if unit_axis_pair(*d).is_some() { 0 } else { 4 })
            }
            TileOp::Cx { .. } | TileOp::Swap { .. } => Some(0),
            TileOp::Mono2q { .. } => Some(9),
            TileOp::Block2q { .. } => Some(25),
            TileOp::Dense2q { .. } => Some(48),
            TileOp::PauliRot { .. } => Some(3),
            TileOp::Gate { .. } => None,
        }
    }
}

fn push_1q<'a>(ops: &mut Vec<TileOp<'a>>, q: usize, m: [[Complex64; 2]; 2]) {
    if is_diagonal_2x2(&m) {
        push_diag1(ops, q, [m[0][0], m[1][1]]);
    } else if is_antidiagonal_2x2(&m) {
        ops.push(TileOp::Anti1 {
            q,
            d: [m[0][1], m[1][0]],
        });
    } else if mat1_form(&m) != 0 {
        ops.push(TileOp::Mat1 { q, m });
    } else if let Some((d, r)) = factor_diag_real(&m) {
        ops.push(TileOp::Mat1 { q, m: r });
        push_diag1(ops, q, d);
    } else if let Some((r, d)) = factor_real_diag(&m) {
        push_diag1(ops, q, d);
        ops.push(TileOp::Mat1 { q, m: r });
    } else if let Some((dl, r, dr)) = factor_zyz(&m) {
        push_diag1(ops, q, dr);
        ops.push(TileOp::Mat1 { q, m: r });
        push_diag1(ops, q, dl);
    } else {
        ops.push(TileOp::Mat1 { q, m });
    }
}

fn push_4x4<'a>(ops: &mut Vec<TileOp<'a>>, hi: usize, lo: usize, m: &'a [[Complex64; 4]; 4]) {
    ops.push(match route_2q(m) {
        Route2q::Cx { control_high: true } => TileOp::Cx {
            control: hi,
            target: lo,
        },
        Route2q::Cx {
            control_high: false,
        } => TileOp::Cx {
            control: lo,
            target: hi,
        },
        Route2q::Swap => TileOp::Swap { a: hi, b: lo },
        Route2q::Cz => controlled_phase(hi, lo, -ONE),
        Route2q::ControlledPhase(p) => controlled_phase(hi, lo, p),
        Route2q::Monomial {
            src: [0, 1, 2, 3],
            scale,
        } => TileOp::Diag2 {
            a: hi,
            b: lo,
            d: scale,
        },
        Route2q::Monomial { src, scale } => TileOp::Mono2q { hi, lo, src, scale },
        Route2q::Dense => match classify_4x4_structure(m) {
            Matrix4Structure::Diagonal(d) => TileOp::Diag2 { a: hi, b: lo, d },
            Matrix4Structure::Monomial { src, scale } => TileOp::Mono2q { hi, lo, src, scale },
            Matrix4Structure::Block2x2 { pairing, b0, b1 } => TileOp::Block2q {
                hi,
                lo,
                pairing,
                b0,
                b1,
            },
            Matrix4Structure::Dense => TileOp::Dense2q { hi, lo, m },
        },
    });
}

fn controlled_phase<'a>(a: usize, b: usize, phase: Complex64) -> TileOp<'a> {
    TileOp::Diag2 {
        a,
        b,
        d: [ONE, ONE, ONE, phase],
    }
}

/// Append the ops `gate` on `targets` lowers to.
pub(crate) fn lower<'a>(ops: &mut Vec<TileOp<'a>>, gate: &'a Gate, targets: &'a [usize]) {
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
        | Gate::Fused(_) => push_1q(ops, targets[0], gate.matrix_2x2()),
        Gate::Cx => ops.push(TileOp::Cx {
            control: targets[0],
            target: targets[1],
        }),
        Gate::Cz => ops.push(controlled_phase(targets[0], targets[1], -ONE)),
        Gate::Swap => ops.push(TileOp::Swap {
            a: targets[0],
            b: targets[1],
        }),
        Gate::Rzz(_) => {
            let m = gate.matrix_4x4();
            ops.push(TileOp::Diag2 {
                a: targets[0],
                b: targets[1],
                d: [m[0][0], m[1][1], m[2][2], m[3][3]],
            });
        }
        Gate::Cu(mat) => match gate.controlled_phase() {
            Some(p) => ops.push(controlled_phase(targets[0], targets[1], p)),
            None if is_diagonal_2x2(mat) => ops.push(TileOp::Diag2 {
                a: targets[0],
                b: targets[1],
                d: [ONE, ONE, mat[0][0], mat[1][1]],
            }),
            None => ops.push(TileOp::Gate { gate, targets }),
        },
        Gate::Fused2q(m) => push_4x4(ops, targets[0], targets[1], m),
        Gate::Multi2q(data) => {
            for (q0, q1, m) in data.gates() {
                push_4x4(ops, *q0, *q1, m);
            }
        }
        Gate::MultiFused(data) => {
            for &(q, m) in &data.gates {
                push_1q(ops, q, m);
            }
        }
        Gate::BatchRzz(data) => {
            for &(a, b, theta) in &data.edges {
                let m = Gate::Rzz(theta).matrix_4x4();
                ops.push(TileOp::Diag2 {
                    a,
                    b,
                    d: [m[0][0], m[1][1], m[2][2], m[3][3]],
                });
            }
        }
        Gate::BatchPhase(data) => {
            for &(target, p) in &data.phases {
                ops.push(controlled_phase(targets[0], target, p));
            }
        }
        Gate::DiagonalBatch(data) => {
            for entry in &data.entries {
                match *entry {
                    DiagEntry::Phase1q { qubit, d0, d1 } => {
                        ops.push(TileOp::Diag1 {
                            q: qubit,
                            d: [d0, d1],
                        });
                    }
                    DiagEntry::Phase2q { q0, q1, phase } => {
                        ops.push(controlled_phase(q0, q1, phase));
                    }
                    DiagEntry::Parity2q { q0, q1, same, diff } => {
                        ops.push(TileOp::Diag2 {
                            a: q0,
                            b: q1,
                            d: [same, diff, diff, same],
                        });
                    }
                }
            }
        }
        Gate::PauliRot(data) => {
            if targets.iter().all(|&q| q < 64) {
                let (xmask, zmask, _) = crate::gates::pauli_rot_masks(targets, data.axes());
                push_pauli_rot(ops, xmask as u64, zmask as u64, data.theta());
            } else {
                ops.push(TileOp::Gate { gate, targets });
            }
        }
        Gate::MultiPauliRot(data) => {
            for &(xmask, zmask, theta) in data.rotations() {
                push_pauli_rot(ops, xmask as u64, zmask as u64, theta);
            }
        }
        Gate::Mcu(_) | Gate::QftBlock { .. } | Gate::Unitary(_) => {
            ops.push(TileOp::Gate { gate, targets });
        }
    }
}

fn push_pauli_rot<'a>(ops: &mut Vec<TileOp<'a>>, xmask: u64, zmask: u64, theta: f64) {
    let support = xmask | zmask;
    match support.count_ones() {
        0 => {
            let (sn, cs) = (theta * 0.5).sin_cos();
            let p = Complex64::new(cs, -sn);
            push_diag1(ops, 0, [p, p]);
        }
        1 => {
            let q = support.trailing_zeros() as usize;
            let gate = match (xmask != 0, zmask != 0) {
                (true, true) => Gate::Ry(theta),
                (true, false) => Gate::Rx(theta),
                _ => Gate::Rz(theta),
            };
            push_1q(ops, q, gate.matrix_2x2());
        }
        2 if xmask == 0 => {
            let q0 = zmask.trailing_zeros() as usize;
            let q1 = (zmask & (zmask - 1)).trailing_zeros() as usize;
            let m = Gate::Rzz(theta).matrix_4x4();
            ops.push(TileOp::Diag2 {
                a: q0,
                b: q1,
                d: [m[0][0], m[1][1], m[2][2], m[3][3]],
            });
        }
        _ => ops.push(TileOp::PauliRot {
            xmask,
            zmask,
            theta,
        }),
    }
}

/// The tile shape the planner fills: the qubits every tile holds, how many others it
/// may add, and the parameter budget of one launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub(crate) anchor: u64,
    pub(crate) budget: u32,
    pub(crate) max_ops: usize,
    pub(crate) max_coefs: usize,
}

impl Geometry {
    /// Total number of qubits one tile of this geometry spans.
    pub(crate) const fn tile_qubits(&self) -> u32 {
        self.anchor.count_ones() + self.budget
    }
}

/// Build the tile mask for a single op launched in a mixed tile, keeping as many anchor
/// qubits as fit within `geometry.tile_qubits()`. Returns `None` when the op itself touches
/// more qubits than one tile can hold.
fn batched_single_tile_mask(support: u64, geometry: &Geometry) -> Option<u64> {
    let width = geometry.tile_qubits();
    if support.count_ones() > width {
        return None;
    }
    let mut mask = support;
    let mut anchor = geometry.anchor & !mask;
    while anchor != 0 && mask.count_ones() < width {
        let bit = anchor & anchor.wrapping_neg();
        mask |= bit;
        anchor ^= bit;
    }
    Some(mask)
}

/// One launch of a planned window. `ops` indexes [`Plan::order`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// One tile pass over `qubits` (anchor included, filler not) applying the ops in order.
    Tile { qubits: u64, ops: Range<usize> },
    /// One 5-qubit fused cluster executed via guarded 3M Ozaki-II.
    Ozaki5q {
        qubits: [usize; 5],
        ops: Range<usize>,
    },
    /// One 6-qubit fused cluster executed via 2-warp cooperative 3M Ozaki-II.
    Ozaki6q {
        qubits: [usize; 6],
        ops: Range<usize>,
    },
    /// One op on its own kernel.
    Single(u32),
}

/// A window's schedule: every op index exactly once, in the order the steps apply them.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    pub(crate) order: Vec<u32>,
    pub(crate) steps: Vec<Step>,
}

/// An op as the planner sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) touched: u64,
    pub(crate) moved: u64,
    /// Parameter doubles in a tile, `u32::MAX` for an op no tile carries.
    pub(crate) coefs: u32,
}

/// Schedule abstract op shapes into tiles of `geometry` and single launches.
pub(crate) fn plan_shapes(shapes: &[Shape], n: usize, geometry: &Geometry, out: &mut Plan) {
    let mut planner = Planner {
        shapes,
        geometry,
        all: if n >= 64 { u64::MAX } else { (1 << n) - 1 },
        skip_limit: 4 * n,
        rem: (0..shapes.len() as u32).collect(),
        taken: Vec::new(),
        front: Vec::new(),
    };
    out.order.clear();
    out.steps.clear();
    while !planner.rem.is_empty() {
        let high = planner.grow();
        let mut taken = std::mem::take(&mut planner.taken);
        planner.scan(geometry.anchor | high, &mut taken, false);
        if taken.len() >= MIN_TILE_OPS {
            let start = out.order.len();
            out.order.extend_from_slice(&taken);
            coalesce_tile_diagonals(&mut out.order[start..], shapes);
            out.steps.push(Step::Tile {
                qubits: geometry.anchor | high,
                ops: start..out.order.len(),
            });
        } else {
            taken.clear();
            taken.push(planner.rem[0]);
            out.order.push(planner.rem[0]);
            out.steps.push(Step::Single(planner.rem[0]));
        }
        let mut next = taken.iter().peekable();
        planner.rem.retain(|k| {
            if next.peek() == Some(&k) {
                next.next();
                false
            } else {
                true
            }
        });
        planner.taken = taken;
    }
}

/// Fewest ops worth a tile pass; one op runs faster on its own kernel.
const MIN_TILE_OPS: usize = 2;
/// Candidate qubit sets one growth step scores.
const MAX_CANDIDATES: usize = 16;

/// Schedule `ops` on an `n`-qubit state into tiles of `geometry` and single launches.
///
/// Each step grows a tile from the anchor over the ops whose dependencies are met: it
/// repeatedly adds the missing qubits of a frontier op that let the tile take the most
/// ops per qubit added, until no addition helps or the budget is spent. Two ops commute
/// when every qubit they share is moved by neither, so an op may run ahead of an earlier
/// one it commutes with. A tile that takes fewer than [`MIN_TILE_OPS`] ops yields the
/// first remaining op as a single launch instead.
#[cfg(test)]
pub(crate) fn plan(ops: &[TileOp<'_>], n: usize, geometry: &Geometry, out: &mut Plan) {
    plan_with_ozaki(ops, n, geometry, false, out);
}

fn pad_mask_to<const K: usize>(mut mask: u64, n: usize) -> [usize; K] {
    for q in 0..n {
        if mask.count_ones() as usize == K {
            break;
        }
        mask |= 1u64 << q;
    }
    let mut qubits = [0usize; K];
    let mut idx = 0usize;
    let mut m = mask;
    while m != 0 {
        let q = m.trailing_zeros() as usize;
        qubits[idx] = q;
        idx += 1;
        m &= m - 1;
    }
    debug_assert_eq!(idx, K);
    qubits
}

fn op_ozaki_work(op: &TileOp<'_>) -> usize {
    match op {
        TileOp::Dense2q { .. } => 15,
        TileOp::Block2q { .. } => 8,
        TileOp::Mono2q { .. } => 4,
        TileOp::Mat1 { m, .. } => {
            if mat1_form(m) != 0 {
                4
            } else {
                8
            }
        }
        TileOp::Diag1 { d, .. } => usize::from(unit_axis_pair(*d).is_none()),
        TileOp::Diag2 { .. } => 2,
        TileOp::PauliRot { xmask, .. } => {
            if *xmask == 0 {
                2
            } else {
                4
            }
        }
        TileOp::Anti1 { .. } | TileOp::Cx { .. } | TileOp::Swap { .. } | TileOp::Gate { .. } => 0,
    }
}

pub(crate) fn plan_with_ozaki(
    ops: &[TileOp<'_>],
    n: usize,
    geometry: &Geometry,
    use_ozaki_5q: bool,
    out: &mut Plan,
) {
    let shapes: Vec<Shape> = ops
        .iter()
        .map(|op| {
            let (touched, moved) = op.masks();
            Shape {
                touched,
                moved,
                coefs: op.coefs().map_or(u32::MAX, |c| c as u32),
            }
        })
        .collect();
    let op_work: Vec<usize> = if use_ozaki_5q && n >= 5 {
        ops.iter().map(op_ozaki_work).collect()
    } else {
        Vec::new()
    };
    let ozaki_geom_5 = Geometry {
        anchor: 0,
        budget: 5,
        max_ops: 256,
        max_coefs: usize::MAX,
    };
    let ozaki_geom_6 = Geometry {
        anchor: 0,
        budget: 6,
        max_ops: 384,
        max_coefs: usize::MAX,
    };
    let mut work_rem: usize = op_work.iter().sum();
    let mut planner = Planner {
        shapes: &shapes,
        geometry,
        all: if n >= 64 { u64::MAX } else { (1 << n) - 1 },
        skip_limit: 4 * n,
        rem: (0..ops.len() as u32).collect(),
        taken: Vec::new(),
        front: Vec::new(),
    };
    out.order.clear();
    out.steps.clear();
    while !planner.rem.is_empty() {
        let mut emitted_ozaki = false;
        let mut taken;
        if work_rem >= k::OZAKI_5Q_MIN_WORK {
            let (best_5_mask, best_5_work, taken_5) =
                planner.pick_ozaki_cluster(&ozaki_geom_5, &op_work, n);
            let (best_6_mask, best_6_work, taken_6) = if n >= 6 && work_rem >= k::OZAKI_6Q_MIN_WORK
            {
                planner.pick_ozaki_cluster(&ozaki_geom_6, &op_work, n)
            } else {
                (0u64, 0usize, Vec::new())
            };
            planner.geometry = geometry;
            if best_6_work >= k::OZAKI_6Q_MIN_WORK
                && best_6_mask.count_ones() <= 6
                && best_6_work * 10 > best_5_work * 14
            {
                taken = taken_6;
                let start = out.order.len();
                out.order.extend_from_slice(&taken);
                out.steps.push(Step::Ozaki6q {
                    qubits: pad_mask_to::<6>(best_6_mask, n),
                    ops: start..out.order.len(),
                });
                work_rem -= best_6_work;
                emitted_ozaki = true;
            } else if best_5_work >= k::OZAKI_5Q_MIN_WORK && best_5_mask.count_ones() <= 5 {
                taken = taken_5;
                let start = out.order.len();
                out.order.extend_from_slice(&taken);
                out.steps.push(Step::Ozaki5q {
                    qubits: pad_mask_to::<5>(best_5_mask, n),
                    ops: start..out.order.len(),
                });
                work_rem -= best_5_work;
                emitted_ozaki = true;
            } else {
                taken = Vec::new();
            }
        } else {
            taken = Vec::new();
        }
        if !emitted_ozaki {
            let high = planner.grow();
            taken = std::mem::take(&mut planner.taken);
            planner.scan(geometry.anchor | high, &mut taken, false);
            if taken.len() >= MIN_TILE_OPS {
                let start = out.order.len();
                out.order.extend_from_slice(&taken);
                coalesce_tile_diagonals(&mut out.order[start..], &shapes);
                out.steps.push(Step::Tile {
                    qubits: geometry.anchor | high,
                    ops: start..out.order.len(),
                });
            } else {
                taken.clear();
                taken.push(planner.rem[0]);
                out.order.push(planner.rem[0]);
                out.steps.push(Step::Single(planner.rem[0]));
            }
            if work_rem > 0 {
                let w: usize = taken.iter().map(|&i| op_work[i as usize]).sum();
                work_rem -= w;
            }
        }
        let mut next = taken.iter().peekable();
        planner.rem.retain(|k| {
            if next.peek() == Some(&k) {
                next.next();
                false
            } else {
                true
            }
        });
        planner.taken = taken;
    }
}

/// Group commuting diagonal ops within one tile into contiguous runs by alternating
/// ready diagonal and non-diagonal waves.
///
/// An op is ready when no earlier unscheduled op conflicts with it (`moved` vs `touched`),
/// so jumping over skipped ops preserves semantics. Alternating whole waves keeps a layer
/// of diagonal gates together even when an earlier pass interleaved them with mixers.
fn coalesce_tile_diagonals(ops: &mut [u32], shapes: &[Shape]) {
    let diag_count = ops
        .iter()
        .filter(|&&k| shapes[k as usize].moved == 0)
        .count();
    if diag_count < 2 || diag_count == ops.len() {
        return;
    }
    let len = ops.len();
    let mut done = vec![false; len];
    let mut out = Vec::with_capacity(len);
    let mut diag_wave = true;
    while out.len() < len {
        let (mut blocked_touched, mut blocked_moved) = (0u64, 0u64);
        for i in 0..len {
            if done[i] {
                continue;
            }
            let s = shapes[ops[i] as usize];
            let is_diag = s.moved == 0;
            let blocked = (s.touched & blocked_moved) | (s.moved & blocked_touched) != 0;
            if is_diag == diag_wave && !blocked {
                done[i] = true;
                out.push(ops[i]);
                continue;
            }
            blocked_touched |= s.touched;
            blocked_moved |= s.moved;
        }
        diag_wave = !diag_wave;
    }
    ops.copy_from_slice(&out);
}

struct Planner<'s> {
    shapes: &'s [Shape],
    geometry: &'s Geometry,
    all: u64,
    skip_limit: usize,
    rem: Vec<u32>,
    taken: Vec<u32>,
    front: Vec<u64>,
}

impl<'s> Planner<'s> {
    /// Fill `taken` with the ops a tile over `allowed` takes from `rem`, in order: each
    /// one that fits, stays within the launch budget, and conflicts with no op skipped
    /// before it. With `front`, also collect the missing qubits of each skipped op
    /// nothing blocked that the budget could still admit.
    fn scan(&mut self, allowed: u64, taken: &mut Vec<u32>, front: bool) {
        taken.clear();
        if front {
            self.front.clear();
        }
        let room = self.geometry.budget - (allowed & !self.geometry.anchor).count_ones();
        let (mut blocked_touched, mut blocked_moved) = (0u64, 0u64);
        let (mut skipped, mut coefs) = (0usize, 0usize);
        for &k in &self.rem {
            let op = self.shapes[k as usize];
            let blocked = (op.touched & blocked_moved) | (op.moved & blocked_touched) != 0;
            if !blocked && op.coefs != u32::MAX {
                let missing = op.touched & !allowed;
                let fits_launch = taken.len() < self.geometry.max_ops
                    && coefs + op.coefs as usize <= self.geometry.max_coefs;
                if missing == 0 && fits_launch {
                    taken.push(k);
                    coefs += op.coefs as usize;
                    continue;
                }
                if front && missing != 0 && missing.count_ones() <= room {
                    self.front.push(missing);
                }
            }
            blocked_touched |= op.touched;
            blocked_moved |= op.moved;
            skipped += 1;
            if skipped > self.skip_limit || blocked_moved == self.all {
                break;
            }
        }
    }

    /// The high qubits of the next tile, grown greedily from none.
    fn grow(&mut self) -> u64 {
        let anchor = self.geometry.anchor;
        let mut high = 0u64;
        let mut taken = std::mem::take(&mut self.taken);
        self.scan(anchor, &mut taken, true);
        let mut base = taken.len();
        loop {
            let mut seen: smallvec::SmallVec<[u64; MAX_CANDIDATES]> = smallvec::SmallVec::new();
            let mut best: Option<(u64, usize)> = None;
            let front = std::mem::take(&mut self.front);
            for &missing in &front {
                if seen.len() == MAX_CANDIDATES {
                    break;
                }
                if seen.contains(&missing) {
                    continue;
                }
                seen.push(missing);
                self.scan(anchor | high | missing, &mut taken, false);
                let count = taken.len();
                if count <= base {
                    continue;
                }
                let better = best.is_none_or(|(b_missing, b_count)| {
                    (count - base) * b_missing.count_ones() as usize
                        > (b_count - base) * missing.count_ones() as usize
                });
                if better {
                    best = Some((missing, count));
                }
            }
            self.front = front;
            let Some((missing, count)) = best else {
                break;
            };
            high |= missing;
            base = count;
            self.scan(anchor | high, &mut taken, true);
        }
        self.taken = taken;
        high
    }

    /// Grow a tile greedily by weighted work per added qubit, breaking ties by op count.
    fn grow_weighted(&mut self, weights: &[usize]) -> u64 {
        const MAX_WEIGHTED_CANDIDATES: usize = 32;
        let anchor = self.geometry.anchor;
        let mut high = 0u64;
        let mut taken = std::mem::take(&mut self.taken);
        self.scan(anchor, &mut taken, true);
        let mut base_work: usize = taken.iter().map(|&i| weights[i as usize]).sum();
        let mut base_count = taken.len();
        loop {
            let mut seen: smallvec::SmallVec<[u64; MAX_WEIGHTED_CANDIDATES]> =
                smallvec::SmallVec::new();
            let mut best: Option<(u64, usize, usize)> = None;
            let front = std::mem::take(&mut self.front);
            for &missing in &front {
                if seen.len() == MAX_WEIGHTED_CANDIDATES {
                    break;
                }
                if seen.contains(&missing) {
                    continue;
                }
                seen.push(missing);
                self.scan(anchor | high | missing, &mut taken, false);
                let work: usize = taken.iter().map(|&i| weights[i as usize]).sum();
                let count = taken.len();
                if work < base_work || (work == base_work && count <= base_count) {
                    continue;
                }
                let dw = work - base_work;
                let dc = count.saturating_sub(base_count);
                let better = best.is_none_or(|(b_missing, b_work, b_count)| {
                    let b_dw = b_work - base_work;
                    let lhs = dw * b_missing.count_ones() as usize;
                    let rhs = b_dw * missing.count_ones() as usize;
                    lhs > rhs
                        || (lhs == rhs
                            && dc * b_missing.count_ones() as usize
                                > b_count.saturating_sub(base_count)
                                    * missing.count_ones() as usize)
                });
                if better {
                    best = Some((missing, work, count));
                }
            }
            self.front = front;
            let Some((missing, work, count)) = best else {
                break;
            };
            high |= missing;
            base_work = work;
            base_count = count;
            self.scan(anchor | high, &mut taken, true);
        }
        self.taken = taken;
        high
    }

    fn pick_ozaki_cluster(
        &mut self,
        ozaki_geom: &'s Geometry,
        op_work: &[usize],
        n: usize,
    ) -> (u64, usize, Vec<u32>) {
        self.geometry = ozaki_geom;
        let k = ozaki_geom.budget as usize;
        let grow_mask = self.grow_weighted(op_work);
        let mut best_mask = grow_mask;
        let mut best_taken = std::mem::take(&mut self.taken);
        self.scan(grow_mask, &mut best_taken, false);
        let mut best_work: usize = best_taken.iter().map(|&i| op_work[i as usize]).sum();
        let mut scratch = Vec::new();
        if n <= 64 && n >= k {
            let win_mask = (1u64 << k) - 1;
            for start in 0..=n - k {
                let cand = win_mask << start;
                if cand == grow_mask {
                    continue;
                }
                self.scan(cand, &mut scratch, false);
                let w: usize = scratch.iter().map(|&i| op_work[i as usize]).sum();
                if w > best_work {
                    best_work = w;
                    best_mask = cand;
                    std::mem::swap(&mut best_taken, &mut scratch);
                }
            }
        }
        (best_mask, best_work, best_taken)
    }
}

/// Lowered gates of one window, planned and launched on [`Window::flush`].
#[derive(Default)]
pub(crate) struct Window<'a> {
    ops: Vec<TileOp<'a>>,
    plan: Plan,
}

impl<'a> Window<'a> {
    /// Lower `gate` for an `n`-qubit state, rejecting a qubit its launcher would reject.
    pub(crate) fn push(&mut self, gate: &'a Gate, targets: &'a [usize], n: usize) -> Result<()> {
        let start = self.ops.len();
        lower(&mut self.ops, gate, targets);
        self.ops[start..].iter().try_for_each(|op| op.check(n))
    }

    /// Plan and launch every pushed op, sending each [`TileOp::Gate`] to `dispatch`.
    #[allow(dead_code)]
    pub(crate) fn flush(
        &mut self,
        state: &mut GpuState,
        dispatch: impl FnMut(&mut GpuState, &Gate, &[usize]) -> Result<()>,
    ) -> Result<()> {
        let (mut mask, mut val) = (0u64, 0u64);
        self.flush_pinned(state, &mut mask, &mut val, dispatch)
    }

    /// Plan and launch every pushed op, tracking and exploiting pinned qubits on tile steps.
    pub(crate) fn flush_pinned(
        &mut self,
        state: &mut GpuState,
        pinned_mask: &mut u64,
        pinned_val: &mut u64,
        mut dispatch: impl FnMut(&mut GpuState, &Gate, &[usize]) -> Result<()>,
    ) -> Result<()> {
        if self.ops.is_empty() {
            return Ok(());
        }
        let ctx = state.context().clone();
        let use_ozaki =
            state.num_qubits() >= k::OZAKI_5Q_MIN_QUBITS && ctx.device().supports_ozaki_5q();
        plan_with_ozaki(
            &self.ops,
            state.num_qubits(),
            &k::MIXED_TILE_GEOMETRY,
            use_ozaki,
            &mut self.plan,
        );
        let unpin = |mask: &mut u64, val: &mut u64, moved: u64| {
            *mask &= !moved;
            *val &= *mask;
        };
        for step in &self.plan.steps {
            match step {
                Step::Tile { qubits, ops } => {
                    let step_moved = self.plan.order[ops.clone()]
                        .iter()
                        .fold(0u64, |acc, &i| acc | self.ops[i as usize].masks().1);
                    unpin(pinned_mask, pinned_val, step_moved);
                    let tile_ops = self.plan.order[ops.clone()]
                        .iter()
                        .map(|&i| &self.ops[i as usize]);
                    k::launch_apply_mixed_tile(
                        &ctx,
                        state,
                        *qubits,
                        tile_ops,
                        *pinned_mask,
                        *pinned_val,
                    )?;
                }
                Step::Ozaki5q { qubits, ops } => {
                    let step_moved = self.plan.order[ops.clone()]
                        .iter()
                        .fold(0u64, |acc, &i| acc | self.ops[i as usize].masks().1);
                    unpin(pinned_mask, pinned_val, step_moved);
                    let tile_ops = self.plan.order[ops.clone()]
                        .iter()
                        .map(|&i| &self.ops[i as usize]);
                    k::launch_apply_ozaki_5q(&ctx, state, *qubits, tile_ops)?;
                }
                Step::Ozaki6q { qubits, ops } => {
                    let step_moved = self.plan.order[ops.clone()]
                        .iter()
                        .fold(0u64, |acc, &i| acc | self.ops[i as usize].masks().1);
                    unpin(pinned_mask, pinned_val, step_moved);
                    let tile_ops = self.plan.order[ops.clone()]
                        .iter()
                        .map(|&i| &self.ops[i as usize]);
                    k::launch_apply_ozaki_6q(&ctx, state, *qubits, tile_ops)?;
                }
                Step::Single(i) => {
                    let op = &self.ops[*i as usize];
                    unpin(pinned_mask, pinned_val, op.masks().1);
                    match *op {
                        TileOp::Gate { gate, targets } => dispatch(state, gate, targets)?,
                        op => launch_single(&ctx, state, &op)?,
                    }
                }
            }
        }
        self.ops.clear();
        Ok(())
    }

    /// Whether every pushed op can execute inside a batched mixed tile on `num_qubits` qubits.
    fn can_flush_batched(&self, num_qubits: usize) -> bool {
        let tile_width = k::MIXED_TILE_GEOMETRY.tile_qubits() as usize;
        if num_qubits < tile_width {
            return false;
        }
        self.ops.iter().all(|op| {
            op.coefs().is_some()
                && batched_single_tile_mask(op.masks().0, &k::MIXED_TILE_GEOMETRY).is_some()
        })
    }

    /// Plan and launch every pushed op over `batch_count` contiguous device states of
    /// `num_qubits` qubits each using `gridDim.y = batch_count` in `apply_mixed_tile_aux`.
    ///
    /// Returns `Ok(false)` without launching if any pushed op cannot run inside a mixed tile.
    pub(crate) fn flush_batched(
        &mut self,
        ctx: &crate::gpu::GpuContext,
        buffer: &mut crate::gpu::GpuBuffer<f64>,
        num_qubits: usize,
        batch_count: usize,
    ) -> Result<bool> {
        if self.ops.is_empty() {
            return Ok(true);
        }
        if !self.can_flush_batched(num_qubits) {
            return Ok(false);
        }
        plan_with_ozaki(
            &self.ops,
            num_qubits,
            &k::MIXED_TILE_GEOMETRY,
            false,
            &mut self.plan,
        );
        let batch_u32 =
            u32::try_from(batch_count).map_err(|_| crate::error::PrismError::InvalidParameter {
                message: format!("batch_count={batch_count} exceeds u32"),
            })?;
        for step in &self.plan.steps {
            match step {
                Step::Tile { qubits, ops } => {
                    let tile_ops = self.plan.order[ops.clone()]
                        .iter()
                        .map(|&i| &self.ops[i as usize]);
                    k::launch_apply_mixed_tile_batched(
                        ctx,
                        buffer.raw_mut(),
                        num_qubits,
                        *qubits,
                        tile_ops,
                        0,
                        0,
                        batch_u32,
                    )?;
                }
                Step::Single(i) => {
                    let op = &self.ops[*i as usize];
                    let Some(tile_mask) =
                        batched_single_tile_mask(op.masks().0, &k::MIXED_TILE_GEOMETRY)
                    else {
                        unreachable!("can_flush_batched rejects ops wider than a mixed tile");
                    };
                    k::launch_apply_mixed_tile_batched(
                        ctx,
                        buffer.raw_mut(),
                        num_qubits,
                        tile_mask,
                        std::iter::once(op),
                        0,
                        0,
                        batch_u32,
                    )?;
                }
                Step::Ozaki5q { .. } | Step::Ozaki6q { .. } => {
                    unreachable!("batched planner disables Ozaki steps")
                }
            }
        }
        self.ops.clear();
        Ok(true)
    }
}

fn launch_single(
    ctx: &crate::gpu::GpuContext,
    state: &mut GpuState,
    op: &TileOp<'_>,
) -> Result<()> {
    let zero = Complex64::new(0.0, 0.0);
    match *op {
        TileOp::Mat1 { q, m } => k::launch_apply_gate_1q(ctx, state, q, m),
        TileOp::Diag1 { q, d } => k::launch_apply_diagonal_1q(ctx, state, q, d[0], d[1]),
        TileOp::Anti1 { q, d } => {
            k::launch_apply_gate_1q(ctx, state, q, [[zero, d[0]], [d[1], zero]])
        }
        TileOp::Cx { control, target } => k::launch_apply_cx(ctx, state, control, target),
        TileOp::Swap { a, b } => k::launch_apply_swap(ctx, state, a, b),
        TileOp::Diag2 { a, b, d } => {
            let mut m = [[zero; 4]; 4];
            for (r, &v) in d.iter().enumerate() {
                m[r][r] = v;
            }
            k::launch_apply_matrix_2q(ctx, state, a, b, &m)
        }
        TileOp::Mono2q { hi, lo, src, scale } => {
            let mut m = [[zero; 4]; 4];
            for r in 0..4 {
                m[r][src[r] as usize] = scale[r];
            }
            k::launch_apply_matrix_2q(ctx, state, hi, lo, &m)
        }
        TileOp::Block2q {
            hi,
            lo,
            pairing,
            b0,
            b1,
        } => {
            let mut m = [[zero; 4]; 4];
            let (p0, p1) = match pairing {
                Block2x2Pairing::Low => ([0, 1], [2, 3]),
                Block2x2Pairing::High => ([0, 2], [1, 3]),
                Block2x2Pairing::Fsim => ([0, 3], [1, 2]),
            };
            for r in 0..2 {
                for c in 0..2 {
                    m[p0[r]][p0[c]] = b0[r][c];
                    m[p1[r]][p1[c]] = b1[r][c];
                }
            }
            k::launch_apply_matrix_2q(ctx, state, hi, lo, &m)
        }
        TileOp::Dense2q { hi, lo, m } => k::launch_apply_matrix_2q(ctx, state, hi, lo, m),
        TileOp::PauliRot {
            xmask,
            zmask,
            theta,
        } => k::launch_apply_pauli_rot_masks(ctx, state, xmask, zmask, theta),
        TileOp::Gate { .. } => unreachable!("gates dispatch through the backend"),
    }
}

#[cfg(test)]
#[path = "tiles_tests.rs"]
mod tests;
