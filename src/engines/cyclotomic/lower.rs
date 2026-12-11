//! Exact Clifford+T gate lowering into `F_p` operations and DAG `3lo + 7hi` tile scheduling.

use std::f64::consts::FRAC_PI_4;

use num_complex::Complex64;

use crate::circuit::{Circuit, Instruction, pauli_rotation_lowering};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

use super::field::PrimeField;

/// Tolerance for snapping rotation angles to exact multiples of `pi / 4`.
const ANGLE_SNAP_EPS: f64 = 1e-12;

/// Tolerance for recognizing exact Clifford+T entries inside `Cu` / `Mcu` 2x2 matrices.
const MATRIX_MATCH_EPS: f64 = 1e-12;

/// Number of low qubits permanently resident in every GPU tile (`2^3 = 8` `u32` = 32 B L2 sector).
#[cfg(any(test, feature = "gpu"))]
pub(crate) const GPU_TILE_LO_QUBITS: usize = 3;
#[cfg(not(any(test, feature = "gpu")))]
const GPU_TILE_LO_QUBITS: usize = 3;

/// Number of high qubits scheduled per 10-qubit GPU tile.
#[cfg(any(test, feature = "gpu"))]
pub(crate) const GPU_TILE_HI_QUBITS: usize = 7;
#[cfg(not(any(test, feature = "gpu")))]
const GPU_TILE_HI_QUBITS: usize = 7;

/// Total qubits per coalesced GPU tile (`2^10 * 4 B = 4 KiB` shared memory).
#[cfg(any(test, feature = "gpu"))]
pub(crate) const GPU_TILE_QUBITS: usize = GPU_TILE_LO_QUBITS + GPU_TILE_HI_QUBITS;
#[cfg(not(any(test, feature = "gpu")))]
const GPU_TILE_QUBITS: usize = GPU_TILE_LO_QUBITS + GPU_TILE_HI_QUBITS;

/// Algebraic Clifford+T primitive before Montgomery encoding for a prime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CyclotomicOp {
    X(usize),
    Y(usize),
    Z(usize),
    H(usize),
    S(usize),
    Sdg(usize),
    T(usize),
    Tdg(usize),
    Sx(usize),
    Sxdg(usize),
    /// `Rz(k * pi / 4) = diag(w_16^{-k}, w_16^{+k})` with `k in 0..16`.
    RzQuarterPi(usize, u8),
    /// `P(k * pi / 4) = diag(1, w_8^k)` with `k in 0..8`.
    PhaseQuarterPi(usize, u8),
    /// `Rx(k * pi / 2)` with `k in 0..8`.
    RxHalfPi(usize, u8),
    /// `Ry(k * pi / 2)` with `k in 0..8`.
    RyHalfPi(usize, u8),
    Cx(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
    /// Controlled phase `diag(1, 1, 1, w_8^k)` with `k in 0..8`.
    CPhaseQuarterPi(usize, usize, u8),
}

impl CyclotomicOp {
    #[inline]
    pub(crate) fn qubits(self) -> (usize, Option<usize>) {
        match self {
            Self::X(q)
            | Self::Y(q)
            | Self::Z(q)
            | Self::H(q)
            | Self::S(q)
            | Self::Sdg(q)
            | Self::T(q)
            | Self::Tdg(q)
            | Self::Sx(q)
            | Self::Sxdg(q)
            | Self::RzQuarterPi(q, _)
            | Self::PhaseQuarterPi(q, _)
            | Self::RxHalfPi(q, _)
            | Self::RyHalfPi(q, _) => (q, None),
            Self::Cx(a, b) | Self::Cz(a, b) | Self::Swap(a, b) | Self::CPhaseQuarterPi(a, b, _) => {
                (a, Some(b))
            }
        }
    }

    /// Exact algebraic inverse (adjoint) of this operation.
    #[inline]
    pub(crate) fn adjoint(self) -> Self {
        match self {
            Self::X(q) => Self::X(q),
            Self::Y(q) => Self::Y(q),
            Self::Z(q) => Self::Z(q),
            Self::H(q) => Self::H(q),
            Self::S(q) => Self::Sdg(q),
            Self::Sdg(q) => Self::S(q),
            Self::T(q) => Self::Tdg(q),
            Self::Tdg(q) => Self::T(q),
            Self::Sx(q) => Self::Sxdg(q),
            Self::Sxdg(q) => Self::Sx(q),
            Self::RzQuarterPi(q, k) => Self::RzQuarterPi(q, (16 - (k % 16)) % 16),
            Self::PhaseQuarterPi(q, k) => Self::PhaseQuarterPi(q, (8 - (k % 8)) % 8),
            Self::RxHalfPi(q, k) => Self::RxHalfPi(q, (8 - (k % 8)) % 8),
            Self::RyHalfPi(q, k) => Self::RyHalfPi(q, (8 - (k % 8)) % 8),
            Self::Cx(c, t) => Self::Cx(c, t),
            Self::Cz(a, b) => Self::Cz(a, b),
            Self::Swap(a, b) => Self::Swap(a, b),
            Self::CPhaseQuarterPi(a, b, k) => Self::CPhaseQuarterPi(a, b, (8 - (k % 8)) % 8),
        }
    }
}

/// Encoded bytecode operation matching `struct CyclotomicOp` in `cyclotomic.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncodedOp {
    pub(crate) kind: u32,
    pub(crate) q0: u32,
    pub(crate) q1: u32,
    pub(crate) c0: u32,
    pub(crate) c1: u32,
    pub(crate) c2: u32,
    pub(crate) c3: u32,
}

pub(crate) const OP_X: u32 = 0;
pub(crate) const OP_Y: u32 = 1;
pub(crate) const OP_Z: u32 = 2;
pub(crate) const OP_H: u32 = 3;
pub(crate) const OP_S: u32 = 4;
pub(crate) const OP_SDG: u32 = 5;
pub(crate) const OP_T: u32 = 6;
pub(crate) const OP_TDG: u32 = 7;
pub(crate) const OP_SX: u32 = 8;
pub(crate) const OP_SXDG: u32 = 9;
pub(crate) const OP_DIAG1Q: u32 = 10;
pub(crate) const OP_MAT1Q: u32 = 11;
pub(crate) const OP_CX: u32 = 12;
pub(crate) const OP_CZ: u32 = 13;
pub(crate) const OP_SWAP: u32 = 14;
pub(crate) const OP_CPHASE: u32 = 15;

impl EncodedOp {
    pub(crate) fn encode(
        op: CyclotomicOp,
        field: &PrimeField,
        local_q: impl Fn(usize) -> u32,
    ) -> Self {
        let zero_op = |kind, q0, q1| Self {
            kind,
            q0,
            q1,
            c0: 0,
            c1: 0,
            c2: 0,
            c3: 0,
        };
        match op {
            CyclotomicOp::X(q) => zero_op(OP_X, local_q(q), 0),
            CyclotomicOp::Y(q) => zero_op(OP_Y, local_q(q), 0),
            CyclotomicOp::Z(q) => zero_op(OP_Z, local_q(q), 0),
            CyclotomicOp::H(q) => zero_op(OP_H, local_q(q), 0),
            CyclotomicOp::S(q) => zero_op(OP_S, local_q(q), 0),
            CyclotomicOp::Sdg(q) => zero_op(OP_SDG, local_q(q), 0),
            CyclotomicOp::T(q) => zero_op(OP_T, local_q(q), 0),
            CyclotomicOp::Tdg(q) => zero_op(OP_TDG, local_q(q), 0),
            CyclotomicOp::Sx(q) => zero_op(OP_SX, local_q(q), 0),
            CyclotomicOp::Sxdg(q) => zero_op(OP_SXDG, local_q(q), 0),
            CyclotomicOp::RzQuarterPi(q, k) => {
                let k = i32::from(k);
                Self {
                    kind: OP_DIAG1Q,
                    q0: local_q(q),
                    q1: 0,
                    c0: field.w16_pow(-k),
                    c1: field.w16_pow(k),
                    c2: 0,
                    c3: 0,
                }
            }
            CyclotomicOp::PhaseQuarterPi(q, k) => Self {
                kind: OP_DIAG1Q,
                q0: local_q(q),
                q1: 0,
                c0: field.mont_one,
                c1: field.w8_pow(i32::from(k)),
                c2: 0,
                c3: 0,
            },
            CyclotomicOp::RxHalfPi(q, k) => {
                let k = i32::from(k);
                let c = field.cos_quarter_pi(k);
                let neg_i_s = field.mont_mul(field.neg_imag, field.sin_quarter_pi(k));
                Self {
                    kind: OP_MAT1Q,
                    q0: local_q(q),
                    q1: 0,
                    c0: c,
                    c1: neg_i_s,
                    c2: neg_i_s,
                    c3: c,
                }
            }
            CyclotomicOp::RyHalfPi(q, k) => {
                let k = i32::from(k);
                let c = field.cos_quarter_pi(k);
                let s = field.sin_quarter_pi(k);
                Self {
                    kind: OP_MAT1Q,
                    q0: local_q(q),
                    q1: 0,
                    c0: c,
                    c1: field.neg(s),
                    c2: s,
                    c3: c,
                }
            }
            CyclotomicOp::Cx(c, t) => zero_op(OP_CX, local_q(c), local_q(t)),
            CyclotomicOp::Cz(a, b) => zero_op(OP_CZ, local_q(a), local_q(b)),
            CyclotomicOp::Swap(a, b) => zero_op(OP_SWAP, local_q(a), local_q(b)),
            CyclotomicOp::CPhaseQuarterPi(a, b, k) => Self {
                kind: OP_CPHASE,
                q0: local_q(a),
                q1: local_q(b),
                c0: field.w8_pow(i32::from(k)),
                c1: 0,
                c2: 0,
                c3: 0,
            },
        }
    }
}

fn unsupported(reason: impl Into<String>) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "cyclotomic".into(),
        operation: reason.into(),
    }
}

/// Snap `theta` to an integer multiple of `pi / 4` (modulo 16 for half angle phases).
fn snap_quarter_pi(theta: f64) -> Option<u8> {
    if !theta.is_finite() {
        return None;
    }
    let ratio = theta / FRAC_PI_4;
    let nearest = ratio.round();
    if (ratio - nearest).abs() * FRAC_PI_4 <= ANGLE_SNAP_EPS {
        let k = (nearest as i64).rem_euclid(16) as u8;
        Some(k)
    } else {
        None
    }
}

/// Snap `theta` to an integer multiple of `pi / 2` (modulo 8 for half angle trig).
fn snap_half_pi(theta: f64) -> Option<u8> {
    let q = snap_quarter_pi(theta)?;
    if q.is_multiple_of(2) {
        Some((q / 2) % 8)
    } else {
        None
    }
}

fn approx_c(a: Complex64, b: Complex64) -> bool {
    (a - b).norm() <= MATRIX_MATCH_EPS
}

fn approx_mat2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> bool {
    approx_c(a[0][0], b[0][0])
        && approx_c(a[0][1], b[0][1])
        && approx_c(a[1][0], b[1][0])
        && approx_c(a[1][1], b[1][1])
}

/// Exact Clifford+T Toffoli (`CCX`) decomposition (6 CNOTs + 7 T/Tdg + 2 H).
fn push_toffoli(c0: usize, c1: usize, t: usize, out: &mut Vec<CyclotomicOp>) {
    out.push(CyclotomicOp::H(t));
    out.push(CyclotomicOp::Cx(c1, t));
    out.push(CyclotomicOp::Tdg(t));
    out.push(CyclotomicOp::Cx(c0, t));
    out.push(CyclotomicOp::T(t));
    out.push(CyclotomicOp::Cx(c1, t));
    out.push(CyclotomicOp::Tdg(t));
    out.push(CyclotomicOp::Cx(c0, t));
    out.push(CyclotomicOp::T(c1));
    out.push(CyclotomicOp::T(t));
    out.push(CyclotomicOp::Cx(c0, c1));
    out.push(CyclotomicOp::H(t));
    out.push(CyclotomicOp::T(c0));
    out.push(CyclotomicOp::Tdg(c1));
    out.push(CyclotomicOp::Cx(c0, c1));
}

/// Exact Clifford+T `CCZ` decomposition (`H t; CCX c0, c1, t; H t`).
fn push_ccz(c0: usize, c1: usize, t: usize, out: &mut Vec<CyclotomicOp>) {
    out.push(CyclotomicOp::H(t));
    push_toffoli(c0, c1, t, out);
    out.push(CyclotomicOp::H(t));
}

fn lower_gate(gate: &Gate, targets: &[usize], out: &mut Vec<CyclotomicOp>) -> Result<()> {
    match gate {
        Gate::Id => Ok(()),
        Gate::X => {
            out.push(CyclotomicOp::X(targets[0]));
            Ok(())
        }
        Gate::Y => {
            out.push(CyclotomicOp::Y(targets[0]));
            Ok(())
        }
        Gate::Z => {
            out.push(CyclotomicOp::Z(targets[0]));
            Ok(())
        }
        Gate::H => {
            out.push(CyclotomicOp::H(targets[0]));
            Ok(())
        }
        Gate::S => {
            out.push(CyclotomicOp::S(targets[0]));
            Ok(())
        }
        Gate::Sdg => {
            out.push(CyclotomicOp::Sdg(targets[0]));
            Ok(())
        }
        Gate::T => {
            out.push(CyclotomicOp::T(targets[0]));
            Ok(())
        }
        Gate::Tdg => {
            out.push(CyclotomicOp::Tdg(targets[0]));
            Ok(())
        }
        Gate::SX => {
            out.push(CyclotomicOp::Sx(targets[0]));
            Ok(())
        }
        Gate::SXdg => {
            out.push(CyclotomicOp::Sxdg(targets[0]));
            Ok(())
        }
        Gate::Rz(theta) => {
            let k = snap_quarter_pi(*theta).ok_or_else(|| {
                unsupported(format!("Rz({theta}) is not an exact multiple of pi/4"))
            })?;
            if k != 0 {
                out.push(CyclotomicOp::RzQuarterPi(targets[0], k));
            }
            Ok(())
        }
        Gate::P(theta) => {
            let k = snap_quarter_pi(*theta).ok_or_else(|| {
                unsupported(format!("P({theta}) is not an exact multiple of pi/4"))
            })? % 8;
            if k != 0 {
                out.push(CyclotomicOp::PhaseQuarterPi(targets[0], k));
            }
            Ok(())
        }
        Gate::Rx(theta) => {
            let k = snap_half_pi(*theta).ok_or_else(|| {
                unsupported(format!("Rx({theta}) is not an exact multiple of pi/2"))
            })?;
            if k != 0 {
                out.push(CyclotomicOp::RxHalfPi(targets[0], k));
            }
            Ok(())
        }
        Gate::Ry(theta) => {
            let k = snap_half_pi(*theta).ok_or_else(|| {
                unsupported(format!("Ry({theta}) is not an exact multiple of pi/2"))
            })?;
            if k != 0 {
                out.push(CyclotomicOp::RyHalfPi(targets[0], k));
            }
            Ok(())
        }
        Gate::Rzz(theta) => {
            let k = snap_quarter_pi(*theta).ok_or_else(|| {
                unsupported(format!("Rzz({theta}) is not an exact multiple of pi/4"))
            })?;
            if k != 0 {
                out.push(CyclotomicOp::Cx(targets[0], targets[1]));
                out.push(CyclotomicOp::RzQuarterPi(targets[1], k));
                out.push(CyclotomicOp::Cx(targets[0], targets[1]));
            }
            Ok(())
        }
        Gate::Cx => {
            out.push(CyclotomicOp::Cx(targets[0], targets[1]));
            Ok(())
        }
        Gate::Cz => {
            out.push(CyclotomicOp::Cz(targets[0], targets[1]));
            Ok(())
        }
        Gate::Swap => {
            out.push(CyclotomicOp::Swap(targets[0], targets[1]));
            Ok(())
        }
        Gate::Cu(mat) => {
            let c = targets[0];
            let t = targets[1];
            if approx_mat2(mat, &Gate::Id.matrix_2x2()) {
                return Ok(());
            }
            if approx_mat2(mat, &Gate::X.matrix_2x2()) {
                out.push(CyclotomicOp::Cx(c, t));
                return Ok(());
            }
            if approx_mat2(mat, &Gate::Z.matrix_2x2()) {
                out.push(CyclotomicOp::Cz(c, t));
                return Ok(());
            }
            if approx_mat2(mat, &Gate::Y.matrix_2x2()) {
                out.push(CyclotomicOp::Sdg(t));
                out.push(CyclotomicOp::Cx(c, t));
                out.push(CyclotomicOp::S(t));
                return Ok(());
            }
            if approx_c(mat[0][0], Complex64::new(1.0, 0.0))
                && approx_c(mat[0][1], Complex64::new(0.0, 0.0))
                && approx_c(mat[1][0], Complex64::new(0.0, 0.0))
            {
                let phase = mat[1][1].arg();
                if (mat[1][1].norm() - 1.0).abs() <= MATRIX_MATCH_EPS
                    && let Some(k) = snap_quarter_pi(phase)
                {
                    let k = k % 8;
                    if k != 0 {
                        out.push(CyclotomicOp::CPhaseQuarterPi(c, t, k));
                    }
                    return Ok(());
                }
            }
            Err(unsupported(
                "Cu gate is not an exact Clifford+T controlled gate",
            ))
        }
        Gate::Mcu(data) => {
            if data.num_controls == 1 {
                return lower_gate(&Gate::Cu(Box::new(data.mat)), targets, out);
            }
            if data.num_controls == 2 {
                let (c0, c1, t) = (targets[0], targets[1], targets[2]);
                if approx_mat2(&data.mat, &Gate::X.matrix_2x2()) {
                    push_toffoli(c0, c1, t, out);
                    return Ok(());
                }
                if approx_mat2(&data.mat, &Gate::Z.matrix_2x2()) {
                    push_ccz(c0, c1, t, out);
                    return Ok(());
                }
            }
            Err(unsupported(format!(
                "Mcu with {} controls is outside the exact Clifford+T lowering set",
                data.num_controls
            )))
        }
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in &data.edges {
                lower_gate(&Gate::Rzz(theta), &[q0, q1], out)?;
            }
            Ok(())
        }
        Gate::PauliRot(data) => {
            let _ = snap_quarter_pi(data.theta).ok_or_else(|| {
                unsupported(format!(
                    "PauliRot({}) is not an exact multiple of pi/4",
                    data.theta
                ))
            })?;
            let mut err = None;
            pauli_rotation_lowering(data.theta, targets, &data.axes, |step, tgts| {
                if err.is_none()
                    && let Err(e) = lower_gate(&step, tgts, out)
                {
                    err = Some(e);
                }
            });
            match err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        }
        Gate::Fused(_)
        | Gate::BatchPhase(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Fused2q(_)
        | Gate::Multi2q(_)
        | Gate::MultiPauliRot(_)
        | Gate::QftBlock { .. }
        | Gate::Unitary(_) => Err(unsupported(format!(
            "gate `{}` is outside the exact Clifford+T cyclotomic gate set",
            gate.name()
        ))),
    }
}

/// Lower a pure Clifford+T circuit into primitive `CyclotomicOp`s.
pub(crate) fn lower_circuit(circuit: &Circuit) -> Result<Vec<CyclotomicOp>> {
    let mut ops = Vec::with_capacity(circuit.instructions.len());
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                gate.validate_targets(targets, circuit.num_qubits)?;
                lower_gate(gate, targets, &mut ops)?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Measure { .. } => {
                return Err(unsupported("measurements are not supported"));
            }
            Instruction::Reset { .. } => {
                return Err(unsupported("resets are not supported"));
            }
            Instruction::Conditional { .. } => {
                return Err(unsupported("classical conditionals are not supported"));
            }
            Instruction::Region(_) => {
                return Err(unsupported("guarded regions are not supported"));
            }
            Instruction::Save { .. } => {
                return Err(unsupported("state saves are not supported"));
            }
        }
    }
    Ok(ops)
}

/// Reverse and algebraically invert a lowered op stream (`U^\dagger`).
pub(crate) fn adjoint_ops(ops: &[CyclotomicOp]) -> Vec<CyclotomicOp> {
    ops.iter().rev().map(|op| op.adjoint()).collect()
}

/// One scheduled 10-qubit (`3lo + 7hi`) tile of operations.
#[derive(Debug, Clone)]
pub(crate) struct ScheduledTile {
    /// Sorted high qubits in `3..num_qubits` (`hi_qubits.len() == 7` when `num_qubits >= 10`).
    #[cfg(any(test, feature = "gpu"))]
    pub(crate) hi_qubits: [u32; GPU_TILE_HI_QUBITS],
    /// Lowered ops assigned to this tile (in valid DAG execution order).
    #[cfg(any(test, feature = "gpu"))]
    pub(crate) ops: Vec<CyclotomicOp>,
}

/// Schedule `ops` into 10-qubit (`3lo + 7hi`) tiles respecting qubit dependencies.
///
/// For `num_qubits < 10`, returns at most one tile holding all ops.
pub(crate) fn schedule_tiles(num_qubits: usize, ops: &[CyclotomicOp]) -> Vec<ScheduledTile> {
    if ops.is_empty() {
        return Vec::new();
    }
    if num_qubits <= GPU_TILE_QUBITS {
        #[cfg(any(test, feature = "gpu"))]
        let mut hi = [0u32; GPU_TILE_HI_QUBITS];
        #[cfg(any(test, feature = "gpu"))]
        for (slot, q) in hi.iter_mut().enumerate() {
            let candidate = GPU_TILE_LO_QUBITS + slot;
            *q = if candidate < num_qubits {
                candidate as u32
            } else {
                0
            };
        }
        return vec![ScheduledTile {
            #[cfg(any(test, feature = "gpu"))]
            hi_qubits: hi,
            #[cfg(any(test, feature = "gpu"))]
            ops: ops.to_vec(),
        }];
    }

    let n_ops = ops.len();
    let mut last_on_qubit = vec![usize::MAX; num_qubits];
    let mut succ: Vec<[usize; 2]> = vec![[usize::MAX, usize::MAX]; n_ops];
    let mut in_deg = vec![0u8; n_ops];

    for (i, &op) in ops.iter().enumerate() {
        let (q0, q1) = op.qubits();
        let prev0 = last_on_qubit[q0];
        if prev0 != usize::MAX {
            if succ[prev0][0] == usize::MAX {
                succ[prev0][0] = i;
            } else {
                succ[prev0][1] = i;
            }
            in_deg[i] += 1;
        }
        last_on_qubit[q0] = i;
        if let Some(q1) = q1 {
            let prev1 = last_on_qubit[q1];
            if prev1 != usize::MAX && prev1 != prev0 {
                if succ[prev1][0] == usize::MAX {
                    succ[prev1][0] = i;
                } else {
                    succ[prev1][1] = i;
                }
                in_deg[i] += 1;
            }
            last_on_qubit[q1] = i;
        }
    }

    let mut ready = Vec::with_capacity(num_qubits);
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.push(i);
        }
    }

    let mut tiles = Vec::new();
    let mut remaining = n_ops;
    let mut in_tile = vec![false; num_qubits];
    for flag in in_tile.iter_mut().take(GPU_TILE_LO_QUBITS) {
        *flag = true;
    }

    while remaining > 0 {
        let mut hi_list: Vec<usize> = Vec::with_capacity(GPU_TILE_HI_QUBITS);
        let mut tile_ops: Vec<CyclotomicOp> = Vec::new();

        loop {
            // Greedily fire every ready op whose qubits are already resident in this tile.
            let mut progressed = true;
            while progressed {
                progressed = false;
                let mut i = 0;
                while i < ready.len() {
                    let op_idx = ready[i];
                    let (q0, q1) = ops[op_idx].qubits();
                    let fits = in_tile[q0] && q1.is_none_or(|b| in_tile[b]);
                    if fits {
                        ready.swap_remove(i);
                        tile_ops.push(ops[op_idx]);
                        remaining -= 1;
                        progressed = true;
                        for &s in &succ[op_idx] {
                            if s != usize::MAX {
                                in_deg[s] -= 1;
                                if in_deg[s] == 0 {
                                    ready.push(s);
                                }
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
            }

            if hi_list.len() == GPU_TILE_HI_QUBITS || ready.is_empty() {
                break;
            }

            // Pick the ready op needing the fewest new high qubits, breaking ties by
            // how many ready + depth-1 successor ops touch the added qubit(s).
            let cap = GPU_TILE_HI_QUBITS - hi_list.len();
            let mut best: Option<(usize, usize, usize)> = None; // (needed, neg_score, op_idx)
            for &op_idx in &ready {
                let (q0, q1) = ops[op_idx].qubits();
                let need0 = !in_tile[q0];
                let need1 = q1.is_some_and(|b| !in_tile[b] && (!need0 || b != q0));
                let needed = usize::from(need0) + usize::from(need1);
                if needed == 0 || needed > cap {
                    continue;
                }
                let mut score = 0usize;
                for &r in &ready {
                    let (rq0, rq1) = ops[r].qubits();
                    let touches = (need0 && (rq0 == q0 || rq1 == Some(q0)))
                        || (need1 && (Some(rq0) == q1 || rq1 == q1));
                    if touches {
                        score += 2;
                    }
                }
                for &s in &succ[op_idx] {
                    if s != usize::MAX {
                        let (sq0, sq1) = ops[s].qubits();
                        let s_fits = (in_tile[sq0] || sq0 == q0 || Some(sq0) == q1)
                            && sq1.is_none_or(|b| in_tile[b] || b == q0 || Some(b) == q1);
                        if s_fits {
                            score += 3;
                        }
                    }
                }
                let replace = match best {
                    None => true,
                    Some((b_need, b_score, b_idx)) => {
                        needed < b_need
                            || (needed == b_need
                                && (score > b_score || (score == b_score && op_idx < b_idx)))
                    }
                };
                if replace {
                    best = Some((needed, score, op_idx));
                }
            }

            let Some((_, _, chosen)) = best else {
                break;
            };
            let (q0, q1) = ops[chosen].qubits();
            if !in_tile[q0] {
                in_tile[q0] = true;
                hi_list.push(q0);
            }
            if let Some(b) = q1
                && !in_tile[b]
            {
                in_tile[b] = true;
                hi_list.push(b);
            }
        }

        for &q in &hi_list {
            in_tile[q] = false;
        }
        // Pad any unused high qubit slots with distinct qubits from `3..num_qubits`.
        for cand in GPU_TILE_LO_QUBITS..num_qubits {
            if hi_list.len() == GPU_TILE_HI_QUBITS {
                break;
            }
            if !hi_list.contains(&cand) {
                hi_list.push(cand);
            }
        }
        hi_list.sort_unstable();
        #[cfg(any(test, feature = "gpu"))]
        let mut hi_qubits = [0u32; GPU_TILE_HI_QUBITS];
        #[cfg(any(test, feature = "gpu"))]
        for (dst, &q) in hi_qubits.iter_mut().zip(&hi_list) {
            *dst = q as u32;
        }
        #[cfg(not(any(test, feature = "gpu")))]
        let _ = tile_ops;
        tiles.push(ScheduledTile {
            #[cfg(any(test, feature = "gpu"))]
            hi_qubits,
            #[cfg(any(test, feature = "gpu"))]
            ops: tile_ops,
        });
    }

    tiles
}
