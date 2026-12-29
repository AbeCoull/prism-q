//! Gate matrix representations, inverses, powers, recognition, and formatting.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::fmt;

use num_complex::Complex64;

use super::data::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, GeneratorKind, McuData,
    Multi2qData, MultiFusedData, MultiPauliRotData, PauliRotData, UnitaryData,
};
use super::diagonal::{NAMED_1Q_CANDIDATES, PRINCIPAL_BRANCH_SNAP, RECOGNIZE_EPS};
use super::validate::{
    check_unitary_2x2, check_unitary_matrix, controlled_block, gate_num_qubits,
    validate_gate_parameters, validate_gate_targets,
};
use super::{
    Gate, NEAR_ZERO_NORM_SQ, adjoint_2x2, adjoint_4x4, cu_matrix_4x4, is_diagonal_2x2,
    is_diagonal_4x4, kron_2x2, mat_mul_2x2, matrices_equal, matrices_equal_4x4,
};
use crate::pauli::PauliAxis;

/// `angle` on the principal branch `(-pi, pi]`.
pub(crate) fn principal_angle(angle: f64) -> f64 {
    let wrapped = angle.rem_euclid(std::f64::consts::TAU);
    let folded = if wrapped > std::f64::consts::PI {
        wrapped - std::f64::consts::TAU
    } else {
        wrapped
    };
    if folded <= -std::f64::consts::PI + PRINCIPAL_BRANCH_SNAP {
        std::f64::consts::PI
    } else {
        folded
    }
}

/// `e^(-i phase) U`, which has determinant 1 when `phase` is half the argument
/// of `det U`.
fn special_unitary(m: &[[Complex64; 2]; 2], phase: f64) -> [[Complex64; 2]; 2] {
    let factor = Complex64::new(0.0, -phase).exp();
    [
        [m[0][0] * factor, m[0][1] * factor],
        [m[1][0] * factor, m[1][1] * factor],
    ]
}

/// Re-orthonormalize a 2x2 unitary matrix to prevent radial drift from growing
/// exponentially during repeated squaring.
fn renormalize_unitary_2x2(m: &mut [[Complex64; 2]; 2]) {
    let n0 = (m[0][0].norm_sqr() + m[1][0].norm_sqr()).sqrt();
    if n0 > 0.0 {
        m[0][0] /= n0;
        m[1][0] /= n0;
    }
    let dot = m[0][0].conj() * m[0][1] + m[1][0].conj() * m[1][1];
    m[0][1] -= dot * m[0][0];
    m[1][1] -= dot * m[1][0];
    let n1 = (m[0][1].norm_sqr() + m[1][1].norm_sqr()).sqrt();
    if n1 > 0.0 {
        m[0][1] /= n1;
        m[1][1] /= n1;
    }
}

/// Principal power `U^t` of a 2x2 unitary matrix.
fn matrix_power_2x2(m: &[[Complex64; 2]; 2], t: f64) -> [[Complex64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let phase = det.arg() / 2.0;
    let special = special_unitary(m, phase);
    let cosine = (special[0][0].re + special[1][1].re) / 2.0;
    let axis = [
        (special[0][1].im + special[1][0].im) / 2.0,
        (special[0][1].re - special[1][0].re) / 2.0,
        (special[0][0].im - special[1][1].im) / 2.0,
    ];
    let norm = axis.iter().map(|c| c * c).sum::<f64>().sqrt();
    let angle = norm.atan2(cosine);
    let unit = if norm > 0.0 {
        [axis[0] / norm, axis[1] / norm, axis[2] / norm]
    } else {
        [0.0, 0.0, 1.0]
    };
    let upper = Complex64::from_polar(1.0, t * principal_angle(phase + angle));
    let lower = Complex64::from_polar(1.0, t * principal_angle(phase - angle));
    let projected = [
        [
            Complex64::new(unit[2], 0.0),
            Complex64::new(unit[0], -unit[1]),
        ],
        [
            Complex64::new(unit[0], unit[1]),
            Complex64::new(-unit[2], 0.0),
        ],
    ];
    let mut powered = [[Complex64::new(0.0, 0.0); 2]; 2];
    for (row, (target, source)) in powered.iter_mut().zip(projected).enumerate() {
        for (column, (cell, entry)) in target.iter_mut().zip(source).enumerate() {
            let identity = Complex64::new(f64::from(u8::from(row == column)), 0.0);
            *cell = ((identity + entry) * upper + (identity - entry) * lower) * 0.5;
        }
    }
    powered
}

impl Gate {
    /// The phase `e^{iθ}` when this is a `Cu` or `Mcu` of `[[1,0],[0,e^{iθ}]]`,
    /// which backends route to phase-only kernels.
    #[inline]
    pub fn controlled_phase(&self) -> Option<Complex64> {
        self.controlled_phase_impl()
    }

    /// True if this is a diagonal single-qubit gate (matrix is `[[a,0],[0,b]]`).
    #[inline]
    pub fn is_diagonal_1q(&self) -> bool {
        self.is_diagonal_1q_impl()
    }

    /// Number of qubits this gate acts on.
    #[inline]
    pub fn num_qubits(&self) -> usize {
        gate_num_qubits(self)
    }

    /// Check the complete target list of a source instruction, including embedded qubits.
    pub fn validate_targets(
        &self,
        targets: &[usize],
        num_qubits: usize,
    ) -> crate::error::Result<()> {
        validate_gate_targets(self, targets, num_qubits)
    }

    pub(crate) fn validate_parameters(&self) -> crate::error::Result<()> {
        validate_gate_parameters(self)
    }

    pub(crate) fn validate_for_circuit(
        &self,
        targets: &[usize],
        num_qubits: usize,
    ) -> crate::error::Result<()> {
        validate_gate_targets(self, targets, num_qubits)?;
        validate_gate_parameters(self)
    }

    /// Returns the 2x2 unitary matrix for elementary single-qubit gates, or
    /// `None` for batched, block, and multi-qubit variants.
    #[inline]
    pub(crate) fn try_matrix_2x2(&self) -> Option<[[Complex64; 2]; 2]> {
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        let i = Complex64::new(0.0, 1.0);
        let neg_i = Complex64::new(0.0, -1.0);
        let h = Complex64::new(FRAC_1_SQRT_2, 0.0);

        match self {
            Gate::Id => Some([[one, zero], [zero, one]]),
            Gate::X => Some([[zero, one], [one, zero]]),
            Gate::Y => Some([[zero, neg_i], [i, zero]]),
            Gate::Z => Some([[one, zero], [zero, -one]]),
            Gate::H => Some([[h, h], [h, -h]]),
            Gate::S => Some([[one, zero], [zero, i]]),
            Gate::Sdg => Some([[one, zero], [zero, neg_i]]),
            Gate::T => {
                let phase = Complex64::from_polar(1.0, PI / 4.0);
                Some([[one, zero], [zero, phase]])
            }
            Gate::Tdg => {
                let phase = Complex64::from_polar(1.0, -PI / 4.0);
                Some([[one, zero], [zero, phase]])
            }
            Gate::SX => {
                let half = Complex64::new(0.5, 0.0);
                let half_i = Complex64::new(0.0, 0.5);
                Some([
                    [half + half_i, half - half_i],
                    [half - half_i, half + half_i],
                ])
            }
            Gate::SXdg => {
                let half = Complex64::new(0.5, 0.0);
                let half_i = Complex64::new(0.0, 0.5);
                Some([
                    [half - half_i, half + half_i],
                    [half + half_i, half - half_i],
                ])
            }
            Gate::Rx(theta) => {
                let c = Complex64::new((theta / 2.0).cos(), 0.0);
                let s = Complex64::new(0.0, -(theta / 2.0).sin());
                Some([[c, s], [s, c]])
            }
            Gate::Ry(theta) => {
                let c = Complex64::new((theta / 2.0).cos(), 0.0);
                let s = Complex64::new((theta / 2.0).sin(), 0.0);
                Some([[c, -s], [s, c]])
            }
            Gate::Rz(theta) => {
                let e_neg = Complex64::from_polar(1.0, -theta / 2.0);
                let e_pos = Complex64::from_polar(1.0, theta / 2.0);
                Some([[e_neg, zero], [zero, e_pos]])
            }
            Gate::P(theta) => {
                let phase = Complex64::from_polar(1.0, *theta);
                Some([[one, zero], [zero, phase]])
            }
            Gate::Fused(mat) => Some(**mat),
            Gate::PauliRot(data) if data.axes.len() == 1 => match data.axes[0] {
                PauliAxis::X => Gate::Rx(data.theta).try_matrix_2x2(),
                PauliAxis::Y => Gate::Ry(data.theta).try_matrix_2x2(),
                PauliAxis::Z => Gate::Rz(data.theta).try_matrix_2x2(),
            },
            Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::BatchPhase(_)
            | Gate::QftBlock { .. }
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_) => None,
        }
    }

    /// Returns the 2×2 unitary matrix for single-qubit gates.
    ///
    /// # Panics
    /// Panics on any variant other than the named single-qubit gates, `Fused`,
    /// and a weight-1 `PauliRot`.
    #[inline]
    pub fn matrix_2x2(&self) -> [[Complex64; 2]; 2] {
        self.try_matrix_2x2().unwrap_or_else(|| {
            panic!(
                "matrix_2x2 called on {}-qubit gate `{}`; use dedicated backend routine",
                self.num_qubits(),
                self.name()
            )
        })
    }

    /// Returns the 4×4 unitary matrix for two-qubit gates.
    ///
    /// Matrix indices follow the convention: row/col `i*2+j` where `i` indexes
    /// `targets[0]` and `j` indexes `targets[1]`.
    ///
    /// A [`Gate::PauliRot`] is admitted at weight 2 only, as
    /// `exp(-i theta/2 * P0 x P1)` with `P0` on `targets[0]`.
    ///
    /// # Panics
    /// Panics on gates other than `Cx`, `Cz`, `Swap`, `Cu`, `Fused2q`, `Rzz`,
    /// and a weight-2 `PauliRot`.
    pub fn matrix_4x4(&self) -> [[Complex64; 4]; 4] {
        let z = Complex64::new(0.0, 0.0);
        let o = Complex64::new(1.0, 0.0);
        let m = Complex64::new(-1.0, 0.0);
        match self {
            Gate::Rzz(theta) => {
                let ps = Complex64::from_polar(1.0, -theta / 2.0);
                let pd = Complex64::from_polar(1.0, theta / 2.0);
                [[ps, z, z, z], [z, pd, z, z], [z, z, pd, z], [z, z, z, ps]]
            }
            Gate::Cx => [[o, z, z, z], [z, o, z, z], [z, z, z, o], [z, z, o, z]],
            Gate::Cz => [[o, z, z, z], [z, o, z, z], [z, z, o, z], [z, z, z, m]],
            Gate::Swap => [[o, z, z, z], [z, z, o, z], [z, o, z, z], [z, z, z, o]],
            Gate::Cu(mat) => cu_matrix_4x4(mat),
            Gate::Fused2q(mat) => **mat,
            Gate::PauliRot(data) if data.axes.len() == 2 => {
                let half = data.theta / 2.0;
                let axis = |a: &PauliAxis| match a {
                    PauliAxis::X => Gate::X.matrix_2x2(),
                    PauliAxis::Y => Gate::Y.matrix_2x2(),
                    PauliAxis::Z => Gate::Z.matrix_2x2(),
                };
                let p = kron_2x2(&axis(&data.axes[0]), &axis(&data.axes[1]));
                let cos = Complex64::new(half.cos(), 0.0);
                let minus_i_sin = Complex64::new(0.0, -half.sin());
                let mut out = [[z; 4]; 4];
                for (r, row) in out.iter_mut().enumerate() {
                    for (c, e) in row.iter_mut().enumerate() {
                        *e = minus_i_sin * p[r][c];
                    }
                    row[r] += cos;
                }
                out
            }
            Gate::Id
            | Gate::X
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
            | Gate::Fused(_)
            | Gate::Mcu(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => panic!(
                "matrix_4x4 called on non-standard-2q gate `{}`",
                self.name()
            ),
        }
    }

    /// Dense matrix over the gate's own targets, row major with `targets[0]`
    /// the most significant bit of both indices.
    ///
    /// `None` for the batched and tiled variants and `QftBlock`, at any width: the
    /// fusion passes assign their targets rather than a caller, and no lowering here
    /// reaches them.
    pub(crate) fn dense_matrix(&self) -> Option<Vec<Complex64>> {
        let zero = Complex64::new(0.0, 0.0);
        match self {
            Gate::Mcu(data) => {
                let dim = 1usize << self.num_qubits();
                let mut out = vec![zero; dim * dim];
                for index in 0..dim - 2 {
                    out[index * dim + index] = Complex64::new(1.0, 0.0);
                }
                for row in 0..2 {
                    for column in 0..2 {
                        out[(dim - 2 + row) * dim + (dim - 2 + column)] = data.mat[row][column];
                    }
                }
                Some(out)
            }
            Gate::PauliRot(data) => {
                let width = data.axes.len();
                let dim = 1usize << width;
                let half = data.theta / 2.0;
                let mut out = vec![zero; dim * dim];
                // `P` holds one non-zero per column, so the string is walked
                // column by column rather than materialized as a product.
                for column in 0..dim {
                    let mut row = column;
                    let mut value = Complex64::new(0.0, -half.sin());
                    for (index, axis) in data.axes.iter().enumerate() {
                        let bit = width - 1 - index;
                        let set = column >> bit & 1;
                        match axis {
                            PauliAxis::X => row ^= 1 << bit,
                            PauliAxis::Y => {
                                row ^= 1 << bit;
                                value *= Complex64::new(0.0, if set == 0 { 1.0 } else { -1.0 });
                            }
                            PauliAxis::Z => {
                                if set == 1 {
                                    value = -value;
                                }
                            }
                        }
                    }
                    out[row * dim + column] += value;
                    out[column * dim + column] += Complex64::new(half.cos(), 0.0);
                }
                Some(out)
            }
            Gate::Unitary(data) => Some(data.mat.clone()),
            Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiPauliRot(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. } => None,
            Gate::Id
            | Gate::X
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
            | Gate::Fused(_) => {
                let m = self.matrix_2x2();
                Some(vec![m[0][0], m[0][1], m[1][0], m[1][1]])
            }
            Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => {
                let m = self.matrix_4x4();
                Some(m.iter().flat_map(|row| row.iter().copied()).collect())
            }
        }
    }

    /// Lowercase gate name, the OpenQASM spelling where one exists.
    #[inline]
    pub fn name(&self) -> &'static str {
        match self {
            Gate::Id => "id",
            Gate::X => "x",
            Gate::Y => "y",
            Gate::Z => "z",
            Gate::H => "h",
            Gate::S => "s",
            Gate::Sdg => "sdg",
            Gate::T => "t",
            Gate::Tdg => "tdg",
            Gate::SX => "sx",
            Gate::SXdg => "sxdg",
            Gate::Rx(_) => "rx",
            Gate::Ry(_) => "ry",
            Gate::Rz(_) => "rz",
            Gate::P(_) => "p",
            Gate::Rzz(_) => "rzz",
            Gate::Cx => "cx",
            Gate::Cz => "cz",
            Gate::Swap => "swap",
            Gate::Cu(_) => "cu",
            Gate::Mcu(_) => "mcu",
            Gate::Fused(_) => "fused",
            Gate::BatchPhase(_) => "batch_phase",
            Gate::QftBlock { .. } => "qft_block",
            Gate::PauliRot(_) => "pauli_rot",
            Gate::MultiPauliRot(_) => "multi_pauli_rot",
            Gate::Unitary(_) => "unitary",
            Gate::BatchRzz(_) => "batch_rzz",
            Gate::DiagonalBatch(_) => "diagonal_batch",
            Gate::MultiFused(_) => "multi_fused",
            Gate::Fused2q(_) => "fused_2q",
            Gate::Multi2q(_) => "multi_2q",
        }
    }

    /// Adjoint of this gate.
    pub fn inverse(&self) -> Gate {
        match self {
            Gate::Id | Gate::X | Gate::Y | Gate::Z | Gate::H => self.clone(),
            Gate::S => Gate::Sdg,
            Gate::Sdg => Gate::S,
            Gate::T => Gate::Tdg,
            Gate::Tdg => Gate::T,
            Gate::SX => Gate::SXdg,
            Gate::SXdg => Gate::SX,
            Gate::Rx(theta) => Gate::Rx(-theta),
            Gate::Ry(theta) => Gate::Ry(-theta),
            Gate::Rz(theta) => Gate::Rz(-theta),
            Gate::P(theta) => Gate::P(-theta),
            Gate::Rzz(theta) => Gate::Rzz(-theta),
            Gate::Cx | Gate::Cz | Gate::Swap => self.clone(),
            Gate::Cu(mat) => Gate::cu(adjoint_2x2(mat)),
            Gate::Mcu(data) => Gate::mcu(adjoint_2x2(&data.mat), data.num_controls),
            Gate::Fused(mat) => Gate::Fused(Box::new(adjoint_2x2(mat))),
            Gate::BatchPhase(data) => Gate::BatchPhase(Box::new(BatchPhaseData {
                phases: data.phases.iter().map(|&(q, p)| (q, p.conj())).collect(),
            })),
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => Gate::QftBlock {
                start: *start,
                num: *num,
                inverse: !inverse,
                swaps: *swaps,
                big_endian: *big_endian,
            },
            Gate::PauliRot(data) => Gate::PauliRot(Box::new(PauliRotData {
                theta: -data.theta,
                axes: data.axes.clone(),
            })),
            Gate::MultiPauliRot(data) => Gate::MultiPauliRot(Box::new(MultiPauliRotData {
                rotations: data
                    .rotations
                    .iter()
                    .rev()
                    .map(|&(xmask, zmask, theta)| (xmask, zmask, -theta))
                    .collect(),
            })),
            Gate::Unitary(data) => Gate::Unitary(Box::new(data.adjoint())),
            Gate::BatchRzz(data) => Gate::BatchRzz(Box::new(BatchRzzData {
                edges: data
                    .edges
                    .iter()
                    .map(|&(q0, q1, theta)| (q0, q1, -theta))
                    .collect(),
            })),
            Gate::DiagonalBatch(data) => Gate::DiagonalBatch(Box::new(DiagonalBatchData {
                entries: data
                    .entries
                    .iter()
                    .map(|e| match e {
                        DiagEntry::Phase1q { qubit, d0, d1 } => DiagEntry::Phase1q {
                            qubit: *qubit,
                            d0: d0.conj(),
                            d1: d1.conj(),
                        },
                        DiagEntry::Phase2q { q0, q1, phase } => DiagEntry::Phase2q {
                            q0: *q0,
                            q1: *q1,
                            phase: phase.conj(),
                        },
                        DiagEntry::Parity2q { q0, q1, same, diff } => DiagEntry::Parity2q {
                            q0: *q0,
                            q1: *q1,
                            same: same.conj(),
                            diff: diff.conj(),
                        },
                    })
                    .collect(),
            })),
            Gate::MultiFused(data) => Gate::MultiFused(Box::new(MultiFusedData {
                gates: data
                    .gates
                    .iter()
                    .map(|&(target, mat)| (target, adjoint_2x2(&mat)))
                    .collect(),
                all_diagonal: data.all_diagonal,
            })),
            Gate::Fused2q(mat) => Gate::Fused2q(Box::new(adjoint_4x4(mat))),
            Gate::Multi2q(data) => Gate::Multi2q(Box::new(Multi2qData {
                gates: data
                    .gates
                    .iter()
                    .rev()
                    .map(|&(q0, q1, ref mat)| (q0, q1, adjoint_4x4(mat)))
                    .collect(),
            })),
        }
    }

    /// Analytic differentiation generator, or `None` for a gate with no angle in
    /// its variant (non-parametric gates, controlled unitaries built from a matrix).
    #[inline]
    pub fn pauli_generator(&self) -> Option<GeneratorKind<'_>> {
        match self {
            Gate::Rx(_) => Some(GeneratorKind::RotX),
            Gate::Ry(_) => Some(GeneratorKind::RotY),
            Gate::Rz(_) => Some(GeneratorKind::RotZ),
            Gate::Rzz(_) => Some(GeneratorKind::RotZz),
            Gate::P(_) => Some(GeneratorKind::Phase),
            Gate::PauliRot(data) => Some(GeneratorKind::RotPauli(&data.axes)),
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => None,
        }
    }

    /// Angle a parameter binds: the rotation angle of `Rx`, `Ry`, `Rz`, `Rzz`, `P`
    /// and `PauliRot`, or `None` for every other variant.
    #[inline]
    pub(crate) fn angle(&self) -> Option<f64> {
        match self {
            Gate::Rx(t) | Gate::Ry(t) | Gate::Rz(t) | Gate::Rzz(t) | Gate::P(t) => Some(*t),
            Gate::PauliRot(data) => Some(data.theta),
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => None,
        }
    }

    /// Mutable form of [`Self::angle`].
    #[inline]
    pub(crate) fn angle_mut(&mut self) -> Option<&mut f64> {
        match self {
            Gate::Rx(t) | Gate::Ry(t) | Gate::Rz(t) | Gate::Rzz(t) | Gate::P(t) => Some(t),
            Gate::PauliRot(data) => Some(&mut data.theta),
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => None,
        }
    }

    /// `U^k` for a single-qubit gate; negative `k` inverts first.
    pub(crate) fn matrix_power(&self, k: i64) -> Gate {
        self.matrix_power_unsigned(k.unsigned_abs(), k < 0)
    }

    fn matrix_power_unsigned(&self, mut exp: u64, invert: bool) -> Gate {
        debug_assert_eq!(
            self.num_qubits(),
            1,
            "matrix_power only for single-qubit gates"
        );
        if exp == 0 {
            return Gate::Id;
        }
        let base = if invert { self.inverse() } else { self.clone() };
        if exp == 1 {
            return base;
        }
        let mut acc = Gate::Id.matrix_2x2();
        let mut sq = base.matrix_2x2();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = mat_mul_2x2(&sq, &acc);
                renormalize_unitary_2x2(&mut acc);
            }
            exp >>= 1;
            if exp > 0 {
                sq = mat_mul_2x2(&sq, &sq);
                renormalize_unitary_2x2(&mut sq);
            }
        }
        Gate::Fused(Box::new(acc))
    }

    /// `U^t` for a real exponent, on a single-qubit gate.
    ///
    /// The principal power: `U` is written as
    /// `e^(i(phi + a)) P+ + e^(i(phi - a)) P-` through the axis-angle form
    /// every 2x2 unitary has, each eigenvalue angle is brought onto the
    /// principal branch `(-pi, pi]`, and both are scaled by `t`. Reading it
    /// from the spectrum rather than from the axis-angle pair keeps
    /// `pow(0.5) @ rx(theta)` at `rx(theta/2)` for a rotation past `pi`, where
    /// scaling the half-angle picks the other root.
    ///
    /// The two decompositions of `U` (`phi` and `phi + pi`) give the same pair
    /// of eigenvalue angles with the projectors exchanged, so the branch `arg`
    /// takes for the determinant does not reach the answer. That is what makes
    /// the sign of a zero harmless here.
    ///
    /// A whole-number exponent goes through [`Gate::matrix_power`] instead, so
    /// that `pow(2) @ t` stays the named `S` rather than becoming a matrix.
    ///
    /// # Panics
    /// Panics in debug builds if the gate is not single-qubit.
    pub(crate) fn matrix_power_real(&self, t: f64) -> Gate {
        debug_assert_eq!(
            self.num_qubits(),
            1,
            "matrix_power_real only for single-qubit gates"
        );
        if t.fract() == 0.0 {
            if t >= i64::MIN as f64 && t < i64::MAX as f64 {
                return self.matrix_power(t as i64);
            }
            // `i64::MAX as f64` rounds up to +2^63 (even) and saturates `as i64`
            // to odd `i64::MAX`; `u64::MAX as f64` rounds up to 2^64, so strict
            // `<` converts without saturation.
            if t.abs() < u64::MAX as f64 {
                return self.matrix_power_unsigned(t.abs() as u64, t < 0.0);
            }
        }
        Gate::Fused(Box::new(matrix_power_2x2(&self.matrix_2x2(), t)))
    }

    /// Principal power `U^t` for gates that stay in the existing variants without dense
    /// matrix synthesis: single-qubit gates, controlled 2x2 gates, and Pauli rotations.
    ///
    /// Returns `(gate, gphase)` where `gate` is omitted when the rotation part is the
    /// identity and `gphase` carries any residual global phase from the `-I` branch cut.
    pub(crate) fn power_real_direct(&self, t: f64) -> Option<(Option<Gate>, f64)> {
        let controlled =
            |mat, controls| Some((Some(Gate::mcu(matrix_power_2x2(&mat, t), controls)), 0.0));
        match self {
            Gate::Id
            | Gate::X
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
            | Gate::Fused(_) => Some((Some(self.matrix_power_real(t)), 0.0)),
            Gate::Cx => controlled(Gate::X.matrix_2x2(), 1),
            Gate::Cz => controlled(Gate::Z.matrix_2x2(), 1),
            Gate::Cu(mat) => controlled(**mat, 1),
            Gate::Mcu(data) => controlled(data.mat, data.num_controls),
            Gate::Rzz(_) | Gate::PauliRot(_) => {
                let half = self.angle().expect("Pauli rotation carries an angle") * 0.5;
                let alpha_plus = principal_angle(-half);
                let alpha_minus = principal_angle(half);
                let rot = t * (alpha_minus - alpha_plus);
                let gphase = t * (alpha_plus + alpha_minus) * 0.5;
                let gate = (rot != 0.0).then(|| {
                    let mut powered = self.clone();
                    *powered
                        .angle_mut()
                        .expect("Pauli rotation carries an angle") = rot;
                    powered
                });
                Some((gate, gphase))
            }
            Gate::Swap
            | Gate::Fused2q(_)
            | Gate::Unitary(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiPauliRot(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. } => None,
        }
    }

    /// Controlled-unitary on the target when the control is `|1>`.
    ///
    /// # Panics
    /// Panics if `mat` has non-finite entries or is not unitary within `1e-9`.
    pub fn cu(mat: [[Complex64; 2]; 2]) -> Gate {
        check_unitary_2x2(&mat).unwrap_or_else(|err| panic!("Gate::cu: {err}"));
        Gate::Cu(Box::new(mat))
    }

    /// Multi-controlled unitary with `num_controls` controls. One control returns
    /// [`Gate::Cu`], so an `Mcu` always carries at least two.
    ///
    /// # Panics
    /// Panics if `num_controls` is zero (use `Gate::Fused(Box::new(mat))` for an
    /// uncontrolled matrix), or if `mat` has non-finite entries or is not unitary
    /// within `1e-9`.
    pub fn mcu(mat: [[Complex64; 2]; 2], num_controls: u8) -> Gate {
        assert!(
            num_controls > 0,
            "Gate::mcu needs at least one control qubit"
        );
        if num_controls == 1 {
            return Gate::cu(mat);
        }
        check_unitary_2x2(&mat).unwrap_or_else(|err| panic!("Gate::mcu: {err}"));
        Gate::Mcu(Box::new(McuData { mat, num_controls }))
    }

    /// Build the gate applying the `2^k x 2^k` matrix `mat` to `k` qubits.
    ///
    /// `mat` is row major with `targets[0]` the most significant bit of both
    /// indices, the packing [`Gate::matrix_4x4`] uses. The result is whichever
    /// existing variant carries the matrix: a named gate or `Fused` at one
    /// qubit; `Cx`, `Cz`, `Swap`, `Rzz`, `Cu`, or `Fused2q` at two; `Mcu` when
    /// the matrix is the identity outside its trailing 2x2 block; and
    /// [`Gate::Unitary`] only for a dense matrix on three or more qubits, so
    /// Clifford recognition, controlled-phase dispatch, and fusion keep firing
    /// on the forms they know. A diagonal on three or more qubits needs the
    /// target qubits to lower; [`crate::Circuit::add_unitary`] does that.
    ///
    /// # Errors
    /// `InvalidParameter` when `num_qubits` is zero or above
    /// [`super::MAX_UNITARY_QUBITS`], when `mat.len()` is not `4^num_qubits`, when an
    /// entry is not finite, or when `U^dagger U` differs from the identity by
    /// more than `1e-9` in any entry.
    pub fn unitary(mat: Vec<Complex64>, num_qubits: usize) -> crate::error::Result<Gate> {
        check_unitary_matrix(&mat, num_qubits)?;
        Ok(match num_qubits {
            1 => {
                let m = [[mat[0], mat[1]], [mat[2], mat[3]]];
                Gate::recognize_matrix(&m).unwrap_or_else(|| Gate::Fused(Box::new(m)))
            }
            2 => {
                let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
                for (row, entries) in m.iter_mut().enumerate() {
                    entries.copy_from_slice(&mat[row * 4..row * 4 + 4]);
                }
                recognize_matrix_4x4(&m)
            }
            _ => match controlled_block(&mat, num_qubits) {
                Some(block) => Gate::mcu(block, (num_qubits - 1) as u8),
                None => Gate::Unitary(Box::new(UnitaryData::from_validated(mat, num_qubits as u8))),
            },
        })
    }

    /// Controlled-phase gate CPhase(θ) = Cu(\[\[1,0\],\[0,e^{iθ}\]\]).
    pub fn cphase(theta: f64) -> Gate {
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        let phase = Complex64::from_polar(1.0, theta);
        Gate::cu([[one, zero], [zero, phase]])
    }

    #[inline]
    pub(crate) fn is_self_inverse_2q(&self) -> bool {
        matches!(self, Gate::Cx | Gate::Cz | Gate::Swap)
    }

    /// True if this gate maps basis states to basis states up to a phase (diagonal
    /// and permutation gates), so it keeps the count of non-zero amplitudes.
    #[inline]
    pub(crate) fn preserves_sparsity(&self) -> bool {
        match self {
            Gate::Id | Gate::X | Gate::Y | Gate::Z => true,
            Gate::S | Gate::Sdg | Gate::T | Gate::Tdg => true,
            Gate::Rz(_) | Gate::P(_) => true,
            Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap => true,
            Gate::Cu(mat) | Gate::Fused(mat) => {
                let is_diag = mat[0][1].norm_sqr() < NEAR_ZERO_NORM_SQ
                    && mat[1][0].norm_sqr() < NEAR_ZERO_NORM_SQ;
                let is_antidiag = mat[0][0].norm_sqr() < NEAR_ZERO_NORM_SQ
                    && mat[1][1].norm_sqr() < NEAR_ZERO_NORM_SQ;
                is_diag || is_antidiag
            }
            Gate::Mcu(data) => {
                let m = &data.mat;
                let is_diag = m[0][1].norm_sqr() < NEAR_ZERO_NORM_SQ
                    && m[1][0].norm_sqr() < NEAR_ZERO_NORM_SQ;
                let is_antidiag = m[0][0].norm_sqr() < NEAR_ZERO_NORM_SQ
                    && m[1][1].norm_sqr() < NEAR_ZERO_NORM_SQ;
                is_diag || is_antidiag
            }
            Gate::BatchPhase(_) | Gate::BatchRzz(_) | Gate::DiagonalBatch(_) => true,
            Gate::PauliRot(data) => data.axes.iter().all(|axis| *axis == PauliAxis::Z),
            Gate::Unitary(data) => data.is_sparse_preserving(),
            Gate::H
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_) => false,
        }
    }

    /// Recognize a 2x2 unitary as a named gate, so passes downstream of fusion see
    /// the Cliffords it produced (T·T → S).
    ///
    /// The match is exact, not up to a global phase: a named gate carries no
    /// scalar, so recognizing `e^{iπ/4}·X` as `X` would change the amplitudes.
    /// Such a product stays a [`Gate::Fused`].
    pub(crate) fn recognize_matrix(mat: &[[Complex64; 2]; 2]) -> Option<Gate> {
        NAMED_1Q_CANDIDATES
            .iter()
            .find(|candidate| matrices_equal(mat, &candidate.matrix_2x2(), RECOGNIZE_EPS))
            .cloned()
    }

    /// Recognize a 2x2 unitary as a named gate or an `Rz`, up to a global phase.
    ///
    /// Returns the gate and the scalar `c` with `mat = c * gate.matrix_2x2()`.
    /// Diagonal matrices outside the named set come back as `Rz(theta)` with
    /// `theta` the argument of `mat[1][1] / mat[0][0]`.
    ///
    /// The phase is dropped on purpose here and nowhere else: fusion keeps the
    /// exact rule above because dense backends export amplitudes, while the
    /// Pauli engines and the stabilizer-rank expansion only ever return
    /// expectation values, probabilities, and samples, all of which are
    /// invariant under a global phase on an uncontrolled gate. A controlled use
    /// restores `c` as a phase rotation on the control.
    pub(crate) fn recognize_matrix_up_to_phase(
        mat: &[[Complex64; 2]; 2],
    ) -> Option<(Gate, Complex64)> {
        for candidate in NAMED_1Q_CANDIDATES {
            let named = candidate.matrix_2x2();
            let (r, c) = if named[0][0].norm_sqr() > 0.25 {
                (0, 0)
            } else {
                (1, 0)
            };
            let phase = mat[r][c] / named[r][c];
            if (phase.norm() - 1.0).abs() > RECOGNIZE_EPS {
                continue;
            }
            let scaled = [
                [named[0][0] * phase, named[0][1] * phase],
                [named[1][0] * phase, named[1][1] * phase],
            ];
            if matrices_equal(mat, &scaled, RECOGNIZE_EPS) {
                return Some((candidate.clone(), phase));
            }
        }
        if is_diagonal_2x2(mat) {
            let theta = (mat[1][1] * mat[0][0].conj()).arg();
            let phase = mat[0][0] * Complex64::from_polar(1.0, theta / 2.0);
            return Some((Gate::Rz(theta), phase));
        }
        None
    }

    /// False when the 2x2 matrix a `Fused` or `Cu` gate carries is not unitary, which
    /// construction does not check.
    pub(crate) fn has_unitary_2x2(&self) -> bool {
        let (Gate::Fused(mat) | Gate::Cu(mat)) = self else {
            return true;
        };
        super::validate::check_unitary_2x2(mat).is_ok()
    }

    /// True for the named Clifford variants; a Clifford carried as a matrix or an
    /// angle (`Fused`, `Rz(π/2)`) reports false.
    #[inline]
    pub fn is_clifford(&self) -> bool {
        matches!(
            self,
            Gate::Id
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::SX
                | Gate::SXdg
                | Gate::Cx
                | Gate::Cz
                | Gate::Swap
        )
    }

    /// Exact operator Schmidt rank for gates supported by raw nearest-neighbor MPS
    /// without lowering, or `None` if the gate is wider than 2 qubits or requires
    /// lowering.
    #[inline]
    pub(crate) fn exact_mps_gate_rank(&self) -> Option<usize> {
        match self {
            Gate::Id
            | Gate::X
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
            | Gate::Fused(_) => Some(1),
            Gate::Cx | Gate::Cz | Gate::Rzz(_) | Gate::Cu(_) => Some(2),
            Gate::Swap | Gate::Fused2q(_) => Some(4),
            Gate::Unitary(data) => match data.num_qubits() {
                1 => Some(1),
                2 => Some(4),
                _ => None,
            },
            Gate::Mcu(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_) => None,
        }
    }
}

/// The named two-qubit gate `mat` equals within `RECOGNIZE_EPS`, then `Rzz`,
/// then `Cu` when the matrix is the identity outside its trailing block, else
/// `Fused2q`. Exact, not up to a global phase, for the reason
/// [`Gate::recognize_matrix`] gives.
fn recognize_matrix_4x4(mat: &[[Complex64; 4]; 4]) -> Gate {
    for candidate in [Gate::Cx, Gate::Cz, Gate::Swap] {
        if matrices_equal_4x4(mat, &candidate.matrix_4x4(), RECOGNIZE_EPS) {
            return candidate;
        }
    }
    if is_diagonal_4x4(mat) {
        let theta = 2.0 * mat[1][1].arg();
        if matrices_equal_4x4(mat, &Gate::Rzz(theta).matrix_4x4(), RECOGNIZE_EPS) {
            return Gate::Rzz(theta);
        }
    }
    let flat: Vec<Complex64> = mat.iter().flat_map(|row| row.iter().copied()).collect();
    match controlled_block(&flat, 2) {
        Some(block) => Gate::cu(block),
        None => Gate::Fused2q(Box::new(*mat)),
    }
}

pub(super) fn format_angle(theta: f64) -> String {
    const FRACTIONS: &[(f64, &str)] = &[
        (1.0, "π"),
        (-1.0, "-π"),
        (0.5, "π/2"),
        (-0.5, "-π/2"),
        (0.25, "π/4"),
        (-0.25, "-π/4"),
        (1.0 / 3.0, "π/3"),
        (-1.0 / 3.0, "-π/3"),
        (2.0 / 3.0, "2π/3"),
        (-2.0 / 3.0, "-2π/3"),
        (1.0 / 6.0, "π/6"),
        (-1.0 / 6.0, "-π/6"),
        (5.0 / 6.0, "5π/6"),
        (-5.0 / 6.0, "-5π/6"),
        (1.0 / 8.0, "π/8"),
        (-1.0 / 8.0, "-π/8"),
        (3.0 / 8.0, "3π/8"),
        (-3.0 / 8.0, "-3π/8"),
        (1.5, "3π/2"),
        (-1.5, "-3π/2"),
        (2.0, "2π"),
        (-2.0, "-2π"),
    ];
    let ratio = theta / std::f64::consts::PI;
    for &(frac, label) in FRACTIONS {
        if (ratio - frac).abs() < 1e-10 {
            return label.to_string();
        }
    }
    format!("{:.4}", theta)
}

impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Gate::Id => f.write_str("I"),
            Gate::X => f.write_str("X"),
            Gate::Y => f.write_str("Y"),
            Gate::Z => f.write_str("Z"),
            Gate::H => f.write_str("H"),
            Gate::S => f.write_str("S"),
            Gate::Sdg => f.write_str("Sdg"),
            Gate::T => f.write_str("T"),
            Gate::Tdg => f.write_str("Tdg"),
            Gate::SX => f.write_str("SX"),
            Gate::SXdg => f.write_str("SXdg"),
            Gate::Rx(t) => write!(f, "Rx({})", format_angle(*t)),
            Gate::Ry(t) => write!(f, "Ry({})", format_angle(*t)),
            Gate::Rz(t) => write!(f, "Rz({})", format_angle(*t)),
            Gate::P(t) => write!(f, "P({})", format_angle(*t)),
            Gate::Rzz(t) => write!(f, "Rzz({})", format_angle(*t)),
            Gate::Cx => f.write_str("CX"),
            Gate::Cz => f.write_str("CZ"),
            Gate::Swap => f.write_str("SWAP"),
            Gate::Cu(_) => f.write_str("CU"),
            Gate::Mcu(data) => write!(f, "MCU({}ctrl)", data.num_controls),
            Gate::Fused(_) => f.write_str("U"),
            Gate::Fused2q(_) => f.write_str("U2"),
            Gate::Unitary(data) => write!(f, "U{}", data.num_qubits()),
            Gate::MultiFused(data) => write!(f, "MF[{}]", data.gates.len()),
            Gate::BatchPhase(data) => write!(f, "BP[{}]", data.phases.len()),
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                let end = *start as usize + *num as usize;
                let prefix = if *inverse { "I" } else { "" };
                let no_swaps = if *swaps { "" } else { ",ns" };
                let endian = if *big_endian { ",be" } else { "" };
                write!(f, "{prefix}QFT[{start}..{end}{no_swaps}{endian}]")
            }
            Gate::PauliRot(data) => {
                f.write_str("R[")?;
                for axis in &data.axes {
                    f.write_str(match axis {
                        PauliAxis::X => "X",
                        PauliAxis::Y => "Y",
                        PauliAxis::Z => "Z",
                    })?;
                }
                write!(f, "]({})", format_angle(data.theta))
            }
            Gate::MultiPauliRot(data) => write!(f, "MR[{}]", data.rotations.len()),
            Gate::BatchRzz(data) => write!(f, "BZZ[{}]", data.edges.len()),
            Gate::DiagonalBatch(data) => write!(f, "BD[{}]", data.entries.len()),
            Gate::Multi2q(data) => write!(f, "M2[{}]", data.gates.len()),
        }
    }
}
