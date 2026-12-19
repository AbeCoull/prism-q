//! Compiled `U(1)` subspace operation and plan types.

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::gates::adjoint_2x2;

/// Factorized subspace topology selected for a `U(1)`-conserving circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubspaceKind {
    /// Two active conserved `U(1)` sectors `(N_up, N_dn)`.
    Bipartite2Sector,
    /// Three or more active conserved `U(1)` sectors (e.g. one-hot encodings).
    MultiSector,
    /// Single active conserved `U(1)` sector split into left/right halves `(k_L, k_R)`.
    SingleHalfSplit,
}

/// One active conserved `U(1)` sector with `dim = C(qubits.len(), k) >= 2`.
#[derive(Debug, Clone)]
pub(crate) struct SectorSpec {
    pub(crate) qubits: Vec<usize>,
    pub(crate) k: usize,
    pub(crate) dim: usize,
}

/// One diagonal gate inside a fused [`SubspaceOp::DiagLayer`].
#[derive(Debug, Clone)]
pub(crate) enum DiagOp {
    Phase1q {
        qubit: usize,
        d0: Complex64,
        d1: Complex64,
    },
    Phase2q {
        q0: usize,
        q1: usize,
        phase: Complex64,
    },
    Parity2q {
        q0: usize,
        q1: usize,
        same: Complex64,
        diff: Complex64,
    },
    Diag2q {
        q0: usize,
        q1: usize,
        phases: [Complex64; 4],
    },
    McuDiag {
        ctrl_mask: u64,
        target: usize,
        d0: Complex64,
        d1: Complex64,
    },
    PauliZ {
        zmask: u64,
        theta: f64,
    },
}

impl DiagOp {
    /// Evaluate this diagonal operation's phase on a single computational basis state `basis`.
    #[inline]
    pub(super) fn eval_on_basis(&self, basis: u64) -> Complex64 {
        match *self {
            Self::Phase1q { qubit, d0, d1 } => {
                if (basis >> qubit) & 1 == 1 {
                    d1
                } else {
                    d0
                }
            }
            Self::Phase2q { q0, q1, phase } => {
                if ((basis >> q0) & 1 == 1) && ((basis >> q1) & 1 == 1) {
                    phase
                } else {
                    Complex64::new(1.0, 0.0)
                }
            }
            Self::Parity2q { q0, q1, same, diff } => {
                if ((basis >> q0) & 1) == ((basis >> q1) & 1) {
                    same
                } else {
                    diff
                }
            }
            Self::Diag2q { q0, q1, phases } => {
                let idx = (((basis >> q0) & 1) << 1) | ((basis >> q1) & 1);
                phases[idx as usize]
            }
            Self::McuDiag {
                ctrl_mask,
                target,
                d0,
                d1,
            } => {
                if (basis & ctrl_mask) == ctrl_mask {
                    if (basis >> target) & 1 == 1 { d1 } else { d0 }
                } else {
                    Complex64::new(1.0, 0.0)
                }
            }
            Self::PauliZ { zmask, theta } => {
                let sign = if (basis & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                Complex64::from_polar(1.0, -0.5 * theta * sign)
            }
        }
    }

    pub(crate) fn adjoint(&self) -> Self {
        match *self {
            Self::Phase1q { qubit, d0, d1 } => Self::Phase1q {
                qubit,
                d0: d0.conj(),
                d1: d1.conj(),
            },
            Self::Phase2q { q0, q1, phase } => Self::Phase2q {
                q0,
                q1,
                phase: phase.conj(),
            },
            Self::Parity2q { q0, q1, same, diff } => Self::Parity2q {
                q0,
                q1,
                same: same.conj(),
                diff: diff.conj(),
            },
            Self::Diag2q { q0, q1, phases } => Self::Diag2q {
                q0,
                q1,
                phases: [
                    phases[0].conj(),
                    phases[1].conj(),
                    phases[2].conj(),
                    phases[3].conj(),
                ],
            },
            Self::McuDiag {
                ctrl_mask,
                target,
                d0,
                d1,
            } => Self::McuDiag {
                ctrl_mask,
                target,
                d0: d0.conj(),
                d1: d1.conj(),
            },
            Self::PauliZ { zmask, theta } => Self::PauliZ {
                zmask,
                theta: -theta,
            },
        }
    }
}

/// Particle-conserving two-qubit mixing gate on `(q0, q1)`.
///
/// `u` acts on `(|q0=0, q1=1>, |q0=1, q1=0>)`. When `z_mask` is non-zero, odd parity of
/// `basis & z_mask` negates the off-diagonals `u[0][1]` and `u[1][0]`.
#[derive(Debug, Clone)]
pub(crate) struct Mix2qOp {
    pub(crate) q0: usize,
    pub(crate) q1: usize,
    pub(crate) d00: Complex64,
    pub(crate) d11: Complex64,
    pub(crate) u: [[Complex64; 2]; 2],
    pub(crate) z_mask: u64,
}

impl Mix2qOp {
    pub(crate) fn adjoint(&self) -> Self {
        Self {
            q0: self.q0,
            q1: self.q1,
            d00: self.d00.conj(),
            d11: self.d11.conj(),
            u: adjoint_2x2(&self.u),
            z_mask: self.z_mask,
        }
    }
}

/// Particle-conserving four-qubit double excitation on `qubits` (ascending).
///
/// Bit `b` of `s0` corresponds to `qubits[b]`. Each entry `(s0, u)` mixes local states
/// `(|s0>, |s0 ^ 0b1111>)` via `u`, with off-diagonals negated when `basis & z_mask` has
/// odd parity.
#[derive(Debug, Clone)]
pub(crate) struct Mix4qOp {
    pub(crate) qubits: [usize; 4],
    pub(crate) z_mask: u64,
    pub(crate) couplings: SmallVec<[(u8, [[Complex64; 2]; 2]); 3]>,
}

impl Mix4qOp {
    pub(crate) fn adjoint(&self) -> Self {
        Self {
            qubits: self.qubits,
            z_mask: self.z_mask,
            couplings: self
                .couplings
                .iter()
                .map(|&(s0, u)| (s0, adjoint_2x2(&u)))
                .collect(),
        }
    }
}

/// Compiled subspace operation.
#[derive(Debug, Clone)]
pub(crate) enum SubspaceOp {
    DiagLayer(Vec<DiagOp>),
    Mix2q(Mix2qOp),
    Mix4q(Mix4qOp),
}

/// Compiled `U(1)` subspace execution plan.
#[derive(Debug, Clone)]
pub(crate) struct SubspacePlan {
    pub(crate) num_qubits: usize,
    pub(crate) kind: SubspaceKind,
    pub(crate) dim_sub: usize,
    #[cfg(test)]
    pub(crate) compression: f64,
    pub(crate) initial_mask: u64,
    pub(crate) initial_phase: Complex64,
    pub(crate) fixed_mask: u64,
    pub(crate) fixed_value: u64,
    pub(crate) sectors: Vec<SectorSpec>,
    pub(crate) ops: Vec<SubspaceOp>,
    /// Original instruction indices per `ops` entry when compiled for adjoint gradients.
    pub(crate) op_sources: Vec<SmallVec<[usize; 2]>>,
}
