//! Diagonal gate predicates, phase evaluation, and diagonal batch construction.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::data::{DiagEntry, DiagonalBatchData};
use super::validate::push_unique_qubit;
use super::{Gate, IDENTITY_EPS, UNITARY_EPS, is_diagonal_2x2, is_diagonal_4x4};

/// A diagonal `2^k x 2^k` matrix over `targets` as a [`Gate::DiagonalBatch`],
/// or `None` when it is not diagonal or its phases do not factor into the one
/// and two body terms [`DiagEntry`] spells (a `CCZ` does not).
///
/// The factorization is the multiplicative Moebius inversion of the diagonal
/// over the subsets of size at most two, and the product is checked against
/// every entry within `UNITARY_EPS` before the batch is trusted. The global
/// phase rides on the first target's `d0`, so the batch reproduces the matrix
/// rather than the matrix up to phase.
pub(crate) fn diagonal_batch(mat: &[Complex64], targets: &[usize]) -> Option<Gate> {
    let k = targets.len();
    let dim = 1usize << k;
    for row in 0..dim {
        for column in 0..dim {
            if row != column && mat[row * dim + column].norm() >= IDENTITY_EPS {
                return None;
            }
        }
    }
    let diag = |index: usize| mat[index * dim + index];
    let unit = |i: usize| 1usize << (k - 1 - i);
    let one = Complex64::new(1.0, 0.0);
    let g0 = diag(0);
    let g1: Vec<Complex64> = (0..k).map(|i| diag(unit(i)) / g0).collect();
    let mut g2 = vec![one; k * k];
    for i in 0..k {
        for j in i + 1..k {
            g2[i * k + j] = diag(unit(i) | unit(j)) * g0 / (diag(unit(i)) * diag(unit(j)));
        }
    }
    for index in 0..dim {
        let mut product = g0;
        for i in 0..k {
            if index & unit(i) == 0 {
                continue;
            }
            product *= g1[i];
            for j in i + 1..k {
                if index & unit(j) != 0 {
                    product *= g2[i * k + j];
                }
            }
        }
        if (product - diag(index)).norm() > UNITARY_EPS {
            return None;
        }
    }
    let mut entries = Vec::with_capacity(k + k * (k - 1) / 2);
    entries.push(DiagEntry::Phase1q {
        qubit: targets[0],
        d0: g0,
        d1: g0 * g1[0],
    });
    for i in 1..k {
        entries.push(DiagEntry::Phase1q {
            qubit: targets[i],
            d0: one,
            d1: g1[i],
        });
    }
    for i in 0..k {
        for j in i + 1..k {
            let phase = g2[i * k + j];
            if (phase - one).norm() >= IDENTITY_EPS {
                entries.push(DiagEntry::Phase2q {
                    q0: targets[i],
                    q1: targets[j],
                    phase,
                });
            }
        }
    }
    Some(Gate::DiagonalBatch(Box::new(DiagonalBatchData { entries })))
}

/// Combined phase factor `entries` apply to the basis state `index`.
#[inline]
pub(crate) fn diag_entries_phase(index: usize, entries: &[DiagEntry]) -> Complex64 {
    let mut combined = Complex64::new(1.0, 0.0);
    for entry in entries {
        match entry {
            DiagEntry::Phase1q { qubit, d0, d1 } => {
                combined *= if (index >> qubit) & 1 == 1 { *d1 } else { *d0 };
            }
            DiagEntry::Phase2q { q0, q1, phase } => {
                if (index >> q0) & 1 == 1 && (index >> q1) & 1 == 1 {
                    combined *= phase;
                }
            }
            DiagEntry::Parity2q { q0, q1, same, diff } => {
                let parity = ((index >> q0) ^ (index >> q1)) & 1;
                combined *= if parity == 0 { *same } else { *diff };
            }
        }
    }
    combined
}

#[inline]
pub(super) fn count_unique_diag_qubits(entries: &[DiagEntry]) -> usize {
    let mut seen: SmallVec<[usize; 8]> = SmallVec::new();
    for entry in entries {
        match entry {
            DiagEntry::Phase1q { qubit, .. } => push_unique_qubit(&mut seen, *qubit),
            DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                push_unique_qubit(&mut seen, *q0);
                push_unique_qubit(&mut seen, *q1);
            }
        }
    }
    seen.len()
}

/// An eigenvalue angle within this of `-pi` is read at `+pi` instead.
///
/// Both spell the same eigenvalue, and the principal branch is closed at `+pi`,
/// so `pow(0.5) @ p(-pi)` gives `S` rather than `S-dagger`: a half turn written
/// the other way round is still a half turn.
pub(super) const PRINCIPAL_BRANCH_SNAP: f64 = 1e-9;

impl Gate {
    #[inline]
    pub(super) fn controlled_phase_impl(&self) -> Option<Complex64> {
        let mat = match self {
            Gate::Cu(mat) => &**mat,
            Gate::Mcu(data) => &data.mat,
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
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => return None,
        };
        if (mat[0][0].re - 1.0).abs() < IDENTITY_EPS
            && mat[0][0].im.abs() < IDENTITY_EPS
            && mat[0][1].norm() < IDENTITY_EPS
            && mat[1][0].norm() < IDENTITY_EPS
            && (mat[1][1].norm() - 1.0).abs() < IDENTITY_EPS
        {
            Some(mat[1][1])
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn is_diagonal_1q_impl(&self) -> bool {
        match self {
            Gate::Id
            | Gate::Z
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::Rz(_)
            | Gate::P(_) => true,
            Gate::Fused(m) => is_diagonal_2x2(m),
            Gate::X
            | Gate::Y
            | Gate::H
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => false,
        }
    }

    /// True when this gate is diagonal and [`Self::push_diag_entries`] can express it.
    #[inline]
    pub(crate) fn is_diag_batchable(&self) -> bool {
        match self {
            Gate::Id
            | Gate::Z
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Cz
            | Gate::Rzz(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_) => true,
            Gate::Fused(m) => is_diagonal_2x2(m),
            Gate::Cu(mat) => is_diagonal_2x2(mat),
            Gate::Fused2q(mat) => is_diagonal_4x4(mat),
            Gate::MultiFused(data) => data.all_diagonal,
            Gate::Multi2q(data) => data.gates.iter().all(|(_, _, m)| is_diagonal_4x4(m)),
            Gate::X
            | Gate::Y
            | Gate::H
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Cx
            | Gate::Swap
            | Gate::Mcu(_)
            | Gate::DiagonalBatch(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => false,
        }
    }

    /// Append the `DiagEntry` values equivalent to this gate on `targets`. Only valid
    /// when `is_diag_batchable()` holds; off-diagonal entries are ignored.
    pub(crate) fn push_diag_entries(&self, targets: &[usize], out: &mut Vec<DiagEntry>) {
        match self {
            Gate::Cz => out.push(DiagEntry::Phase2q {
                q0: targets[0],
                q1: targets[1],
                phase: Complex64::new(-1.0, 0.0),
            }),
            Gate::Rzz(theta) => out.push(rzz_entry(targets[0], targets[1], *theta)),
            Gate::BatchRzz(data) => out.extend(
                data.edges
                    .iter()
                    .map(|&(q0, q1, theta)| rzz_entry(q0, q1, theta)),
            ),
            Gate::BatchPhase(data) => {
                out.extend(data.phases.iter().map(|&(q1, phase)| DiagEntry::Phase2q {
                    q0: targets[0],
                    q1,
                    phase,
                }))
            }
            Gate::Cu(mat) => {
                let phase = match self.controlled_phase() {
                    Some(phase) => phase,
                    None => {
                        out.push(DiagEntry::Phase1q {
                            qubit: targets[0],
                            d0: Complex64::new(1.0, 0.0),
                            d1: mat[0][0],
                        });
                        mat[1][1] / mat[0][0]
                    }
                };
                out.push(DiagEntry::Phase2q {
                    q0: targets[0],
                    q1: targets[1],
                    phase,
                });
            }
            Gate::Fused2q(mat) => push_diag_4x4_entries(targets[0], targets[1], mat, out),
            Gate::Multi2q(data) => {
                for (q0, q1, mat) in &data.gates {
                    push_diag_4x4_entries(*q0, *q1, mat, out);
                }
            }
            Gate::MultiFused(data) => {
                out.extend(data.gates.iter().map(|(qubit, m)| DiagEntry::Phase1q {
                    qubit: *qubit,
                    d0: m[0][0],
                    d1: m[1][1],
                }))
            }
            Gate::Id
            | Gate::Z
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Fused(_) => {
                let mat = self.matrix_2x2();
                out.push(DiagEntry::Phase1q {
                    qubit: targets[0],
                    d0: mat[0][0],
                    d1: mat[1][1],
                });
            }
            Gate::X
            | Gate::Y
            | Gate::H
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Cx
            | Gate::Swap
            | Gate::Mcu(_)
            | Gate::DiagonalBatch(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => {
                unreachable!(
                    "push_diag_entries called on non-batchable gate `{}`",
                    self.name()
                );
            }
        }
    }
}

fn rzz_entry(q0: usize, q1: usize, theta: f64) -> DiagEntry {
    DiagEntry::Parity2q {
        q0,
        q1,
        same: Complex64::from_polar(1.0, -theta / 2.0),
        diff: Complex64::from_polar(1.0, theta / 2.0),
    }
}

/// Split a diagonal two-qubit unitary on `[q0, q1]` (row index `2 * b0 + b1`) into a
/// phase on each qubit and one on `|11>`. Unitarity keeps every divisor at unit modulus.
fn push_diag_4x4_entries(
    q0: usize,
    q1: usize,
    mat: &[[Complex64; 4]; 4],
    out: &mut Vec<DiagEntry>,
) {
    let (d00, d01, d10, d11) = (mat[0][0], mat[1][1], mat[2][2], mat[3][3]);
    out.push(DiagEntry::Phase1q {
        qubit: q0,
        d0: d00,
        d1: d10,
    });
    out.push(DiagEntry::Phase1q {
        qubit: q1,
        d0: Complex64::new(1.0, 0.0),
        d1: d01 / d00,
    });
    out.push(DiagEntry::Phase2q {
        q0,
        q1,
        phase: d11 * d00 / (d10 * d01),
    });
}

/// Per-entry magnitude tolerance for `recognize_matrix` and
/// `recognize_matrix_up_to_phase`.
///
/// Taken from `IDENTITY_EPS` so neither can accept a matrix the fusion pass
/// would refuse to drop as an identity: a disc of this radius on each entry
/// sits inside the box the identity check puts on the real and imaginary
/// parts. A tolerance on `norm_sqr` would admit the square root of this, which
/// is large enough to swallow a whole rotation: `Rx(1e-5)` differs from the
/// identity by 5e-6 per entry but by only 2.5e-11 squared.
pub(super) const RECOGNIZE_EPS: f64 = IDENTITY_EPS;

/// Named single-qubit gates the matrix recognizers try, in order.
pub(super) const NAMED_1Q_CANDIDATES: &[Gate] = &[
    Gate::Id,
    Gate::H,
    Gate::X,
    Gate::Y,
    Gate::Z,
    Gate::S,
    Gate::Sdg,
    Gate::T,
    Gate::Tdg,
    Gate::SX,
    Gate::SXdg,
];
