//! Gate arity, target validation, and unitary matrix verification.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::data::DiagEntry;
use super::diagonal::count_unique_diag_qubits;
use super::{Gate, IDENTITY_EPS, MAX_UNITARY_QUBITS, UNITARY_EPS};

/// Accumulate the upper triangle (`j >= i`) of `mat^dagger * mat` into `gram`
/// in row-outer order so reads from `mat` are sequential and zero entries are skipped.
pub(crate) fn accumulate_gram_upper(mat: &[Complex64], dim: usize, gram: &mut [Complex64]) {
    for row in 0..dim {
        let r = &mat[row * dim..(row + 1) * dim];
        for i in 0..dim {
            let ci = r[i].conj();
            if ci.re == 0.0 && ci.im == 0.0 {
                continue;
            }
            let g_row = &mut gram[i * dim..(i + 1) * dim];
            for j in i..dim {
                g_row[j] += ci * r[j];
            }
        }
    }
}

/// Reject a matrix [`Gate::unitary`] cannot carry: a width outside
/// `1..=MAX_UNITARY_QUBITS`, a length other than `4^k`, a non-finite entry,
/// or a deviation of `U^dagger U` from the identity past `UNITARY_EPS`.
pub(super) fn check_unitary_matrix(
    mat: &[Complex64],
    num_qubits: usize,
) -> crate::error::Result<()> {
    let invalid = |message: String| crate::error::PrismError::InvalidParameter { message };
    if num_qubits == 0 || num_qubits > MAX_UNITARY_QUBITS {
        return Err(invalid(format!(
            "a unitary needs between 1 and {MAX_UNITARY_QUBITS} qubits, got {num_qubits}"
        )));
    }
    let dim = crate::limits::checked_pow2(num_qubits).ok_or_else(|| {
        invalid(format!(
            "unitary width {num_qubits} overflows dimension arithmetic"
        ))
    })?;
    let expected_len = dim.checked_mul(dim).ok_or_else(|| {
        invalid(format!(
            "unitary dimension {dim}x{dim} overflows matrix length arithmetic"
        ))
    })?;
    if mat.len() != expected_len {
        return Err(invalid(format!(
            "a {num_qubits}-qubit unitary needs {expected_len} entries ({dim}x{dim}), got {}",
            mat.len()
        )));
    }
    if let Some(index) = mat.iter().position(|entry| !entry.is_finite()) {
        return Err(invalid(format!(
            "unitary entry ({}, {}) is not finite",
            index / dim,
            index % dim
        )));
    }

    let mut gram = vec![Complex64::new(0.0, 0.0); expected_len];
    accumulate_gram_upper(mat, dim, &mut gram);

    let mut worst = (0.0f64, 0usize, 0usize);
    for i in 0..dim {
        for j in i..dim {
            let mut dot = gram[i * dim + j];
            if i == j {
                dot.re -= 1.0;
            }
            let deviation = dot.norm();
            if deviation > worst.0 {
                worst = (deviation, i, j);
            }
        }
    }
    if worst.0 > UNITARY_EPS {
        return Err(invalid(format!(
            "matrix is not unitary: U^dagger U differs from the identity by {:.3e} at ({}, {}), \
             above the {UNITARY_EPS:e} tolerance",
            worst.0, worst.1, worst.2
        )));
    }
    Ok(())
}

/// Reject a 2x2 matrix whose entries are non-finite or not unitary within `UNITARY_EPS`.
pub(super) fn check_unitary_2x2(mat: &[[Complex64; 2]; 2]) -> crate::error::Result<()> {
    let flat = [mat[0][0], mat[0][1], mat[1][0], mat[1][1]];
    check_unitary_matrix(&flat, 1)
}

/// Reject any non-finite angle or matrix entry carried by `gate`.
///
/// Leaves unitarity unchecked on internal fused variants (`Gate::Fused`, `Gate::Fused2q`,
/// `Gate::MultiFused`, `Gate::Multi2q`) so existing internal kernel tests can pass arbitrary
/// finite matrices.
pub(super) fn validate_gate_parameters(gate: &Gate) -> crate::error::Result<()> {
    use crate::error::PrismError;

    let bad_angle = |name: &str, angle: f64| PrismError::InvalidParameter {
        message: format!("gate `{name}` angle must be finite, got {angle}"),
    };
    let bad_entry = |name: &str| PrismError::InvalidParameter {
        message: format!("gate `{name}` contains a non-finite matrix or phase entry"),
    };
    let check_2x2 = |name: &str, mat: &[[Complex64; 2]; 2]| {
        if mat.iter().flatten().all(|c| c.is_finite()) {
            Ok(())
        } else {
            Err(bad_entry(name))
        }
    };
    let check_4x4 = |name: &str, mat: &[[Complex64; 4]; 4]| {
        if mat.iter().flatten().all(|c| c.is_finite()) {
            Ok(())
        } else {
            Err(bad_entry(name))
        }
    };

    match gate {
        Gate::Rx(a) | Gate::Ry(a) | Gate::Rz(a) | Gate::P(a) | Gate::Rzz(a) => {
            if !a.is_finite() {
                return Err(bad_angle(gate.name(), *a));
            }
        }
        Gate::Cu(mat) => check_2x2(gate.name(), mat)?,
        Gate::Mcu(data) => check_2x2(gate.name(), &data.mat)?,
        Gate::Fused(mat) => check_2x2(gate.name(), mat)?,
        Gate::Fused2q(mat) => check_4x4(gate.name(), mat)?,
        Gate::BatchPhase(data) => {
            if !data.phases.iter().all(|(_, p)| p.is_finite()) {
                return Err(bad_entry(gate.name()));
            }
        }
        Gate::BatchRzz(data) => {
            if let Some(&(_, _, a)) = data.edges.iter().find(|(_, _, a)| !a.is_finite()) {
                return Err(bad_angle(gate.name(), a));
            }
        }
        Gate::DiagonalBatch(data) => {
            let finite = data.entries.iter().all(|entry| match *entry {
                DiagEntry::Phase1q { d0, d1, .. } => d0.is_finite() && d1.is_finite(),
                DiagEntry::Phase2q { phase, .. } => phase.is_finite(),
                DiagEntry::Parity2q { same, diff, .. } => same.is_finite() && diff.is_finite(),
            });
            if !finite {
                return Err(bad_entry(gate.name()));
            }
        }
        Gate::MultiFused(data) => {
            for (_, mat) in &data.gates {
                check_2x2(gate.name(), mat)?;
            }
        }
        Gate::Multi2q(data) => {
            for (_, _, mat) in &data.gates {
                check_4x4(gate.name(), mat)?;
            }
        }
        Gate::PauliRot(data) => {
            if !data.theta.is_finite() {
                return Err(bad_angle(gate.name(), data.theta));
            }
        }
        Gate::MultiPauliRot(data) => {
            if let Some(&(_, _, a)) = data.rotations.iter().find(|(_, _, a)| !a.is_finite()) {
                return Err(bad_angle(gate.name(), a));
            }
        }
        Gate::Unitary(data) => {
            if !data.mat.iter().all(|c| c.is_finite()) {
                return Err(bad_entry(gate.name()));
            }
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
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::QftBlock { .. } => {}
    }
    Ok(())
}

/// The trailing 2x2 block of `mat` when everything outside it is the identity,
/// which is the `Mcu` shape with every other qubit a control.
pub(super) fn controlled_block(
    mat: &[Complex64],
    num_qubits: usize,
) -> Option<[[Complex64; 2]; 2]> {
    let dim = 1usize << num_qubits;
    let split = dim - 2;
    for row in 0..dim {
        for column in 0..dim {
            if row >= split && column >= split {
                continue;
            }
            let expected = if row == column { 1.0 } else { 0.0 };
            if (mat[row * dim + column] - Complex64::new(expected, 0.0)).norm() >= IDENTITY_EPS {
                return None;
            }
        }
    }
    Some([
        [mat[split * dim + split], mat[split * dim + split + 1]],
        [
            mat[(split + 1) * dim + split],
            mat[(split + 1) * dim + split + 1],
        ],
    ])
}

#[inline]
fn count_unique_qubits<I: IntoIterator<Item = usize>>(iter: I) -> usize {
    let mut seen: SmallVec<[usize; 8]> = SmallVec::new();
    for q in iter {
        if !seen.contains(&q) {
            seen.push(q);
        }
    }
    seen.len()
}

#[inline]
pub(super) fn push_unique_qubit(seen: &mut SmallVec<[usize; 8]>, qubit: usize) {
    if !seen.contains(&qubit) {
        seen.push(qubit);
    }
}

pub(super) fn gate_num_qubits(gate: &Gate) -> usize {
    match gate {
        Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => 2,
        Gate::Mcu(data) => data.num_controls as usize + 1,
        Gate::BatchPhase(data) => 1 + data.phases.len(),
        Gate::QftBlock { num, .. } => *num as usize,
        Gate::BatchRzz(data) => {
            count_unique_qubits(data.edges.iter().flat_map(|&(q0, q1, _)| [q0, q1]))
        }
        Gate::DiagonalBatch(data) => count_unique_diag_qubits(&data.entries),
        Gate::PauliRot(data) => data.axes.len(),
        Gate::MultiPauliRot(data) => data.support().count_ones() as usize,
        Gate::Unitary(data) => data.num_qubits(),
        Gate::MultiFused(data) => data.gates.len(),
        Gate::Multi2q(data) => {
            count_unique_qubits(data.gates.iter().flat_map(|&(q0, q1, _)| [q0, q1]))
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
        | Gate::Fused(_) => 1,
    }
}

pub(super) fn validate_gate_targets(
    gate: &Gate,
    targets: &[usize],
    num_qubits: usize,
) -> crate::error::Result<()> {
    use crate::error::PrismError;

    let expected = gate.num_qubits();
    if targets.len() != expected {
        return Err(PrismError::GateArity {
            gate: gate.name().into(),
            expected,
            got: targets.len(),
        });
    }
    if targets.is_empty() {
        return Err(PrismError::InvalidParameter {
            message: format!("gate `{}` has no targets", gate.name()),
        });
    }
    for (i, &q) in targets.iter().enumerate() {
        if q >= num_qubits {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: num_qubits,
            });
        }
        if targets[..i].contains(&q) {
            return Err(PrismError::InvalidParameter {
                message: format!("qubit {q} named twice"),
            });
        }
    }
    let pair = |a, b| a != b && targets.contains(&a) && targets.contains(&b);
    let agrees = match gate {
        Gate::BatchPhase(data) => targets[1..]
            .iter()
            .all(|q| data.phases.iter().any(|(p, _)| p == q)),
        Gate::BatchRzz(data) => data.edges.iter().all(|&(a, b, _)| pair(a, b)),
        Gate::DiagonalBatch(data) => data.entries.iter().all(|entry| match *entry {
            DiagEntry::Phase1q { qubit, .. } => targets.contains(&qubit),
            DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => pair(q0, q1),
        }),
        Gate::MultiFused(data) => data.gates.iter().all(|(q, _)| targets.contains(q)),
        Gate::Multi2q(data) => data.gates.iter().all(|(a, b, _)| pair(*a, *b)),
        Gate::MultiPauliRot(data) => {
            let mask = data.support();
            targets
                .iter()
                .all(|&q| q < usize::BITS as usize && (mask >> q) & 1 != 0)
        }
        Gate::QftBlock { start, num, .. } => {
            *num != 0
                && targets
                    .iter()
                    .copied()
                    .eq(usize::from(*start)..usize::from(*start) + usize::from(*num))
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
        | Gate::Rzz(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::Fused(_)
        | Gate::Fused2q(_)
        | Gate::PauliRot(_)
        | Gate::Unitary(_) => true,
    };
    if !agrees {
        return Err(PrismError::InvalidParameter {
            message: format!("gate `{}` payload disagrees with its targets", gate.name()),
        });
    }
    Ok(())
}
