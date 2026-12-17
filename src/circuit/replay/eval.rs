//! Matrix evaluation, caching, and write-back for fusion replay.

use std::ops::Range;

use num_complex::Complex64;

use super::super::fusion::is_identity;
use super::super::parameter::angle_of;
use super::super::{Circuit, Instruction};
use crate::gates::{
    DiagEntry, Gate, is_diagonal_2x2, is_diagonal_4x4, kron_2x2, mat_mul_2x2, mat_mul_4x4,
    swap_qubit_order_4x4,
};

use super::*;

pub(super) fn cached_product_2x2(
    pool: &[Step],
    bound: &Circuit,
    sr: &StepRange,
    mat2: Option<&mut [Option<[[Complex64; 2]; 2]>]>,
    mat4: Option<&mut [Option<[[Complex64; 4]; 4]>]>,
) -> [[Complex64; 2]; 2] {
    if let (Some(slot), Some(cache)) = (sr.slot, mat2.as_deref())
        && let Some(cached) = cache[slot as usize]
    {
        return cached;
    }
    let mat = product_2x2(pool, bound, sr.range.clone(), mat4);
    if let (Some(slot), Some(cache)) = (sr.slot, mat2) {
        cache[slot as usize] = Some(mat);
    }
    mat
}

pub(super) fn cached_product_4x4(
    pool: &[Step],
    bound: &Circuit,
    range: Range<u32>,
    slot: Option<u32>,
    mut mat4: Option<&mut [Option<[[Complex64; 4]; 4]>]>,
) -> [[Complex64; 4]; 4] {
    if let (Some(slot), Some(cache)) = (slot, mat4.as_deref())
        && let Some(cached) = cache[slot as usize]
    {
        return cached;
    }
    let mat = product_4x4(pool, bound, range, mat4.as_deref_mut());
    if let (Some(slot), Some(cache)) = (slot, mat4) {
        cache[slot as usize] = Some(mat);
    }
    mat
}

pub(super) fn product_2x2(
    pool: &[Step],
    bound: &Circuit,
    range: Range<u32>,
    mut mat4: Option<&mut [Option<[[Complex64; 4]; 4]>]>,
) -> [[Complex64; 2]; 2] {
    let steps = &pool[range.start as usize..range.end as usize];
    let Some((first, rest)) = steps.split_first() else {
        return Gate::Id.matrix_2x2();
    };
    let mut factor = |step: &Step| match step {
        Step::M1 { src } => gate_2x2(bound, *src),
        Step::Project {
            steps,
            part,
            high: None,
            slot,
        } => projected_1q(steps, *part, *slot, bound, mat4.as_deref_mut()),
        _ => unreachable!("2x2 recipe holds 1q steps"),
    };
    let mut acc = factor(first);
    for step in rest {
        acc = mat_mul_2x2(&factor(step), &acc);
    }
    acc
}

pub(super) fn product_4x4(
    pool: &[Step],
    bound: &Circuit,
    range: Range<u32>,
    mut mat4: Option<&mut [Option<[[Complex64; 4]; 4]>]>,
) -> [[Complex64; 4]; 4] {
    let id = Gate::Id.matrix_2x2();
    let steps = &pool[range.start as usize..range.end as usize];
    let Some((first, rest)) = steps.split_first() else {
        return kron_2x2(&id, &id);
    };
    let mut factor = |step: &Step| match step {
        Step::M1 { src } => kron_2x2(&gate_2x2(bound, *src), &id),
        Step::E1 { src, high } => {
            let m = gate_2x2(bound, *src);
            if *high {
                kron_2x2(&id, &m)
            } else {
                kron_2x2(&m, &id)
            }
        }
        Step::M2 { src, swapped } => {
            let m = gate_4x4(bound, *src);
            if *swapped {
                swap_qubit_order_4x4(&m)
            } else {
                m
            }
        }
        Step::Rzz { src } => Gate::Rzz(angle_of(&bound.instructions[*src as usize])).matrix_4x4(),
        Step::Project {
            steps,
            part: DiagPart::Phase,
            slot,
            ..
        } => {
            let m = cached_product_4x4(
                steps,
                bound,
                0..steps.len() as u32,
                *slot,
                mat4.as_deref_mut(),
            );
            let phase = m[3][3] * m[0][0] / (m[2][2] * m[1][1]);
            let mut out = kron_2x2(&id, &id);
            out[3][3] = phase;
            out
        }
        Step::Project {
            steps,
            part,
            high,
            slot,
        } => {
            let m = projected_1q(steps, *part, *slot, bound, mat4.as_deref_mut());
            if high == &Some(true) {
                kron_2x2(&id, &m)
            } else {
                kron_2x2(&m, &id)
            }
        }
    };
    let mut acc = factor(first);
    for step in rest {
        acc = mat_mul_4x4(&factor(step), &acc);
    }
    acc
}

pub(super) fn projected_1q(
    steps: &[Step],
    part: DiagPart,
    slot: Option<u32>,
    bound: &Circuit,
    mat4: Option<&mut [Option<[[Complex64; 4]; 4]>]>,
) -> [[Complex64; 2]; 2] {
    let m = cached_product_4x4(steps, bound, 0..steps.len() as u32, slot, mat4);
    let zero = Complex64::new(0.0, 0.0);
    let (d0, d1) = match part {
        DiagPart::First => (m[0][0], m[2][2]),
        DiagPart::Second => (Complex64::new(1.0, 0.0), m[1][1] / m[0][0]),
        DiagPart::Phase => unreachable!("phase projection is two-qubit"),
    };
    [[d0, zero], [zero, d1]]
}

pub(super) fn gate_2x2(circuit: &Circuit, src: u32) -> [[Complex64; 2]; 2] {
    match &circuit.instructions[src as usize] {
        Instruction::Gate { gate, .. } => gate.matrix_2x2(),
        _ => unreachable!("recipe step names a gate instruction"),
    }
}

pub(super) fn gate_4x4(circuit: &Circuit, src: u32) -> [[Complex64; 4]; 4] {
    match &circuit.instructions[src as usize] {
        Instruction::Gate { gate, .. } => gate.matrix_4x4(),
        _ => unreachable!("recipe step names a gate instruction"),
    }
}

/// True when `mat` still fuses the way capture recorded: not the identity, not
/// a named gate, and diagonal exactly as the captured block was.
pub(super) fn matrix_2x2_still_fuses(mat: &[[Complex64; 2]; 2], diagonal: bool) -> bool {
    !is_identity(mat)
        && is_diagonal_2x2(mat) == diagonal
        && (!could_be_named(mat) || Gate::recognize_matrix(mat).is_none())
}

/// Necessary condition for [`Gate::recognize_matrix`] to match: every candidate
/// it scans has `|m[0][0]|^2` in {0, 1/2, 1}. A generic binding fails this and
/// skips the scan.
#[inline]
pub(super) fn could_be_named(mat: &[[Complex64; 2]; 2]) -> bool {
    const EPS: f64 = 1e-8;
    let a = mat[0][0].norm_sqr();
    a < EPS || (a - 0.5).abs() < EPS || (a - 1.0).abs() < EPS
}

pub(super) fn write_2x2(
    inst: &mut Instruction,
    entry: usize,
    mat: [[Complex64; 2]; 2],
    diagonal: bool,
) -> bool {
    let Instruction::Gate { gate, .. } = inst else {
        return false;
    };
    if let Gate::DiagonalBatch(data) = gate {
        if !is_diagonal_2x2(&mat) {
            return false;
        }
        let DiagEntry::Phase1q { d0, d1, .. } = &mut data.entries[entry] else {
            return false;
        };
        *d0 = mat[0][0];
        *d1 = mat[1][1];
        return true;
    }
    if !matrix_2x2_still_fuses(&mat, diagonal) {
        return false;
    }
    match gate {
        Gate::Fused(b) => {
            **b = mat;
            true
        }
        Gate::MultiFused(d) => match d.gates.get_mut(entry) {
            Some(slot) => {
                slot.1 = mat;
                true
            }
            None => false,
        },
        _ => false,
    }
}

pub(super) fn is_phase_pair(mat: &[[Complex64; 4]; 4]) -> bool {
    let one = Complex64::new(1.0, 0.0);
    is_diagonal_4x4(mat)
        && (0..3).all(|i| (mat[i][i] - one).norm() < crate::gates::IDENTITY_EPS)
        && (mat[3][3].norm() - 1.0).abs() < crate::gates::IDENTITY_EPS
}

pub(super) fn write_diagonal_pair(
    inst: &mut Instruction,
    entry: usize,
    mat: [[Complex64; 4]; 4],
    parity: bool,
) -> bool {
    if !is_diagonal_4x4(&mat) {
        return false;
    }
    let equal = |a: Complex64, b: Complex64| (a - b).norm() < crate::gates::IDENTITY_EPS;
    if parity {
        if !equal(mat[0][0], mat[3][3]) || !equal(mat[1][1], mat[2][2]) {
            return false;
        }
    } else if !is_phase_pair(&mat) {
        return false;
    }
    let Instruction::Gate { gate, .. } = inst else {
        return false;
    };
    match gate {
        Gate::DiagonalBatch(data) => match &mut data.entries[entry] {
            DiagEntry::Phase2q { phase, .. } if !parity => *phase = mat[3][3],
            DiagEntry::Parity2q { same, diff, .. } if parity => {
                *same = mat[0][0];
                *diff = mat[1][1];
            }
            _ => return false,
        },
        Gate::BatchPhase(data) if !parity => data.phases[entry].1 = mat[3][3],
        Gate::Cu(m) if !parity => m[1][1] = mat[3][3],
        _ => return false,
    }
    true
}

pub(super) fn write_4x4(
    inst: &mut Instruction,
    entry: usize,
    mat: [[Complex64; 4]; 4],
    diagonal: bool,
) -> bool {
    let Instruction::Gate { gate, .. } = inst else {
        return false;
    };
    if is_diagonal_4x4(&mat) != diagonal {
        return false;
    }
    match gate {
        Gate::Fused2q(b) => {
            **b = mat;
            true
        }
        Gate::Multi2q(d) => match d.gates.get_mut(entry) {
            Some(slot) => {
                slot.2 = mat;
                true
            }
            None => false,
        },
        _ => false,
    }
}

pub(crate) fn write_angle(inst: &mut Instruction, entry: usize, theta: f64) -> bool {
    let Instruction::Gate { gate, .. } = inst else {
        return false;
    };
    if let Some(angle) = gate.angle_mut() {
        *angle = theta;
        return true;
    }
    match gate {
        Gate::BatchRzz(d) => match d.edges.get_mut(entry) {
            Some(edge) => {
                edge.2 = theta;
                true
            }
            None => false,
        },
        Gate::MultiPauliRot(d) => match d.rotations.get_mut(entry) {
            Some(rotation) => {
                rotation.2 = theta;
                true
            }
            None => false,
        },
        _ => false,
    }
}
