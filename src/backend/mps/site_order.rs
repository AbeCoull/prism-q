//! Qubit order an [`MpsBackend`] chain starts in.

use std::ops::Range;
use std::sync::Arc;

use num_complex::Complex64;

use super::{MpsBackend, ONE, ZERO};
use crate::circuit::Instruction;
use crate::circuit::reorder::{LinearOrder1d, recover_1d_order};
use crate::gates::{Gate, cu_matrix_4x4};

/// Multiply the bond bound of every cut in `cuts` by a gate's operator Schmidt `rank`, up
/// to the full rank of the cut, and return the widest. `None` once one passes `cap`.
pub(crate) fn grow_bond_bounds(
    bonds: &mut [usize],
    cuts: Range<usize>,
    rank: usize,
    cap: usize,
) -> Option<usize> {
    let sites = bonds.len() + 1;
    let mut widest = 1;
    for cut in cuts {
        let full = crate::limits::checked_pow2((cut + 1).min(sites - cut - 1));
        bonds[cut] = bonds[cut]
            .saturating_mul(rank)
            .min(full.unwrap_or(usize::MAX));
        widest = widest.max(bonds[cut]);
    }
    (widest <= cap).then_some(widest)
}

/// Pivot magnitude, relative to the largest entry, below which an operator Schmidt value
/// counts as zero.
const SCHMIDT_REL_EPS: f64 = 1e-12;

/// Operator Schmidt rank of `mat`, by elimination on its realigned form.
fn operator_schmidt_rank(mat: &[[Complex64; 4]; 4]) -> usize {
    let mut m = [[ZERO; 4]; 4];
    for (r, row) in mat.iter().enumerate() {
        for (c, &value) in row.iter().enumerate() {
            m[(r & 2) | (c >> 1)][((r & 1) << 1) | (c & 1)] = value;
        }
    }
    let mut floor = 0.0;
    for step in 0..4 {
        let (mut row, mut col, mut best) = (step, step, 0.0);
        for (r, entries) in m.iter().enumerate().skip(step) {
            for (c, value) in entries.iter().enumerate().skip(step) {
                if value.norm() > best {
                    (row, col, best) = (r, c, value.norm());
                }
            }
        }
        if step == 0 {
            floor = best * SCHMIDT_REL_EPS;
        }
        if best <= floor {
            return step;
        }
        m.swap(step, row);
        for entries in &mut m {
            entries.swap(step, col);
        }
        let pivot = m[step];
        for entries in m.iter_mut().skip(step + 1) {
            let factor = entries[step] / pivot[step];
            for (value, &p) in entries.iter_mut().zip(&pivot).skip(step) {
                *value -= factor * p;
            }
        }
    }
    4
}

impl MpsBackend {
    /// Start every run in `order`, for a caller that applies its circuit in pieces
    /// `apply_instructions` cannot recover the order from.
    pub(crate) fn set_site_order(&mut self, order: Arc<LinearOrder1d>) {
        self.site_order = Some(order);
    }

    pub(super) fn reset_layout(&mut self) {
        if let Some(order) = &self.site_order {
            debug_assert_eq!(order.old_to_new.len(), self.num_qubits);
            self.logical_to_site.clone_from(&order.old_to_new);
            self.site_to_logical.clone_from(&order.new_to_old);
        } else {
            self.logical_to_site = (0..self.num_qubits).collect();
            self.site_to_logical = (0..self.num_qubits).collect();
        }
    }

    /// Lay a fresh chain out in the order `instructions` recover, unless one was set.
    pub(super) fn recover_layout(&mut self, instructions: &[Instruction]) {
        if self.fresh_zero
            && self.site_order.is_none()
            && let Some(order) = recover_1d_order(self.num_qubits, instructions, None)
        {
            self.logical_to_site = order.old_to_new;
            self.site_to_logical = order.new_to_old;
        }
    }

    /// Whether applying `instructions` gate by gate to a product state in the current
    /// layout stays within the bond cap. `false` when a gate would be routed or is wider
    /// than two qubits.
    pub(super) fn dense_path_fits_cap(&self, instructions: &[Instruction]) -> bool {
        let mut bonds = vec![1usize; self.num_qubits.saturating_sub(1)];
        let mut push = |q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]| {
            let (s0, s1) = (self.site_for_logical(q0), self.site_for_logical(q1));
            if s0.abs_diff(s1) != 1 {
                return false;
            }
            let cuts = s0.min(s1)..s0.max(s1);
            grow_bond_bounds(
                &mut bonds,
                cuts,
                operator_schmidt_rank(mat),
                self.max_bond_dim,
            )
            .is_some()
        };
        instructions.iter().all(|instruction| {
            let Instruction::Gate { gate, targets } = instruction else {
                return matches!(instruction, Instruction::Barrier { .. });
            };
            match gate {
                Gate::BatchPhase(data) => data.phases.iter().all(|&(q, phase)| {
                    push(targets[0], q, &cu_matrix_4x4(&[[ONE, ZERO], [ZERO, phase]]))
                }),
                Gate::BatchRzz(data) => data
                    .edges
                    .iter()
                    .all(|&(q0, q1, theta)| push(q0, q1, &Gate::Rzz(theta).matrix_4x4())),
                Gate::DiagonalBatch(data) => data.entries.iter().all(|entry| {
                    entry
                        .as_2q_matrix()
                        .is_none_or(|(q0, q1, mat)| push(q0, q1, &mat))
                }),
                Gate::Multi2q(data) => data.gates.iter().all(|(q0, q1, mat)| push(*q0, *q1, mat)),
                Gate::Cx
                | Gate::Cz
                | Gate::Swap
                | Gate::Rzz(_)
                | Gate::Cu(_)
                | Gate::Fused2q(_) => push(targets[0], targets[1], &gate.matrix_4x4()),
                Gate::PauliRot(_) => match targets[..] {
                    [_] => true,
                    [q0, q1] => push(q0, q1, &gate.matrix_4x4()),
                    _ => false,
                },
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
                | Gate::MultiFused(_) => true,
                Gate::Mcu(_)
                | Gate::QftBlock { .. }
                | Gate::MultiPauliRot(_)
                | Gate::Unitary(_) => false,
            }
        })
    }
}
