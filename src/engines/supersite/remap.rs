//! Patch-local qubit remapping for gates with embedded qubit indices.

use crate::error::{PrismError, Result};
use crate::gates::{DiagEntry, Gate};

pub(super) fn remap_gate_for_patch(gate: &Gate, offset: usize, patch_width: usize) -> Result<Gate> {
    let remap = |q: usize| -> Result<usize> {
        q.checked_sub(offset)
            .filter(|&local| local < patch_width)
            .ok_or_else(|| PrismError::BackendUnsupported {
                backend: "supersite".into(),
                operation: format!(
                    "cross-patch gate `{}` with embedded qubit {q} outside patch [{offset}..{})",
                    gate.name(),
                    offset + patch_width
                ),
            })
    };

    let mut local_gate = gate.clone();
    match &mut local_gate {
        Gate::QftBlock { start, num, .. } => {
            let local_start = remap(usize::from(*start))?;
            if local_start + usize::from(*num) > patch_width {
                return Err(PrismError::BackendUnsupported {
                    backend: "supersite".into(),
                    operation: format!(
                        "cross-patch gate `{}` spanning {}..{} outside patch [{offset}..{})",
                        gate.name(),
                        *start,
                        usize::from(*start) + usize::from(*num),
                        offset + patch_width
                    ),
                });
            }
            *start = local_start as u8;
        }
        Gate::BatchPhase(data) => {
            for (q, _) in &mut data.phases {
                *q = remap(*q)?;
            }
        }
        Gate::BatchRzz(data) => {
            for (q0, q1, _) in &mut data.edges {
                *q0 = remap(*q0)?;
                *q1 = remap(*q1)?;
            }
        }
        Gate::DiagonalBatch(data) => {
            for entry in &mut data.entries {
                match entry {
                    DiagEntry::Phase1q { qubit, .. } => *qubit = remap(*qubit)?,
                    DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                        *q0 = remap(*q0)?;
                        *q1 = remap(*q1)?;
                    }
                }
            }
        }
        Gate::MultiFused(data) => {
            for (q, _) in &mut data.gates {
                *q = remap(*q)?;
            }
        }
        Gate::Multi2q(data) => {
            for (q0, q1, _) in &mut data.gates {
                *q0 = remap(*q0)?;
                *q1 = remap(*q1)?;
            }
        }
        Gate::MultiPauliRot(data) => {
            let remap_mask = |mut mask: usize| -> Result<usize> {
                let mut mapped = 0usize;
                while mask != 0 {
                    let q = mask.trailing_zeros() as usize;
                    mapped |= 1usize << remap(q)?;
                    mask &= mask - 1;
                }
                Ok(mapped)
            };
            for (x, z, _) in &mut data.rotations {
                *x = remap_mask(*x)?;
                *z = remap_mask(*z)?;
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
        | Gate::Unitary(_) => {}
    }
    Ok(local_gate)
}
