//! Computational-basis pinned-qubit tracking for skipping provably zero subcubes.
//!
//! Tracks qubits whose bit value is identical across every non-zero amplitude in the
//! statevector (`(idx & mask) == val`). Any subcube or GPU tile whose fixed outer bits
//! disagree with `(mask, val)` is guaranteed to be all zeros and can be skipped without
//! gathering from memory or launching compute.

use smallvec::SmallVec;

use crate::gates::{Gate, is_diagonal_2x2, is_diagonal_4x4};
use crate::pauli::PauliAxis;

/// Mask of qubits currently pinned to known computational-basis bit values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PinnedBasis {
    mask: u64,
    val: u64,
    enabled: bool,
}

#[inline(always)]
fn mask_below(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

impl PinnedBasis {
    /// Initial `|0...0>` state on `n` qubits: every qubit below `min(n, 64)` is pinned to `0`.
    #[inline(always)]
    pub(crate) fn all_zero(n: usize) -> Self {
        Self {
            mask: mask_below(n),
            val: 0,
            enabled: true,
        }
    }

    /// Clear all pinned knowledge (conservative fallback after arbitrary state mutation).
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.mask = 0;
        self.val = 0;
    }

    /// Permanently disable pinned tracking until the next `init` (for shard or density-matrix
    /// wrappers that mutate the backing buffer directly).
    #[inline(always)]
    pub(crate) fn disable(&mut self) {
        self.mask = 0;
        self.val = 0;
        self.enabled = false;
    }

    #[inline(always)]
    pub(crate) fn is_empty(self) -> bool {
        self.mask == 0
    }

    #[cfg(feature = "gpu")]
    #[inline(always)]
    pub(crate) fn raw_parts_mut(&mut self) -> (&mut u64, &mut u64) {
        (&mut self.mask, &mut self.val)
    }

    /// Release every qubit in `moved` from the pinned set.
    #[inline(always)]
    pub(crate) fn unpin(&mut self, moved: u64) {
        self.mask &= !moved;
        self.val &= self.mask;
    }

    /// Pin `qubit` to `outcome` after a projective measurement, postselection, or reset.
    #[inline(always)]
    pub(crate) fn pin(&mut self, qubit: usize, outcome: bool) {
        if self.enabled && qubit < 64 {
            let bit = 1u64 << qubit;
            self.mask |= bit;
            if outcome {
                self.val |= bit;
            } else {
                self.val &= !bit;
            }
        }
    }

    /// True when `control` is pinned to `|0>`, making `Cx(control, _)` an exact no-op.
    #[inline(always)]
    pub(crate) fn is_pinned_zero(self, qubit: usize) -> bool {
        qubit < 64 && ((self.mask >> qubit) & 1) != 0 && ((self.val >> qubit) & 1) == 0
    }

    /// True when a flat contiguous tile starting at `tile_base` (aligned to `2^tile_bits`)
    /// agrees with all pinned bits above `tile_bits`.
    #[inline(always)]
    pub(crate) fn matches_flat_tile(self, tile_base: usize, tile_bits: usize) -> bool {
        if self.mask == 0 || tile_bits >= 64 {
            return true;
        }
        let outer = self.mask & !mask_below(tile_bits);
        ((tile_base as u64) & outer) == (self.val & outer)
    }

    /// Partition `rest` (outer qubits outside a subcube tile) into the unpinned qubits
    /// that must be iterated and the constant `fixed_base` bitmask contributed by pinned
    /// outer qubits.
    #[inline]
    pub(crate) fn filter_rest(self, rest: &[usize]) -> (SmallVec<[usize; 24]>, usize) {
        let mut active = SmallVec::with_capacity(rest.len());
        let mut fixed_base = 0usize;
        for &q in rest {
            if q < 64 && ((self.mask >> q) & 1) != 0 {
                if ((self.val >> q) & 1) != 0 {
                    fixed_base |= 1usize << q;
                }
            } else {
                active.push(q);
            }
        }
        (active, fixed_base)
    }
}

/// Bitmask of qubits that `gate` on `targets` may move between `|0>` and `|1>`.
pub(crate) fn gate_moved_mask(gate: &Gate, targets: &[usize]) -> u64 {
    let bit = |q: usize| if q < 64 { 1u64 << q } else { 0 };
    match gate {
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
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_) => 0,
        Gate::X | Gate::Y | Gate::H | Gate::SX | Gate::SXdg | Gate::Rx(_) | Gate::Ry(_) => {
            bit(targets[0])
        }
        Gate::Fused(m) => {
            if is_diagonal_2x2(m) {
                0
            } else {
                bit(targets[0])
            }
        }
        Gate::Cx => bit(targets[1]),
        Gate::Swap => bit(targets[0]) | bit(targets[1]),
        Gate::Cu(m) => {
            if is_diagonal_2x2(m) {
                0
            } else {
                bit(targets[1])
            }
        }
        Gate::Mcu(data) => {
            if is_diagonal_2x2(&data.mat) {
                0
            } else {
                bit(targets[data.num_controls as usize])
            }
        }
        Gate::Fused2q(m) => {
            if is_diagonal_4x4(m) {
                0
            } else {
                bit(targets[0]) | bit(targets[1])
            }
        }
        Gate::MultiFused(data) => {
            if data.all_diagonal {
                0
            } else {
                data.gates.iter().fold(0u64, |acc, &(q, ref m)| {
                    if is_diagonal_2x2(m) {
                        acc
                    } else {
                        acc | bit(q)
                    }
                })
            }
        }
        Gate::Multi2q(data) => data.gates().iter().fold(0u64, |acc, &(a, b, ref m)| {
            if is_diagonal_4x4(m) {
                acc
            } else {
                acc | bit(a) | bit(b)
            }
        }),
        Gate::PauliRot(data) => targets
            .iter()
            .zip(data.axes())
            .fold(0u64, |acc, (&q, &axis)| {
                if matches!(axis, PauliAxis::Z) {
                    acc
                } else {
                    acc | bit(q)
                }
            }),
        Gate::MultiPauliRot(data) => data
            .rotations()
            .iter()
            .fold(0u64, |acc, &(xmask, _, _)| acc | xmask as u64),
        Gate::QftBlock { start, num, .. } => {
            let mut m = 0u64;
            for q in (*start as usize)..(*start as usize + *num as usize) {
                m |= bit(q);
            }
            m
        }
        Gate::Unitary(_) => targets.iter().fold(0u64, |acc, &q| acc | bit(q)),
    }
}

impl super::StatevectorBackend {
    /// Initialize an unpinned `|0...0>` buffer for callers (such as the density-matrix
    /// backend) that write directly into the backing storage.
    pub(crate) fn init_unpinned(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> crate::error::Result<()> {
        use crate::backend::Backend;
        self.init(num_qubits, num_classical_bits)?;
        self.pinned.disable();
        Ok(())
    }

    #[inline(always)]
    pub(super) fn finish_collapse(&mut self, qubit: usize, outcome: bool, inv_norm: f64) {
        self.pending_norm *= inv_norm;
        if self.pending_norm > super::MAX_PENDING_NORM {
            self.fold_pending_norm();
        }
        self.pinned.pin(qubit, outcome);
    }
}
