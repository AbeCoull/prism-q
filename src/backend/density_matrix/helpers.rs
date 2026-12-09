//! Matrix conjugation, tiling, and ket-register lifting helpers for [`DensityMatrixBackend`].

use std::borrow::Cow;

use num_complex::Complex64;

use crate::backend::statevector::kernels;
use crate::backend::{insert_zero_bit, simd};
#[cfg(feature = "gpu")]
use crate::error::Result;
use crate::gates::{DiagEntry, Gate, McuData};
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;

/// Collapse one tile of `rho` onto the `outcome` subspace of the qubit whose
/// row and column bits in the buffer index are `rmask` and `cmask`, scaling the
/// survivors by `scale`. `base` is the tile's buffer index, and the tile must
/// not straddle `rmask`, so one test fixes its row class: a tile on the
/// eliminated row is a contiguous zero fill, and only the surviving row pays a
/// per-entry column test.
pub(super) fn project_tile(
    tile: &mut [Complex64],
    base: usize,
    rmask: usize,
    cmask: usize,
    outcome: bool,
    scale: Complex64,
) {
    if ((base & rmask) != 0) != outcome {
        simd::zero_slice(tile);
        return;
    }
    let zero = Complex64::new(0.0, 0.0);
    for (j, amp) in tile.iter_mut().enumerate() {
        *amp = if (((base + j) & cmask) != 0) == outcome {
            *amp * scale
        } else {
            zero
        };
    }
}

/// Fold the row-set half of one `2 * rmask` block of `rho` onto the row-clear
/// half, then clear it. `r0` and `r1` are the two halves, or matching sub-tiles
/// of them, and `cmask` is the qubit's column bit.
pub(super) fn reset_fold_pair(r0: &mut [Complex64], r1: &mut [Complex64], cmask: usize) {
    let zero = Complex64::new(0.0, 0.0);
    for (j, amp) in r0.iter_mut().enumerate() {
        *amp = if j & cmask == 0 {
            *amp + r1[j | cmask]
        } else {
            zero
        };
    }
    simd::zero_slice(r1);
}

/// Tile size for a parallel sweep over `rho` whose body reads the qubit's row
/// class from the tile's own base index. Both `rmask` and `2 * cmask` are powers
/// of two and `rmask >= 2 * cmask`, so the result is a multiple of the column run
/// that divides `rmask`: a tile can never straddle the row bit.
#[cfg(feature = "parallel")]
pub(super) fn row_aligned_tile(cmask: usize, rmask: usize) -> usize {
    (cmask << 1).max(crate::backend::MIN_PAR_ELEMS).min(rmask)
}

/// Base buffer index of block `m`, expanding the four block bit positions out
/// of the compacted index. `positions` must be ascending.
#[inline(always)]
pub(super) fn block_base(m: usize, positions: &[usize; 4]) -> usize {
    let mut base = m;
    for &pos in positions {
        base = insert_zero_bit(base, pos);
    }
    base
}

/// Index into the 16-entry superoperator diagonal for the amplitude at buffer
/// index `idx`: `4 * tr + tc` with `tr` read from the ket bits and `tc` from
/// the bra bits of `(q0, q1)`, matching the flat order in
/// [`DensityMatrixBackend::block_layout`].
#[inline(always)]
pub(super) fn diag_slot(idx: usize, q0: usize, q1: usize, n: usize) -> usize {
    ((idx >> (q0 + n)) & 1) << 3
        | ((idx >> (q1 + n)) & 1) << 2
        | ((idx >> q0) & 1) << 1
        | ((idx >> q1) & 1)
}

pub(super) fn conjugate_2x2(m: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [m[0][0].conj(), m[0][1].conj()],
        [m[1][0].conj(), m[1][1].conj()],
    ]
}

pub(super) fn conjugate_4x4(m: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = *m;
    for row in &mut out {
        for entry in row {
            *entry = entry.conj();
        }
    }
    out
}

/// The gate's 2x2 matrix, or `None` for anything else. `Gate::num_qubits` is
/// not a usable test here: it reports 1 for a `BatchPhase` with no phases, a
/// single-qubit `DiagonalBatch`, and `QftBlock { num: 1 }`, none of which
/// `matrix_2x2` accepts.
pub(super) fn matrix_1q(gate: &Gate) -> Option<[[Complex64; 2]; 2]> {
    match gate {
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
        | Gate::Fused(_) => Some(gate.matrix_2x2()),
        _ => None,
    }
}

/// `conj(gate)` as a native gate variant, which is what the bra register of
/// `rho -> U rho U^dagger` needs. `Cx`, `Cz`, and `Swap` are real, so they are
/// their own conjugate. `None` means the variant has no native conjugate form
/// and the caller falls back to conjugating the buffer around the gate.
pub(super) fn conjugate_gate(gate: &Gate) -> Option<Gate> {
    match gate {
        Gate::Cx | Gate::Cz | Gate::Swap => Some(gate.clone()),
        Gate::Rzz(theta) => Some(Gate::Rzz(-*theta)),
        Gate::Fused2q(mat) => Some(Gate::Fused2q(Box::new(conjugate_4x4(mat)))),
        Gate::Cu(mat) => Some(Gate::Cu(Box::new(conjugate_2x2(mat)))),
        Gate::Mcu(data) => Some(Gate::Mcu(Box::new(McuData {
            mat: conjugate_2x2(&data.mat),
            num_controls: data.num_controls,
        }))),
        Gate::Unitary(data) => Some(Gate::Unitary(Box::new(data.conjugated()))),
        _ => None,
    }
}

/// The batch payload as a flat [`DiagEntry`] list, or `None` for a gate that is
/// not a diagonal batch. `BatchPhase` keeps its shared control in the
/// instruction targets rather than in the payload, so it arrives separately.
pub(super) fn diagonal_batch_entries(gate: &Gate, targets: &[usize]) -> Option<Vec<DiagEntry>> {
    match gate {
        Gate::BatchPhase(data) => Some(
            data.phases
                .iter()
                .map(|&(target, phase)| DiagEntry::Phase2q {
                    q0: targets[0],
                    q1: target,
                    phase,
                })
                .collect(),
        ),
        Gate::BatchRzz(data) => Some(
            data.edges
                .iter()
                .map(|&(q0, q1, theta)| DiagEntry::Parity2q {
                    q0,
                    q1,
                    same: Complex64::from_polar(1.0, -theta / 2.0),
                    diff: Complex64::from_polar(1.0, theta / 2.0),
                })
                .collect(),
        ),
        Gate::DiagonalBatch(data) => Some(data.entries.clone()),
        _ => None,
    }
}

/// `gates` cut into the runs [`kernels::multi_2q_ordered_prefix`] allows, in order.
pub(super) fn ordered_runs(
    gates: &[(usize, usize, [[Complex64; 4]; 4])],
    num_qubits: usize,
) -> impl Iterator<Item = &[(usize, usize, [[Complex64; 4]; 4])]> {
    let mut rest = gates;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (run, tail) = rest.split_at(kernels::multi_2q_ordered_prefix(rest, num_qubits));
        rest = tail;
        Some(run)
    })
}

/// The gate with every qubit index stored inside its payload shifted onto the
/// ket register. Offsetting the instruction targets is not enough for
/// `QftBlock`, whose whole range lives in the variant. Borrows the gate when it
/// carries no such index.
///
/// `MultiFused` and `Multi2q` are absent: [`DensityMatrixBackend::apply_unitary`]
/// shifts their constituents itself. The diagonal batches are absent because
/// [`DensityMatrixBackend::apply_diagonal_sandwich`] takes them before the
/// two-product route is reached.
pub(super) fn ket_register_gate(gate: &Gate, n: usize) -> Cow<'_, Gate> {
    match gate {
        Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } => Cow::Owned(Gate::QftBlock {
            start: start + n as u8,
            num: *num,
            inverse: *inverse,
            swaps: *swaps,
            big_endian: *big_endian,
        }),
        _ => Cow::Borrowed(gate),
    }
}

/// Reject a mixture the device cannot hold before anything is allocated: the
/// `4^n` buffer at 16 bytes per entry plus the `2^n` diagonal scratch.
#[cfg(feature = "gpu")]
pub(super) fn check_device_budget(context: &GpuContext, num_qubits: usize) -> Result<()> {
    let needed = (2 * num_qubits < usize::BITS as usize - 4)
        .then(|| (1usize << (2 * num_qubits)) * 16 + (1usize << num_qubits) * 8);
    context.require_device_bytes(
        "density_matrix-gpu",
        format!("the 4^n mixture of a {num_qubits}-qubit circuit on the device"),
        needed,
    )
}

/// The channel entry points are infallible by signature, so a device launch
/// that fails under one has nowhere to report and stops the run instead.
#[cfg(feature = "gpu")]
pub(super) fn launched<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|e| panic!("density-matrix device kernel failed: {e}"))
}
