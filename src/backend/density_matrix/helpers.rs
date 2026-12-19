//! Matrix conjugation, tiling, and ket-register lifting helpers for [`DensityMatrixBackend`].

use std::borrow::Cow;

use num_complex::Complex64;

use crate::backend::statevector::kernels;
use crate::backend::{insert_zero_bit, simd};
#[cfg(feature = "gpu")]
use crate::error::Result;
use crate::gates::{DiagEntry, Gate, McuData, MultiPauliRotData, PauliRotData};
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
use crate::pauli::PauliAxis;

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

/// Bit positions, 16-entry flat offsets, and block count for two-qubit channel sweeps.
pub(super) fn block_layout_for(n: usize, q0: usize, q1: usize) -> ([usize; 4], [usize; 16], usize) {
    assert!(
        q0 != q1 && q0 < n && q1 < n,
        "two-qubit channel on ({q0}, {q1}) needs distinct targets inside the {n}-qubit register"
    );
    let mut positions = [q0, q1, q0 + n, q1 + n];
    positions.sort_unstable();

    let mut flats = [0usize; 16];
    for tr in 0..4 {
        for tc in 0..4 {
            flats[4 * tr + tc] = (if tr & 2 != 0 { 1usize << (q0 + n) } else { 0 })
                | (if tr & 1 != 0 { 1usize << (q1 + n) } else { 0 })
                | (if tc & 2 != 0 { 1usize << q0 } else { 0 })
                | (if tc & 1 != 0 { 1usize << q1 } else { 0 });
        }
    }

    let d = 1usize << n;
    (positions, flats, (d * d) >> 4)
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
/// their own conjugate. `PauliRot` and `MultiPauliRot` conjugate by negating
/// the rotation angle when the Y factor count is even and preserving it when
/// odd (`conj(P) = (-1)^(#Y) P`). A `QftBlock` with `swaps` (or at most one
/// qubit) is complex symmetric and unitary, so `conj(F) = F^dagger` flips
/// `inverse`; a swap-free block of two or more qubits is not symmetric and
/// falls back to buffer conjugation. `None` means the variant has no native
/// conjugate form and the caller falls back to conjugating the buffer around
/// the gate.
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
        Gate::PauliRot(data) => {
            let num_y = data
                .axes
                .iter()
                .filter(|axis| matches!(axis, PauliAxis::Y))
                .count();
            let theta = if num_y.is_multiple_of(2) {
                -data.theta
            } else {
                data.theta
            };
            Some(Gate::PauliRot(Box::new(PauliRotData {
                axes: data.axes.clone(),
                theta,
            })))
        }
        Gate::MultiPauliRot(data) => Some(Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: data
                .rotations
                .iter()
                .map(|&(xm, zm, theta)| {
                    let conj_theta = if (xm & zm).count_ones().is_multiple_of(2) {
                        -theta
                    } else {
                        theta
                    };
                    (xm, zm, conj_theta)
                })
                .collect(),
        }))),
        Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } if *swaps || *num <= 1 => Some(Gate::QftBlock {
            start: *start,
            num: *num,
            inverse: !*inverse,
            swaps: *swaps,
            big_endian: *big_endian,
        }),
        Gate::Unitary(data) => Some(Gate::Unitary(Box::new(data.conjugated()))),
        _ => None,
    }
}

/// Borrow or materialize the batch payload as a flat [`DiagEntry`] slice,
/// reusing `scratch` for `BatchPhase` and `BatchRzz` and borrowing
/// `DiagonalBatch` directly without cloning. Returns `None` for non-diagonal
/// batch variants.
pub(super) fn diagonal_batch_entries<'a>(
    gate: &'a Gate,
    targets: &[usize],
    scratch: &'a mut Vec<DiagEntry>,
) -> Option<&'a [DiagEntry]> {
    match gate {
        Gate::BatchPhase(data) => {
            scratch.clear();
            scratch.extend(
                data.phases
                    .iter()
                    .map(|&(target, phase)| DiagEntry::Phase2q {
                        q0: targets[0],
                        q1: target,
                        phase,
                    }),
            );
            Some(scratch.as_slice())
        }
        Gate::BatchRzz(data) => {
            scratch.clear();
            scratch.extend(data.edges.iter().map(|&(q0, q1, theta)| {
                let (sin_h, cos_h) = (theta / 2.0).sin_cos();
                DiagEntry::Parity2q {
                    q0,
                    q1,
                    same: Complex64::new(cos_h, -sin_h),
                    diff: Complex64::new(cos_h, sin_h),
                }
            }));
            Some(scratch.as_slice())
        }
        Gate::DiagonalBatch(data) => Some(data.entries.as_slice()),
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
        Gate::MultiPauliRot(data) => Cow::Owned(Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: data
                .rotations
                .iter()
                .map(|&(xm, zm, theta)| (xm << n, zm << n, theta))
                .collect(),
        }))),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::backend::density_matrix::{CONJUGATE_BUFFER_CALLS, DensityMatrixBackend};
    use crate::backend::statevector::StatevectorBackend;
    use crate::circuit::Circuit;
    use crate::gates::{DiagonalBatchData, pauli_rot_masks};

    fn assert_dm_matches_sv(circuit: &Circuit) {
        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let psi = sv.state_vector();

        let mut dm = DensityMatrixBackend::new(42);
        dm.init(circuit.num_qubits, 0).unwrap();
        dm.apply_instructions(&circuit.instructions).unwrap();
        let rho = dm.density_matrix().unwrap();
        let dim = 1usize << circuit.num_qubits;

        for r in 0..dim {
            for c in 0..dim {
                let expected = psi[r] * psi[c].conj();
                let got = rho[r * dim + c];
                assert!(
                    (got - expected).norm() < 1e-11,
                    "rho[{r},{c}] mismatch: got {got:?}, expected {expected:?}"
                );
            }
        }
    }

    fn prep_non_basis_3q() -> Circuit {
        let mut c = Circuit::new(3, 0);
        c.add_gate(Gate::Ry(0.7), &[0]);
        c.add_gate(Gate::Rx(1.1), &[1]);
        c.add_gate(Gate::Rz(0.4), &[1]);
        c.add_gate(Gate::H, &[2]);
        c.add_gate(Gate::T, &[2]);
        c.add_gate(Gate::Cx, &[0, 1]);
        c.add_gate(Gate::Cz, &[1, 2]);
        c
    }

    #[test]
    fn conjugate_pauli_rot_and_multi_pauli_rot_skip_buffer_conjugation() {
        let cases: &[(&[PauliAxis], &[usize], f64)] = &[
            (&[PauliAxis::X, PauliAxis::X], &[0, 1], 0.37),
            (&[PauliAxis::Y, PauliAxis::Y], &[0, 2], 0.53),
            (&[PauliAxis::X, PauliAxis::Y], &[0, 1], 0.61),
            (&[PauliAxis::Z, PauliAxis::Y], &[1, 2], -0.42),
            (
                &[PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
                &[0, 1, 2],
                0.29,
            ),
            (
                &[PauliAxis::X, PauliAxis::Y, PauliAxis::Y],
                &[0, 1, 2],
                0.44,
            ),
            (
                &[PauliAxis::Y, PauliAxis::Y, PauliAxis::Y],
                &[0, 1, 2],
                -0.33,
            ),
        ];

        for &(axes, targets, theta) in cases {
            let mut c = prep_non_basis_3q();
            c.add_gate(
                Gate::PauliRot(Box::new(PauliRotData {
                    axes: axes.into(),
                    theta,
                })),
                targets,
            );
            CONJUGATE_BUFFER_CALLS.with(|n| n.set(0));
            assert_dm_matches_sv(&c);
            assert_eq!(
                CONJUGATE_BUFFER_CALLS.with(|n| n.get()),
                0,
                "PauliRot {axes:?} must not fall back to conjugate_buffer"
            );
        }

        let mut c = prep_non_basis_3q();
        let mut rots = Vec::new();
        for &(axes, targets, theta) in cases {
            let (xm, zm, _) = pauli_rot_masks(targets, axes);
            rots.push((xm, zm, theta));
        }
        c.add_gate(
            Gate::MultiPauliRot(Box::new(MultiPauliRotData { rotations: rots })),
            &[0, 1, 2],
        );
        CONJUGATE_BUFFER_CALLS.with(|n| n.set(0));
        assert_dm_matches_sv(&c);
        assert_eq!(
            CONJUGATE_BUFFER_CALLS.with(|n| n.get()),
            0,
            "MultiPauliRot must not fall back to conjugate_buffer"
        );
    }

    #[test]
    fn conjugate_qft_block_matches_statevector_across_all_flag_combinations() {
        for swaps in [true, false] {
            for inverse in [false, true] {
                for big_endian in [false, true] {
                    let mut c = prep_non_basis_3q();
                    c.add_gate(
                        Gate::QftBlock {
                            start: 0,
                            num: 3,
                            inverse,
                            swaps,
                            big_endian,
                        },
                        &[0, 1, 2],
                    );
                    CONJUGATE_BUFFER_CALLS.with(|n| n.set(0));
                    assert_dm_matches_sv(&c);
                    let calls = CONJUGATE_BUFFER_CALLS.with(|n| n.get());
                    if swaps {
                        assert_eq!(
                            calls, 0,
                            "QftBlock(swaps=true, inverse={inverse}, big_endian={big_endian}) must skip conjugate_buffer"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn diagonal_batch_entries_borrows_without_cloning() {
        let data = Box::new(DiagonalBatchData {
            entries: vec![
                DiagEntry::Phase1q {
                    qubit: 0,
                    d0: Complex64::new(1.0, 0.0),
                    d1: Complex64::from_polar(1.0, 0.4),
                },
                DiagEntry::Phase2q {
                    q0: 0,
                    q1: 1,
                    phase: Complex64::from_polar(1.0, -0.7),
                },
                DiagEntry::Parity2q {
                    q0: 1,
                    q1: 2,
                    same: Complex64::from_polar(1.0, -0.2),
                    diff: Complex64::from_polar(1.0, 0.2),
                },
            ],
        });
        let expected_ptr = data.entries.as_ptr();
        let gate = Gate::DiagonalBatch(data);
        let mut scratch = Vec::new();
        let borrowed = diagonal_batch_entries(&gate, &[0, 1, 2], &mut scratch).unwrap();
        assert!(std::ptr::eq(borrowed.as_ptr(), expected_ptr));
        assert!(scratch.is_empty());

        let mut c = prep_non_basis_3q();
        c.add_gate(gate, &[0, 1, 2]);
        assert_dm_matches_sv(&c);
    }
}

#[cfg(any(kani, test))]
#[path = "index_proofs.rs"]
mod index_proofs;
