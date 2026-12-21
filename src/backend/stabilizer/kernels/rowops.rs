//! Row-level Clifford tableau operations shared by the dense stabilizer
//! backend, its SGI path, and the factored sub-tableaux.
//!
//! Rows live in a flat `xz` buffer of `2 * nw` words per row (X words then
//! Z words) with a parallel `phase` bit per row. Callers resolve a qubit to
//! a `QubitBit` once per gate; the per-row functions take the precomputed
//! coordinates so no derivation sits inside the row loop.

use super::simd::rowmul_words;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};
use std::borrow::Cow;

#[derive(Clone, Copy)]
pub(crate) struct QubitBit {
    pub word: usize,
    pub bit: usize,
    pub mask: u64,
}

impl QubitBit {
    #[inline(always)]
    pub(crate) fn of(q: usize) -> Self {
        QubitBit {
            word: q / 64,
            bit: q % 64,
            mask: 1u64 << (q % 64),
        }
    }
}

#[inline(always)]
pub(crate) fn h_row(row: &mut [u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let xw = row[a.word];
    let zw = row[nw + a.word];
    let x = xw & a.mask;
    let z = zw & a.mask;
    *phase ^= (x != 0) && (z != 0);
    row[a.word] = (xw & !a.mask) | z;
    row[nw + a.word] = (zw & !a.mask) | x;
}

#[inline(always)]
pub(crate) fn s_row(row: &mut [u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let x = row[a.word] & a.mask;
    let z = row[nw + a.word] & a.mask;
    *phase ^= (x != 0) && (z != 0);
    row[nw + a.word] ^= x;
}

#[inline(always)]
pub(crate) fn sdg_row(row: &mut [u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let x = row[a.word] & a.mask;
    row[nw + a.word] ^= x;
    let z_new = row[nw + a.word] & a.mask;
    *phase ^= (x != 0) && (z_new != 0);
}

#[inline(always)]
pub(crate) fn x_row(row: &[u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let z = row[nw + a.word] & a.mask;
    *phase ^= z != 0;
}

#[inline(always)]
pub(crate) fn y_row(row: &[u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let x = row[a.word] & a.mask;
    let z = row[nw + a.word] & a.mask;
    *phase ^= (x ^ z) != 0;
}

#[inline(always)]
pub(crate) fn z_row(row: &[u64], phase: &mut bool, _nw: usize, a: QubitBit) {
    let x = row[a.word] & a.mask;
    *phase ^= x != 0;
}

#[inline(always)]
pub(crate) fn sx_row(row: &mut [u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let x = row[a.word] & a.mask;
    let z = row[nw + a.word] & a.mask;
    *phase ^= (z != 0) && (x == 0);
    row[a.word] ^= z;
}

#[inline(always)]
pub(crate) fn sxdg_row(row: &mut [u64], phase: &mut bool, nw: usize, a: QubitBit) {
    let x = row[a.word] & a.mask;
    let z = row[nw + a.word] & a.mask;
    *phase ^= (x != 0) && (z != 0);
    row[a.word] ^= z;
}

#[inline(always)]
pub(crate) fn cx_row(row: &mut [u64], phase: &mut bool, nw: usize, c: QubitBit, t: QubitBit) {
    let xa = (row[c.word] >> c.bit) & 1;
    let za = (row[nw + c.word] >> c.bit) & 1;
    let xb = (row[t.word] >> t.bit) & 1;
    let zb = (row[nw + t.word] >> t.bit) & 1;

    *phase ^= (xa & zb & (xb ^ za ^ 1)) == 1;

    if xa == 1 {
        row[t.word] ^= t.mask;
    }
    if zb == 1 {
        row[nw + c.word] ^= c.mask;
    }
}

#[inline(always)]
pub(crate) fn cz_row(row: &mut [u64], phase: &mut bool, nw: usize, a: QubitBit, b: QubitBit) {
    let xa = (row[a.word] >> a.bit) & 1;
    let xb = (row[b.word] >> b.bit) & 1;
    let za = (row[nw + a.word] >> a.bit) & 1;
    let zb = (row[nw + b.word] >> b.bit) & 1;

    *phase ^= (xa & xb & (za ^ zb)) == 1;

    if xb == 1 {
        row[nw + a.word] ^= a.mask;
    }
    if xa == 1 {
        row[nw + b.word] ^= b.mask;
    }
}

#[inline(always)]
pub(crate) fn swap_row(row: &mut [u64], nw: usize, a: QubitBit, b: QubitBit) {
    let xa = (row[a.word] >> a.bit) & 1;
    let xb = (row[b.word] >> b.bit) & 1;
    if xa != xb {
        row[a.word] ^= a.mask;
        row[b.word] ^= b.mask;
    }

    let za = (row[nw + a.word] >> a.bit) & 1;
    let zb = (row[nw + b.word] >> b.bit) & 1;
    if za != zb {
        row[nw + a.word] ^= a.mask;
        row[nw + b.word] ^= b.mask;
    }
}

#[inline(always)]
pub(crate) fn sweep(
    xz: &mut [u64],
    phase: &mut [bool],
    nw: usize,
    par: bool,
    row_op: impl Fn(&mut [u64], &mut bool) + Send + Sync,
) {
    let stride = 2 * nw;
    #[cfg(feature = "parallel")]
    if par {
        use rayon::prelude::*;
        xz.par_chunks_mut(stride)
            .zip(phase.par_iter_mut())
            .for_each(|(row, phase)| row_op(row, phase));
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = par;
    for (row, phase) in xz.chunks_mut(stride).zip(phase.iter_mut()) {
        row_op(row, phase);
    }
}

#[inline(always)]
pub(crate) fn h_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| h_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn s_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| s_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn sdg_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| sdg_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn x_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| x_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn y_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| y_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn z_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| z_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn sx_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| sx_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn sxdg_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize) {
    let a = QubitBit::of(a);
    sweep(xz, phase, nw, par, |row, phase| sxdg_row(row, phase, nw, a));
}

#[inline(always)]
pub(crate) fn cx_all(
    xz: &mut [u64],
    phase: &mut [bool],
    nw: usize,
    par: bool,
    control: usize,
    target: usize,
) {
    let c = QubitBit::of(control);
    let t = QubitBit::of(target);
    sweep(xz, phase, nw, par, |row, phase| {
        cx_row(row, phase, nw, c, t)
    });
}

#[inline(always)]
pub(crate) fn cz_all(xz: &mut [u64], phase: &mut [bool], nw: usize, par: bool, a: usize, b: usize) {
    let a = QubitBit::of(a);
    let b = QubitBit::of(b);
    sweep(xz, phase, nw, par, |row, phase| {
        cz_row(row, phase, nw, a, b)
    });
}

#[inline(always)]
pub(crate) fn swap_all(
    xz: &mut [u64],
    phase: &mut [bool],
    nw: usize,
    par: bool,
    a: usize,
    b: usize,
) {
    let a = QubitBit::of(a);
    let b = QubitBit::of(b);
    sweep(xz, phase, nw, par, |row, _phase| swap_row(row, nw, a, b));
}

/// Apply `gate` to every row `rows` yields, returning false for a non-Clifford gate.
///
/// `rows` runs only for a gate that changes the tableau, so `Id` and a rejected gate
/// never call it. The factored sub-tableau marks its destabilizers stale inside `rows`.
#[inline(always)]
pub(crate) fn apply_clifford_all<'a>(
    gate: &Gate,
    targets: &[usize],
    nw: usize,
    par: bool,
    rows: impl FnOnce() -> (&'a mut [u64], &'a mut [bool]),
) -> bool {
    match gate {
        Gate::Id => {}
        Gate::X => {
            let (xz, phase) = rows();
            x_all(xz, phase, nw, par, targets[0]);
        }
        Gate::Y => {
            let (xz, phase) = rows();
            y_all(xz, phase, nw, par, targets[0]);
        }
        Gate::Z => {
            let (xz, phase) = rows();
            z_all(xz, phase, nw, par, targets[0]);
        }
        Gate::H => {
            let (xz, phase) = rows();
            h_all(xz, phase, nw, par, targets[0]);
        }
        Gate::S => {
            let (xz, phase) = rows();
            s_all(xz, phase, nw, par, targets[0]);
        }
        Gate::Sdg => {
            let (xz, phase) = rows();
            sdg_all(xz, phase, nw, par, targets[0]);
        }
        Gate::SX => {
            let (xz, phase) = rows();
            sx_all(xz, phase, nw, par, targets[0]);
        }
        Gate::SXdg => {
            let (xz, phase) = rows();
            sxdg_all(xz, phase, nw, par, targets[0]);
        }
        Gate::Cx => {
            let (xz, phase) = rows();
            cx_all(xz, phase, nw, par, targets[0], targets[1]);
        }
        Gate::Cz => {
            let (xz, phase) = rows();
            cz_all(xz, phase, nw, par, targets[0], targets[1]);
        }
        Gate::Swap => {
            let (xz, phase) = rows();
            swap_all(xz, phase, nw, par, targets[0], targets[1]);
        }
        Gate::T
        | Gate::Tdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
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
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => return false,
    }
    true
}

/// Multiply row `h` by row `i` (replace `h` with the Pauli product).
///
/// Fused phase+XOR: AG g-function with wordwise popcount, row XOR in the
/// same loop to avoid a separate memory pass.
pub(crate) fn rowmul(xz: &mut [u64], phase: &mut [bool], nw: usize, h: usize, i: usize) {
    debug_assert_ne!(h, i);
    let stride = 2 * nw;
    let base_h = h * stride;
    let base_i = i * stride;

    let initial_sum = if phase[i] { 2u64 } else { 0 } + if phase[h] { 2u64 } else { 0 };

    // SAFETY: h != i, so row regions [base_h..base_h+stride] and
    // [base_i..base_i+stride] are non-overlapping.
    let (dst_x, dst_z, src_x, src_z) = unsafe {
        let ptr = xz.as_mut_ptr();
        (
            std::slice::from_raw_parts_mut(ptr.add(base_h), nw),
            std::slice::from_raw_parts_mut(ptr.add(base_h + nw), nw),
            std::slice::from_raw_parts(ptr.add(base_i) as *const u64, nw),
            std::slice::from_raw_parts(ptr.add(base_i + nw) as *const u64, nw),
        )
    };

    let sum = rowmul_words(dst_x, dst_z, src_x, src_z, initial_sum);
    phase[h] = (sum & 3) >= 2;
}

pub(crate) fn copy_row(xz: &mut [u64], phase: &mut [bool], nw: usize, dst: usize, src: usize) {
    let stride = 2 * nw;
    let src_start = src * stride;
    let dst_start = dst * stride;
    xz.copy_within(src_start..src_start + stride, dst_start);
    phase[dst] = phase[src];
}

pub(crate) fn zero_row(xz: &mut [u64], phase: &mut [bool], nw: usize, r: usize) {
    let stride = 2 * nw;
    let start = r * stride;
    xz[start..start + stride].fill(0);
    phase[r] = false;
}

/// Rebuild rows 0..n as unit destabilizers via Gaussian elimination and
/// replace the stabilizer half (rows n..2n) with the reduced basis they pair
/// with. Row operations preserve the stabilizer group and its phases, so the
/// state is unchanged; the write-back is what makes destabilizer i
/// anticommute with stabilizer i and commute with every other generator,
/// which measurement relies on. After the call, stabilizer row n+q is the
/// unique generator with a pivot at qubit q, so each generator's support is
/// confined to one entanglement component of the state.
pub(crate) fn materialize_destabilizers(xz: &mut [u64], phase: &mut [bool], n: usize, nw: usize) {
    if n == 0 {
        return;
    }
    let stride = 2 * nw;

    xz[..n * stride].fill(0);
    phase[..n].fill(false);

    let mut stab_copy: Vec<u64> = xz[n * stride..2 * n * stride].to_vec();
    let mut stab_phase: Vec<bool> = phase[n..2 * n].to_vec();
    let mut pivot_row: Vec<u64> = vec![0u64; stride];

    for col in 0..n {
        let mut pivot = None;
        for row in col..n {
            let word = col / 64;
            let bit = col % 64;
            if stab_copy[row * stride + word] & (1u64 << bit) != 0 {
                pivot = Some(row);
                break;
            }
        }

        if pivot.is_none() {
            for row in col..n {
                let word = col / 64;
                let bit = col % 64;
                if stab_copy[row * stride + nw + word] & (1u64 << bit) != 0 {
                    pivot = Some(row);
                    break;
                }
            }

            if let Some(p) = pivot {
                if p != col {
                    let col_off = col * stride;
                    let p_off = p * stride;
                    for w in 0..stride {
                        stab_copy.swap(col_off + w, p_off + w);
                    }
                    stab_phase.swap(col, p);
                }

                let word = col / 64;
                let bit = col % 64;
                let bit_mask = 1u64 << bit;
                pivot_row.copy_from_slice(&stab_copy[col * stride..(col + 1) * stride]);
                let sp = stab_phase[col];

                for row in 0..n {
                    if row == col {
                        continue;
                    }
                    if stab_copy[row * stride + nw + word] & bit_mask != 0 {
                        let dst = &mut stab_copy[row * stride..(row + 1) * stride];
                        let initial =
                            if sp { 2u64 } else { 0 } + if stab_phase[row] { 2u64 } else { 0 };
                        let (dx, dz) = dst.split_at_mut(nw);
                        let sum = rowmul_words(
                            dx,
                            &mut dz[..nw],
                            &pivot_row[..nw],
                            &pivot_row[nw..2 * nw],
                            initial,
                        );
                        stab_phase[row] = (sum & 3) >= 2;
                    }
                }

                xz[col * stride + word] |= bit_mask;
                phase[col] = false;
            } else {
                xz[col * stride + col / 64] |= 1u64 << (col % 64);
                phase[col] = false;
            }
            continue;
        }

        let p = pivot.unwrap();
        if p != col {
            let col_off = col * stride;
            let p_off = p * stride;
            for w in 0..stride {
                stab_copy.swap(col_off + w, p_off + w);
            }
            stab_phase.swap(col, p);
        }

        let word = col / 64;
        let bit = col % 64;
        let bit_mask = 1u64 << bit;
        pivot_row.copy_from_slice(&stab_copy[col * stride..(col + 1) * stride]);
        let sp = stab_phase[col];

        for row in 0..n {
            if row == col {
                continue;
            }
            if stab_copy[row * stride + word] & bit_mask != 0 {
                let dst = &mut stab_copy[row * stride..(row + 1) * stride];
                let initial = if sp { 2u64 } else { 0 } + if stab_phase[row] { 2u64 } else { 0 };
                let (dx, dz) = dst.split_at_mut(nw);
                let sum = rowmul_words(
                    dx,
                    &mut dz[..nw],
                    &pivot_row[..nw],
                    &pivot_row[nw..2 * nw],
                    initial,
                );
                stab_phase[row] = (sum & 3) >= 2;
            }
        }

        xz[col * stride + nw + word] |= bit_mask;
        phase[col] = false;
    }

    xz[n * stride..2 * n * stride].copy_from_slice(&stab_copy);
    for (i, p) in stab_phase.into_iter().enumerate() {
        phase[n + i] = p;
    }
}

/// True when the Pauli string `(term_x, term_z)` anticommutes with the tableau
/// row `row` (`2 * nw` words, X then Z).
#[inline(always)]
fn anticommutes(row: &[u64], nw: usize, term_x: &[u64], term_z: &[u64]) -> bool {
    let (row_x, row_z) = row.split_at(nw);
    let mut parity = 0u32;
    for w in 0..nw {
        parity ^= (term_x[w] & row_z[w]).count_ones() ^ (term_z[w] & row_x[w]).count_ones();
    }
    parity & 1 == 1
}

/// Check that `xz` and `phase` hold `2 * n + 1` rows in the export layout and
/// that destabilizer `i` anticommutes with stabilizer `i` for every `i`. The
/// rest of the commutation structure is not checked.
pub(crate) fn check_imported_rows(n: usize, xz: &[u64], phase: &[bool]) -> Result<()> {
    let nw = n.div_ceil(64);
    let stride = 2 * nw;
    let rows = 2 * n + 1;
    if xz.len() != rows * stride {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "tableau import for {n} qubits takes {} words ({rows} rows of {stride}), got {}",
                rows * stride,
                xz.len()
            ),
        });
    }
    if phase.len() != rows {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "tableau import for {n} qubits takes {rows} phases, got {}",
                phase.len()
            ),
        });
    }
    if nw > 0 && !n.is_multiple_of(64) {
        let unused_mask = !((1u64 << (n % 64)) - 1);
        for row in 0..rows {
            let base = row * stride;
            if (xz[base + nw - 1] | xz[base + stride - 1]) & unused_mask != 0 {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "tableau import: row {row} sets bits beyond the {n}-qubit width"
                    ),
                });
            }
        }
    }
    for i in 0..n {
        let destab = &xz[i * stride..(i + 1) * stride];
        let stab = &xz[(n + i) * stride..(n + i + 1) * stride];
        if !anticommutes(stab, nw, &destab[..nw], &destab[nw..]) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "tableau import: destabilizer row {i} commutes with stabilizer row {i}"
                ),
            });
        }
    }
    Ok(())
}

/// Tableau rows with current destabilizers for a read-only query, borrowed
/// when the backend's own rows qualify and owned when they had to be rebuilt.
pub(crate) type TableauRows<'a> = (Cow<'a, [u64]>, Cow<'a, [bool]>);

/// Expectation of the Pauli string `term` (one row: `nw` X words then `nw` Z
/// words) on the state the tableau stabilizes: 0 when the string anticommutes
/// with a generator, otherwise the sign (+1 or -1) that puts it in the
/// stabilizer group.
///
/// Destabilizer rows must be current: destabilizer `j` anticommutes with the
/// string exactly when generator `j` is a factor of it, so the sign comes from
/// multiplying those generators into the scratch row `acc` with the `rowmul`
/// phase rule. Cost is `O(n * nw)` words per string.
pub(crate) fn pauli_expectation(
    xz: &[u64],
    phase: &[bool],
    n: usize,
    nw: usize,
    term: &[u64],
    acc: &mut [u64],
) -> f64 {
    let stride = 2 * nw;
    let (term_x, term_z) = term.split_at(nw);
    let (acc_x, acc_z) = acc.split_at_mut(nw);
    for r in n..2 * n {
        if anticommutes(&xz[r * stride..(r + 1) * stride], nw, term_x, term_z) {
            return 0.0;
        }
    }

    acc_x.fill(0);
    acc_z.fill(0);
    let mut acc_phase = false;
    for j in 0..n {
        if anticommutes(&xz[j * stride..(j + 1) * stride], nw, term_x, term_z) {
            let g = (n + j) * stride;
            let initial = if phase[n + j] { 2u64 } else { 0 } + if acc_phase { 2u64 } else { 0 };
            let sum = rowmul_words(
                acc_x,
                acc_z,
                &xz[g..g + nw],
                &xz[g + nw..g + stride],
                initial,
            );
            acc_phase = (sum & 3) >= 2;
        }
    }
    debug_assert_eq!(acc_x, term_x);
    debug_assert_eq!(acc_z, term_z);
    if acc_phase { -1.0 } else { 1.0 }
}

/// Pack a joint Pauli observable into one tableau row over `n` qubits (`nw` X
/// words then `nw` Z words). Rejects a factor past `n` and a duplicate factor,
/// which the set bits detect without a separate table.
pub(crate) fn pack_pauli_string(
    observable: &[PauliTerm],
    n: usize,
    nw: usize,
    term: &mut [u64],
) -> Result<()> {
    term.fill(0);
    let (term_x, term_z) = term.split_at_mut(nw);
    for factor in observable {
        if factor.qubit >= n {
            return Err(PrismError::InvalidQubit {
                index: factor.qubit,
                register_size: n,
            });
        }
        let q = QubitBit::of(factor.qubit);
        if (term_x[q.word] | term_z[q.word]) & q.mask != 0 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "joint Pauli observable has duplicate factor on qubit {}",
                    factor.qubit
                ),
            });
        }
        match factor.axis {
            PauliAxis::X => term_x[q.word] |= q.mask,
            PauliAxis::Z => term_z[q.word] |= q.mask,
            PauliAxis::Y => {
                term_x[q.word] |= q.mask;
                term_z[q.word] |= q.mask;
            }
        }
    }
    Ok(())
}

/// Forward Heisenberg conjugation `U P U^dagger` of a bit-packed Pauli string
/// `(term_x, term_z)` through an eager Aaronson-Gottesman tableau `(xz, phase)`
/// representing `U` (rows `0..n` = `U X_q U^dagger`, `n..2n` = `U Z_q U^dagger`).
///
/// Writes the resulting `(out_x, out_z)` into `out` (`2 * nw` words) and returns
/// `true` iff the conjugated Pauli carries a `-1` sign. Runs in `O(k * nw)` word
/// operations with zero heap allocation.
pub(crate) fn conjugate_pauli_packed(
    xz: &[u64],
    phase: &[bool],
    n: usize,
    nw: usize,
    term_x: &[u64],
    term_z: &[u64],
    out: &mut [u64],
) -> bool {
    let stride = 2 * nw;
    out.fill(0);
    let (out_x, out_z) = out.split_at_mut(nw);
    let mut phase4 = 0u64;

    // For each qubit q, write P_q as:
    //   Z_q -> multiply U Z_q U^dagger
    //   X_q -> multiply U X_q U^dagger
    //   Y_q = i X_q Z_q -> multiply U Z_q U^dagger, then left-multiply U X_q U^dagger,
    //                      and add +1 to phase4 (for the factor of i).
    // Note: rowmul_words(dst, src, init) computes src * dst.
    for w in 0..nw {
        let mut active = term_x[w] | term_z[w];
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let q = w * 64 + bit;
            if q >= n {
                break;
            }
            let mask = 1u64 << bit;
            let has_x = (term_x[w] & mask) != 0;
            let has_z = (term_z[w] & mask) != 0;
            if has_z {
                let row = n + q;
                let base = row * stride;
                let init = (phase4 & 3) + if phase[row] { 2 } else { 0 };
                phase4 = rowmul_words(
                    out_x,
                    out_z,
                    &xz[base..base + nw],
                    &xz[base + nw..base + stride],
                    init,
                );
            }
            if has_x {
                let row = q;
                let base = row * stride;
                let init = (phase4 & 3) + if phase[row] { 2 } else { 0 };
                phase4 = rowmul_words(
                    out_x,
                    out_z,
                    &xz[base..base + nw],
                    &xz[base + nw..base + stride],
                    init,
                );
            }
            if has_x && has_z {
                phase4 = phase4.wrapping_add(1);
            }
        }
    }

    debug_assert_eq!(
        phase4 & 1,
        0,
        "conjugation of a Hermitian Pauli is Hermitian"
    );
    (phase4 & 3) == 2
}

/// Symplectic tableau inversion: given a full unitary tableau `(xz, phase)` of `U`
/// (rows `0..n` = `U X_q U^dagger`, `n..2n` = `U Z_q U^dagger`), return `(inv_xz, inv_phase)`
/// for `U^dagger` (rows `0..n` = `U^dagger X_q U`, `n..2n` = `U^dagger Z_q U`).
pub(crate) fn invert_unitary_tableau(
    xz: &[u64],
    phase: &[bool],
    n: usize,
    nw: usize,
) -> (Vec<u64>, Vec<bool>) {
    let stride = 2 * nw;
    let total_rows = 2 * n + 1;
    let mut inv_xz = vec![0u64; total_rows * stride];
    let mut inv_phase = vec![false; total_rows];

    // Symplectic inverse S^{-1} = Omega S^T Omega = [[D^T, B^T], [C^T, A^T]].
    for j in 0..n {
        let x_row = j * stride;
        let z_row = (n + j) * stride;
        let jw = j >> 6;
        let jm = 1u64 << (j & 63);
        for k in 0..n {
            let kw = k >> 6;
            let km = 1u64 << (k & 63);
            // Destabilizer row k: X-bit j = D[j, k], Z-bit j = B[j, k].
            if (xz[z_row + nw + kw] & km) != 0 {
                inv_xz[k * stride + jw] |= jm;
            }
            if (xz[x_row + nw + kw] & km) != 0 {
                inv_xz[k * stride + nw + jw] |= jm;
            }
            // Stabilizer row n + k: X-bit j = C[j, k], Z-bit j = A[j, k].
            if (xz[z_row + kw] & km) != 0 {
                inv_xz[(n + k) * stride + jw] |= jm;
            }
            if (xz[x_row + kw] & km) != 0 {
                inv_xz[(n + k) * stride + nw + jw] |= jm;
            }
        }
    }

    // Resolve each row's exact phase via forward conjugation through U.
    let mut out = vec![0u64; stride];
    for (r, phase_slot) in inv_phase.iter_mut().enumerate().take(2 * n) {
        let base = r * stride;
        let neg = conjugate_pauli_packed(
            xz,
            phase,
            n,
            nw,
            &inv_xz[base..base + nw],
            &inv_xz[base + nw..base + stride],
            &mut out,
        );
        *phase_slot = neg;
    }

    (inv_xz, inv_phase)
}

/// Unpack a tableau row `(x_words, z_words)` into canonical `Vec<PauliTerm>`.
pub(crate) fn unpack_pauli_string(x_words: &[u64], z_words: &[u64], n: usize) -> Vec<PauliTerm> {
    let mut terms = Vec::new();
    for q in 0..n {
        let w = q >> 6;
        let m = 1u64 << (q & 63);
        let x = (x_words[w] & m) != 0;
        let z = (z_words[w] & m) != 0;
        match (x, z) {
            (true, false) => terms.push(PauliTerm::x(q)),
            (false, true) => terms.push(PauliTerm::z(q)),
            (true, true) => terms.push(PauliTerm::y(q)),
            (false, false) => {}
        }
    }
    terms
}

#[cfg(any(kani, test))]
#[path = "../algebra_proofs.rs"]
mod algebra_proofs;
