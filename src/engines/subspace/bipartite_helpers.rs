//! Diagonal evaluators, Pauli transition builders, and strided sector pair loops
//! shared by [`super::bipartite`].

use num_complex::Complex64;

use super::bipartite::SectorData;
use super::detect::DiagOp;
use super::kernels::{
    apply_2x2_contiguous_rows, apply_2x2_single_row_pairs, apply_2x2_two_rows_pairs,
};

pub(super) type ExtraMcuOp = (u32, u32, Option<(usize, usize)>, Complex64, Complex64);

#[inline]
pub(super) fn eval_diag_op(op: &DiagOp, basis: u64) -> Complex64 {
    match *op {
        DiagOp::Phase1q { qubit, d0, d1 } => {
            if (basis >> qubit) & 1 == 1 {
                d1
            } else {
                d0
            }
        }
        DiagOp::Phase2q { q0, q1, phase } => {
            if ((basis >> q0) & 1 == 1) && ((basis >> q1) & 1 == 1) {
                phase
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        DiagOp::Parity2q { q0, q1, same, diff } => {
            if ((basis >> q0) & 1) == ((basis >> q1) & 1) {
                same
            } else {
                diff
            }
        }
        DiagOp::Diag2q { q0, q1, phases } => {
            let idx = (((basis >> q0) & 1) << 1) | ((basis >> q1) & 1);
            phases[idx as usize]
        }
        DiagOp::McuDiag {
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
        DiagOp::PauliZ { zmask, theta } => {
            let s = if (basis & zmask).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            Complex64::from_polar(1.0, -0.5 * theta * s)
        }
    }
}

#[inline(always)]
pub(super) fn eval_extra_2sec(
    m_up: u32,
    m_dn: u32,
    extra_mcu: &[ExtraMcuOp],
    extra_pz: &[(u32, u32, f64)],
) -> Complex64 {
    let mut ph = Complex64::new(1.0, 0.0);
    for &(c_up, c_dn, tgt_loc, d0, d1) in extra_mcu {
        if (m_up & c_up) == c_up && (m_dn & c_dn) == c_dn {
            let bit = match tgt_loc {
                None => false,
                Some((0, loc)) => (m_up >> loc) & 1 == 1,
                Some((_, loc)) => (m_dn >> loc) & 1 == 1,
            };
            ph *= if bit { d1 } else { d0 };
        }
    }
    for &(z_up, z_dn, theta) in extra_pz {
        let odd = ((m_up & z_up).count_ones() + (m_dn & z_dn).count_ones()) & 1;
        let s = if odd == 1 { -1.0 } else { 1.0 };
        ph *= Complex64::from_polar(1.0, -0.5 * theta * s);
    }
    ph
}

pub(super) fn sector_pauli_transitions(
    sec: &SectorData,
    x_loc: u32,
    z_loc: u32,
) -> Vec<(u32, u32, f64)> {
    if x_loc == 0 {
        return sec
            .masks
            .iter()
            .enumerate()
            .map(|(i, &m)| {
                let s = if (m & z_loc).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                (i as u32, i as u32, s)
            })
            .collect();
    }
    let half_w = x_loc.count_ones() / 2;
    let mut out = Vec::new();
    for (i, &m) in sec.masks.iter().enumerate() {
        if (m & x_loc).count_ones() == half_w {
            let partner = sec.table.rank(m ^ x_loc, sec.k);
            let s = if (m & z_loc).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            out.push((i as u32, partner as u32, s));
        }
    }
    out
}

/// Apply a 2x2 unitary across all `(i0, i1)` pairs of one sector with strides `(outer, dim, inner)`.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(super) fn apply_sector_pairs(
    state: &mut [Complex64],
    outer: usize,
    dim: usize,
    inner: usize,
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
    par: bool,
) {
    if pairs.is_empty() {
        return;
    }
    if inner == 1 {
        let two_rows = 2 * dim;
        let full = (outer / 2) * two_rows;
        let (paired, rem) = state.split_at_mut(full);
        #[cfg(feature = "parallel")]
        if par && outer >= 4 {
            use rayon::prelude::*;
            paired.par_chunks_exact_mut(two_rows).for_each(|chunk| {
                let (row_a, row_b) = chunk.split_at_mut(dim);
                apply_2x2_two_rows_pairs(row_a, row_b, pairs, u);
            });
            if !rem.is_empty() {
                apply_2x2_single_row_pairs(rem, pairs, u);
            }
            return;
        }
        #[cfg(not(feature = "parallel"))]
        let _ = par;
        for chunk in paired.chunks_exact_mut(two_rows) {
            let (row_a, row_b) = chunk.split_at_mut(dim);
            apply_2x2_two_rows_pairs(row_a, row_b, pairs, u);
        }
        if !rem.is_empty() {
            apply_2x2_single_row_pairs(rem, pairs, u);
        }
        return;
    }

    let block = dim * inner;
    #[cfg(feature = "parallel")]
    if par {
        use rayon::prelude::*;
        if outer >= 4 {
            state.par_chunks_exact_mut(block).for_each(|blk| {
                apply_contiguous_pairs_in_block(blk, inner, pairs, u);
            });
        } else {
            let ptr = crate::backend::SendPtr(state.as_mut_ptr());
            for o in 0..outer {
                let base = o * block;
                pairs.par_iter().for_each(|&(i0, i1)| {
                    let off0 = base + (i0 as usize) * inner;
                    let off1 = base + (i1 as usize) * inner;
                    // SAFETY: Pairs within a sector are mutually disjoint (i0 != i1 and each
                    // index appears at most once), so the two slices of length `inner` do not
                    // overlap with each other or any other task's slices.
                    let (row0, row1) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(ptr.as_complex_ptr().add(off0), inner),
                            std::slice::from_raw_parts_mut(ptr.as_complex_ptr().add(off1), inner),
                        )
                    };
                    apply_2x2_contiguous_rows(row0, row1, u);
                });
            }
        }
        return;
    }

    for blk in state.chunks_exact_mut(block) {
        apply_contiguous_pairs_in_block(blk, inner, pairs, u);
    }
}

#[inline]
fn apply_contiguous_pairs_in_block(
    blk: &mut [Complex64],
    inner: usize,
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    for &(i0, i1) in pairs {
        let i0 = i0 as usize;
        let i1 = i1 as usize;
        let (row0, row1) = if i0 < i1 {
            let (left, right) = blk.split_at_mut(i1 * inner);
            (&mut left[i0 * inner..(i0 + 1) * inner], &mut right[..inner])
        } else {
            let (left, right) = blk.split_at_mut(i0 * inner);
            (&mut right[..inner], &mut left[i1 * inner..(i1 + 1) * inner])
        };
        apply_2x2_contiguous_rows(row0, row1, u);
    }
}
