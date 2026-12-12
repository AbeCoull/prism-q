//! Pauli transition builder and strided sector pair dispatcher for [`super::bipartite`].

use num_complex::Complex64;

use super::bipartite::SectorData;
use super::kernels::{apply_pairs_inner1, apply_pairs_strided};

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
#[inline]
pub(super) fn apply_sector_pairs(
    state: &mut [Complex64],
    outer: usize,
    dim: usize,
    inner: usize,
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
    par: bool,
) {
    if inner == 1 {
        apply_pairs_inner1(state, outer, dim, pairs, u, par);
    } else {
        apply_pairs_strided(state, outer, dim, inner, pairs, u, par);
    }
}
