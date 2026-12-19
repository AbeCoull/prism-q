//! Pauli transition builder and strided sector pair dispatcher for [`super::bipartite`].

use num_complex::Complex64;

use crate::hash::FxHashMap;

use super::kernels::{CombinadicTable, apply_pairs_inner1, apply_pairs_strided, build_pair_table};

#[derive(Debug, Clone)]
pub(super) struct SectorData {
    pub(super) qubits: Vec<usize>,
    pub(super) k: usize,
    pub(super) dim: usize,
    pub(super) outer: usize,
    pub(super) inner: usize,
    pub(super) masks: Vec<u32>,
    pub(super) table: CombinadicTable,
    pub(super) pair_cache: FxHashMap<(usize, usize), Vec<(u32, u32)>>,
}

impl SectorData {
    pub(super) fn get_or_build_pairs(&mut self, p: usize, q: usize) -> &[(u32, u32)] {
        let entry = self
            .pair_cache
            .entry((p, q))
            .or_insert_with(|| build_pair_table(&self.masks, &self.table, self.k, p, q));
        entry.as_slice()
    }

    #[inline(always)]
    pub(super) fn global_to_local_mask(&self, global_mask: u64) -> u32 {
        let mut local = 0u32;
        for (bit, &q) in self.qubits.iter().enumerate() {
            if (global_mask >> q) & 1 == 1 {
                local |= 1u32 << bit;
            }
        }
        local
    }

    #[inline(always)]
    pub(super) fn local_to_global_mask(&self, local_mask: u32) -> u64 {
        let mut global = 0u64;
        let mut m = local_mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            global |= 1u64 << self.qubits[bit];
            m &= m - 1;
        }
        global
    }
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
