//! Factorized multi-sector `U(1)` subspace statevector (`Bipartite2Sector` and `MultiSector`).

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::{BasisSamples, is_phase_one, reserve_dense_output};
use crate::error::Result;
use crate::hash::FxHashMap;
use crate::observable::i_pow;

use super::bipartite_helpers::{
    ExtraMcuOp, apply_sector_pairs, eval_diag_op, eval_extra_2sec, sector_pauli_transitions,
};
use super::detect::{DiagOp, Mix2qOp, Mix4qOp, SubspaceOp, SubspacePlan};
use super::kernels::{
    CombinadicTable, apply_2x2_cross_rows_pairs, apply_2x2_single_row_pairs, build_pair_table,
    dot_rows, fill_phase_lut, generate_masks, mul_slices_complex, negate_off_diag,
    scale_slice_complex,
};

#[cfg(feature = "parallel")]
const PAR_MIN_ELEMS: usize = 1 << 14;

#[cfg(feature = "parallel")]
#[inline(always)]
fn use_parallel(len: usize) -> bool {
    len >= PAR_MIN_ELEMS && !crate::backend::serial_kernels()
}

#[cfg(not(feature = "parallel"))]
#[inline(always)]
fn use_parallel(_len: usize) -> bool {
    false
}

#[derive(Debug, Clone, Copy)]
enum QubitLoc {
    Fixed(bool),
    Sector { sec: usize, local: usize },
}

#[derive(Debug, Clone)]
pub(super) struct SectorData {
    qubits: Vec<usize>,
    pub(super) k: usize,
    dim: usize,
    outer: usize,
    inner: usize,
    pub(super) masks: Vec<u32>,
    pub(super) table: CombinadicTable,
    pair_cache: FxHashMap<(usize, usize), Vec<(u32, u32)>>,
}

impl SectorData {
    fn get_or_build_pairs(&mut self, p: usize, q: usize) -> &[(u32, u32)] {
        let entry = self
            .pair_cache
            .entry((p, q))
            .or_insert_with(|| build_pair_table(&self.masks, &self.table, self.k, p, q));
        entry.as_slice()
    }

    #[inline(always)]
    fn global_to_local_mask(&self, global_mask: u64) -> u32 {
        let mut local = 0u32;
        for (bit, &q) in self.qubits.iter().enumerate() {
            if (global_mask >> q) & 1 == 1 {
                local |= 1u32 << bit;
            }
        }
        local
    }

    #[inline(always)]
    fn local_to_global_mask(&self, local_mask: u32) -> u64 {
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

/// Zero-hash factorized subspace statevector for `S >= 2` conserved `U(1)` sectors.
#[derive(Debug, Clone)]
pub(super) struct BipartiteSubspaceSv {
    num_qubits: usize,
    fixed_mask: u64,
    fixed_value: u64,
    sectors: Vec<SectorData>,
    qubit_map: Vec<QubitLoc>,
    state: Vec<Complex64>,
}

impl BipartiteSubspaceSv {
    pub(super) fn new(plan: &SubspacePlan) -> Result<Self> {
        let mut sv = Self::allocate(plan)?;
        let init_idx = sv.basis_to_flat_index(plan.initial_mask);
        sv.state[init_idx] = plan.initial_phase;
        Ok(sv)
    }

    pub(super) fn new_zero(plan: &SubspacePlan) -> Result<Self> {
        Self::allocate(plan)
    }

    fn allocate(plan: &SubspacePlan) -> Result<Self> {
        let mut state = Vec::new();
        reserve_dense_output(&mut state, plan.dim_sub, "Statevector", "subspace state")?;
        state.resize(plan.dim_sub, Complex64::new(0.0, 0.0));

        let num_sec = plan.sectors.len();
        let mut inner_strides = vec![1usize; num_sec];
        for c in (0..num_sec.saturating_sub(1)).rev() {
            inner_strides[c] = inner_strides[c + 1] * plan.sectors[c + 1].dim;
        }
        let mut outer_strides = vec![1usize; num_sec];
        for c in 1..num_sec {
            outer_strides[c] = outer_strides[c - 1] * plan.sectors[c - 1].dim;
        }

        let mut qubit_map = vec![QubitLoc::Fixed(false); plan.num_qubits];
        for (q, slot) in qubit_map.iter_mut().enumerate() {
            *slot = QubitLoc::Fixed((plan.fixed_value >> q) & 1 == 1);
        }

        let mut sectors = Vec::with_capacity(num_sec);
        for (c, spec) in plan.sectors.iter().enumerate() {
            let m = spec.qubits.len();
            let masks = generate_masks(m, spec.k);
            let table = CombinadicTable::new(m, spec.k);
            for (local, &q) in spec.qubits.iter().enumerate() {
                qubit_map[q] = QubitLoc::Sector { sec: c, local };
            }
            sectors.push(SectorData {
                qubits: spec.qubits.clone(),
                k: spec.k,
                dim: spec.dim,
                outer: outer_strides[c],
                inner: inner_strides[c],
                masks,
                table,
                pair_cache: FxHashMap::default(),
            });
        }

        Ok(Self {
            num_qubits: plan.num_qubits,
            fixed_mask: plan.fixed_mask,
            fixed_value: plan.fixed_value,
            sectors,
            qubit_map,
            state,
        })
    }

    #[inline]
    fn basis_to_flat_index(&self, global_mask: u64) -> usize {
        let mut flat = 0usize;
        for sec in &self.sectors {
            let local = sec.global_to_local_mask(global_mask);
            let idx = sec.table.rank(local, sec.k);
            flat += idx * sec.inner;
        }
        flat
    }

    #[inline]
    fn flat_index_to_basis(&self, mut flat: usize) -> u64 {
        let mut basis = self.fixed_value;
        for sec in &self.sectors {
            let idx = flat / sec.inner;
            flat %= sec.inner;
            basis |= sec.local_to_global_mask(sec.masks[idx]);
        }
        basis
    }

    pub(super) fn apply_op(&mut self, op: &SubspaceOp) {
        match op {
            SubspaceOp::DiagLayer(layer) => self.apply_diag_layer(layer),
            SubspaceOp::Mix2q(mix) => self.apply_mix2q(mix),
            SubspaceOp::Mix4q(mix) => self.apply_mix4q(mix),
        }
    }

    pub(super) fn apply_op_inverse(&mut self, op: &SubspaceOp) {
        match op {
            SubspaceOp::DiagLayer(layer) => {
                let inv: Vec<DiagOp> = layer.iter().map(DiagOp::adjoint).collect();
                self.apply_diag_layer(&inv);
            }
            SubspaceOp::Mix2q(mix) => self.apply_mix2q(&mix.adjoint()),
            SubspaceOp::Mix4q(mix) => self.apply_mix4q(&mix.adjoint()),
        }
    }

    fn apply_diag_layer(&mut self, layer: &[DiagOp]) {
        if layer.is_empty() {
            return;
        }
        if self.sectors.len() == 2 {
            self.apply_diag_layer_2sec(layer);
        } else {
            self.apply_diag_layer_general(layer);
        }
    }

    fn apply_diag_layer_2sec(&mut self, layer: &[DiagOp]) {
        let one = Complex64::new(1.0, 0.0);
        let d_up = self.sectors[0].dim;
        let d_dn = self.sectors[1].dim;
        let m_dn = self.sectors[1].qubits.len();
        let mut global_scale = one;
        let mut phase_up = vec![one; d_up];
        let mut phase_dn = vec![one; d_dn];
        let mut cross_2q: Vec<(usize, usize, [Complex64; 4])> = Vec::new();
        let mut extra_mcu: Vec<ExtraMcuOp> = Vec::new();
        let mut extra_pz: Vec<(u32, u32, f64)> = Vec::new();

        let apply_1q = |phase_up: &mut [Complex64],
                        phase_dn: &mut [Complex64],
                        global_scale: &mut Complex64,
                        loc: QubitLoc,
                        d0: Complex64,
                        d1: Complex64,
                        masks_up: &[u32],
                        masks_dn: &[u32]| {
            match loc {
                QubitLoc::Fixed(b) => *global_scale *= if b { d1 } else { d0 },
                QubitLoc::Sector { sec: 0, local } => {
                    let bit = 1u32 << local;
                    for (ph, &m) in phase_up.iter_mut().zip(masks_up) {
                        *ph *= if (m & bit) != 0 { d1 } else { d0 };
                    }
                }
                QubitLoc::Sector { sec: 1, local } => {
                    let bit = 1u32 << local;
                    for (ph, &m) in phase_dn.iter_mut().zip(masks_dn) {
                        *ph *= if (m & bit) != 0 { d1 } else { d0 };
                    }
                }
                QubitLoc::Sector { .. } => unreachable!(),
            }
        };

        let masks_up = &self.sectors[0].masks;
        let masks_dn = &self.sectors[1].masks;

        for op in layer {
            match *op {
                DiagOp::Phase1q { qubit, d0, d1 } => {
                    apply_1q(
                        &mut phase_up,
                        &mut phase_dn,
                        &mut global_scale,
                        self.qubit_map[qubit],
                        d0,
                        d1,
                        masks_up,
                        masks_dn,
                    );
                }
                DiagOp::Phase2q { q0, q1, phase } => {
                    let phases = [one, one, one, phase];
                    self.classify_2q_diag(
                        q0,
                        q1,
                        phases,
                        &mut phase_up,
                        &mut phase_dn,
                        &mut global_scale,
                        &mut cross_2q,
                    );
                }
                DiagOp::Parity2q { q0, q1, same, diff } => {
                    let phases = [same, diff, diff, same];
                    self.classify_2q_diag(
                        q0,
                        q1,
                        phases,
                        &mut phase_up,
                        &mut phase_dn,
                        &mut global_scale,
                        &mut cross_2q,
                    );
                }
                DiagOp::Diag2q { q0, q1, phases } => {
                    self.classify_2q_diag(
                        q0,
                        q1,
                        phases,
                        &mut phase_up,
                        &mut phase_dn,
                        &mut global_scale,
                        &mut cross_2q,
                    );
                }
                DiagOp::McuDiag {
                    ctrl_mask,
                    target,
                    d0,
                    d1,
                } => {
                    // Check if any control is fixed to 0.
                    let fixed_ctrls = ctrl_mask & self.fixed_mask;
                    if (fixed_ctrls & self.fixed_value) != fixed_ctrls {
                        continue;
                    }
                    let c_up = self.sectors[0].global_to_local_mask(ctrl_mask);
                    let c_dn = self.sectors[1].global_to_local_mask(ctrl_mask);
                    let tgt_loc = match self.qubit_map[target] {
                        QubitLoc::Fixed(b) => {
                            let ph = if b { d1 } else { d0 };
                            extra_mcu.push((c_up, c_dn, None, ph, ph));
                            continue;
                        }
                        QubitLoc::Sector { sec, local } => Some((sec, local)),
                    };
                    extra_mcu.push((c_up, c_dn, tgt_loc, d0, d1));
                }
                DiagOp::PauliZ { zmask, theta } => {
                    let fixed_odd = (self.fixed_value & self.fixed_mask & zmask).count_ones() & 1;
                    let eff_theta = if fixed_odd == 1 { -theta } else { theta };
                    let z_up = self.sectors[0].global_to_local_mask(zmask);
                    let z_dn = self.sectors[1].global_to_local_mask(zmask);
                    if z_dn == 0 {
                        for (ph, &m) in phase_up.iter_mut().zip(masks_up) {
                            let s = if (m & z_up).count_ones() & 1 == 1 {
                                -1.0
                            } else {
                                1.0
                            };
                            *ph *= Complex64::from_polar(1.0, -0.5 * eff_theta * s);
                        }
                    } else if z_up == 0 {
                        for (ph, &m) in phase_dn.iter_mut().zip(masks_dn) {
                            let s = if (m & z_dn).count_ones() & 1 == 1 {
                                -1.0
                            } else {
                                1.0
                            };
                            *ph *= Complex64::from_polar(1.0, -0.5 * eff_theta * s);
                        }
                    } else {
                        extra_pz.push((z_up, z_dn, eff_theta));
                    }
                }
            }
        }

        let masks_up = &self.sectors[0].masks;
        let masks_dn = &self.sectors[1].masks;

        if cross_2q.is_empty() && extra_mcu.is_empty() && extra_pz.is_empty() {
            let apply_row = |(u, row): (usize, &mut [Complex64])| {
                mul_slices_complex(row, &phase_dn, global_scale * phase_up[u]);
            };
            #[cfg(feature = "parallel")]
            if use_parallel(self.state.len()) {
                use rayon::prelude::*;
                self.state
                    .par_chunks_exact_mut(d_dn)
                    .enumerate()
                    .for_each(apply_row);
                return;
            }
            for (u, row) in self.state.chunks_exact_mut(d_dn).enumerate() {
                apply_row((u, row));
            }
            return;
        }

        let lo_bits = m_dn / 2;
        let hi_bits = m_dn - lo_bits;
        let use_lut = m_dn <= 20;
        let lo_mask = (1usize << lo_bits) - 1;

        let apply_row = |(u, row): (usize, &mut [Complex64])| {
            let m_up = masks_up[u];
            let mut row_scale = global_scale * phase_up[u];
            let mut q_dn_phases = [one; 32];
            for &(u_bit, d_bit, phases) in &cross_2q {
                if (m_up >> u_bit) & 1 == 0 {
                    row_scale *= phases[0];
                    q_dn_phases[d_bit] *= phases[1] * phases[0].conj();
                } else {
                    row_scale *= phases[2];
                    q_dn_phases[d_bit] *= phases[3] * phases[2].conj();
                }
            }

            if use_lut {
                let mut lut_lo = [one; 1024];
                let mut lut_hi = [one; 1024];
                fill_phase_lut(&q_dn_phases[..lo_bits], &mut lut_lo[..1 << lo_bits]);
                fill_phase_lut(&q_dn_phases[lo_bits..m_dn], &mut lut_hi[..1 << hi_bits]);
                for (d, amp) in row.iter_mut().enumerate() {
                    let md = masks_dn[d] as usize;
                    let mut ph =
                        row_scale * phase_dn[d] * lut_lo[md & lo_mask] * lut_hi[md >> lo_bits];
                    if !extra_mcu.is_empty() || !extra_pz.is_empty() {
                        ph *= eval_extra_2sec(m_up, md as u32, &extra_mcu, &extra_pz);
                    }
                    *amp *= ph;
                }
            } else {
                for (d, amp) in row.iter_mut().enumerate() {
                    let md = masks_dn[d];
                    let mut ph = row_scale * phase_dn[d];
                    let mut bits = md;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        ph *= q_dn_phases[b];
                        bits &= bits - 1;
                    }
                    if !extra_mcu.is_empty() || !extra_pz.is_empty() {
                        ph *= eval_extra_2sec(m_up, md, &extra_mcu, &extra_pz);
                    }
                    *amp *= ph;
                }
            }
        };

        #[cfg(feature = "parallel")]
        if use_parallel(self.state.len()) {
            use rayon::prelude::*;
            self.state
                .par_chunks_exact_mut(d_dn)
                .enumerate()
                .for_each(apply_row);
            return;
        }
        for (u, row) in self.state.chunks_exact_mut(d_dn).enumerate() {
            apply_row((u, row));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_2q_diag(
        &self,
        q0: usize,
        q1: usize,
        phases: [Complex64; 4],
        phase_up: &mut [Complex64],
        phase_dn: &mut [Complex64],
        global_scale: &mut Complex64,
        cross_2q: &mut Vec<(usize, usize, [Complex64; 4])>,
    ) {
        let l0 = self.qubit_map[q0];
        let l1 = self.qubit_map[q1];
        match (l0, l1) {
            (QubitLoc::Fixed(b0), QubitLoc::Fixed(b1)) => {
                let idx = (usize::from(b0) << 1) | usize::from(b1);
                *global_scale *= phases[idx];
            }
            (QubitLoc::Fixed(b0), QubitLoc::Sector { sec, local }) => {
                let base = usize::from(b0) << 1;
                let (d0, d1) = (phases[base], phases[base | 1]);
                let bit = 1u32 << local;
                let (dst, masks) = if sec == 0 {
                    (&mut *phase_up, &self.sectors[0].masks)
                } else {
                    (&mut *phase_dn, &self.sectors[1].masks)
                };
                for (ph, &m) in dst.iter_mut().zip(masks) {
                    *ph *= if (m & bit) != 0 { d1 } else { d0 };
                }
            }
            (QubitLoc::Sector { sec, local }, QubitLoc::Fixed(b1)) => {
                let off = usize::from(b1);
                let (d0, d1) = (phases[off], phases[2 | off]);
                let bit = 1u32 << local;
                let (dst, masks) = if sec == 0 {
                    (&mut *phase_up, &self.sectors[0].masks)
                } else {
                    (&mut *phase_dn, &self.sectors[1].masks)
                };
                for (ph, &m) in dst.iter_mut().zip(masks) {
                    *ph *= if (m & bit) != 0 { d1 } else { d0 };
                }
            }
            (
                QubitLoc::Sector {
                    sec: 0,
                    local: loc0,
                },
                QubitLoc::Sector {
                    sec: 0,
                    local: loc1,
                },
            ) => {
                for (ph, &m) in phase_up.iter_mut().zip(&self.sectors[0].masks) {
                    let idx = (((m >> loc0) & 1) << 1) | ((m >> loc1) & 1);
                    *ph *= phases[idx as usize];
                }
            }
            (
                QubitLoc::Sector {
                    sec: 1,
                    local: loc0,
                },
                QubitLoc::Sector {
                    sec: 1,
                    local: loc1,
                },
            ) => {
                for (ph, &m) in phase_dn.iter_mut().zip(&self.sectors[1].masks) {
                    let idx = (((m >> loc0) & 1) << 1) | ((m >> loc1) & 1);
                    *ph *= phases[idx as usize];
                }
            }
            (
                QubitLoc::Sector {
                    sec: 0,
                    local: u_bit,
                },
                QubitLoc::Sector {
                    sec: 1,
                    local: d_bit,
                },
            ) => {
                cross_2q.push((u_bit, d_bit, phases));
            }
            (
                QubitLoc::Sector {
                    sec: 1,
                    local: d_bit,
                },
                QubitLoc::Sector {
                    sec: 0,
                    local: u_bit,
                },
            ) => {
                // Swap (01) and (10) so index is (bit_up << 1) | bit_dn.
                cross_2q.push((u_bit, d_bit, [phases[0], phases[2], phases[1], phases[3]]));
            }
            _ => unreachable!("2-sector diagonal classifier called with >2 sectors"),
        }
    }

    fn apply_diag_layer_general(&mut self, layer: &[DiagOp]) {
        #[cfg(feature = "parallel")]
        let len = self.state.len();
        let sectors = &self.sectors;
        let fixed_value = self.fixed_value;
        let eval_elem = |mut flat: usize| -> Complex64 {
            let mut basis = fixed_value;
            for sec in sectors {
                let idx = flat / sec.inner;
                flat %= sec.inner;
                basis |= sec.local_to_global_mask(sec.masks[idx]);
            }
            let mut ph = Complex64::new(1.0, 0.0);
            for op in layer {
                ph *= eval_diag_op(op, basis);
            }
            ph
        };
        #[cfg(feature = "parallel")]
        if use_parallel(len) {
            use rayon::prelude::*;
            self.state
                .par_iter_mut()
                .enumerate()
                .for_each(|(flat, amp)| {
                    *amp *= eval_elem(flat);
                });
            return;
        }
        for (flat, amp) in self.state.iter_mut().enumerate() {
            *amp *= eval_elem(flat);
        }
    }

    fn apply_mix2q(&mut self, mix: &Mix2qOp) {
        let loc0 = self.qubit_map[mix.q0];
        let loc1 = self.qubit_map[mix.q1];
        let (sec, p, q) = match (loc0, loc1) {
            (QubitLoc::Fixed(b0), QubitLoc::Fixed(b1)) => {
                let scale = match (b0, b1) {
                    (false, false) => mix.d00,
                    (true, true) => mix.d11,
                    _ => unreachable!("fixed sector cannot hold unequal bits for an active mix2q"),
                };
                if !is_phase_one(scale) {
                    scale_slice_complex(&mut self.state, scale);
                }
                return;
            }
            (QubitLoc::Sector { sec: s0, local: p }, QubitLoc::Sector { sec: s1, local: q }) => {
                debug_assert_eq!(s0, s1);
                (s0, p, q)
            }
            _ => unreachable!("mix2q qubits must share a conserved sector"),
        };

        let dim = self.sectors[sec].dim;
        let outer = self.sectors[sec].outer;
        let inner = self.sectors[sec].inner;

        // Apply non-unit diagonal phases on |00> and |11> states in this sector.
        if !is_phase_one(mix.d00) || !is_phase_one(mix.d11) {
            let bp = 1u32 << p;
            let bq = 1u32 << q;
            let both = bp | bq;
            let block = dim * inner;
            for o in 0..outer {
                let base = o * block;
                for i in 0..dim {
                    let bits = self.sectors[sec].masks[i] & both;
                    let ph = if bits == 0 {
                        mix.d00
                    } else if bits == both {
                        mix.d11
                    } else {
                        continue;
                    };
                    if !is_phase_one(ph) {
                        let start = base + i * inner;
                        scale_slice_complex(&mut self.state[start..start + inner], ph);
                    }
                }
            }
        }

        // Compute Jordan-Wigner Z-string masks across fixed, same-sector, and other sectors.
        let fixed_z_odd = (self.fixed_value & self.fixed_mask & mix.z_mask).count_ones() & 1 == 1;
        let u_base = if fixed_z_odd {
            negate_off_diag(mix.u)
        } else {
            mix.u
        };
        let u_neg = negate_off_diag(u_base);
        let z_local = self.sectors[sec].global_to_local_mask(mix.z_mask);
        let sec_global_mask = self.sectors[sec]
            .qubits
            .iter()
            .fold(0u64, |acc, &q| acc | (1u64 << q));
        let other_z_mask = mix.z_mask & !self.fixed_mask & !sec_global_mask;

        // Ensure pair table is cached before borrowing slices.
        self.sectors[sec].get_or_build_pairs(p, q);
        let pairs = &self.sectors[sec].pair_cache[&(p, q)];
        let masks = &self.sectors[sec].masks;
        let par = use_parallel(self.state.len());

        if other_z_mask == 0 {
            if z_local == 0 {
                apply_sector_pairs(&mut self.state, outer, dim, inner, pairs, u_base, par);
            } else {
                let mut even_pairs = Vec::with_capacity(pairs.len());
                let mut odd_pairs = Vec::with_capacity(pairs.len());
                for &(i0, i1) in pairs {
                    if (masks[i0 as usize] & z_local).count_ones() & 1 == 1 {
                        odd_pairs.push((i0, i1));
                    } else {
                        even_pairs.push((i0, i1));
                    }
                }
                if !even_pairs.is_empty() {
                    apply_sector_pairs(
                        &mut self.state,
                        outer,
                        dim,
                        inner,
                        &even_pairs,
                        u_base,
                        par,
                    );
                }
                if !odd_pairs.is_empty() {
                    apply_sector_pairs(&mut self.state, outer, dim, inner, &odd_pairs, u_neg, par);
                }
            }
            return;
        }

        // Cross-sector Jordan-Wigner Z-string (e.g. interleaved spin ordering).
        let mut z_other_per_sec = vec![0u32; self.sectors.len()];
        for (c, s) in self.sectors.iter().enumerate() {
            if c != sec {
                z_other_per_sec[c] = s.global_to_local_mask(other_z_mask);
            }
        }
        let block = dim * inner;
        if self.sectors.len() == 2 && sec == 1 {
            // Fast path: sec 1 is inner, other sector 0 is outer (one parity bit per row).
            let z_up = z_other_per_sec[0];
            let masks_up = &self.sectors[0].masks;
            let mut even_pairs = Vec::new();
            let mut odd_pairs = Vec::new();
            if z_local != 0 {
                for &(i0, i1) in pairs {
                    if (masks[i0 as usize] & z_local).count_ones() & 1 == 1 {
                        odd_pairs.push((i0, i1));
                    } else {
                        even_pairs.push((i0, i1));
                    }
                }
            }
            let run_row = |(u, row): (usize, &mut [Complex64])| {
                let up_odd = (masks_up[u] & z_up).count_ones() & 1 == 1;
                if z_local == 0 {
                    apply_2x2_single_row_pairs(row, pairs, if up_odd { u_neg } else { u_base });
                } else {
                    apply_2x2_single_row_pairs(
                        row,
                        &even_pairs,
                        if up_odd { u_neg } else { u_base },
                    );
                    apply_2x2_single_row_pairs(
                        row,
                        &odd_pairs,
                        if up_odd { u_base } else { u_neg },
                    );
                }
            };
            #[cfg(feature = "parallel")]
            if par {
                use rayon::prelude::*;
                self.state
                    .par_chunks_exact_mut(dim)
                    .enumerate()
                    .for_each(run_row);
                return;
            }
            for (u, row) in self.state.chunks_exact_mut(dim).enumerate() {
                run_row((u, row));
            }
            return;
        }

        // General cross-sector JW Z-string path.
        for o in 0..outer {
            let base = o * block;
            for &(i0, i1) in pairs {
                let loc_odd = (masks[i0 as usize] & z_local).count_ones() & 1 == 1;
                let off0 = base + (i0 as usize) * inner;
                let off1 = base + (i1 as usize) * inner;
                for j in 0..inner {
                    let flat0 = off0 + j;
                    let basis = self.flat_index_to_basis(flat0);
                    let other_odd = (basis & other_z_mask).count_ones() & 1 == 1;
                    let u = if loc_odd ^ other_odd { u_neg } else { u_base };
                    let a = self.state[flat0];
                    let b = self.state[off1 + j];
                    self.state[flat0] = u[0][0] * a + u[0][1] * b;
                    self.state[off1 + j] = u[1][0] * a + u[1][1] * b;
                }
            }
        }
    }

    fn apply_mix4q(&mut self, mix: &Mix4qOp) {
        let fixed_z_odd = (self.fixed_value & self.fixed_mask & mix.z_mask).count_ones() & 1 == 1;
        for &(s0, u_raw) in &mix.couplings {
            let u_base = if fixed_z_odd {
                negate_off_diag(u_raw)
            } else {
                u_raw
            };
            let u_neg = negate_off_diag(u_base);

            let mut locs = [QubitLoc::Fixed(false); 4];
            for (loc, &q) in locs.iter_mut().zip(&mix.qubits) {
                *loc = self.qubit_map[q];
            }
            if locs.iter().any(|l| matches!(l, QubitLoc::Fixed(_))) {
                // Frozen qubits cannot flip in an active double excitation.
                continue;
            }
            let mut sec_ids = [0usize; 4];
            let mut local_ids = [0usize; 4];
            for b in 0..4 {
                let QubitLoc::Sector { sec, local } = locs[b] else {
                    unreachable!()
                };
                sec_ids[b] = sec;
                local_ids[b] = local;
            }

            if sec_ids[0] == sec_ids[1] && sec_ids[1] == sec_ids[2] && sec_ids[2] == sec_ids[3] {
                // All 4 qubits in one sector.
                let sec = sec_ids[0];
                let mut target_mask = 0u32;
                let mut flip_mask = 0u32;
                for (b, &local_id) in local_ids.iter().enumerate() {
                    let bit = 1u32 << local_id;
                    flip_mask |= bit;
                    if (s0 >> b) & 1 == 1 {
                        target_mask |= bit;
                    }
                }
                let masks = &self.sectors[sec].masks;
                let table = &self.sectors[sec].table;
                let k = self.sectors[sec].k;
                let mut pairs = Vec::new();
                for (idx, &m) in masks.iter().enumerate() {
                    if (m & flip_mask) == target_mask {
                        let partner = table.rank(m ^ flip_mask, k);
                        pairs.push((idx as u32, partner as u32));
                    }
                }
                let outer = self.sectors[sec].outer;
                let dim = self.sectors[sec].dim;
                let inner = self.sectors[sec].inner;
                let z_local = self.sectors[sec].global_to_local_mask(mix.z_mask);
                let sec_global_mask = self.sectors[sec]
                    .qubits
                    .iter()
                    .fold(0u64, |acc, &q| acc | (1u64 << q));
                let other_z_mask = mix.z_mask & !self.fixed_mask & !sec_global_mask;
                let par = use_parallel(self.state.len());

                if other_z_mask == 0 && z_local == 0 {
                    apply_sector_pairs(&mut self.state, outer, dim, inner, &pairs, u_base, par);
                } else {
                    let block = dim * inner;
                    for o in 0..outer {
                        let base = o * block;
                        for &(i0, i1) in &pairs {
                            let off0 = base + (i0 as usize) * inner;
                            let off1 = base + (i1 as usize) * inner;
                            for j in 0..inner {
                                let flat0 = off0 + j;
                                let basis = self.flat_index_to_basis(flat0);
                                let odd =
                                    (basis & mix.z_mask & !self.fixed_mask).count_ones() & 1 == 1;
                                let u = if odd { u_neg } else { u_base };
                                let a = self.state[flat0];
                                let b = self.state[off1 + j];
                                self.state[flat0] = u[0][0] * a + u[0][1] * b;
                                self.state[off1 + j] = u[1][0] * a + u[1][1] * b;
                            }
                        }
                    }
                }
                continue;
            }

            // Two qubits in sector A and two qubits in sector B.
            let sec_a = sec_ids[0];
            let sec_b = sec_ids
                .iter()
                .copied()
                .find(|&s| s != sec_a)
                .expect("4q excitation spans two sectors");
            let (sec_lo, sec_hi) = if sec_a < sec_b {
                (sec_a, sec_b)
            } else {
                (sec_b, sec_a)
            };
            let mut p_lo = 0usize;
            let mut q_lo = 0usize;
            let mut p_hi = 0usize;
            let mut q_hi = 0usize;
            for b in 0..4 {
                let is_one = (s0 >> b) & 1 == 1;
                if sec_ids[b] == sec_lo {
                    if is_one {
                        q_lo = local_ids[b];
                    } else {
                        p_lo = local_ids[b];
                    }
                } else if is_one {
                    q_hi = local_ids[b];
                } else {
                    p_hi = local_ids[b];
                }
            }

            self.sectors[sec_lo].get_or_build_pairs(p_lo, q_lo);
            self.sectors[sec_hi].get_or_build_pairs(p_hi, q_hi);

            if self.sectors.len() == 2 {
                let d_dn = self.sectors[1].dim;
                let pairs_up = &self.sectors[0].pair_cache[&(p_lo, q_lo)];
                let pairs_dn = &self.sectors[1].pair_cache[&(p_hi, q_hi)];
                let z_up = self.sectors[0].global_to_local_mask(mix.z_mask);
                let z_dn = self.sectors[1].global_to_local_mask(mix.z_mask);
                let masks_up = &self.sectors[0].masks;
                let masks_dn = &self.sectors[1].masks;

                if z_up == 0 && z_dn == 0 {
                    #[cfg(feature = "parallel")]
                    if use_parallel(pairs_up.len().saturating_mul(pairs_dn.len()) * 2)
                        && pairs_up.len() >= 4
                    {
                        use rayon::prelude::*;
                        let ptr = crate::backend::SendPtr(self.state.as_mut_ptr());
                        pairs_up.par_iter().for_each(|&(u0, u1)| {
                            let base0 = (u0 as usize) * d_dn;
                            let base1 = (u1 as usize) * d_dn;
                            // SAFETY: Every (u0, u1) pair in pairs_up references two strictly
                            // disjoint rows of length d_dn in self.state.
                            let (row0, row1) = unsafe {
                                (
                                    std::slice::from_raw_parts_mut(
                                        ptr.as_complex_ptr().add(base0),
                                        d_dn,
                                    ),
                                    std::slice::from_raw_parts_mut(
                                        ptr.as_complex_ptr().add(base1),
                                        d_dn,
                                    ),
                                )
                            };
                            apply_2x2_cross_rows_pairs(row0, row1, pairs_dn, u_base);
                        });
                        continue;
                    }
                    for &(u0, u1) in pairs_up {
                        let u0 = u0 as usize;
                        let u1 = u1 as usize;
                        let (lo, hi) = if u0 < u1 {
                            let (left, right) = self.state.split_at_mut(u1 * d_dn);
                            (&mut left[u0 * d_dn..(u0 + 1) * d_dn], &mut right[..d_dn])
                        } else {
                            let (left, right) = self.state.split_at_mut(u0 * d_dn);
                            (&mut right[..d_dn], &mut left[u1 * d_dn..(u1 + 1) * d_dn])
                        };
                        apply_2x2_cross_rows_pairs(lo, hi, pairs_dn, u_base);
                    }
                } else {
                    for &(u0, u1) in pairs_up {
                        let up_odd = (masks_up[u0 as usize] & z_up).count_ones() & 1 == 1;
                        let base0 = (u0 as usize) * d_dn;
                        let base1 = (u1 as usize) * d_dn;
                        for &(d0, d1) in pairs_dn {
                            let dn_odd = (masks_dn[d0 as usize] & z_dn).count_ones() & 1 == 1;
                            let u = if up_odd ^ dn_odd { u_neg } else { u_base };
                            let i0 = base0 + d0 as usize;
                            let i1 = base1 + d1 as usize;
                            let a = self.state[i0];
                            let b = self.state[i1];
                            self.state[i0] = u[0][0] * a + u[0][1] * b;
                            self.state[i1] = u[1][0] * a + u[1][1] * b;
                        }
                    }
                }
            } else {
                // MultiSector (>= 3 sectors): iterate remaining sector coordinates.
                let pairs_lo = self.sectors[sec_lo].pair_cache[&(p_lo, q_lo)].clone();
                let pairs_hi = self.sectors[sec_hi].pair_cache[&(p_hi, q_hi)].clone();
                let inner_lo = self.sectors[sec_lo].inner;
                let inner_hi = self.sectors[sec_hi].inner;
                let other_secs: Vec<(usize, usize)> = (0..self.sectors.len())
                    .filter(|&c| c != sec_lo && c != sec_hi)
                    .map(|c| (self.sectors[c].dim, self.sectors[c].inner))
                    .collect();
                let mut coords = vec![0usize; other_secs.len()];
                loop {
                    let base: usize = coords
                        .iter()
                        .zip(&other_secs)
                        .map(|(&idx, &(_, stride))| idx * stride)
                        .sum();
                    for &(u0, u1) in &pairs_lo {
                        for &(d0, d1) in &pairs_hi {
                            let i0 = base + (u0 as usize) * inner_lo + (d0 as usize) * inner_hi;
                            let i1 = base + (u1 as usize) * inner_lo + (d1 as usize) * inner_hi;
                            let odd = if mix.z_mask == 0 {
                                false
                            } else {
                                let basis = self.flat_index_to_basis(i0);
                                (basis & mix.z_mask & !self.fixed_mask).count_ones() & 1 == 1
                            };
                            let u = if odd { u_neg } else { u_base };
                            let a = self.state[i0];
                            let b = self.state[i1];
                            self.state[i0] = u[0][0] * a + u[0][1] * b;
                            self.state[i1] = u[1][0] * a + u[1][1] * b;
                        }
                    }
                    let mut done = other_secs.is_empty();
                    let mut pos = other_secs.len();
                    while pos > 0 {
                        pos -= 1;
                        coords[pos] += 1;
                        if coords[pos] < other_secs[pos].0 {
                            break;
                        }
                        coords[pos] = 0;
                        if pos == 0 {
                            done = true;
                        }
                    }
                    if done {
                        break;
                    }
                }
            }
        }
    }

    pub(super) fn expect_pauli_masks(&self, masks: &[(u64, u64, u32)]) -> Vec<f64> {
        let mut results = vec![0.0f64; masks.len()];
        let mut diag_indices = Vec::new();
        let mut diag_zmasks = Vec::new();
        for (i, &(xm, zm, ny)) in masks.iter().enumerate() {
            if xm == 0 {
                diag_indices.push(i);
                diag_zmasks.push(zm);
            } else {
                results[i] = self.pauli_sandwich(self, xm, zm, ny).re;
            }
        }
        if !diag_indices.is_empty() {
            let diag_vals = self.expect_diag_batch(&diag_zmasks);
            for (idx, val) in diag_indices.into_iter().zip(diag_vals) {
                results[idx] = val;
            }
        }
        results
    }

    pub(super) fn expect_weighted_masks(&self, terms: &[(f64, u64, u64, u32)]) -> f64 {
        let mut diag_z = Vec::new();
        let mut diag_c = Vec::new();
        let mut total = 0.0f64;
        for &(coeff, xm, zm, ny) in terms {
            if coeff == 0.0 {
                continue;
            }
            if xm == 0 {
                diag_z.push(zm);
                diag_c.push(coeff);
            } else {
                total += coeff * self.pauli_sandwich(self, xm, zm, ny).re;
            }
        }
        if !diag_z.is_empty() {
            let vals = self.expect_diag_batch(&diag_z);
            for (c, v) in diag_c.into_iter().zip(vals) {
                total += c * v;
            }
        }
        total
    }

    fn expect_diag_batch(&self, zmasks: &[u64]) -> Vec<f64> {
        if self.sectors.len() == 2 {
            return self.expect_diag_batch_2sec(zmasks);
        }
        let mut sums = vec![0.0f64; zmasks.len()];
        for (flat, amp) in self.state.iter().enumerate() {
            let p = amp.norm_sqr();
            if p == 0.0 {
                continue;
            }
            let basis = self.flat_index_to_basis(flat);
            for (acc, &zm) in sums.iter_mut().zip(zmasks) {
                if (basis & zm).count_ones() & 1 == 1 {
                    *acc -= p;
                } else {
                    *acc += p;
                }
            }
        }
        sums
    }

    fn expect_diag_batch_2sec(&self, zmasks: &[u64]) -> Vec<f64> {
        let d_up = self.sectors[0].dim;
        let d_dn = self.sectors[1].dim;
        let masks_up = &self.sectors[0].masks;
        let masks_dn = &self.sectors[1].masks;

        let mut results = vec![0.0f64; zmasks.len()];
        let mut up_only = Vec::new();
        let mut dn_only = Vec::new();
        let mut both = Vec::new();

        for (idx, &zm) in zmasks.iter().enumerate() {
            let fixed_sign = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            let z_up = self.sectors[0].global_to_local_mask(zm);
            let z_dn = self.sectors[1].global_to_local_mask(zm);
            match (z_up == 0, z_dn == 0) {
                (true, true) => results[idx] = fixed_sign,
                (false, true) => up_only.push((idx, z_up, fixed_sign)),
                (true, false) => dn_only.push((idx, z_dn, fixed_sign)),
                (false, false) => both.push((idx, z_up, z_dn, fixed_sign)),
            }
        }

        if !up_only.is_empty() || !dn_only.is_empty() {
            let mut p_up = vec![0.0f64; d_up];
            let mut p_dn = vec![0.0f64; d_dn];
            for (u, row) in self.state.chunks_exact(d_dn).enumerate() {
                let mut r_sum = 0.0;
                for (d, amp) in row.iter().enumerate() {
                    let p = amp.norm_sqr();
                    r_sum += p;
                    p_dn[d] += p;
                }
                p_up[u] = r_sum;
            }
            for &(idx, z_up, fixed_sign) in &up_only {
                let mut acc = 0.0;
                for (&p, &m) in p_up.iter().zip(masks_up) {
                    acc += if (m & z_up).count_ones() & 1 == 1 {
                        -p
                    } else {
                        p
                    };
                }
                results[idx] = acc * fixed_sign;
            }
            for &(idx, z_dn, fixed_sign) in &dn_only {
                let mut acc = 0.0;
                for (&p, &m) in p_dn.iter().zip(masks_dn) {
                    acc += if (m & z_dn).count_ones() & 1 == 1 {
                        -p
                    } else {
                        p
                    };
                }
                results[idx] = acc * fixed_sign;
            }
        }

        if !both.is_empty() {
            let row_eval = |u: usize, row: &[Complex64], acc: &mut [f64]| {
                let m_up = masks_up[u];
                for (k, &(_, z_up, z_dn, fixed_sign)) in both.iter().enumerate() {
                    let s_up = if (m_up & z_up).count_ones() & 1 == 1 {
                        -fixed_sign
                    } else {
                        fixed_sign
                    };
                    let mut sum = 0.0;
                    for (amp, &md) in row.iter().zip(masks_dn) {
                        let p = amp.norm_sqr();
                        sum += if (md & z_dn).count_ones() & 1 == 1 {
                            -p
                        } else {
                            p
                        };
                    }
                    acc[k] += s_up * sum;
                }
            };
            let totals = {
                #[cfg(feature = "parallel")]
                if use_parallel(self.state.len()) {
                    use rayon::prelude::*;
                    self.state
                        .par_chunks_exact(d_dn)
                        .enumerate()
                        .fold(
                            || vec![0.0f64; both.len()],
                            |mut acc, (u, row)| {
                                row_eval(u, row, &mut acc);
                                acc
                            },
                        )
                        .reduce(
                            || vec![0.0f64; both.len()],
                            |mut a, b| {
                                for (dst, src) in a.iter_mut().zip(b) {
                                    *dst += src;
                                }
                                a
                            },
                        )
                } else {
                    let mut acc = vec![0.0f64; both.len()];
                    for (u, row) in self.state.chunks_exact(d_dn).enumerate() {
                        row_eval(u, row, &mut acc);
                    }
                    acc
                }
                #[cfg(not(feature = "parallel"))]
                {
                    let mut acc = vec![0.0f64; both.len()];
                    for (u, row) in self.state.chunks_exact(d_dn).enumerate() {
                        row_eval(u, row, &mut acc);
                    }
                    acc
                }
            };
            for (val, &(idx, _, _, _)) in totals.into_iter().zip(&both) {
                results[idx] = val;
            }
        }
        results
    }

    /// Compute `<lambda | P | self>` inside the conserved subspace.
    pub(super) fn pauli_sandwich(
        &self,
        lambda: &Self,
        xmask: u64,
        zmask: u64,
        num_y: u32,
    ) -> Complex64 {
        let zero = Complex64::new(0.0, 0.0);
        if (xmask & self.fixed_mask) != 0 {
            return zero;
        }
        let fixed_sign = if (self.fixed_value & self.fixed_mask & zmask).count_ones() & 1 == 1 {
            -1.0
        } else {
            1.0
        };
        let phase = i_pow(num_y) * fixed_sign;

        if self.sectors.len() == 2 {
            let x_up = self.sectors[0].global_to_local_mask(xmask);
            let x_dn = self.sectors[1].global_to_local_mask(xmask);
            if !x_up.count_ones().is_multiple_of(2) || !x_dn.count_ones().is_multiple_of(2) {
                return zero;
            }
            let z_up = self.sectors[0].global_to_local_mask(zmask);
            let z_dn = self.sectors[1].global_to_local_mask(zmask);
            let d_dn = self.sectors[1].dim;
            let masks_up = &self.sectors[0].masks;
            let masks_dn = &self.sectors[1].masks;

            if x_up == 0 && x_dn == 0 {
                let mut acc = zero;
                for (u, (l_row, p_row)) in lambda
                    .state
                    .chunks_exact(d_dn)
                    .zip(self.state.chunks_exact(d_dn))
                    .enumerate()
                {
                    let s_up = if (masks_up[u] & z_up).count_ones() & 1 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    let mut row_acc = zero;
                    for ((&la, &pa), &md) in l_row.iter().zip(p_row).zip(masks_dn) {
                        let prod = la.conj() * pa;
                        row_acc += if (md & z_dn).count_ones() & 1 == 1 {
                            -prod
                        } else {
                            prod
                        };
                    }
                    acc += row_acc * s_up;
                }
                return acc * phase;
            }

            if x_dn == 0 {
                let up_trans = sector_pauli_transitions(&self.sectors[0], x_up, z_up);
                let eval_entry = |&(u0, u1, s_up): &(u32, u32, f64)| -> Complex64 {
                    let l_row = &lambda.state[u1 as usize * d_dn..(u1 as usize + 1) * d_dn];
                    let p_row = &self.state[u0 as usize * d_dn..(u0 as usize + 1) * d_dn];
                    if z_dn == 0 {
                        dot_rows(l_row, p_row) * s_up
                    } else {
                        let mut acc = zero;
                        for ((&la, &pa), &md) in l_row.iter().zip(p_row).zip(masks_dn) {
                            let prod = la.conj() * pa;
                            acc += if (md & z_dn).count_ones() & 1 == 1 {
                                -prod
                            } else {
                                prod
                            };
                        }
                        acc * s_up
                    }
                };
                #[cfg(feature = "parallel")]
                if use_parallel(up_trans.len() * d_dn) {
                    use rayon::prelude::*;
                    let sum: Complex64 = up_trans.par_iter().map(eval_entry).sum();
                    return sum * phase;
                }
                let sum: Complex64 = up_trans.iter().map(eval_entry).sum();
                return sum * phase;
            }

            if x_up == 0 {
                let dn_trans = sector_pauli_transitions(&self.sectors[1], x_dn, z_dn);
                let eval_row = |(u, (l_row, p_row)): (usize, (&[Complex64], &[Complex64]))| {
                    let s_up = if (masks_up[u] & z_up).count_ones() & 1 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    let mut acc = zero;
                    for &(d0, d1, s_dn) in &dn_trans {
                        acc += l_row[d1 as usize].conj() * p_row[d0 as usize] * s_dn;
                    }
                    acc * s_up
                };
                #[cfg(feature = "parallel")]
                if use_parallel(self.sectors[0].dim * dn_trans.len()) {
                    use rayon::prelude::*;
                    let sum: Complex64 = lambda
                        .state
                        .par_chunks_exact(d_dn)
                        .zip(self.state.par_chunks_exact(d_dn))
                        .enumerate()
                        .map(eval_row)
                        .sum();
                    return sum * phase;
                }
                let sum: Complex64 = lambda
                    .state
                    .chunks_exact(d_dn)
                    .zip(self.state.chunks_exact(d_dn))
                    .enumerate()
                    .map(eval_row)
                    .sum();
                return sum * phase;
            }

            let up_trans = sector_pauli_transitions(&self.sectors[0], x_up, z_up);
            let dn_trans = sector_pauli_transitions(&self.sectors[1], x_dn, z_dn);
            let mut sum = zero;
            for &(u0, u1, s_up) in &up_trans {
                let l_row = &lambda.state[u1 as usize * d_dn..(u1 as usize + 1) * d_dn];
                let p_row = &self.state[u0 as usize * d_dn..(u0 as usize + 1) * d_dn];
                let mut r_acc = zero;
                for &(d0, d1, s_dn) in &dn_trans {
                    r_acc += l_row[d1 as usize].conj() * p_row[d0 as usize] * s_dn;
                }
                sum += r_acc * s_up;
            }
            return sum * phase;
        }

        // General multi-sector Pauli sandwich.
        let mut trans_per_sec = Vec::with_capacity(self.sectors.len());
        for sec in &self.sectors {
            let xm_loc = sec.global_to_local_mask(xmask);
            if !xm_loc.count_ones().is_multiple_of(2) {
                return zero;
            }
            let zm_loc = sec.global_to_local_mask(zmask);
            trans_per_sec.push(sector_pauli_transitions(sec, xm_loc, zm_loc));
        }
        let mut acc = zero;
        self.visit_multi_transitions(&trans_per_sec, 0, 0, 0, 1.0, &mut |src, dst, sign| {
            acc += lambda.state[dst].conj() * self.state[src] * sign;
        });
        acc * phase
    }

    fn visit_multi_transitions(
        &self,
        trans: &[Vec<(u32, u32, f64)>],
        sec: usize,
        src: usize,
        dst: usize,
        sign: f64,
        f: &mut impl FnMut(usize, usize, f64),
    ) {
        if sec == self.sectors.len() {
            f(src, dst, sign);
            return;
        }
        let stride = self.sectors[sec].inner;
        for &(i0, i1, s) in &trans[sec] {
            self.visit_multi_transitions(
                trans,
                sec + 1,
                src + (i0 as usize) * stride,
                dst + (i1 as usize) * stride,
                sign * s,
                f,
            );
        }
    }

    /// Evaluate `Im <lambda | Z_S | self>` for a batch of Z-masks in one pass.
    pub(super) fn diag_sandwiches_im(&self, lambda: &Self, zmasks: &[u64]) -> Vec<f64> {
        if zmasks.is_empty() {
            return Vec::new();
        }
        if self.sectors.len() == 2 {
            let d_up = self.sectors[0].dim;
            let d_dn = self.sectors[1].dim;
            let masks_up = &self.sectors[0].masks;
            let masks_dn = &self.sectors[1].masks;
            let mut results = vec![0.0f64; zmasks.len()];
            let mut up_only = Vec::new();
            let mut dn_only = Vec::new();
            let mut both = Vec::new();
            for (idx, &zm) in zmasks.iter().enumerate() {
                let fixed_sign = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1
                {
                    -1.0
                } else {
                    1.0
                };
                let z_up = self.sectors[0].global_to_local_mask(zm);
                let z_dn = self.sectors[1].global_to_local_mask(zm);
                match (z_up == 0, z_dn == 0) {
                    (true, true) => results[idx] = 0.0,
                    (false, true) => up_only.push((idx, z_up, fixed_sign)),
                    (true, false) => dn_only.push((idx, z_dn, fixed_sign)),
                    (false, false) => both.push((idx, z_up, z_dn, fixed_sign)),
                }
            }
            if !up_only.is_empty() || !dn_only.is_empty() {
                let mut im_up = vec![0.0f64; d_up];
                let mut im_dn = vec![0.0f64; d_dn];
                for (u, (l_row, p_row)) in lambda
                    .state
                    .chunks_exact(d_dn)
                    .zip(self.state.chunks_exact(d_dn))
                    .enumerate()
                {
                    let mut r_sum = 0.0;
                    for (d, (&la, &pa)) in l_row.iter().zip(p_row).enumerate() {
                        let im = la.re * pa.im - la.im * pa.re;
                        r_sum += im;
                        im_dn[d] += im;
                    }
                    im_up[u] = r_sum;
                }
                for &(idx, z_up, fixed_sign) in &up_only {
                    let mut acc = 0.0;
                    for (&v, &m) in im_up.iter().zip(masks_up) {
                        acc += if (m & z_up).count_ones() & 1 == 1 {
                            -v
                        } else {
                            v
                        };
                    }
                    results[idx] = acc * fixed_sign;
                }
                for &(idx, z_dn, fixed_sign) in &dn_only {
                    let mut acc = 0.0;
                    for (&v, &m) in im_dn.iter().zip(masks_dn) {
                        acc += if (m & z_dn).count_ones() & 1 == 1 {
                            -v
                        } else {
                            v
                        };
                    }
                    results[idx] = acc * fixed_sign;
                }
            }
            if !both.is_empty() {
                let row_eval =
                    |u: usize, l_row: &[Complex64], p_row: &[Complex64], acc: &mut [f64]| {
                        let m_up = masks_up[u];
                        for (k, &(_, z_up, z_dn, fixed_sign)) in both.iter().enumerate() {
                            let s_up = if (m_up & z_up).count_ones() & 1 == 1 {
                                -fixed_sign
                            } else {
                                fixed_sign
                            };
                            let mut sum = 0.0;
                            for ((&la, &pa), &md) in l_row.iter().zip(p_row).zip(masks_dn) {
                                let im = la.re * pa.im - la.im * pa.re;
                                sum += if (md & z_dn).count_ones() & 1 == 1 {
                                    -im
                                } else {
                                    im
                                };
                            }
                            acc[k] += s_up * sum;
                        }
                    };
                let totals = {
                    #[cfg(feature = "parallel")]
                    if use_parallel(self.state.len()) {
                        use rayon::prelude::*;
                        lambda
                            .state
                            .par_chunks_exact(d_dn)
                            .zip(self.state.par_chunks_exact(d_dn))
                            .enumerate()
                            .fold(
                                || vec![0.0f64; both.len()],
                                |mut acc, (u, (l_row, p_row))| {
                                    row_eval(u, l_row, p_row, &mut acc);
                                    acc
                                },
                            )
                            .reduce(
                                || vec![0.0f64; both.len()],
                                |mut a, b| {
                                    for (dst, src) in a.iter_mut().zip(b) {
                                        *dst += src;
                                    }
                                    a
                                },
                            )
                    } else {
                        let mut acc = vec![0.0f64; both.len()];
                        for (u, (l_row, p_row)) in lambda
                            .state
                            .chunks_exact(d_dn)
                            .zip(self.state.chunks_exact(d_dn))
                            .enumerate()
                        {
                            row_eval(u, l_row, p_row, &mut acc);
                        }
                        acc
                    }
                    #[cfg(not(feature = "parallel"))]
                    {
                        let mut acc = vec![0.0f64; both.len()];
                        for (u, (l_row, p_row)) in lambda
                            .state
                            .chunks_exact(d_dn)
                            .zip(self.state.chunks_exact(d_dn))
                            .enumerate()
                        {
                            row_eval(u, l_row, p_row, &mut acc);
                        }
                        acc
                    }
                };
                for (val, &(idx, _, _, _)) in totals.into_iter().zip(&both) {
                    results[idx] = val;
                }
            }
            return results;
        }

        let mut sums = vec![0.0f64; zmasks.len()];
        for (flat, (&la, &pa)) in lambda.state.iter().zip(&self.state).enumerate() {
            let im = la.re * pa.im - la.im * pa.re;
            let basis = self.flat_index_to_basis(flat);
            for (acc, &zm) in sums.iter_mut().zip(zmasks) {
                *acc += if (basis & zm).count_ones() & 1 == 1 {
                    -im
                } else {
                    im
                };
            }
        }
        sums
    }

    /// Populate `lambda = P_S H |self>` and return `Re <self | lambda> = <H>`.
    pub(super) fn apply_hamiltonian_projected(
        &self,
        terms: &[(f64, u64, u64, u32)],
        lambda: &mut Self,
    ) -> f64 {
        lambda.state.fill(Complex64::new(0.0, 0.0));
        let mut diag_terms: Vec<(f64, u64)> = Vec::new();
        let mut offdiag_terms: Vec<(f64, u64, u64, u32)> = Vec::new();
        for &(coeff, xm, zm, ny) in terms {
            if coeff == 0.0 || (xm & self.fixed_mask) != 0 {
                continue;
            }
            if xm == 0 {
                diag_terms.push((coeff, zm));
            } else {
                offdiag_terms.push((coeff, xm, zm, ny));
            }
        }

        // Accumulate all diagonal terms in one pass.
        if !diag_terms.is_empty() {
            if self.sectors.len() == 2 {
                let d_up = self.sectors[0].dim;
                let d_dn = self.sectors[1].dim;
                let masks_up = &self.sectors[0].masks;
                let masks_dn = &self.sectors[1].masks;
                let mut h_up = vec![0.0f64; d_up];
                let mut h_dn = vec![0.0f64; d_dn];
                let mut h_cross = Vec::new();
                let mut h_const = 0.0f64;
                for &(coeff, zm) in &diag_terms {
                    let c = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                        -coeff
                    } else {
                        coeff
                    };
                    let z_up = self.sectors[0].global_to_local_mask(zm);
                    let z_dn = self.sectors[1].global_to_local_mask(zm);
                    match (z_up == 0, z_dn == 0) {
                        (true, true) => h_const += c,
                        (false, true) => {
                            for (slot, &m) in h_up.iter_mut().zip(masks_up) {
                                *slot += if (m & z_up).count_ones() & 1 == 1 {
                                    -c
                                } else {
                                    c
                                };
                            }
                        }
                        (true, false) => {
                            for (slot, &m) in h_dn.iter_mut().zip(masks_dn) {
                                *slot += if (m & z_dn).count_ones() & 1 == 1 {
                                    -c
                                } else {
                                    c
                                };
                            }
                        }
                        (false, false) => h_cross.push((c, z_up, z_dn)),
                    }
                }
                let fill_row = |(u, (l_row, p_row)): (usize, (&mut [Complex64], &[Complex64]))| {
                    let m_up = masks_up[u];
                    let base = h_const + h_up[u];
                    for d in 0..d_dn {
                        let md = masks_dn[d];
                        let mut h = base + h_dn[d];
                        for &(c, z_up, z_dn) in &h_cross {
                            let odd = ((m_up & z_up).count_ones() + (md & z_dn).count_ones()) & 1;
                            h += if odd == 1 { -c } else { c };
                        }
                        l_row[d] += p_row[d] * h;
                    }
                };
                #[cfg(feature = "parallel")]
                if use_parallel(self.state.len()) {
                    use rayon::prelude::*;
                    lambda
                        .state
                        .par_chunks_exact_mut(d_dn)
                        .zip(self.state.par_chunks_exact(d_dn))
                        .enumerate()
                        .for_each(fill_row);
                } else {
                    for (u, pair) in lambda
                        .state
                        .chunks_exact_mut(d_dn)
                        .zip(self.state.chunks_exact(d_dn))
                        .enumerate()
                    {
                        fill_row((u, pair));
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (u, pair) in lambda
                    .state
                    .chunks_exact_mut(d_dn)
                    .zip(self.state.chunks_exact(d_dn))
                    .enumerate()
                {
                    fill_row((u, pair));
                }
            } else {
                for (flat, (la, &pa)) in lambda.state.iter_mut().zip(&self.state).enumerate() {
                    let basis = self.flat_index_to_basis(flat);
                    let mut h = 0.0;
                    for &(coeff, zm) in &diag_terms {
                        h += if (basis & zm).count_ones() & 1 == 1 {
                            -coeff
                        } else {
                            coeff
                        };
                    }
                    *la += pa * h;
                }
            }
        }

        // Accumulate off-diagonal terms inside the conserved subspace.
        for &(coeff, xm, zm, ny) in &offdiag_terms {
            let fixed_sign = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            let factor = i_pow(ny) * (coeff * fixed_sign);
            if self.sectors.len() == 2 {
                let x_up = self.sectors[0].global_to_local_mask(xm);
                let x_dn = self.sectors[1].global_to_local_mask(xm);
                if !x_up.count_ones().is_multiple_of(2) || !x_dn.count_ones().is_multiple_of(2) {
                    continue;
                }
                let z_up = self.sectors[0].global_to_local_mask(zm);
                let z_dn = self.sectors[1].global_to_local_mask(zm);
                let d_dn = self.sectors[1].dim;
                let masks_up = &self.sectors[0].masks;
                let masks_dn = &self.sectors[1].masks;

                if x_dn == 0 {
                    let up_trans = sector_pauli_transitions(&self.sectors[0], x_up, z_up);
                    for &(u0, u1, s_up) in &up_trans {
                        let f = factor * s_up;
                        let p_row = &self.state[u0 as usize * d_dn..(u0 as usize + 1) * d_dn];
                        let l_row = &mut lambda.state[u1 as usize * d_dn..(u1 as usize + 1) * d_dn];
                        if z_dn == 0 {
                            for (la, &pa) in l_row.iter_mut().zip(p_row) {
                                *la += f * pa;
                            }
                        } else {
                            for ((la, &pa), &md) in l_row.iter_mut().zip(p_row).zip(masks_dn) {
                                let s = if (md & z_dn).count_ones() & 1 == 1 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                *la += f * s * pa;
                            }
                        }
                    }
                } else if x_up == 0 {
                    let dn_trans = sector_pauli_transitions(&self.sectors[1], x_dn, z_dn);
                    let apply_row =
                        |(u, (l_row, p_row)): (usize, (&mut [Complex64], &[Complex64]))| {
                            let s_up = if (masks_up[u] & z_up).count_ones() & 1 == 1 {
                                -1.0
                            } else {
                                1.0
                            };
                            let f = factor * s_up;
                            for &(d0, d1, s_dn) in &dn_trans {
                                l_row[d1 as usize] += f * s_dn * p_row[d0 as usize];
                            }
                        };
                    #[cfg(feature = "parallel")]
                    if use_parallel(self.state.len()) {
                        use rayon::prelude::*;
                        lambda
                            .state
                            .par_chunks_exact_mut(d_dn)
                            .zip(self.state.par_chunks_exact(d_dn))
                            .enumerate()
                            .for_each(apply_row);
                    } else {
                        for (u, pair) in lambda
                            .state
                            .chunks_exact_mut(d_dn)
                            .zip(self.state.chunks_exact(d_dn))
                            .enumerate()
                        {
                            apply_row((u, pair));
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    for (u, pair) in lambda
                        .state
                        .chunks_exact_mut(d_dn)
                        .zip(self.state.chunks_exact(d_dn))
                        .enumerate()
                    {
                        apply_row((u, pair));
                    }
                } else {
                    let up_trans = sector_pauli_transitions(&self.sectors[0], x_up, z_up);
                    let dn_trans = sector_pauli_transitions(&self.sectors[1], x_dn, z_dn);
                    for &(u0, u1, s_up) in &up_trans {
                        let f = factor * s_up;
                        let p_row = &self.state[u0 as usize * d_dn..(u0 as usize + 1) * d_dn];
                        let l_row = &mut lambda.state[u1 as usize * d_dn..(u1 as usize + 1) * d_dn];
                        for &(d0, d1, s_dn) in &dn_trans {
                            l_row[d1 as usize] += f * s_dn * p_row[d0 as usize];
                        }
                    }
                }
            } else {
                let mut trans_per_sec = Vec::with_capacity(self.sectors.len());
                let mut valid = true;
                for sec in &self.sectors {
                    let xm_loc = sec.global_to_local_mask(xm);
                    if !xm_loc.count_ones().is_multiple_of(2) {
                        valid = false;
                        break;
                    }
                    let zm_loc = sec.global_to_local_mask(zm);
                    trans_per_sec.push(sector_pauli_transitions(sec, xm_loc, zm_loc));
                }
                if !valid {
                    continue;
                }
                self.visit_multi_transitions(
                    &trans_per_sec,
                    0,
                    0,
                    0,
                    1.0,
                    &mut |src, dst, sign| {
                        lambda.state[dst] += factor * sign * self.state[src];
                    },
                );
            }
        }

        let mut val = 0.0f64;
        for (&pa, &la) in self.state.iter().zip(&lambda.state) {
            val += pa.re * la.re + pa.im * la.im;
        }
        val
    }

    pub(super) fn marginals(&self) -> Vec<(f64, f64)> {
        let mut p1 = vec![0.0f64; self.num_qubits];
        for (q, &loc) in self.qubit_map.iter().enumerate() {
            if let QubitLoc::Fixed(true) = loc {
                p1[q] = 1.0;
            }
        }

        if self.sectors.len() == 2 {
            let d_up = self.sectors[0].dim;
            let d_dn = self.sectors[1].dim;
            let mut m_up = vec![0.0f64; d_up];
            let mut m_dn = vec![0.0f64; d_dn];
            for (u, row) in self.state.chunks_exact(d_dn).enumerate() {
                let mut r_sum = 0.0;
                for (d, amp) in row.iter().enumerate() {
                    let p = amp.norm_sqr();
                    r_sum += p;
                    m_dn[d] += p;
                }
                m_up[u] = r_sum;
            }
            for (&p, &mask) in m_up.iter().zip(&self.sectors[0].masks) {
                let mut m = mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    p1[self.sectors[0].qubits[b]] += p;
                    m &= m - 1;
                }
            }
            for (&p, &mask) in m_dn.iter().zip(&self.sectors[1].masks) {
                let mut m = mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    p1[self.sectors[1].qubits[b]] += p;
                    m &= m - 1;
                }
            }
        } else {
            for (flat, amp) in self.state.iter().enumerate() {
                let p = amp.norm_sqr();
                if p == 0.0 {
                    continue;
                }
                let mut rem = flat;
                for sec in &self.sectors {
                    let idx = rem / sec.inner;
                    rem %= sec.inner;
                    let mut m = sec.masks[idx];
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        p1[sec.qubits[b]] += p;
                        m &= m - 1;
                    }
                }
            }
        }

        p1.into_iter()
            .map(|p| {
                let p1 = p.clamp(0.0, 1.0);
                (1.0 - p1, p1)
            })
            .collect()
    }

    pub(super) fn sample_basis_states(&self, num_shots: usize, seed: u64) -> BasisSamples {
        let mut samples = BasisSamples::new(num_shots, self.num_qubits);
        if num_shots == 0 {
            return samples;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut draws: Vec<(f64, usize)> = (0..num_shots)
            .map(|shot| (rng.random::<f64>(), shot))
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let total: f64 = self.state.iter().map(Complex64::norm_sqr).sum();
        let inv_total = if total > 0.0 { 1.0 / total } else { 0.0 };

        let mut acc = 0.0f64;
        let mut cursor = 0usize;
        for (flat, amp) in self.state.iter().enumerate() {
            acc += amp.norm_sqr() * inv_total;
            if cursor < draws.len() && draws[cursor].0 <= acc {
                let basis = self.flat_index_to_basis(flat) as usize;
                while cursor < draws.len() && draws[cursor].0 <= acc {
                    samples.set_index(draws[cursor].1, basis);
                    cursor += 1;
                }
                if cursor == draws.len() {
                    break;
                }
            }
        }
        if cursor < draws.len() {
            let last_basis = self.flat_index_to_basis(self.state.len() - 1) as usize;
            for &(_, shot) in &draws[cursor..] {
                samples.set_index(shot, last_basis);
            }
        }
        samples
    }

    #[cfg(test)]
    pub(super) fn to_dense_state(&self) -> Vec<Complex64> {
        let mut dense = vec![Complex64::new(0.0, 0.0); 1usize << self.num_qubits];
        for (flat, &amp) in self.state.iter().enumerate() {
            let basis = self.flat_index_to_basis(flat) as usize;
            dense[basis] = amp;
        }
        dense
    }
}
