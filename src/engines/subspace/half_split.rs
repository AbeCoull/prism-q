//! Single-sector `U(1)` half-split subspace statevector (`k = k_L + k_R`).

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::{BasisSamples, is_phase_one, reserve_dense_output};
use crate::error::Result;
use crate::hash::FxHashMap;
use crate::observable::i_pow;

use super::detect::{DiagOp, Mix2qOp, Mix4qOp, SubspaceOp, SubspacePlan};
use super::kernels::{
    CombinadicTable, apply_2x2_contiguous_rows, apply_2x2_cross_rows_pairs,
    apply_2x2_single_row_pairs, apply_2x2_two_rows_pairs, build_insert_pairs, build_pair_table,
    build_remove_pairs, dot_rows, fill_phase_lut, generate_masks, mul_slices_complex,
    negate_off_diag, scale_slice_complex,
};

#[cfg(feature = "parallel")]
const PAR_MIN_ELEMS: usize = 1 << 14;

#[cfg(feature = "parallel")]
#[inline(always)]
fn use_parallel(len: usize) -> bool {
    len >= PAR_MIN_ELEMS && !crate::backend::serial_kernels()
}

#[derive(Debug, Clone, Copy)]
enum HalfLoc {
    Fixed(bool),
    Left(usize),
    Right(usize),
}

#[derive(Debug, Clone)]
struct HalfBlock {
    k_l: usize,
    k_r: usize,
    d_l: usize,
    d_r: usize,
    offset: usize,
    masks_l: Vec<u32>,
    masks_r: Vec<u32>,
}

impl HalfBlock {
    #[inline(always)]
    fn len(&self) -> usize {
        self.d_l * self.d_r
    }
}

/// Zero-hash subspace statevector for a single conserved `U(1)` sector split into left
/// and right halves `(k_L, k_R)` with `k_L + k_R = k`.
#[derive(Debug, Clone)]
pub(super) struct HalfSplitSubspaceSv {
    num_qubits: usize,
    fixed_mask: u64,
    fixed_value: u64,
    l_qubits: Vec<usize>,
    r_qubits: Vec<usize>,
    k: usize,
    k_l_min: usize,
    k_l_max: usize,
    blocks: Vec<HalfBlock>,
    table_l: CombinadicTable,
    table_r: CombinadicTable,
    intra_l_cache: FxHashMap<(usize, usize, usize), Vec<(u32, u32)>>,
    intra_r_cache: FxHashMap<(usize, usize, usize), Vec<(u32, u32)>>,
    cross_l_cache: FxHashMap<(usize, usize), Vec<(u32, u32)>>,
    cross_r_cache: FxHashMap<(usize, usize), Vec<(u32, u32)>>,
    qubit_map: Vec<HalfLoc>,
    state: Vec<Complex64>,
}

impl HalfSplitSubspaceSv {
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
        debug_assert_eq!(plan.sectors.len(), 1);
        let spec = &plan.sectors[0];
        let m = spec.qubits.len();
        let k = spec.k;
        let n_l = m / 2;
        let n_r = m - n_l;
        let l_qubits = spec.qubits[..n_l].to_vec();
        let r_qubits = spec.qubits[n_l..].to_vec();

        let mut qubit_map = vec![HalfLoc::Fixed(false); plan.num_qubits];
        for (q, slot) in qubit_map.iter_mut().enumerate() {
            *slot = HalfLoc::Fixed((plan.fixed_value >> q) & 1 == 1);
        }
        for (local, &q) in l_qubits.iter().enumerate() {
            qubit_map[q] = HalfLoc::Left(local);
        }
        for (local, &q) in r_qubits.iter().enumerate() {
            qubit_map[q] = HalfLoc::Right(local);
        }

        let k_l_min = k.saturating_sub(n_r);
        let k_l_max = k.min(n_l);
        let table_l = CombinadicTable::new(n_l, k_l_max);
        let table_r = CombinadicTable::new(n_r, k.min(n_r));

        let mut blocks = Vec::with_capacity(k_l_max - k_l_min + 1);
        let mut offset = 0usize;
        for k_l in k_l_min..=k_l_max {
            let k_r = k - k_l;
            let masks_l = generate_masks(n_l, k_l);
            let masks_r = generate_masks(n_r, k_r);
            let d_l = masks_l.len();
            let d_r = masks_r.len();
            blocks.push(HalfBlock {
                k_l,
                k_r,
                d_l,
                d_r,
                offset,
                masks_l,
                masks_r,
            });
            offset += d_l * d_r;
        }
        debug_assert_eq!(offset, plan.dim_sub);

        let mut state = Vec::new();
        reserve_dense_output(&mut state, offset, "Statevector", "subspace state")?;
        state.resize(offset, Complex64::new(0.0, 0.0));

        Ok(Self {
            num_qubits: plan.num_qubits,
            fixed_mask: plan.fixed_mask,
            fixed_value: plan.fixed_value,
            l_qubits,
            r_qubits,
            k,
            k_l_min,
            k_l_max,
            blocks,
            table_l,
            table_r,
            intra_l_cache: FxHashMap::default(),
            intra_r_cache: FxHashMap::default(),
            cross_l_cache: FxHashMap::default(),
            cross_r_cache: FxHashMap::default(),
            qubit_map,
            state,
        })
    }

    #[inline(always)]
    fn global_to_l_mask(&self, global: u64) -> u32 {
        let mut local = 0u32;
        for (bit, &q) in self.l_qubits.iter().enumerate() {
            if (global >> q) & 1 == 1 {
                local |= 1u32 << bit;
            }
        }
        local
    }

    #[inline(always)]
    fn global_to_r_mask(&self, global: u64) -> u32 {
        let mut local = 0u32;
        for (bit, &q) in self.r_qubits.iter().enumerate() {
            if (global >> q) & 1 == 1 {
                local |= 1u32 << bit;
            }
        }
        local
    }

    #[inline(always)]
    fn halves_to_global(&self, ml: u32, mr: u32) -> u64 {
        let mut basis = self.fixed_value;
        let mut m = ml;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            basis |= 1u64 << self.l_qubits[b];
            m &= m - 1;
        }
        let mut m = mr;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            basis |= 1u64 << self.r_qubits[b];
            m &= m - 1;
        }
        basis
    }

    fn basis_to_flat_index(&self, global: u64) -> usize {
        let ml = self.global_to_l_mask(global);
        let mr = self.global_to_r_mask(global);
        let k_l = ml.count_ones() as usize;
        let k_r = mr.count_ones() as usize;
        let b = k_l - self.k_l_min;
        let u = self.table_l.rank(ml, k_l);
        let d = self.table_r.rank(mr, k_r);
        self.blocks[b].offset + u * self.blocks[b].d_r + d
    }

    fn flat_index_to_basis(&self, flat: usize) -> u64 {
        let b = self
            .blocks
            .partition_point(|blk| blk.offset <= flat)
            .saturating_sub(1);
        let blk = &self.blocks[b];
        let rel = flat - blk.offset;
        let u = rel / blk.d_r;
        let d = rel % blk.d_r;
        self.halves_to_global(blk.masks_l[u], blk.masks_r[d])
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
        let one = Complex64::new(1.0, 0.0);
        let mut global_scale = one;
        let mut ops_l_1q: Vec<(usize, Complex64, Complex64)> = Vec::new();
        let mut ops_r_1q: Vec<(usize, Complex64, Complex64)> = Vec::new();
        let mut ops_l_2q: Vec<(usize, usize, [Complex64; 4])> = Vec::new();
        let mut ops_r_2q: Vec<(usize, usize, [Complex64; 4])> = Vec::new();
        let mut cross_2q: Vec<(usize, usize, [Complex64; 4])> = Vec::new();
        let mut extra_mcu: Vec<HalfExtraMcuOp> = Vec::new();
        let mut extra_pz: Vec<(u32, u32, f64)> = Vec::new();

        let mut push_2q =
            |q0: usize,
             q1: usize,
             phases: [Complex64; 4],
             global_scale: &mut Complex64,
             ops_l_1q: &mut Vec<(usize, Complex64, Complex64)>,
             ops_r_1q: &mut Vec<(usize, Complex64, Complex64)>| match (
                self.qubit_map[q0],
                self.qubit_map[q1],
            ) {
                (HalfLoc::Fixed(b0), HalfLoc::Fixed(b1)) => {
                    *global_scale *= phases[(usize::from(b0) << 1) | usize::from(b1)];
                }
                (HalfLoc::Fixed(b0), HalfLoc::Left(loc)) => {
                    let base = usize::from(b0) << 1;
                    ops_l_1q.push((loc, phases[base], phases[base | 1]));
                }
                (HalfLoc::Fixed(b0), HalfLoc::Right(loc)) => {
                    let base = usize::from(b0) << 1;
                    ops_r_1q.push((loc, phases[base], phases[base | 1]));
                }
                (HalfLoc::Left(loc), HalfLoc::Fixed(b1)) => {
                    let off = usize::from(b1);
                    ops_l_1q.push((loc, phases[off], phases[2 | off]));
                }
                (HalfLoc::Right(loc), HalfLoc::Fixed(b1)) => {
                    let off = usize::from(b1);
                    ops_r_1q.push((loc, phases[off], phases[2 | off]));
                }
                (HalfLoc::Left(a), HalfLoc::Left(b)) => ops_l_2q.push((a, b, phases)),
                (HalfLoc::Right(a), HalfLoc::Right(b)) => ops_r_2q.push((a, b, phases)),
                (HalfLoc::Left(l), HalfLoc::Right(r)) => cross_2q.push((l, r, phases)),
                (HalfLoc::Right(r), HalfLoc::Left(l)) => {
                    cross_2q.push((l, r, [phases[0], phases[2], phases[1], phases[3]]));
                }
            };

        for op in layer {
            match *op {
                DiagOp::Phase1q { qubit, d0, d1 } => match self.qubit_map[qubit] {
                    HalfLoc::Fixed(b) => global_scale *= if b { d1 } else { d0 },
                    HalfLoc::Left(loc) => ops_l_1q.push((loc, d0, d1)),
                    HalfLoc::Right(loc) => ops_r_1q.push((loc, d0, d1)),
                },
                DiagOp::Phase2q { q0, q1, phase } => push_2q(
                    q0,
                    q1,
                    [one, one, one, phase],
                    &mut global_scale,
                    &mut ops_l_1q,
                    &mut ops_r_1q,
                ),
                DiagOp::Parity2q { q0, q1, same, diff } => push_2q(
                    q0,
                    q1,
                    [same, diff, diff, same],
                    &mut global_scale,
                    &mut ops_l_1q,
                    &mut ops_r_1q,
                ),
                DiagOp::Diag2q { q0, q1, phases } => push_2q(
                    q0,
                    q1,
                    phases,
                    &mut global_scale,
                    &mut ops_l_1q,
                    &mut ops_r_1q,
                ),
                DiagOp::McuDiag {
                    ctrl_mask,
                    target,
                    d0,
                    d1,
                } => {
                    let fixed_ctrls = ctrl_mask & self.fixed_mask;
                    if (fixed_ctrls & self.fixed_value) != fixed_ctrls {
                        continue;
                    }
                    let c_l = self.global_to_l_mask(ctrl_mask);
                    let c_r = self.global_to_r_mask(ctrl_mask);
                    match self.qubit_map[target] {
                        HalfLoc::Fixed(b) => {
                            let ph = if b { d1 } else { d0 };
                            extra_mcu.push((c_l, c_r, None, ph, ph));
                        }
                        HalfLoc::Left(loc) => extra_mcu.push((c_l, c_r, Some((true, loc)), d0, d1)),
                        HalfLoc::Right(loc) => {
                            extra_mcu.push((c_l, c_r, Some((false, loc)), d0, d1))
                        }
                    }
                }
                DiagOp::PauliZ { zmask, theta } => {
                    let fixed_odd = (self.fixed_value & self.fixed_mask & zmask).count_ones() & 1;
                    let eff_theta = if fixed_odd == 1 { -theta } else { theta };
                    let z_l = self.global_to_l_mask(zmask);
                    let z_r = self.global_to_r_mask(zmask);
                    extra_pz.push((z_l, z_r, eff_theta));
                }
            }
        }

        let n_r = self.r_qubits.len();
        let lo_bits = n_r / 2;
        let hi_bits = n_r - lo_bits;
        let use_lut = n_r <= 20;
        let lo_mask = (1usize << lo_bits) - 1;

        for blk in &self.blocks {
            let mut phase_l = vec![one; blk.d_l];
            for (ph, &ml) in phase_l.iter_mut().zip(&blk.masks_l) {
                for &(loc, d0, d1) in &ops_l_1q {
                    *ph *= if (ml >> loc) & 1 == 1 { d1 } else { d0 };
                }
                for &(a, b, phases) in &ops_l_2q {
                    let idx = (((ml >> a) & 1) << 1) | ((ml >> b) & 1);
                    *ph *= phases[idx as usize];
                }
            }
            let mut phase_r = vec![one; blk.d_r];
            for (ph, &mr) in phase_r.iter_mut().zip(&blk.masks_r) {
                for &(loc, d0, d1) in &ops_r_1q {
                    *ph *= if (mr >> loc) & 1 == 1 { d1 } else { d0 };
                }
                for &(a, b, phases) in &ops_r_2q {
                    let idx = (((mr >> a) & 1) << 1) | ((mr >> b) & 1);
                    *ph *= phases[idx as usize];
                }
            }

            let blk_slice = &mut self.state[blk.offset..blk.offset + blk.len()];
            let d_r = blk.d_r;
            let masks_l = &blk.masks_l;
            let masks_r = &blk.masks_r;

            if cross_2q.is_empty() && extra_mcu.is_empty() && extra_pz.is_empty() {
                let apply_row = |(u, row): (usize, &mut [Complex64])| {
                    mul_slices_complex(row, &phase_r, global_scale * phase_l[u]);
                };
                #[cfg(feature = "parallel")]
                if use_parallel(blk_slice.len()) {
                    use rayon::prelude::*;
                    blk_slice
                        .par_chunks_exact_mut(d_r)
                        .enumerate()
                        .for_each(apply_row);
                    continue;
                }
                for (u, row) in blk_slice.chunks_exact_mut(d_r).enumerate() {
                    apply_row((u, row));
                }
                continue;
            }

            let apply_row = |(u, row): (usize, &mut [Complex64])| {
                let ml = masks_l[u];
                let mut row_scale = global_scale * phase_l[u];
                let mut q_r_phases = [one; 32];
                for &(l_bit, r_bit, phases) in &cross_2q {
                    if (ml >> l_bit) & 1 == 0 {
                        row_scale *= phases[0];
                        q_r_phases[r_bit] *= phases[1] * phases[0].conj();
                    } else {
                        row_scale *= phases[2];
                        q_r_phases[r_bit] *= phases[3] * phases[2].conj();
                    }
                }
                if use_lut {
                    let mut lut_lo = [one; 1024];
                    let mut lut_hi = [one; 1024];
                    fill_phase_lut(&q_r_phases[..lo_bits], &mut lut_lo[..1 << lo_bits]);
                    fill_phase_lut(&q_r_phases[lo_bits..n_r], &mut lut_hi[..1 << hi_bits]);
                    for (d, amp) in row.iter_mut().enumerate() {
                        let mr = masks_r[d] as usize;
                        let mut ph =
                            row_scale * phase_r[d] * lut_lo[mr & lo_mask] * lut_hi[mr >> lo_bits];
                        if !extra_mcu.is_empty() || !extra_pz.is_empty() {
                            ph *= eval_extra_half(ml, mr as u32, &extra_mcu, &extra_pz);
                        }
                        *amp *= ph;
                    }
                } else {
                    for (d, amp) in row.iter_mut().enumerate() {
                        let mr = masks_r[d];
                        let mut ph = row_scale * phase_r[d];
                        let mut bits = mr;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            ph *= q_r_phases[b];
                            bits &= bits - 1;
                        }
                        if !extra_mcu.is_empty() || !extra_pz.is_empty() {
                            ph *= eval_extra_half(ml, mr, &extra_mcu, &extra_pz);
                        }
                        *amp *= ph;
                    }
                }
            };

            #[cfg(feature = "parallel")]
            if use_parallel(blk_slice.len()) {
                use rayon::prelude::*;
                blk_slice
                    .par_chunks_exact_mut(d_r)
                    .enumerate()
                    .for_each(apply_row);
                continue;
            }
            for (u, row) in blk_slice.chunks_exact_mut(d_r).enumerate() {
                apply_row((u, row));
            }
        }
    }

    fn apply_mix2q(&mut self, mix: &Mix2qOp) {
        let fixed_z_odd = (self.fixed_value & self.fixed_mask & mix.z_mask).count_ones() & 1 == 1;
        let u_base = if fixed_z_odd {
            negate_off_diag(mix.u)
        } else {
            mix.u
        };
        let z_l = self.global_to_l_mask(mix.z_mask);
        let z_r = self.global_to_r_mask(mix.z_mask);

        match (self.qubit_map[mix.q0], self.qubit_map[mix.q1]) {
            (HalfLoc::Fixed(b0), HalfLoc::Fixed(b1)) => {
                let scale = if !b0 && !b1 { mix.d00 } else { mix.d11 };
                if !is_phase_one(scale) {
                    scale_slice_complex(&mut self.state, scale);
                }
            }
            (HalfLoc::Left(p), HalfLoc::Left(q)) => {
                self.apply_intra_l(p, q, mix.d00, mix.d11, u_base, z_l, z_r);
            }
            (HalfLoc::Right(p), HalfLoc::Right(q)) => {
                self.apply_intra_r(p, q, mix.d00, mix.d11, u_base, z_l, z_r);
            }
            (HalfLoc::Left(p), HalfLoc::Right(q)) => {
                self.apply_cross_lr(p, q, mix.d00, mix.d11, u_base, z_l, z_r);
            }
            (HalfLoc::Right(q), HalfLoc::Left(p)) => {
                let u_swapped = [[u_base[1][1], u_base[1][0]], [u_base[0][1], u_base[0][0]]];
                self.apply_cross_lr(p, q, mix.d00, mix.d11, u_swapped, z_l, z_r);
            }
            _ => unreachable!("mix2q qubits must belong to the same conserved sector"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_intra_l(
        &mut self,
        p: usize,
        q: usize,
        d00: Complex64,
        d11: Complex64,
        u_base: [[Complex64; 2]; 2],
        z_l: u32,
        z_r: u32,
    ) {
        let u_neg = negate_off_diag(u_base);
        let bp = 1u32 << p;
        let bq = 1u32 << q;
        let both = bp | bq;
        let n_l = self.l_qubits.len();
        let num_blocks = self.blocks.len();

        for b in 0..num_blocks {
            let k_l = self.blocks[b].k_l;
            let d_l = self.blocks[b].d_l;
            let d_r = self.blocks[b].d_r;
            let offset = self.blocks[b].offset;
            let len = d_l * d_r;

            if !is_phase_one(d00) || !is_phase_one(d11) {
                for u in 0..d_l {
                    let bits = self.blocks[b].masks_l[u] & both;
                    let ph = if bits == 0 {
                        d00
                    } else if bits == both {
                        d11
                    } else {
                        continue;
                    };
                    if !is_phase_one(ph) {
                        let start = offset + u * d_r;
                        scale_slice_complex(&mut self.state[start..start + d_r], ph);
                    }
                }
            }

            if k_l == 0 || k_l == n_l {
                continue;
            }
            let pairs = self
                .intra_l_cache
                .entry((b, p, q))
                .or_insert_with(|| {
                    build_pair_table(&self.blocks[b].masks_l, &self.table_l, k_l, p, q)
                })
                .as_slice();
            let blk = &mut self.state[offset..offset + len];
            let masks_l = &self.blocks[b].masks_l;
            let masks_r = &self.blocks[b].masks_r;

            if z_r == 0 {
                if z_l == 0 {
                    apply_row_pairs_in_block(blk, d_r, pairs, u_base);
                } else {
                    for &(u0, u1) in pairs {
                        let odd = (masks_l[u0 as usize] & z_l).count_ones() & 1 == 1;
                        let u = if odd { u_neg } else { u_base };
                        apply_single_row_pair_in_block(blk, d_r, u0 as usize, u1 as usize, u);
                    }
                }
            } else {
                for &(u0, u1) in pairs {
                    let l_odd = (masks_l[u0 as usize] & z_l).count_ones() & 1 == 1;
                    let base0 = (u0 as usize) * d_r;
                    let base1 = (u1 as usize) * d_r;
                    for (d, &mr) in masks_r.iter().enumerate() {
                        let r_odd = (mr & z_r).count_ones() & 1 == 1;
                        let u = if l_odd ^ r_odd { u_neg } else { u_base };
                        let a = blk[base0 + d];
                        let b_val = blk[base1 + d];
                        blk[base0 + d] = u[0][0] * a + u[0][1] * b_val;
                        blk[base1 + d] = u[1][0] * a + u[1][1] * b_val;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_intra_r(
        &mut self,
        p: usize,
        q: usize,
        d00: Complex64,
        d11: Complex64,
        u_base: [[Complex64; 2]; 2],
        z_l: u32,
        z_r: u32,
    ) {
        let u_neg = negate_off_diag(u_base);
        let bp = 1u32 << p;
        let bq = 1u32 << q;
        let both = bp | bq;
        let n_r = self.r_qubits.len();
        let num_blocks = self.blocks.len();

        for b in 0..num_blocks {
            let k_r = self.blocks[b].k_r;
            let d_l = self.blocks[b].d_l;
            let d_r = self.blocks[b].d_r;
            let offset = self.blocks[b].offset;
            let len = d_l * d_r;

            if !is_phase_one(d00) || !is_phase_one(d11) {
                let masks_r = &self.blocks[b].masks_r;
                for row in self.state[offset..offset + len].chunks_exact_mut(d_r) {
                    for (amp, &mr) in row.iter_mut().zip(masks_r) {
                        let bits = mr & both;
                        if bits == 0 {
                            *amp *= d00;
                        } else if bits == both {
                            *amp *= d11;
                        }
                    }
                }
            }

            if k_r == 0 || k_r == n_r {
                continue;
            }
            let pairs = self
                .intra_r_cache
                .entry((b, p, q))
                .or_insert_with(|| {
                    build_pair_table(&self.blocks[b].masks_r, &self.table_r, k_r, p, q)
                })
                .as_slice();
            let blk = &mut self.state[offset..offset + len];
            let masks_l = &self.blocks[b].masks_l;
            let masks_r = &self.blocks[b].masks_r;

            if z_l == 0 && z_r == 0 {
                apply_inner_pairs_in_block(blk, d_l, d_r, pairs, u_base);
            } else {
                let mut even_p = Vec::new();
                let mut odd_p = Vec::new();
                for &(d0, d1) in pairs {
                    if (masks_r[d0 as usize] & z_r).count_ones() & 1 == 1 {
                        odd_p.push((d0, d1));
                    } else {
                        even_p.push((d0, d1));
                    }
                }
                let run_row = |(u, row): (usize, &mut [Complex64])| {
                    let l_odd = (masks_l[u] & z_l).count_ones() & 1 == 1;
                    if !even_p.is_empty() {
                        apply_2x2_single_row_pairs(
                            row,
                            &even_p,
                            if l_odd { u_neg } else { u_base },
                        );
                    }
                    if !odd_p.is_empty() {
                        apply_2x2_single_row_pairs(row, &odd_p, if l_odd { u_base } else { u_neg });
                    }
                };
                #[cfg(feature = "parallel")]
                if use_parallel(blk.len()) && d_l >= 4 {
                    use rayon::prelude::*;
                    blk.par_chunks_exact_mut(d_r).enumerate().for_each(run_row);
                    continue;
                }
                for (u, row) in blk.chunks_exact_mut(d_r).enumerate() {
                    run_row((u, row));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_cross_lr(
        &mut self,
        p: usize,
        q: usize,
        d00: Complex64,
        d11: Complex64,
        u_base: [[Complex64; 2]; 2],
        z_l: u32,
        z_r: u32,
    ) {
        let u_neg = negate_off_diag(u_base);
        let bp = 1u32 << p;
        let bq = 1u32 << q;

        // Apply non-unit diagonal phases on (p=0, q=0) and (p=1, q=1) within each block.
        if !is_phase_one(d00) || !is_phase_one(d11) {
            for blk in &self.blocks {
                let d_r = blk.d_r;
                let slice = &mut self.state[blk.offset..blk.offset + blk.len()];
                for (u, row) in slice.chunks_exact_mut(d_r).enumerate() {
                    let p_set = (blk.masks_l[u] & bp) != 0;
                    if !p_set && !is_phase_one(d00) {
                        for (amp, &mr) in row.iter_mut().zip(&blk.masks_r) {
                            if (mr & bq) == 0 {
                                *amp *= d00;
                            }
                        }
                    } else if p_set && !is_phase_one(d11) {
                        for (amp, &mr) in row.iter_mut().zip(&blk.masks_r) {
                            if (mr & bq) != 0 {
                                *amp *= d11;
                            }
                        }
                    }
                }
            }
        }

        let num_blocks = self.blocks.len();
        for b in 0..num_blocks.saturating_sub(1) {
            let k_l = self.blocks[b].k_l;
            let k_r = self.blocks[b].k_r;
            let off0 = self.blocks[b].offset;
            let off1 = self.blocks[b + 1].offset;
            let len1 = self.blocks[b + 1].len();
            let d_r0 = self.blocks[b].d_r;
            let d_r1 = self.blocks[b + 1].d_r;

            let l_pairs = self
                .cross_l_cache
                .entry((b, p))
                .or_insert_with(|| {
                    build_insert_pairs(&self.blocks[b].masks_l, &self.table_l, k_l, p)
                })
                .as_slice();
            let r_pairs = self
                .cross_r_cache
                .entry((b, q))
                .or_insert_with(|| {
                    build_remove_pairs(&self.blocks[b].masks_r, &self.table_r, k_r, q)
                })
                .as_slice();
            if l_pairs.is_empty() || r_pairs.is_empty() {
                continue;
            }

            let (left, right) = self.state.split_at_mut(off1);
            let blk0 = &mut left[off0..];
            let blk1 = &mut right[..len1];

            if z_l == 0 && z_r == 0 {
                #[cfg(feature = "parallel")]
                if use_parallel(l_pairs.len().saturating_mul(r_pairs.len()) * 2)
                    && l_pairs.len() >= 4
                {
                    use rayon::prelude::*;
                    let p0 = crate::backend::SendPtr(blk0.as_mut_ptr());
                    let p1 = crate::backend::SendPtr(blk1.as_mut_ptr());
                    l_pairs.par_iter().for_each(|&(u0, u1)| {
                        // SAFETY: Every (u0, u1) in l_pairs has a unique row u0 in blk0 and
                        // a unique row u1 in blk1, and blk0 and blk1 are disjoint slices.
                        let (row0, row1) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(
                                    p0.as_complex_ptr().add((u0 as usize) * d_r0),
                                    d_r0,
                                ),
                                std::slice::from_raw_parts_mut(
                                    p1.as_complex_ptr().add((u1 as usize) * d_r1),
                                    d_r1,
                                ),
                            )
                        };
                        apply_2x2_cross_rows_pairs(row0, row1, r_pairs, u_base);
                    });
                    continue;
                }
                for &(u0, u1) in l_pairs {
                    let row0 = &mut blk0[(u0 as usize) * d_r0..(u0 as usize + 1) * d_r0];
                    let row1 = &mut blk1[(u1 as usize) * d_r1..(u1 as usize + 1) * d_r1];
                    apply_2x2_cross_rows_pairs(row0, row1, r_pairs, u_base);
                }
            } else {
                let masks_l0 = &self.blocks[b].masks_l;
                let masks_r0 = &self.blocks[b].masks_r;
                for &(u0, u1) in l_pairs {
                    let l_odd = (masks_l0[u0 as usize] & z_l).count_ones() & 1 == 1;
                    let row0 = &mut blk0[(u0 as usize) * d_r0..(u0 as usize + 1) * d_r0];
                    let row1 = &mut blk1[(u1 as usize) * d_r1..(u1 as usize + 1) * d_r1];
                    for &(d0, d1) in r_pairs {
                        let r_odd = (masks_r0[d0 as usize] & z_r).count_ones() & 1 == 1;
                        let u = if l_odd ^ r_odd { u_neg } else { u_base };
                        let a = row0[d0 as usize];
                        let b_val = row1[d1 as usize];
                        row0[d0 as usize] = u[0][0] * a + u[0][1] * b_val;
                        row1[d1 as usize] = u[1][0] * a + u[1][1] * b_val;
                    }
                }
            }
        }
    }

    fn apply_mix4q(&mut self, mix: &Mix4qOp) {
        let fixed_z_odd = (self.fixed_value & self.fixed_mask & mix.z_mask).count_ones() & 1 == 1;
        let z_l = self.global_to_l_mask(mix.z_mask);
        let z_r = self.global_to_r_mask(mix.z_mask);

        for &(s0, u_raw) in &mix.couplings {
            let u_base = if fixed_z_odd {
                negate_off_diag(u_raw)
            } else {
                u_raw
            };
            let u_neg = negate_off_diag(u_base);

            let mut l_flip = 0u32;
            let mut l_want = 0u32;
            let mut r_flip = 0u32;
            let mut r_want = 0u32;
            let mut has_fixed = false;
            for b in 0..4 {
                let is_one = (s0 >> b) & 1 == 1;
                match self.qubit_map[mix.qubits[b]] {
                    HalfLoc::Fixed(_) => {
                        has_fixed = true;
                        break;
                    }
                    HalfLoc::Left(loc) => {
                        l_flip |= 1u32 << loc;
                        if is_one {
                            l_want |= 1u32 << loc;
                        }
                    }
                    HalfLoc::Right(loc) => {
                        r_flip |= 1u32 << loc;
                        if is_one {
                            r_want |= 1u32 << loc;
                        }
                    }
                }
            }
            if has_fixed {
                continue;
            }
            let delta_l = (l_flip.count_ones() as isize) - 2 * (l_want.count_ones() as isize);
            let num_blocks = self.blocks.len();

            for b in 0..num_blocks {
                let b2_signed = b as isize + delta_l;
                if b2_signed < 0 || b2_signed >= num_blocks as isize {
                    continue;
                }
                let b2 = b2_signed as usize;
                let k_l2 = self.blocks[b2].k_l;
                let k_r2 = self.blocks[b2].k_r;

                let mut l_pairs = Vec::new();
                for (u0, &ml) in self.blocks[b].masks_l.iter().enumerate() {
                    if (ml & l_flip) == l_want {
                        let u1 = self.table_l.rank(ml ^ l_flip, k_l2);
                        l_pairs.push((u0 as u32, u1 as u32));
                    }
                }
                if l_pairs.is_empty() {
                    continue;
                }
                let mut r_pairs = Vec::new();
                for (d0, &mr) in self.blocks[b].masks_r.iter().enumerate() {
                    if (mr & r_flip) == r_want {
                        let d1 = self.table_r.rank(mr ^ r_flip, k_r2);
                        r_pairs.push((d0 as u32, d1 as u32));
                    }
                }
                if r_pairs.is_empty() {
                    continue;
                }

                let off0 = self.blocks[b].offset;
                let off1 = self.blocks[b2].offset;
                let d_r0 = self.blocks[b].d_r;
                let d_r1 = self.blocks[b2].d_r;
                let masks_l0 = &self.blocks[b].masks_l;
                let masks_r0 = &self.blocks[b].masks_r;

                for &(u0, u1) in &l_pairs {
                    let l_odd = (masks_l0[u0 as usize] & z_l).count_ones() & 1 == 1;
                    for &(d0, d1) in &r_pairs {
                        let r_odd = (masks_r0[d0 as usize] & z_r).count_ones() & 1 == 1;
                        let u = if l_odd ^ r_odd { u_neg } else { u_base };
                        let i0 = off0 + (u0 as usize) * d_r0 + d0 as usize;
                        let i1 = off1 + (u1 as usize) * d_r1 + d1 as usize;
                        let a = self.state[i0];
                        let b_val = self.state[i1];
                        self.state[i0] = u[0][0] * a + u[0][1] * b_val;
                        self.state[i1] = u[1][0] * a + u[1][1] * b_val;
                    }
                }
            }
        }
    }

    pub(super) fn expect_pauli_masks(&self, masks: &[(u64, u64, u32)]) -> Vec<f64> {
        let mut results = vec![0.0f64; masks.len()];
        let mut diag_indices = Vec::new();
        let mut diag_z = Vec::new();
        for (i, &(xm, zm, ny)) in masks.iter().enumerate() {
            if xm == 0 {
                diag_indices.push(i);
                diag_z.push(zm);
            } else {
                results[i] = self.pauli_sandwich(self, xm, zm, ny).re;
            }
        }
        if !diag_indices.is_empty() {
            let vals = self.expect_diag_batch(&diag_z);
            for (idx, val) in diag_indices.into_iter().zip(vals) {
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
        let terms: Vec<(u32, u32, f64)> = zmasks
            .iter()
            .map(|&zm| {
                let s = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                (self.global_to_l_mask(zm), self.global_to_r_mask(zm), s)
            })
            .collect();

        let mut sums = vec![0.0f64; terms.len()];
        for blk in &self.blocks {
            let slice = &self.state[blk.offset..blk.offset + blk.len()];
            let d_r = blk.d_r;
            let masks_l = &blk.masks_l;
            let masks_r = &blk.masks_r;
            let eval_row = |u: usize, row: &[Complex64], acc: &mut [f64]| {
                let ml = masks_l[u];
                for (t_idx, &(z_l, z_r, fixed_s)) in terms.iter().enumerate() {
                    let s_l = if (ml & z_l).count_ones() & 1 == 1 {
                        -fixed_s
                    } else {
                        fixed_s
                    };
                    if z_r == 0 {
                        let p_row: f64 = row.iter().map(Complex64::norm_sqr).sum();
                        acc[t_idx] += s_l * p_row;
                    } else {
                        let mut sum = 0.0;
                        for (amp, &mr) in row.iter().zip(masks_r) {
                            let p = amp.norm_sqr();
                            sum += if (mr & z_r).count_ones() & 1 == 1 {
                                -p
                            } else {
                                p
                            };
                        }
                        acc[t_idx] += s_l * sum;
                    }
                }
            };
            #[cfg(feature = "parallel")]
            if use_parallel(slice.len()) {
                use rayon::prelude::*;
                let blk_sums = slice
                    .par_chunks_exact(d_r)
                    .enumerate()
                    .fold(
                        || vec![0.0f64; terms.len()],
                        |mut acc, (u, row)| {
                            eval_row(u, row, &mut acc);
                            acc
                        },
                    )
                    .reduce(
                        || vec![0.0f64; terms.len()],
                        |mut a, b| {
                            for (dst, src) in a.iter_mut().zip(b) {
                                *dst += src;
                            }
                            a
                        },
                    );
                for (dst, src) in sums.iter_mut().zip(blk_sums) {
                    *dst += src;
                }
                continue;
            }
            for (u, row) in slice.chunks_exact(d_r).enumerate() {
                eval_row(u, row, &mut sums);
            }
        }
        sums
    }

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
        let x_l = self.global_to_l_mask(xmask);
        let x_r = self.global_to_r_mask(xmask);
        if !(x_l.count_ones() + x_r.count_ones()).is_multiple_of(2) {
            return zero;
        }
        let z_l = self.global_to_l_mask(zmask);
        let z_r = self.global_to_r_mask(zmask);
        let fixed_sign = if (self.fixed_value & self.fixed_mask & zmask).count_ones() & 1 == 1 {
            -1.0
        } else {
            1.0
        };
        let phase = i_pow(num_y) * fixed_sign;
        let num_blocks = self.blocks.len();

        let mut total = zero;
        for b in 0..num_blocks {
            let blk = &self.blocks[b];
            let mut by_target: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); num_blocks];
            for (u0, &ml) in blk.masks_l.iter().enumerate() {
                let ml2 = ml ^ x_l;
                let k_l2 = ml2.count_ones() as usize;
                if k_l2 < self.k_l_min || k_l2 > self.k_l_max {
                    continue;
                }
                let b2 = k_l2 - self.k_l_min;
                let u1 = self.table_l.rank(ml2, k_l2);
                let s_l = if (ml & z_l).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                by_target[b2].push((u0 as u32, u1 as u32, s_l));
            }

            for (b2, l_trans) in by_target.iter().enumerate() {
                if l_trans.is_empty() {
                    continue;
                }
                let blk2 = &self.blocks[b2];
                let d_r0 = blk.d_r;
                let d_r1 = blk2.d_r;
                let off0 = blk.offset;
                let off1 = blk2.offset;

                if x_r == 0 && b2 == b {
                    let masks_r = &blk.masks_r;
                    for &(u0, u1, s_l) in l_trans {
                        let p_row =
                            &self.state[off0 + u0 as usize * d_r0..off0 + (u0 as usize + 1) * d_r0];
                        let l_row = &lambda.state
                            [off1 + u1 as usize * d_r1..off1 + (u1 as usize + 1) * d_r1];
                        if z_r == 0 {
                            total += dot_rows(l_row, p_row) * s_l;
                        } else {
                            let mut r_acc = zero;
                            for ((&la, &pa), &mr) in l_row.iter().zip(p_row).zip(masks_r) {
                                let prod = la.conj() * pa;
                                r_acc += if (mr & z_r).count_ones() & 1 == 1 {
                                    -prod
                                } else {
                                    prod
                                };
                            }
                            total += r_acc * s_l;
                        }
                    }
                    continue;
                }

                let target_k_r = self.k - blk2.k_l;
                let mut r_trans = Vec::new();
                for (d0, &mr) in blk.masks_r.iter().enumerate() {
                    let mr2 = mr ^ x_r;
                    if mr2.count_ones() as usize != target_k_r {
                        continue;
                    }
                    let d1 = self.table_r.rank(mr2, target_k_r);
                    let s_r = if (mr & z_r).count_ones() & 1 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    r_trans.push((d0 as u32, d1 as u32, s_r));
                }
                if r_trans.is_empty() {
                    continue;
                }

                let eval_row = |&(u0, u1, s_l): &(u32, u32, f64)| -> Complex64 {
                    let p_row =
                        &self.state[off0 + u0 as usize * d_r0..off0 + (u0 as usize + 1) * d_r0];
                    let l_row =
                        &lambda.state[off1 + u1 as usize * d_r1..off1 + (u1 as usize + 1) * d_r1];
                    let mut r_acc = zero;
                    for &(d0, d1, s_r) in &r_trans {
                        r_acc += l_row[d1 as usize].conj() * p_row[d0 as usize] * s_r;
                    }
                    r_acc * s_l
                };
                #[cfg(feature = "parallel")]
                if use_parallel(l_trans.len() * r_trans.len()) {
                    use rayon::prelude::*;
                    total += l_trans.par_iter().map(eval_row).sum::<Complex64>();
                    continue;
                }
                total += l_trans.iter().map(eval_row).sum::<Complex64>();
            }
        }
        total * phase
    }

    pub(super) fn diag_sandwiches_im(&self, lambda: &Self, zmasks: &[u64]) -> Vec<f64> {
        if zmasks.is_empty() {
            return Vec::new();
        }
        let terms: Vec<(u32, u32, f64)> = zmasks
            .iter()
            .map(|&zm| {
                let s = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                (self.global_to_l_mask(zm), self.global_to_r_mask(zm), s)
            })
            .collect();

        let mut sums = vec![0.0f64; terms.len()];
        for blk in &self.blocks {
            let p_slice = &self.state[blk.offset..blk.offset + blk.len()];
            let l_slice = &lambda.state[blk.offset..blk.offset + blk.len()];
            let d_r = blk.d_r;
            let masks_l = &blk.masks_l;
            let masks_r = &blk.masks_r;
            let eval_row = |u: usize, l_row: &[Complex64], p_row: &[Complex64], acc: &mut [f64]| {
                let ml = masks_l[u];
                for (t_idx, &(z_l, z_r, fixed_s)) in terms.iter().enumerate() {
                    let s_l = if (ml & z_l).count_ones() & 1 == 1 {
                        -fixed_s
                    } else {
                        fixed_s
                    };
                    let mut sum = 0.0;
                    for ((&la, &pa), &mr) in l_row.iter().zip(p_row).zip(masks_r) {
                        let im = la.re * pa.im - la.im * pa.re;
                        sum += if (mr & z_r).count_ones() & 1 == 1 {
                            -im
                        } else {
                            im
                        };
                    }
                    acc[t_idx] += s_l * sum;
                }
            };
            #[cfg(feature = "parallel")]
            if use_parallel(p_slice.len()) {
                use rayon::prelude::*;
                let blk_sums = l_slice
                    .par_chunks_exact(d_r)
                    .zip(p_slice.par_chunks_exact(d_r))
                    .enumerate()
                    .fold(
                        || vec![0.0f64; terms.len()],
                        |mut acc, (u, (l_row, p_row))| {
                            eval_row(u, l_row, p_row, &mut acc);
                            acc
                        },
                    )
                    .reduce(
                        || vec![0.0f64; terms.len()],
                        |mut a, b| {
                            for (dst, src) in a.iter_mut().zip(b) {
                                *dst += src;
                            }
                            a
                        },
                    );
                for (dst, src) in sums.iter_mut().zip(blk_sums) {
                    *dst += src;
                }
                continue;
            }
            for (u, (l_row, p_row)) in l_slice
                .chunks_exact(d_r)
                .zip(p_slice.chunks_exact(d_r))
                .enumerate()
            {
                eval_row(u, l_row, p_row, &mut sums);
            }
        }
        sums
    }

    pub(super) fn apply_hamiltonian_projected(
        &self,
        terms: &[(f64, u64, u64, u32)],
        lambda: &mut Self,
    ) -> f64 {
        lambda.state.fill(Complex64::new(0.0, 0.0));
        let mut diag_terms: Vec<(f64, u32, u32)> = Vec::new();
        let mut offdiag_terms: Vec<(f64, u64, u64, u32)> = Vec::new();
        for &(coeff, xm, zm, ny) in terms {
            if coeff == 0.0 || (xm & self.fixed_mask) != 0 {
                continue;
            }
            if xm == 0 {
                let c = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                    -coeff
                } else {
                    coeff
                };
                diag_terms.push((c, self.global_to_l_mask(zm), self.global_to_r_mask(zm)));
            } else {
                offdiag_terms.push((coeff, xm, zm, ny));
            }
        }

        if !diag_terms.is_empty() {
            for blk in &self.blocks {
                let d_r = blk.d_r;
                let masks_l = &blk.masks_l;
                let masks_r = &blk.masks_r;
                let p_blk = &self.state[blk.offset..blk.offset + blk.len()];
                let l_blk = &mut lambda.state[blk.offset..blk.offset + blk.len()];
                let fill_row = |(u, (l_row, p_row)): (usize, (&mut [Complex64], &[Complex64]))| {
                    let ml = masks_l[u];
                    for d in 0..d_r {
                        let mr = masks_r[d];
                        let mut h = 0.0;
                        for &(c, z_l, z_r) in &diag_terms {
                            let odd = ((ml & z_l).count_ones() + (mr & z_r).count_ones()) & 1;
                            h += if odd == 1 { -c } else { c };
                        }
                        l_row[d] += p_row[d] * h;
                    }
                };
                #[cfg(feature = "parallel")]
                if use_parallel(p_blk.len()) {
                    use rayon::prelude::*;
                    l_blk
                        .par_chunks_exact_mut(d_r)
                        .zip(p_blk.par_chunks_exact(d_r))
                        .enumerate()
                        .for_each(fill_row);
                    continue;
                }
                for (u, pair) in l_blk
                    .chunks_exact_mut(d_r)
                    .zip(p_blk.chunks_exact(d_r))
                    .enumerate()
                {
                    fill_row((u, pair));
                }
            }
        }

        let num_blocks = self.blocks.len();
        for &(coeff, xm, zm, ny) in &offdiag_terms {
            let x_l = self.global_to_l_mask(xm);
            let x_r = self.global_to_r_mask(xm);
            if !(x_l.count_ones() + x_r.count_ones()).is_multiple_of(2) {
                continue;
            }
            let z_l = self.global_to_l_mask(zm);
            let z_r = self.global_to_r_mask(zm);
            let fixed_sign = if (self.fixed_value & self.fixed_mask & zm).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            let factor = i_pow(ny) * (coeff * fixed_sign);

            for b in 0..num_blocks {
                let blk = &self.blocks[b];
                let mut by_target: Vec<Vec<(u32, u32, f64)>> = vec![Vec::new(); num_blocks];
                for (u0, &ml) in blk.masks_l.iter().enumerate() {
                    let ml2 = ml ^ x_l;
                    let k_l2 = ml2.count_ones() as usize;
                    if k_l2 < self.k_l_min || k_l2 > self.k_l_max {
                        continue;
                    }
                    let b2 = k_l2 - self.k_l_min;
                    let u1 = self.table_l.rank(ml2, k_l2);
                    let s_l = if (ml & z_l).count_ones() & 1 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    by_target[b2].push((u0 as u32, u1 as u32, s_l));
                }
                for (b2, l_trans) in by_target.iter().enumerate() {
                    if l_trans.is_empty() {
                        continue;
                    }
                    let blk2 = &self.blocks[b2];
                    let target_k_r = self.k - blk2.k_l;
                    let mut r_trans = Vec::new();
                    for (d0, &mr) in blk.masks_r.iter().enumerate() {
                        let mr2 = mr ^ x_r;
                        if mr2.count_ones() as usize != target_k_r {
                            continue;
                        }
                        let d1 = self.table_r.rank(mr2, target_k_r);
                        let s_r = if (mr & z_r).count_ones() & 1 == 1 {
                            -1.0
                        } else {
                            1.0
                        };
                        r_trans.push((d0 as u32, d1 as u32, s_r));
                    }
                    if r_trans.is_empty() {
                        continue;
                    }
                    let off0 = blk.offset;
                    let off1 = blk2.offset;
                    let d_r0 = blk.d_r;
                    let d_r1 = blk2.d_r;
                    for &(u0, u1, s_l) in l_trans {
                        let f = factor * s_l;
                        let p_row =
                            &self.state[off0 + u0 as usize * d_r0..off0 + (u0 as usize + 1) * d_r0];
                        let l_row = &mut lambda.state
                            [off1 + u1 as usize * d_r1..off1 + (u1 as usize + 1) * d_r1];
                        for &(d0, d1, s_r) in &r_trans {
                            l_row[d1 as usize] += f * s_r * p_row[d0 as usize];
                        }
                    }
                }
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
            if let HalfLoc::Fixed(true) = loc {
                p1[q] = 1.0;
            }
        }
        for blk in &self.blocks {
            let slice = &self.state[blk.offset..blk.offset + blk.len()];
            let mut m_r = vec![0.0f64; blk.d_r];
            for (u, row) in slice.chunks_exact(blk.d_r).enumerate() {
                let mut r_sum = 0.0;
                for (d, amp) in row.iter().enumerate() {
                    let p = amp.norm_sqr();
                    r_sum += p;
                    m_r[d] += p;
                }
                let mut ml = blk.masks_l[u];
                while ml != 0 {
                    let b = ml.trailing_zeros() as usize;
                    p1[self.l_qubits[b]] += r_sum;
                    ml &= ml - 1;
                }
            }
            for (&p, &mask) in m_r.iter().zip(&blk.masks_r) {
                let mut mr = mask;
                while mr != 0 {
                    let b = mr.trailing_zeros() as usize;
                    p1[self.r_qubits[b]] += p;
                    mr &= mr - 1;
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
        for blk in &self.blocks {
            let slice = &self.state[blk.offset..blk.offset + blk.len()];
            for (u, row) in slice.chunks_exact(blk.d_r).enumerate() {
                let ml = blk.masks_l[u];
                for (d, &amp) in row.iter().enumerate() {
                    let basis = self.halves_to_global(ml, blk.masks_r[d]) as usize;
                    dense[basis] = amp;
                }
            }
        }
        dense
    }
}

type HalfExtraMcuOp = (u32, u32, Option<(bool, usize)>, Complex64, Complex64);

#[inline(always)]
fn eval_extra_half(
    ml: u32,
    mr: u32,
    extra_mcu: &[HalfExtraMcuOp],
    extra_pz: &[(u32, u32, f64)],
) -> Complex64 {
    let mut ph = Complex64::new(1.0, 0.0);
    for &(c_l, c_r, tgt_loc, d0, d1) in extra_mcu {
        if (ml & c_l) == c_l && (mr & c_r) == c_r {
            let bit = match tgt_loc {
                None => false,
                Some((true, loc)) => (ml >> loc) & 1 == 1,
                Some((false, loc)) => (mr >> loc) & 1 == 1,
            };
            ph *= if bit { d1 } else { d0 };
        }
    }
    for &(z_l, z_r, theta) in extra_pz {
        let odd = ((ml & z_l).count_ones() + (mr & z_r).count_ones()) & 1;
        let s = if odd == 1 { -1.0 } else { 1.0 };
        ph *= Complex64::from_polar(1.0, -0.5 * theta * s);
    }
    ph
}

#[inline]
fn apply_single_row_pair_in_block(
    blk: &mut [Complex64],
    d_r: usize,
    u0: usize,
    u1: usize,
    u: [[Complex64; 2]; 2],
) {
    let (row0, row1) = if u0 < u1 {
        let (left, right) = blk.split_at_mut(u1 * d_r);
        (&mut left[u0 * d_r..(u0 + 1) * d_r], &mut right[..d_r])
    } else {
        let (left, right) = blk.split_at_mut(u0 * d_r);
        (&mut right[..d_r], &mut left[u1 * d_r..(u1 + 1) * d_r])
    };
    apply_2x2_contiguous_rows(row0, row1, u);
}

fn apply_row_pairs_in_block(
    blk: &mut [Complex64],
    d_r: usize,
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    if pairs.is_empty() {
        return;
    }
    #[cfg(feature = "parallel")]
    if use_parallel(pairs.len().saturating_mul(d_r) * 2) && pairs.len() >= 4 {
        use rayon::prelude::*;
        let ptr = crate::backend::SendPtr(blk.as_mut_ptr());
        pairs.par_iter().for_each(|&(u0, u1)| {
            // SAFETY: Every (u0, u1) pair in pairs accesses two strictly disjoint rows of
            // length d_r inside blk.
            let (row0, row1) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        ptr.as_complex_ptr().add((u0 as usize) * d_r),
                        d_r,
                    ),
                    std::slice::from_raw_parts_mut(
                        ptr.as_complex_ptr().add((u1 as usize) * d_r),
                        d_r,
                    ),
                )
            };
            apply_2x2_contiguous_rows(row0, row1, u);
        });
        return;
    }
    for &(u0, u1) in pairs {
        apply_single_row_pair_in_block(blk, d_r, u0 as usize, u1 as usize, u);
    }
}

fn apply_inner_pairs_in_block(
    blk: &mut [Complex64],
    d_l: usize,
    d_r: usize,
    pairs: &[(u32, u32)],
    u: [[Complex64; 2]; 2],
) {
    if pairs.is_empty() {
        return;
    }
    #[cfg(feature = "parallel")]
    let blk_len = blk.len();
    let two_rows = 2 * d_r;
    let full = (d_l / 2) * two_rows;
    let (paired, rem) = blk.split_at_mut(full);
    #[cfg(feature = "parallel")]
    if use_parallel(blk_len) && d_l >= 4 {
        use rayon::prelude::*;
        paired.par_chunks_exact_mut(two_rows).for_each(|chunk| {
            let (row_a, row_b) = chunk.split_at_mut(d_r);
            apply_2x2_two_rows_pairs(row_a, row_b, pairs, u);
        });
        if !rem.is_empty() {
            apply_2x2_single_row_pairs(rem, pairs, u);
        }
        return;
    }
    for chunk in paired.chunks_exact_mut(two_rows) {
        let (row_a, row_b) = chunk.split_at_mut(d_r);
        apply_2x2_two_rows_pairs(row_a, row_b, pairs, u);
    }
    if !rem.is_empty() {
        apply_2x2_single_row_pairs(rem, pairs, u);
    }
}
