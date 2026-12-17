//! Generic `SparseState<K>` gate kernels, measurements, observables, and RDM.

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::MIN_STATES_FOR_PAR_SAMPLE;
use super::key::{BasisKey, diag_entries_phase_key, pauli_masks_key};
#[cfg(feature = "parallel")]
use super::{MIN_STATES_FOR_PAR_BRANCH, MIN_STATES_FOR_PAR_INPLACE, MIN_STATES_FOR_PAR_QUERY};
use crate::backend::{BasisSamples, is_phase_one, overlap, reduced_density};
use crate::error::{PrismError, Result};
use crate::gates::{DiagEntry, MultiPauliRotData, is_antidiagonal_2x2, is_diagonal_2x2};
use crate::hash::FxHashMap;
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};

#[cfg(feature = "parallel")]
type ParChunk<K> = (Vec<(K, Complex64)>, f64, f64);

pub(super) struct SparseState<K: BasisKey> {
    pub(super) state: FxHashMap<K, Complex64>,
    pub(super) swap_buf: FxHashMap<K, Complex64>,
    pub(super) num_qubits: usize,
}

impl<K: BasisKey> Default for SparseState<K> {
    fn default() -> Self {
        Self {
            state: FxHashMap::default(),
            swap_buf: FxHashMap::default(),
            num_qubits: 0,
        }
    }
}

impl<K: BasisKey> SparseState<K> {
    pub(super) fn from_map(num_qubits: usize, state: FxHashMap<K, Complex64>) -> Self {
        Self {
            state,
            swap_buf: FxHashMap::default(),
            num_qubits,
        }
    }

    pub(super) fn reset_to_zero(&mut self, num_qubits: usize) {
        self.num_qubits = num_qubits;
        self.state.clear();
        self.swap_buf.clear();
        self.state
            .insert(K::zero(num_qubits), Complex64::new(1.0, 0.0));
    }

    #[inline(always)]
    pub(super) fn prune(&mut self, epsilon: f64, pruned_weight: &mut f64) {
        let mut dropped = 0.0;
        let mut kept = 0.0;
        self.state.retain(|_, amp| {
            let weight = amp.norm_sqr();
            if weight > epsilon {
                kept += weight;
                true
            } else {
                dropped += weight;
                false
            }
        });
        *pruned_weight += dropped;
        if dropped > 0.0 && kept > 0.0 {
            let scale = ((kept + dropped) / kept).sqrt();
            if scale != 1.0 {
                #[cfg(feature = "parallel")]
                if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
                    self.state.par_iter_mut().for_each(|(_, amp)| *amp *= scale);
                    return;
                }
                for amp in self.state.values_mut() {
                    *amp *= scale;
                }
            }
        }
    }

    #[cfg(feature = "parallel")]
    fn finish_parallel_entries(&mut self, chunks: Vec<ParChunk<K>>, pruned_weight: &mut f64) {
        let mut total_len = 0usize;
        let mut total_kept = 0.0f64;
        let mut total_dropped = 0.0f64;
        for (entries, kept, dropped) in &chunks {
            total_len += entries.len();
            total_kept += kept;
            total_dropped += dropped;
        }
        *pruned_weight += total_dropped;
        let scale = if total_dropped > 0.0 && total_kept > 0.0 {
            ((total_kept + total_dropped) / total_kept).sqrt()
        } else {
            1.0
        };
        self.swap_buf.clear();
        self.swap_buf.reserve(total_len);
        if scale != 1.0 {
            for (entries, _, _) in chunks {
                self.swap_buf
                    .extend(entries.into_iter().map(|(k, a)| (k, a * scale)));
            }
        } else {
            for (entries, _, _) in chunks {
                self.swap_buf.extend(entries);
            }
        }
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    fn check_entry_growth(
        &self,
        factor: usize,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        let projected = self.state.len().saturating_mul(factor);
        if projected > entry_cap {
            return Err(entry_growth_error(
                self.state.len(),
                projected,
                entry_cap,
                limits,
            ));
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn apply_x(&mut self, target: usize) {
        if self.state.len() == 1 {
            let entry = self.state.drain().next();
            if let Some((mut idx, amp)) = entry {
                idx.xor_bit_assign(target);
                self.state.insert(idx, amp);
            }
            return;
        }
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf
            .extend(self.state.drain().map(|(mut idx, amp)| {
                idx.xor_bit_assign(target);
                (idx, amp)
            }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    pub(super) fn apply_y(&mut self, target: usize) {
        let pos_i = Complex64::new(0.0, 1.0);
        let neg_i = Complex64::new(0.0, -1.0);
        if self.state.len() == 1 {
            let entry = self.state.drain().next();
            if let Some((mut idx, amp)) = entry {
                let scale = if idx.has_bit(target) { neg_i } else { pos_i };
                idx.xor_bit_assign(target);
                self.state.insert(idx, amp * scale);
            }
            return;
        }
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf
            .extend(self.state.drain().map(|(mut idx, amp)| {
                let scale = if idx.has_bit(target) { neg_i } else { pos_i };
                idx.xor_bit_assign(target);
                (idx, amp * scale)
            }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    pub(super) fn apply_z(&mut self, target: usize) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_bit(target) {
                    *amp = -*amp;
                }
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_bit(target) {
                *amp = -*amp;
            }
        }
    }

    #[inline(always)]
    pub(super) fn apply_phase_1q(&mut self, target: usize, phase: Complex64) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_bit(target) {
                    *amp *= phase;
                }
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_bit(target) {
                *amp *= phase;
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[inline(never)]
    fn apply_single_qubit_par(
        &mut self,
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        let chunks: Vec<ParChunk<K>> = self
            .state
            .par_iter()
            .fold(
                || (Vec::new(), 0.0f64, 0.0f64),
                |(mut out, mut kept, mut dropped), (idx, &amp)| {
                    let bit = idx.bit_at(target);
                    let partner = idx.xor_bit(target);
                    if let Some(&amp_p) = self.state.get(&partner) {
                        if bit == 1 {
                            return (out, kept, dropped);
                        }
                        let out0 = mat[0][0] * amp + mat[0][1] * amp_p;
                        let out1 = mat[1][0] * amp + mat[1][1] * amp_p;
                        let w0 = out0.norm_sqr();
                        if w0 > epsilon {
                            kept += w0;
                            out.push((idx.clone(), out0));
                        } else {
                            dropped += w0;
                        }
                        let w1 = out1.norm_sqr();
                        if w1 > epsilon {
                            kept += w1;
                            out.push((partner, out1));
                        } else {
                            dropped += w1;
                        }
                    } else {
                        let out_self = mat[bit][bit] * amp;
                        let out_partner = mat[1 - bit][bit] * amp;
                        let ws = out_self.norm_sqr();
                        if ws > epsilon {
                            kept += ws;
                            out.push((idx.clone(), out_self));
                        } else {
                            dropped += ws;
                        }
                        let wp = out_partner.norm_sqr();
                        if wp > epsilon {
                            kept += wp;
                            out.push((partner, out_partner));
                        } else {
                            dropped += wp;
                        }
                    }
                    (out, kept, dropped)
                },
            )
            .collect();
        self.finish_parallel_entries(chunks, pruned_weight);
    }

    #[inline(always)]
    pub(super) fn apply_single_qubit(
        &mut self,
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        if is_diagonal_2x2(&mat) {
            self.apply_diagonal_1q(target, mat[0][0], mat[1][1], epsilon, pruned_weight);
            return Ok(());
        }
        if is_antidiagonal_2x2(&mat) {
            self.apply_antidiagonal_1q(target, mat[0][1], mat[1][0], epsilon, pruned_weight);
            return Ok(());
        }
        self.check_entry_growth(2, entry_cap, limits)?;

        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_BRANCH {
            self.apply_single_qubit_par(target, mat, epsilon, pruned_weight);
            return Ok(());
        }

        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (idx, &amp) in &self.state {
            let bit = idx.bit_at(target);
            let partner = idx.xor_bit(target);

            *self.swap_buf.entry(idx.clone()).or_insert(zero) += mat[bit][bit] * amp;
            *self.swap_buf.entry(partner).or_insert(zero) += mat[1 - bit][bit] * amp;
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    #[inline(always)]
    pub(super) fn apply_diagonal_1q(
        &mut self,
        target: usize,
        d0: Complex64,
        d1: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                *amp *= if idx.has_bit(target) { d1 } else { d0 };
            });
            if d0.norm_sqr() < 1.0 - 1e-12 || d1.norm_sqr() < 1.0 - 1e-12 {
                self.prune(epsilon, pruned_weight);
            }
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            *amp *= if idx.has_bit(target) { d1 } else { d0 };
        }
        if d0.norm_sqr() < 1.0 - 1e-12 || d1.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[inline(always)]
    fn apply_antidiagonal_1q(
        &mut self,
        target: usize,
        a01: Complex64,
        a10: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        if self.state.len() == 1 {
            let entry = self.state.drain().next();
            if let Some((mut idx, amp)) = entry {
                let scale = if !idx.has_bit(target) { a10 } else { a01 };
                idx.xor_bit_assign(target);
                self.state.insert(idx, amp * scale);
            }
        } else {
            self.swap_buf.clear();
            self.swap_buf.reserve(self.state.len());
            self.swap_buf
                .extend(self.state.drain().map(|(mut idx, amp)| {
                    let scale = if !idx.has_bit(target) { a10 } else { a01 };
                    idx.xor_bit_assign(target);
                    (idx, amp * scale)
                }));
            std::mem::swap(&mut self.state, &mut self.swap_buf);
        }
        if a01.norm_sqr() < 1.0 - 1e-12 || a10.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[inline(always)]
    pub(super) fn apply_cx(&mut self, control: usize, target: usize) {
        if self.state.len() == 1 {
            if self
                .state
                .keys()
                .next()
                .is_some_and(|idx| idx.has_bit(control))
            {
                let entry = self.state.drain().next();
                if let Some((mut idx, amp)) = entry {
                    idx.xor_bit_assign(target);
                    self.state.insert(idx, amp);
                }
            }
            return;
        }
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf
            .extend(self.state.drain().map(|(mut idx, amp)| {
                if idx.has_bit(control) {
                    idx.xor_bit_assign(target);
                }
                (idx, amp)
            }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    pub(super) fn apply_cz(&mut self, q0: usize, q1: usize) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_bit(q0) && idx.has_bit(q1) {
                    *amp = -*amp;
                }
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_bit(q0) && idx.has_bit(q1) {
                *amp = -*amp;
            }
        }
    }

    #[inline(always)]
    pub(super) fn apply_swap(&mut self, q0: usize, q1: usize) {
        if self.state.len() == 1 {
            if self
                .state
                .keys()
                .next()
                .is_some_and(|idx| idx.bit_at(q0) != idx.bit_at(q1))
            {
                let entry = self.state.drain().next();
                if let Some((mut idx, amp)) = entry {
                    idx.xor_bit_assign(q0);
                    idx.xor_bit_assign(q1);
                    self.state.insert(idx, amp);
                }
            }
            return;
        }
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf
            .extend(self.state.drain().map(|(mut idx, amp)| {
                if idx.bit_at(q0) != idx.bit_at(q1) {
                    idx.xor_bit_assign(q0);
                    idx.xor_bit_assign(q1);
                }
                (idx, amp)
            }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    fn apply_diagonal_cu(
        &mut self,
        control: usize,
        target: usize,
        d0: Complex64,
        d1: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_bit(control) {
                    *amp *= if idx.has_bit(target) { d1 } else { d0 };
                }
            });
            if d0.norm_sqr() < 1.0 - 1e-12 || d1.norm_sqr() < 1.0 - 1e-12 {
                self.prune(epsilon, pruned_weight);
            }
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_bit(control) {
                *amp *= if idx.has_bit(target) { d1 } else { d0 };
            }
        }
        if d0.norm_sqr() < 1.0 - 1e-12 || d1.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[inline(always)]
    fn apply_antidiagonal_cu(
        &mut self,
        control: usize,
        target: usize,
        a01: Complex64,
        a10: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        if self.state.len() == 1 {
            if self
                .state
                .keys()
                .next()
                .is_some_and(|idx| idx.has_bit(control))
            {
                let entry = self.state.drain().next();
                if let Some((mut idx, amp)) = entry {
                    let scale = if idx.has_bit(target) { a01 } else { a10 };
                    idx.xor_bit_assign(target);
                    self.state.insert(idx, amp * scale);
                }
            }
        } else {
            self.swap_buf.clear();
            self.swap_buf.reserve(self.state.len());
            self.swap_buf
                .extend(self.state.drain().map(|(mut idx, amp)| {
                    if idx.has_bit(control) {
                        let scale = if idx.has_bit(target) { a01 } else { a10 };
                        idx.xor_bit_assign(target);
                        (idx, amp * scale)
                    } else {
                        (idx, amp)
                    }
                }));
            std::mem::swap(&mut self.state, &mut self.swap_buf);
        }
        if a01.norm_sqr() < 1.0 - 1e-12 || a10.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[cfg(feature = "parallel")]
    #[inline(never)]
    fn apply_cu_par(
        &mut self,
        control: usize,
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        let chunks: Vec<ParChunk<K>> = self
            .state
            .par_iter()
            .fold(
                || (Vec::new(), 0.0f64, 0.0f64),
                |(mut out, mut kept, mut dropped), (idx, &amp)| {
                    if !idx.has_bit(control) {
                        let w = amp.norm_sqr();
                        if w > epsilon {
                            kept += w;
                            out.push((idx.clone(), amp));
                        } else {
                            dropped += w;
                        }
                        return (out, kept, dropped);
                    }
                    let bit = idx.bit_at(target);
                    let partner = idx.xor_bit(target);
                    if let Some(&amp_p) = self.state.get(&partner) {
                        if bit == 1 {
                            return (out, kept, dropped);
                        }
                        let out0 = mat[0][0] * amp + mat[0][1] * amp_p;
                        let out1 = mat[1][0] * amp + mat[1][1] * amp_p;
                        let w0 = out0.norm_sqr();
                        if w0 > epsilon {
                            kept += w0;
                            out.push((idx.clone(), out0));
                        } else {
                            dropped += w0;
                        }
                        let w1 = out1.norm_sqr();
                        if w1 > epsilon {
                            kept += w1;
                            out.push((partner, out1));
                        } else {
                            dropped += w1;
                        }
                    } else {
                        let out_self = mat[bit][bit] * amp;
                        let out_partner = mat[1 - bit][bit] * amp;
                        let ws = out_self.norm_sqr();
                        if ws > epsilon {
                            kept += ws;
                            out.push((idx.clone(), out_self));
                        } else {
                            dropped += ws;
                        }
                        let wp = out_partner.norm_sqr();
                        if wp > epsilon {
                            kept += wp;
                            out.push((partner, out_partner));
                        } else {
                            dropped += wp;
                        }
                    }
                    (out, kept, dropped)
                },
            )
            .collect();
        self.finish_parallel_entries(chunks, pruned_weight);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_cu(
        &mut self,
        control: usize,
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        if is_diagonal_2x2(&mat) {
            self.apply_diagonal_cu(
                control,
                target,
                mat[0][0],
                mat[1][1],
                epsilon,
                pruned_weight,
            );
            return Ok(());
        }
        if is_antidiagonal_2x2(&mat) {
            self.apply_antidiagonal_cu(
                control,
                target,
                mat[0][1],
                mat[1][0],
                epsilon,
                pruned_weight,
            );
            return Ok(());
        }
        self.check_entry_growth(2, entry_cap, limits)?;

        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_BRANCH {
            self.apply_cu_par(control, target, mat, epsilon, pruned_weight);
            return Ok(());
        }

        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (idx, &amp) in &self.state {
            if !idx.has_bit(control) {
                *self.swap_buf.entry(idx.clone()).or_insert(zero) += amp;
            } else {
                let bit = idx.bit_at(target);
                let partner = idx.xor_bit(target);
                *self.swap_buf.entry(idx.clone()).or_insert(zero) += mat[bit][bit] * amp;
                *self.swap_buf.entry(partner).or_insert(zero) += mat[1 - bit][bit] * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    #[inline(always)]
    fn build_mask(&self, qubits: &[usize]) -> K {
        let mut mask = K::zero(self.num_qubits);
        for &q in qubits {
            mask.or_bit_assign(q);
        }
        mask
    }

    #[inline(always)]
    fn apply_diagonal_mcu(
        &mut self,
        ctrl_mask: &K,
        target: usize,
        d0: Complex64,
        d1: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_all_bits(ctrl_mask) {
                    *amp *= if idx.has_bit(target) { d1 } else { d0 };
                }
            });
            if d0.norm_sqr() < 1.0 - 1e-12 || d1.norm_sqr() < 1.0 - 1e-12 {
                self.prune(epsilon, pruned_weight);
            }
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_all_bits(ctrl_mask) {
                *amp *= if idx.has_bit(target) { d1 } else { d0 };
            }
        }
        if d0.norm_sqr() < 1.0 - 1e-12 || d1.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[inline(always)]
    fn apply_antidiagonal_mcu(
        &mut self,
        ctrl_mask: &K,
        target: usize,
        a01: Complex64,
        a10: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        if self.state.len() == 1 {
            if self
                .state
                .keys()
                .next()
                .is_some_and(|idx| idx.has_all_bits(ctrl_mask))
            {
                let entry = self.state.drain().next();
                if let Some((mut idx, amp)) = entry {
                    let scale = if idx.has_bit(target) { a01 } else { a10 };
                    idx.xor_bit_assign(target);
                    self.state.insert(idx, amp * scale);
                }
            }
        } else {
            self.swap_buf.clear();
            self.swap_buf.reserve(self.state.len());
            self.swap_buf
                .extend(self.state.drain().map(|(mut idx, amp)| {
                    if idx.has_all_bits(ctrl_mask) {
                        let scale = if idx.has_bit(target) { a01 } else { a10 };
                        idx.xor_bit_assign(target);
                        (idx, amp * scale)
                    } else {
                        (idx, amp)
                    }
                }));
            std::mem::swap(&mut self.state, &mut self.swap_buf);
        }
        if a01.norm_sqr() < 1.0 - 1e-12 || a10.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[cfg(feature = "parallel")]
    #[inline(never)]
    fn apply_mcu_par(
        &mut self,
        ctrl_mask: &K,
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        let chunks: Vec<ParChunk<K>> = self
            .state
            .par_iter()
            .fold(
                || (Vec::new(), 0.0f64, 0.0f64),
                |(mut out, mut kept, mut dropped), (idx, &amp)| {
                    if !idx.has_all_bits(ctrl_mask) {
                        let w = amp.norm_sqr();
                        if w > epsilon {
                            kept += w;
                            out.push((idx.clone(), amp));
                        } else {
                            dropped += w;
                        }
                        return (out, kept, dropped);
                    }
                    let bit = idx.bit_at(target);
                    let partner = idx.xor_bit(target);
                    if let Some(&amp_p) = self.state.get(&partner) {
                        if bit == 1 {
                            return (out, kept, dropped);
                        }
                        let out0 = mat[0][0] * amp + mat[0][1] * amp_p;
                        let out1 = mat[1][0] * amp + mat[1][1] * amp_p;
                        let w0 = out0.norm_sqr();
                        if w0 > epsilon {
                            kept += w0;
                            out.push((idx.clone(), out0));
                        } else {
                            dropped += w0;
                        }
                        let w1 = out1.norm_sqr();
                        if w1 > epsilon {
                            kept += w1;
                            out.push((partner, out1));
                        } else {
                            dropped += w1;
                        }
                    } else {
                        let out_self = mat[bit][bit] * amp;
                        let out_partner = mat[1 - bit][bit] * amp;
                        let ws = out_self.norm_sqr();
                        if ws > epsilon {
                            kept += ws;
                            out.push((idx.clone(), out_self));
                        } else {
                            dropped += ws;
                        }
                        let wp = out_partner.norm_sqr();
                        if wp > epsilon {
                            kept += wp;
                            out.push((partner, out_partner));
                        } else {
                            dropped += wp;
                        }
                    }
                    (out, kept, dropped)
                },
            )
            .collect();
        self.finish_parallel_entries(chunks, pruned_weight);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_mcu(
        &mut self,
        controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        let ctrl_mask = self.build_mask(controls);
        if is_diagonal_2x2(&mat) {
            self.apply_diagonal_mcu(
                &ctrl_mask,
                target,
                mat[0][0],
                mat[1][1],
                epsilon,
                pruned_weight,
            );
            return Ok(());
        }
        if is_antidiagonal_2x2(&mat) {
            self.apply_antidiagonal_mcu(
                &ctrl_mask,
                target,
                mat[0][1],
                mat[1][0],
                epsilon,
                pruned_weight,
            );
            return Ok(());
        }
        self.check_entry_growth(2, entry_cap, limits)?;

        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_BRANCH {
            self.apply_mcu_par(&ctrl_mask, target, mat, epsilon, pruned_weight);
            return Ok(());
        }

        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (idx, &amp) in &self.state {
            if !idx.has_all_bits(&ctrl_mask) {
                *self.swap_buf.entry(idx.clone()).or_insert(zero) += amp;
            } else {
                let bit = idx.bit_at(target);
                let partner = idx.xor_bit(target);
                *self.swap_buf.entry(idx.clone()).or_insert(zero) += mat[bit][bit] * amp;
                *self.swap_buf.entry(partner).or_insert(zero) += mat[1 - bit][bit] * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    #[inline(always)]
    pub(super) fn apply_cu_phase(&mut self, control: usize, target: usize, phase: Complex64) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_bit(control) && idx.has_bit(target) {
                    *amp *= phase;
                }
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_bit(control) && idx.has_bit(target) {
                *amp *= phase;
            }
        }
    }

    #[inline(always)]
    pub(super) fn apply_mcu_phase(&mut self, controls: &[usize], target: usize, phase: Complex64) {
        let ctrl_mask = self.build_mask(controls);
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if idx.has_all_bits(&ctrl_mask) && idx.has_bit(target) {
                    *amp *= phase;
                }
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if idx.has_all_bits(&ctrl_mask) && idx.has_bit(target) {
                *amp *= phase;
            }
        }
    }

    #[inline(always)]
    pub(super) fn apply_rzz(&mut self, q0: usize, q1: usize, theta: f64) {
        let phase_same = Complex64::from_polar(1.0, -theta / 2.0);
        let phase_diff = Complex64::from_polar(1.0, theta / 2.0);
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                let parity = idx.bit_at(q0) ^ idx.bit_at(q1);
                *amp *= if parity == 0 { phase_same } else { phase_diff };
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            let parity = idx.bit_at(q0) ^ idx.bit_at(q1);
            *amp *= if parity == 0 { phase_same } else { phase_diff };
        }
    }

    pub(super) fn apply_batch_rzz(&mut self, edges: &[(usize, usize, f64)]) {
        let phases: Vec<(usize, usize, [Complex64; 2])> = edges
            .iter()
            .map(|&(q0, q1, theta)| {
                let same = Complex64::from_polar(1.0, -theta / 2.0);
                let diff = Complex64::from_polar(1.0, theta / 2.0);
                (q0, q1, [same, diff])
            })
            .collect();

        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                let mut combined = Complex64::new(1.0, 0.0);
                for &(q0, q1, pair) in &phases {
                    combined *= pair[idx.bit_at(q0) ^ idx.bit_at(q1)];
                }
                *amp *= combined;
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            let mut combined = Complex64::new(1.0, 0.0);
            for &(q0, q1, pair) in &phases {
                combined *= pair[idx.bit_at(q0) ^ idx.bit_at(q1)];
            }
            *amp *= combined;
        }
    }

    pub(super) fn apply_batch_phase(&mut self, control: usize, phases: &[(usize, Complex64)]) {
        let one = Complex64::new(1.0, 0.0);
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                if !idx.has_bit(control) {
                    return;
                }
                let mut combined = one;
                for &(target, phase) in phases {
                    if idx.has_bit(target) {
                        combined *= phase;
                    }
                }
                if !is_phase_one(combined) {
                    *amp *= combined;
                }
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            if !idx.has_bit(control) {
                continue;
            }
            let mut combined = one;
            for &(target, phase) in phases {
                if idx.has_bit(target) {
                    combined *= phase;
                }
            }
            if !is_phase_one(combined) {
                *amp *= combined;
            }
        }
    }

    pub(super) fn apply_diagonal_batch(&mut self, entries: &[DiagEntry]) {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
            self.state.par_iter_mut().for_each(|(idx, amp)| {
                *amp *= diag_entries_phase_key(idx, entries);
            });
            return;
        }
        for (idx, amp) in self.state.iter_mut() {
            *amp *= diag_entries_phase_key(idx, entries);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_pauli_rot(
        &mut self,
        targets: &[usize],
        axes: &[PauliAxis],
        theta: f64,
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        let mut xmask = K::zero(self.num_qubits);
        let mut zmask = K::zero(self.num_qubits);
        let mut num_y = 0u32;
        for (&q, &axis) in targets.iter().zip(axes) {
            match axis {
                PauliAxis::X => xmask.or_bit_assign(q),
                PauliAxis::Z => zmask.or_bit_assign(q),
                PauliAxis::Y => {
                    xmask.or_bit_assign(q);
                    zmask.or_bit_assign(q);
                    num_y += 1;
                }
            }
        }
        self.apply_pauli_rot_masks(
            &xmask,
            &zmask,
            num_y,
            theta,
            epsilon,
            pruned_weight,
            entry_cap,
            limits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_multi_pauli_rot(
        &mut self,
        data: &MultiPauliRotData,
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        for &(xmask_raw, zmask_raw, theta) in data.rotations() {
            let xmask = K::from_usize_mask(self.num_qubits, xmask_raw);
            let zmask = K::from_usize_mask(self.num_qubits, zmask_raw);
            let num_y = (xmask_raw & zmask_raw).count_ones();
            self.apply_pauli_rot_masks(
                &xmask,
                &zmask,
                num_y,
                theta,
                epsilon,
                pruned_weight,
                entry_cap,
                limits,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "parallel")]
    #[inline(never)]
    fn apply_pauli_rot_masks_par(
        &mut self,
        xmask: &K,
        zmask: &K,
        c: Complex64,
        neg_i_s: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        let chunks: Vec<ParChunk<K>> = self
            .state
            .par_iter()
            .fold(
                || (Vec::new(), 0.0f64, 0.0f64),
                |(mut out, mut kept, mut dropped), (idx, &amp)| {
                    let partner = idx.xor_mask(xmask);
                    if let Some(&amp_p) = self.state.get(&partner) {
                        if idx > &partner {
                            return (out, kept, dropped);
                        }
                        let sign_a = if idx.bitand_count_ones(zmask) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let sign_b = if partner.bitand_count_ones(zmask) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let out_a = c * amp + neg_i_s * (sign_b * amp_p);
                        let out_b = c * amp_p + neg_i_s * (sign_a * amp);
                        let wa = out_a.norm_sqr();
                        if wa > epsilon {
                            kept += wa;
                            out.push((idx.clone(), out_a));
                        } else {
                            dropped += wa;
                        }
                        let wb = out_b.norm_sqr();
                        if wb > epsilon {
                            kept += wb;
                            out.push((partner, out_b));
                        } else {
                            dropped += wb;
                        }
                    } else {
                        let sign_a = if idx.bitand_count_ones(zmask) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let out_a = c * amp;
                        let out_b = neg_i_s * (sign_a * amp);
                        let wa = out_a.norm_sqr();
                        if wa > epsilon {
                            kept += wa;
                            out.push((idx.clone(), out_a));
                        } else {
                            dropped += wa;
                        }
                        let wb = out_b.norm_sqr();
                        if wb > epsilon {
                            kept += wb;
                            out.push((partner, out_b));
                        } else {
                            dropped += wb;
                        }
                    }
                    (out, kept, dropped)
                },
            )
            .collect();
        self.finish_parallel_entries(chunks, pruned_weight);
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_pauli_rot_masks(
        &mut self,
        xmask: &K,
        zmask: &K,
        num_y: u32,
        theta: f64,
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        let half = 0.5 * theta;
        let (sin_h, cos_h) = half.sin_cos();

        if sin_h.abs() < 1e-15 {
            if (cos_h - 1.0).abs() > 1e-15 {
                #[cfg(feature = "parallel")]
                if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
                    self.state.par_iter_mut().for_each(|(_, amp)| *amp *= cos_h);
                    return Ok(());
                }
                for amp in self.state.values_mut() {
                    *amp *= cos_h;
                }
            }
            return Ok(());
        }

        if xmask.is_zero() {
            let p_even = Complex64::new(cos_h, -sin_h);
            let p_odd = Complex64::new(cos_h, sin_h);
            #[cfg(feature = "parallel")]
            if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
                self.state.par_iter_mut().for_each(|(idx, amp)| {
                    let parity = idx.bitand_count_ones(zmask) & 1;
                    *amp *= if parity == 0 { p_even } else { p_odd };
                });
                return Ok(());
            }
            for (idx, amp) in self.state.iter_mut() {
                let parity = idx.bitand_count_ones(zmask) & 1;
                *amp *= if parity == 0 { p_even } else { p_odd };
            }
            return Ok(());
        }

        let neg_i_s = Complex64::new(0.0, -sin_h) * crate::observable::i_pow(num_y);
        if cos_h.abs() < 1e-15 {
            if self.state.len() == 1 {
                let entry = self.state.drain().next();
                if let Some((mut idx, amp)) = entry {
                    let sign = if idx.bitand_count_ones(zmask) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    idx.xor_mask_assign(xmask);
                    self.state.insert(idx, neg_i_s * (sign * amp));
                }
                return Ok(());
            }
            self.swap_buf.clear();
            self.swap_buf.reserve(self.state.len());
            self.swap_buf
                .extend(self.state.drain().map(|(mut idx, amp)| {
                    let sign = if idx.bitand_count_ones(zmask) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    idx.xor_mask_assign(xmask);
                    (idx, neg_i_s * (sign * amp))
                }));
            std::mem::swap(&mut self.state, &mut self.swap_buf);
            return Ok(());
        }

        self.check_entry_growth(2, entry_cap, limits)?;
        let c = Complex64::new(cos_h, 0.0);

        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_BRANCH {
            self.apply_pauli_rot_masks_par(xmask, zmask, c, neg_i_s, epsilon, pruned_weight);
            return Ok(());
        }

        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (idx, &amp) in &self.state {
            let sign = if idx.bitand_count_ones(zmask) & 1 == 0 {
                1.0
            } else {
                -1.0
            };
            let partner = idx.xor_mask(xmask);
            *self.swap_buf.entry(idx.clone()).or_insert(zero) += c * amp;
            *self.swap_buf.entry(partner).or_insert(zero) += neg_i_s * (sign * amp);
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    fn apply_monomial_2q(
        &mut self,
        q0: usize,
        q1: usize,
        dest: [usize; 4],
        scale: [Complex64; 4],
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        if dest == [0, 1, 2, 3] {
            #[cfg(feature = "parallel")]
            if self.state.len() >= MIN_STATES_FOR_PAR_INPLACE {
                self.state.par_iter_mut().for_each(|(idx, amp)| {
                    let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                    *amp *= scale[row];
                });
                if scale.iter().any(|c| c.norm_sqr() < 1.0 - 1e-12) {
                    self.prune(epsilon, pruned_weight);
                }
                return;
            }
            for (idx, amp) in self.state.iter_mut() {
                let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                *amp *= scale[row];
            }
        } else {
            let mask_01 = K::bit(self.num_qubits, q0).bitor(&K::bit(self.num_qubits, q1));
            let scatter = [
                K::zero(self.num_qubits),
                K::bit(self.num_qubits, q1),
                K::bit(self.num_qubits, q0),
                mask_01.clone(),
            ];
            if self.state.len() == 1 {
                let entry = self.state.drain().next();
                if let Some((idx, amp)) = entry {
                    let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                    let col = dest[row];
                    let new_idx = if col == row {
                        idx
                    } else {
                        idx.and_not(&mask_01).bitor(&scatter[col])
                    };
                    self.state.insert(new_idx, amp * scale[row]);
                }
            } else {
                self.swap_buf.clear();
                self.swap_buf.reserve(self.state.len());
                self.swap_buf.extend(self.state.drain().map(|(idx, amp)| {
                    let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                    let col = dest[row];
                    let new_idx = idx.and_not(&mask_01).bitor(&scatter[col]);
                    (new_idx, amp * scale[row])
                }));
                std::mem::swap(&mut self.state, &mut self.swap_buf);
            }
        }
        if scale.iter().any(|c| c.norm_sqr() < 1.0 - 1e-12) {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[cfg(feature = "parallel")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn apply_fused_2q_par(
        &mut self,
        q0: usize,
        q1: usize,
        mask_01: &K,
        scatter: &[K; 4],
        mat: &[[Complex64; 4]; 4],
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        let zero = Complex64::new(0.0, 0.0);
        let chunks: Vec<ParChunk<K>> = self
            .state
            .par_iter()
            .fold(
                || (Vec::new(), 0.0f64, 0.0f64),
                |(mut out, mut kept, mut dropped), (idx, &amp)| {
                    let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                    let base = idx.and_not(mask_01);
                    for prev in scatter.iter().take(row) {
                        if self.state.contains_key(&base.bitor(prev)) {
                            return (out, kept, dropped);
                        }
                    }
                    let mut inp = [zero; 4];
                    inp[row] = amp;
                    for r in (row + 1)..4 {
                        if let Some(&a) = self.state.get(&base.bitor(&scatter[r])) {
                            inp[r] = a;
                        }
                    }
                    for (col, mat_row) in mat.iter().enumerate() {
                        let val = mat_row[0] * inp[0]
                            + mat_row[1] * inp[1]
                            + mat_row[2] * inp[2]
                            + mat_row[3] * inp[3];
                        let w = val.norm_sqr();
                        if w > epsilon {
                            kept += w;
                            out.push((base.bitor(&scatter[col]), val));
                        } else {
                            dropped += w;
                        }
                    }
                    (out, kept, dropped)
                },
            )
            .collect();
        self.finish_parallel_entries(chunks, pruned_weight);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_fused_2q(
        &mut self,
        q0: usize,
        q1: usize,
        mat: &[[Complex64; 4]; 4],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        if let Some((dest, scale)) = monomial_4x4(mat) {
            self.apply_monomial_2q(q0, q1, dest, scale, epsilon, pruned_weight);
            return Ok(());
        }
        self.check_entry_growth(4, entry_cap, limits)?;
        let mask_01 = K::bit(self.num_qubits, q0).bitor(&K::bit(self.num_qubits, q1));
        let scatter = [
            K::zero(self.num_qubits),
            K::bit(self.num_qubits, q1),
            K::bit(self.num_qubits, q0),
            mask_01.clone(),
        ];
        let zero = Complex64::new(0.0, 0.0);

        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_BRANCH {
            self.apply_fused_2q_par(q0, q1, &mask_01, &scatter, mat, epsilon, pruned_weight);
            return Ok(());
        }

        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (idx, &amp) in &self.state {
            let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
            let base = idx.and_not(&mask_01);

            for (col, mat_row) in mat.iter().enumerate() {
                let coeff = mat_row[row];
                if coeff == zero {
                    continue;
                }
                let dest = base.bitor(&scatter[col]);
                *self.swap_buf.entry(dest).or_insert(zero) += coeff * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    /// Dense k-qubit unitary, row-major `2^k x 2^k` with `targets[0]` as the
    /// most significant index bit.
    pub(super) fn apply_unitary(
        &mut self,
        targets: &[usize],
        mat: &[Complex64],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        let k = targets.len();
        let dim = 1usize << k;
        let zero = Complex64::new(0.0, 0.0);
        let max_col_nnz = (0..dim)
            .map(|col| (0..dim).filter(|&row| mat[row * dim + col] != zero).count())
            .max()
            .unwrap_or(1)
            .max(1);
        self.check_entry_growth(max_col_nnz, entry_cap, limits)?;

        let clear_mask = self.build_mask(targets);
        let scatter: Vec<K> = (0..dim)
            .map(|row| {
                let mut bits = K::zero(self.num_qubits);
                for (i, &q) in targets.iter().enumerate() {
                    if (row >> (k - 1 - i)) & 1 == 1 {
                        bits.or_bit_assign(q);
                    }
                }
                bits
            })
            .collect();

        self.swap_buf.clear();
        self.swap_buf
            .reserve(self.state.len().saturating_mul(max_col_nnz.min(dim)));

        for (idx, &amp) in &self.state {
            let mut col = 0usize;
            for &q in targets {
                col = (col << 1) | idx.bit_at(q);
            }
            let base = idx.and_not(&clear_mask);
            for (row, row_bits) in scatter.iter().enumerate() {
                let coeff = mat[row * dim + col];
                if coeff == zero {
                    continue;
                }
                *self.swap_buf.entry(base.bitor(row_bits)).or_insert(zero) += coeff * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    pub(super) fn masked_prob(&self, qubit: usize, bit_set: bool) -> f64 {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_QUERY {
            return self
                .state
                .par_iter()
                .filter(|&(idx, _)| idx.has_bit(qubit) == bit_set)
                .map(|(_, amp)| amp.norm_sqr())
                .sum();
        }
        self.state
            .iter()
            .filter(|&(idx, _)| idx.has_bit(qubit) == bit_set)
            .map(|(_, amp)| amp.norm_sqr())
            .sum()
    }

    pub(super) fn apply_reset(&mut self, qubit: usize, rng: &mut ChaCha8Rng) {
        let prob_one = self.masked_prob(qubit, true);
        let outcome = rng.random::<f64>() < prob_one;
        let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);

        if !outcome {
            self.state.retain(|idx, amp| {
                if !idx.has_bit(qubit) {
                    *amp *= inv_norm;
                    true
                } else {
                    false
                }
            });
            return;
        }

        self.swap_buf.clear();
        self.swap_buf.extend(
            self.state
                .drain()
                .filter(|(idx, _)| idx.has_bit(qubit))
                .map(|(mut idx, amp)| {
                    idx.xor_bit_assign(qubit);
                    (idx, amp * inv_norm)
                }),
        );
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    pub(super) fn apply_measure(
        &mut self,
        qubit: usize,
        classical_bit: usize,
        classical_bits: &mut [bool],
        rng: &mut ChaCha8Rng,
    ) {
        let prob_one = self.masked_prob(qubit, true);
        let outcome = rng.random::<f64>() < prob_one;
        classical_bits[classical_bit] = outcome;

        let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);

        self.state.retain(|idx, amp| {
            let matches = idx.has_bit(qubit) == outcome;
            if matches {
                *amp *= inv_norm;
            }
            matches
        });
    }

    pub(super) fn reduced_density_matrix_1q(&self, qubit: usize) -> [[Complex64; 2]; 2] {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_QUERY {
            let (p0, p1, r) = self
                .state
                .par_iter()
                .fold(
                    || (0.0f64, 0.0f64, Complex64::new(0.0, 0.0)),
                    |(mut p0, mut p1, mut r), (idx, &amp)| {
                        if !idx.has_bit(qubit) {
                            p0 += amp.norm_sqr();
                            if let Some(&amp_one) = self.state.get(&idx.xor_bit(qubit)) {
                                r += amp_one * amp.conj();
                            }
                        } else {
                            p1 += amp.norm_sqr();
                        }
                        (p0, p1, r)
                    },
                )
                .reduce(
                    || (0.0f64, 0.0f64, Complex64::new(0.0, 0.0)),
                    |(a0, a1, ar), (b0, b1, br)| (a0 + b0, a1 + b1, ar + br),
                );
            return [
                [Complex64::new(p0, 0.0), r.conj()],
                [r, Complex64::new(p1, 0.0)],
            ];
        }

        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        let mut r = Complex64::new(0.0, 0.0);

        for (idx, &amp) in &self.state {
            if !idx.has_bit(qubit) {
                p0 += amp.norm_sqr();
                if let Some(&amp_one) = self.state.get(&idx.xor_bit(qubit)) {
                    r += amp_one * amp.conj();
                }
            } else {
                p1 += amp.norm_sqr();
            }
        }

        [
            [Complex64::new(p0, 0.0), r.conj()],
            [r, Complex64::new(p1, 0.0)],
        ]
    }

    pub(super) fn reduced_density_matrix(&self, subsystem: &[usize], dim: usize) -> Vec<Complex64> {
        let named = self.build_mask(subsystem);
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR_QUERY {
            let mut entries: Vec<(K, usize, Complex64)> = self
                .state
                .par_iter()
                .map(|(idx, &amp)| {
                    let t = subsystem
                        .iter()
                        .enumerate()
                        .fold(0, |t, (i, &q)| t | (idx.bit_at(q) << i));
                    (idx.and_not(&named), t, amp)
                })
                .collect();
            entries.par_sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let runs: Vec<&[(K, usize, Complex64)]> = entries.chunk_by(|a, b| a.0 == b.0).collect();
            let zero = Complex64::new(0.0, 0.0);
            let mut rho = runs
                .par_iter()
                .fold(
                    || vec![zero; dim * dim],
                    |mut acc, run| {
                        for &(_, t, a) in *run {
                            for &(_, tp, b) in *run {
                                acc[t * dim + tp] += a * b.conj();
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![zero; dim * dim],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                );
            reduced_density::normalize_trace(&mut rho, dim);
            return rho;
        }

        let mut entries: Vec<(K, usize, Complex64)> = self
            .state
            .iter()
            .map(|(idx, &amp)| {
                let t = subsystem
                    .iter()
                    .enumerate()
                    .fold(0, |t, (i, &q)| t | (idx.bit_at(q) << i));
                (idx.and_not(&named), t, amp)
            })
            .collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut rho = vec![Complex64::new(0.0, 0.0); dim * dim];
        for run in entries.chunk_by(|a, b| a.0 == b.0) {
            for &(_, t, a) in run {
                for &(_, tp, b) in run {
                    rho[t * dim + tp] += a * b.conj();
                }
            }
        }
        reduced_density::normalize_trace(&mut rho, dim);
        rho
    }

    pub(super) fn overlap_sq(&self, other: &Self) -> f64 {
        let (smaller, larger) = if self.state.len() <= other.state.len() {
            (&self.state, &other.state)
        } else {
            (&other.state, &self.state)
        };
        #[cfg(feature = "parallel")]
        if larger.len() >= MIN_STATES_FOR_PAR_QUERY {
            let (inner, left) = if smaller.len() >= MIN_STATES_FOR_PAR_QUERY {
                smaller
                    .par_iter()
                    .fold(
                        || (Complex64::new(0.0, 0.0), 0.0f64),
                        |(mut inn, mut norm), (index, &amp)| {
                            norm += amp.norm_sqr();
                            if let Some(&theirs) = larger.get(index) {
                                inn += amp.conj() * theirs;
                            }
                            (inn, norm)
                        },
                    )
                    .reduce(
                        || (Complex64::new(0.0, 0.0), 0.0f64),
                        |(i1, n1), (i2, n2)| (i1 + i2, n1 + n2),
                    )
            } else {
                let mut inn = Complex64::new(0.0, 0.0);
                let mut norm = 0.0f64;
                for (index, &amp) in smaller {
                    norm += amp.norm_sqr();
                    if let Some(&theirs) = larger.get(index) {
                        inn += amp.conj() * theirs;
                    }
                }
                (inn, norm)
            };
            let right: f64 = larger.par_iter().map(|(_, amp)| amp.norm_sqr()).sum();
            return overlap::normalized(inner.norm_sqr(), left, right);
        }

        let mut inner = Complex64::new(0.0, 0.0);
        let mut left = 0.0f64;
        for (index, &amp) in smaller {
            left += amp.norm_sqr();
            if let Some(&theirs) = larger.get(index) {
                inner += amp.conj() * theirs;
            }
        }
        let right: f64 = larger.values().map(Complex64::norm_sqr).sum();
        overlap::normalized(inner.norm_sqr(), left, right)
    }

    pub(super) fn sample_basis_states(
        &self,
        num_qubits: usize,
        num_shots: usize,
        seed: u64,
    ) -> Result<BasisSamples> {
        let mut indices: Vec<K> = self.state.keys().cloned().collect();
        indices.sort_unstable();
        let probs: Vec<f64> = indices
            .iter()
            .map(|idx| self.state[idx].norm_sqr())
            .collect();
        let cdf = crate::backend::sampling::build_cdf(&probs);

        let mut samples = BasisSamples::new(num_shots, num_qubits);
        let words_per_shot = samples.words_per_shot();
        let parallel = num_shots >= crate::backend::sampling::MIN_SHOTS_FOR_PAR
            && cdf.len() >= MIN_STATES_FOR_PAR_SAMPLE;
        crate::backend::sampling::sample_in_shot_blocks(
            samples.words_mut(),
            words_per_shot,
            seed,
            parallel,
            |rng, block_words| {
                for shot_words in block_words.chunks_mut(words_per_shot) {
                    let r: f64 = rng.random();
                    let drawn = &indices[crate::backend::sampling::sample_from_cdf(&cdf, r)];
                    drawn.write_sample_words(shot_words);
                }
            },
        );
        Ok(samples)
    }

    pub(super) fn pauli_expectations(
        &self,
        observables: &[Vec<PauliTerm>],
        num_qubits: usize,
    ) -> Result<Vec<f64>> {
        let masks = observables
            .iter()
            .map(|observable| pauli_masks_key::<K>(observable, num_qubits))
            .collect::<Result<Vec<_>>>()?;

        let z_only: Vec<&K> = masks
            .iter()
            .filter(|(xmask, _, _)| xmask.is_zero())
            .map(|(_, zmask, _)| zmask)
            .collect();
        let general: Vec<(&K, &K)> = masks
            .iter()
            .filter(|(xmask, _, _)| !xmask.is_zero())
            .map(|(xmask, zmask, _)| (xmask, zmask))
            .collect();

        let (norm, z_sum, g_sum) = {
            #[cfg(feature = "parallel")]
            if self.state.len() >= MIN_STATES_FOR_PAR_QUERY {
                let z_len = z_only.len();
                let g_len = general.len();
                let zero = Complex64::new(0.0, 0.0);
                self.state
                    .par_iter()
                    .fold(
                        || (0.0f64, vec![0.0f64; z_len], vec![zero; g_len]),
                        |(mut norm, mut zs, mut gs), (idx, &amp)| {
                            let norm_sqr = amp.norm_sqr();
                            norm += norm_sqr;
                            for (slot, zmask) in zs.iter_mut().zip(&z_only) {
                                let sign = if idx.bitand_count_ones(zmask) & 1 == 1 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                *slot += norm_sqr * sign;
                            }
                            for (slot, &(xmask, zmask)) in gs.iter_mut().zip(&general) {
                                let Some(&partner) = self.state.get(&idx.xor_mask(xmask)) else {
                                    continue;
                                };
                                let sign = if idx.bitand_count_ones(zmask) & 1 == 1 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                *slot += partner.conj() * amp * sign;
                            }
                            (norm, zs, gs)
                        },
                    )
                    .reduce(
                        || (0.0f64, vec![0.0f64; z_len], vec![zero; g_len]),
                        |(n1, mut z1, mut g1), (n2, z2, g2)| {
                            for (a, b) in z1.iter_mut().zip(z2) {
                                *a += b;
                            }
                            for (a, b) in g1.iter_mut().zip(g2) {
                                *a += b;
                            }
                            (n1 + n2, z1, g1)
                        },
                    )
            } else {
                self.pauli_expectations_serial(&z_only, &general)
            }
            #[cfg(not(feature = "parallel"))]
            {
                self.pauli_expectations_serial(&z_only, &general)
            }
        };

        if norm == 0.0 {
            return Ok(vec![0.0; masks.len()]);
        }

        let (mut zi, mut gi) = (0, 0);
        Ok(masks
            .iter()
            .map(|(xmask, _, num_y)| {
                if xmask.is_zero() {
                    zi += 1;
                    z_sum[zi - 1] / norm
                } else {
                    gi += 1;
                    (g_sum[gi - 1] * crate::observable::i_pow(*num_y)).re / norm
                }
            })
            .collect())
    }

    fn pauli_expectations_serial(
        &self,
        z_only: &[&K],
        general: &[(&K, &K)],
    ) -> (f64, Vec<f64>, Vec<Complex64>) {
        let mut norm = 0.0f64;
        let mut z_sum = vec![0.0f64; z_only.len()];
        let mut g_sum = vec![Complex64::new(0.0, 0.0); general.len()];
        for (idx, &amp) in &self.state {
            let norm_sqr = amp.norm_sqr();
            norm += norm_sqr;
            for (slot, zmask) in z_sum.iter_mut().zip(z_only) {
                let sign = if idx.bitand_count_ones(zmask) & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                *slot += norm_sqr * sign;
            }
            for (slot, &(xmask, zmask)) in g_sum.iter_mut().zip(general) {
                let Some(&partner) = self.state.get(&idx.xor_mask(xmask)) else {
                    continue;
                };
                let sign = if idx.bitand_count_ones(zmask) & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                *slot += partner.conj() * amp * sign;
            }
        }
        (norm, z_sum, g_sum)
    }

    pub(super) fn fill_probabilities(&self, probs: &mut [f64]) {
        for (idx, amp) in &self.state {
            probs[idx.to_usize()] = amp.norm_sqr();
        }
    }

    pub(super) fn fill_statevector(&self, sv: &mut [Complex64]) {
        for (idx, &amp) in &self.state {
            sv[idx.to_usize()] = amp;
        }
    }
}

#[cold]
fn entry_growth_error(
    current: usize,
    projected: usize,
    entry_cap: usize,
    limits: &ResolvedLimits,
) -> PrismError {
    crate::limits::resource_limit_error(
        "sparse",
        format!("a gate on a state of {current} entries"),
        crate::error::ResourceKind::Entries,
        projected as u128,
        entry_cap as u128,
        crate::limits::LimitKnob::SparseQubits,
        limits.sparse_qubits.source,
    )
}

/// Exact structural test for a monomial 4x4: one nonzero per source basis
/// state and per destination. Structural zeros only, no tolerance, so a
/// matrix product carrying float dust off its pattern stays on the general
/// path.
fn monomial_4x4(mat: &[[Complex64; 4]; 4]) -> Option<([usize; 4], [Complex64; 4])> {
    let zero = Complex64::new(0.0, 0.0);
    let mut dest = [usize::MAX; 4];
    let mut scale = [zero; 4];
    let mut used = 0u8;
    for (col, mat_row) in mat.iter().enumerate() {
        for (row, &coeff) in mat_row.iter().enumerate() {
            if coeff != zero {
                if dest[row] != usize::MAX {
                    return None;
                }
                dest[row] = col;
                scale[row] = coeff;
            }
        }
    }
    for &d in &dest {
        if d == usize::MAX || used & (1 << d) != 0 {
            return None;
        }
        used |= 1 << d;
    }
    Some((dest, scale))
}
