//! Sparse state-vector simulation backend.
//!
//! Stores only non-zero amplitudes in a map keyed by basis-state index, giving
//! O(k) memory where k is the number of non-zero basis states. Entries whose
//! squared amplitude is at or below 1e-28 (magnitude 1e-14, cancellation
//! roundoff) are dropped after gates that can shrink or cancel amplitudes, and
//! the kept entries are rescaled so the state keeps its norm.
//!
//! Every gate walks the map, so the map hashes basis-state indices with the
//! crate's multiply-xor hasher rather than the stdlib default.
//!
//! # Memory layout
//!
//! - `FxHashMap<u64, Complex64>` for circuits up to 64 qubits, and
//!   `FxHashMap<u128, Complex64>` for 65 to 128 qubits, holding non-zero
//!   amplitudes only.
//! - A retained swap-buffer map lets amplitude-moving gates rebuild the state
//!   without reallocating.
//!
//! # Gate support
//!
//! The full gate set, including MCU, dense k-qubit [`Gate::Unitary`], and every
//! fused or batched variant. Diagonal gates scale amplitudes in place without
//! moving keys. Shot sampling and Pauli expectations run natively on the map.
//!
//! # When to prefer this backend
//!
//! - States with few non-zero amplitudes: basis states, classical-like
//!   circuits, limited branching.
//! - Large qubit counts (up to 128) where the state stays sparse throughout the
//!   circuit.
//!
//! # When NOT to use this backend
//!
//! - After a layer of Hadamard gates (state becomes maximally dense).
//! - Small qubit counts where dense statevector is faster due to HashMap overhead.
//! - Circuits wider than 128 qubits, which the basis index cannot address.
//!   [`Backend::init`] rejects them and `Auto` routes them to MPS.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const MIN_STATES_FOR_PAR: usize = 4096;

use crate::backend::{
    Backend, BasisSamples, dense_probability_len, dense_statevector_len, is_phase_one, overlap,
    reduced_density, reserve_dense_output, schmidt,
};
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::gates::{DiagEntry, Gate, is_antidiagonal_2x2, is_diagonal_2x2};
use crate::hash::FxHashMap;
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};

/// Squared magnitude at or below which an entry is roundoff dust: a unit amplitude
/// carries about 1e-16 of error per gate, so this keeps every amplitude a gate
/// could legitimately produce while still clearing exact cancellations.
const DEFAULT_EPSILON: f64 = 1e-28;

/// Widest circuit the basis-index representation addresses.
///
/// Circuits up to 64 qubits use a `u64` key with zero overhead; circuits from
/// 65 to 128 qubits switch to `u128` keys.
pub(crate) const MAX_SPARSE_INDEX_QUBITS: usize = u128::BITS as usize;

pub(crate) fn check_index_width(num_qubits: usize) -> Result<()> {
    if num_qubits > MAX_SPARSE_INDEX_QUBITS {
        return Err(PrismError::ResourceLimit(Box::new(
            crate::error::ResourceLimit {
                backend: "sparse".to_string(),
                operation: "the basis index of the circuit".to_string(),
                resource: crate::error::ResourceKind::Qubits,
                required: num_qubits as u128,
                limit: MAX_SPARSE_INDEX_QUBITS as u128,
                env_var: None,
                knob: None,
                limit_source: crate::limits::LimitSource::Detected,
            },
        )));
    }
    Ok(())
}

trait BasisKey: Copy + Eq + std::hash::Hash + Ord + Send + Sync + 'static {
    const ZERO: Self;
    fn bit(q: usize) -> Self;
    fn bit_at(self, q: usize) -> usize;
    fn has_bit(self, mask: Self) -> bool;
    fn bitand(self, rhs: Self) -> Self;
    fn bitor(self, rhs: Self) -> Self;
    fn bitxor(self, rhs: Self) -> Self;
    fn bitnot(self) -> Self;
    fn count_ones(self) -> u32;
    fn to_usize(self) -> usize;
    fn write_sample_words(self, dst: &mut [u64]);
}

impl BasisKey for u64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn bit(q: usize) -> Self {
        1u64 << q
    }

    #[inline(always)]
    fn bit_at(self, q: usize) -> usize {
        ((self >> q) & 1) as usize
    }

    #[inline(always)]
    fn has_bit(self, mask: Self) -> bool {
        (self & mask) != 0
    }

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        self & rhs
    }

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        self | rhs
    }

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        self ^ rhs
    }

    #[inline(always)]
    fn bitnot(self) -> Self {
        !self
    }

    #[inline(always)]
    fn count_ones(self) -> u32 {
        u64::count_ones(self)
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }

    #[inline(always)]
    fn write_sample_words(self, dst: &mut [u64]) {
        dst[0] = self;
    }
}

impl BasisKey for u128 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn bit(q: usize) -> Self {
        1u128 << q
    }

    #[inline(always)]
    fn bit_at(self, q: usize) -> usize {
        ((self >> q) & 1) as usize
    }

    #[inline(always)]
    fn has_bit(self, mask: Self) -> bool {
        (self & mask) != 0
    }

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        self & rhs
    }

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        self | rhs
    }

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        self ^ rhs
    }

    #[inline(always)]
    fn bitnot(self) -> Self {
        !self
    }

    #[inline(always)]
    fn count_ones(self) -> u32 {
        u128::count_ones(self)
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }

    #[inline(always)]
    fn write_sample_words(self, dst: &mut [u64]) {
        dst[0] = self as u64;
        if dst.len() > 1 {
            dst[1] = (self >> 64) as u64;
        }
    }
}

#[inline(always)]
fn diag_entries_phase_key<K: BasisKey>(index: K, entries: &[DiagEntry]) -> Complex64 {
    let mut combined = Complex64::new(1.0, 0.0);
    for entry in entries {
        match entry {
            DiagEntry::Phase1q { qubit, d0, d1 } => {
                combined *= if index.bit_at(*qubit) == 1 { *d1 } else { *d0 };
            }
            DiagEntry::Phase2q { q0, q1, phase } => {
                if index.bit_at(*q0) == 1 && index.bit_at(*q1) == 1 {
                    combined *= phase;
                }
            }
            DiagEntry::Parity2q { q0, q1, same, diff } => {
                let parity = index.bit_at(*q0) ^ index.bit_at(*q1);
                combined *= if parity == 0 { *same } else { *diff };
            }
        }
    }
    combined
}

fn pauli_masks_key<K: BasisKey>(
    observable: &[PauliTerm],
    num_qubits: usize,
) -> Result<(K, K, u32)> {
    let mut xmask = K::ZERO;
    let mut zmask = K::ZERO;
    let mut num_y = 0u32;
    let mut seen = vec![false; num_qubits];
    for term in observable {
        if term.qubit >= num_qubits {
            return Err(PrismError::InvalidQubit {
                index: term.qubit,
                register_size: num_qubits,
            });
        }
        if seen[term.qubit] {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "joint Pauli observable has duplicate factor on qubit {}",
                    term.qubit
                ),
            });
        }
        seen[term.qubit] = true;
        let bit = K::bit(term.qubit);
        match term.axis {
            PauliAxis::X => xmask = xmask.bitor(bit),
            PauliAxis::Z => zmask = zmask.bitor(bit),
            PauliAxis::Y => {
                xmask = xmask.bitor(bit);
                zmask = zmask.bitor(bit);
                num_y += 1;
            }
        }
    }
    Ok((xmask, zmask, num_y))
}

struct SparseState<K: BasisKey> {
    state: FxHashMap<K, Complex64>,
    swap_buf: FxHashMap<K, Complex64>,
}

impl<K: BasisKey> Default for SparseState<K> {
    fn default() -> Self {
        Self {
            state: FxHashMap::default(),
            swap_buf: FxHashMap::default(),
        }
    }
}

impl<K: BasisKey> SparseState<K> {
    fn reset_to_zero(&mut self) {
        self.state.clear();
        self.state.insert(K::ZERO, Complex64::new(1.0, 0.0));
    }

    #[inline(always)]
    fn prune(&mut self, epsilon: f64, pruned_weight: &mut f64) {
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
                for amp in self.state.values_mut() {
                    *amp *= scale;
                }
            }
        }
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
    fn apply_single_qubit(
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

        let mask = K::bit(target);
        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (&idx, &amp) in &self.state {
            let bit = idx.bit_at(target);
            let partner = idx.bitxor(mask);

            *self.swap_buf.entry(idx).or_insert(zero) += mat[bit][bit] * amp;
            *self.swap_buf.entry(partner).or_insert(zero) += mat[1 - bit][bit] * amp;
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    #[inline(always)]
    fn apply_diagonal_1q(
        &mut self,
        target: usize,
        d0: Complex64,
        d1: Complex64,
        epsilon: f64,
        pruned_weight: &mut f64,
    ) {
        for (idx, amp) in self.state.iter_mut() {
            *amp *= if idx.bit_at(target) == 1 { d1 } else { d0 };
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
        let mask = K::bit(target);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf.extend(self.state.drain().map(|(idx, amp)| {
            let scale = if !idx.has_bit(mask) { a10 } else { a01 };
            (idx.bitxor(mask), amp * scale)
        }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
        if a01.norm_sqr() < 1.0 - 1e-12 || a10.norm_sqr() < 1.0 - 1e-12 {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[inline(always)]
    fn apply_cx(&mut self, control: usize, target: usize) {
        let ctrl_mask = K::bit(control);
        let tgt_mask = K::bit(target);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf.extend(self.state.drain().map(|(idx, amp)| {
            if idx.has_bit(ctrl_mask) {
                (idx.bitxor(tgt_mask), amp)
            } else {
                (idx, amp)
            }
        }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    fn apply_cz(&mut self, q0: usize, q1: usize) {
        let mask0 = K::bit(q0);
        let mask1 = K::bit(q1);
        for (&idx, amp) in self.state.iter_mut() {
            if idx.has_bit(mask0) && idx.has_bit(mask1) {
                *amp = -*amp;
            }
        }
    }

    #[inline(always)]
    fn apply_swap(&mut self, q0: usize, q1: usize) {
        let swap_mask = K::bit(q0).bitor(K::bit(q1));
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len());
        self.swap_buf.extend(self.state.drain().map(|(idx, amp)| {
            if idx.bit_at(q0) != idx.bit_at(q1) {
                (idx.bitxor(swap_mask), amp)
            } else {
                (idx, amp)
            }
        }));
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn apply_cu(
        &mut self,
        control: usize,
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        self.check_entry_growth(2, entry_cap, limits)?;
        let ctrl_mask = K::bit(control);
        let tgt_mask = K::bit(target);
        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (&idx, &amp) in &self.state {
            if !idx.has_bit(ctrl_mask) {
                *self.swap_buf.entry(idx).or_insert(zero) += amp;
            } else {
                let bit = idx.bit_at(target);
                let partner = idx.bitxor(tgt_mask);
                *self.swap_buf.entry(idx).or_insert(zero) += mat[bit][bit] * amp;
                *self.swap_buf.entry(partner).or_insert(zero) += mat[1 - bit][bit] * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn apply_mcu(
        &mut self,
        controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
        epsilon: f64,
        pruned_weight: &mut f64,
        entry_cap: usize,
        limits: &ResolvedLimits,
    ) -> Result<()> {
        self.check_entry_growth(2, entry_cap, limits)?;
        let ctrl_mask = controls
            .iter()
            .fold(K::ZERO, |acc, &q| acc.bitor(K::bit(q)));
        let tgt_mask = K::bit(target);
        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (&idx, &amp) in &self.state {
            if idx.bitand(ctrl_mask) != ctrl_mask {
                *self.swap_buf.entry(idx).or_insert(zero) += amp;
            } else {
                let bit = idx.bit_at(target);
                let partner = idx.bitxor(tgt_mask);
                *self.swap_buf.entry(idx).or_insert(zero) += mat[bit][bit] * amp;
                *self.swap_buf.entry(partner).or_insert(zero) += mat[1 - bit][bit] * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    #[inline(always)]
    fn apply_cu_phase(&mut self, control: usize, target: usize, phase: Complex64) {
        let ctrl_mask = K::bit(control);
        let tgt_mask = K::bit(target);
        for (&idx, amp) in self.state.iter_mut() {
            if idx.has_bit(ctrl_mask) && idx.has_bit(tgt_mask) {
                *amp *= phase;
            }
        }
    }

    #[inline(always)]
    fn apply_mcu_phase(&mut self, controls: &[usize], target: usize, phase: Complex64) {
        let ctrl_mask = controls
            .iter()
            .fold(K::ZERO, |acc, &q| acc.bitor(K::bit(q)));
        let tgt_mask = K::bit(target);
        for (&idx, amp) in self.state.iter_mut() {
            if idx.bitand(ctrl_mask) == ctrl_mask && idx.has_bit(tgt_mask) {
                *amp *= phase;
            }
        }
    }

    #[inline(always)]
    fn apply_rzz(&mut self, q0: usize, q1: usize, theta: f64) {
        let phase_same = Complex64::from_polar(1.0, -theta / 2.0);
        let phase_diff = Complex64::from_polar(1.0, theta / 2.0);
        for (idx, amp) in self.state.iter_mut() {
            let parity = idx.bit_at(q0) ^ idx.bit_at(q1);
            *amp *= if parity == 0 { phase_same } else { phase_diff };
        }
    }

    fn apply_batch_rzz(&mut self, edges: &[(usize, usize, f64)]) {
        let phases: Vec<(usize, usize, [Complex64; 2])> = edges
            .iter()
            .map(|&(q0, q1, theta)| {
                let same = Complex64::from_polar(1.0, -theta / 2.0);
                let diff = Complex64::from_polar(1.0, theta / 2.0);
                (q0, q1, [same, diff])
            })
            .collect();

        for (idx, amp) in self.state.iter_mut() {
            let mut combined = Complex64::new(1.0, 0.0);
            for &(q0, q1, pair) in &phases {
                combined *= pair[idx.bit_at(q0) ^ idx.bit_at(q1)];
            }
            *amp *= combined;
        }
    }

    fn apply_batch_phase(&mut self, control: usize, phases: &[(usize, Complex64)]) {
        let ctrl_mask = K::bit(control);
        let one = Complex64::new(1.0, 0.0);
        for (&idx, amp) in self.state.iter_mut() {
            if !idx.has_bit(ctrl_mask) {
                continue;
            }
            let mut combined = one;
            for &(target, phase) in phases {
                if idx.has_bit(K::bit(target)) {
                    combined *= phase;
                }
            }
            if !is_phase_one(combined) {
                *amp *= combined;
            }
        }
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
            for (idx, amp) in self.state.iter_mut() {
                let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                *amp *= scale[row];
            }
        } else {
            let clear = K::bit(q0).bitor(K::bit(q1)).bitnot();
            let scatter = [
                K::ZERO,
                K::bit(q1),
                K::bit(q0),
                K::bit(q0).bitor(K::bit(q1)),
            ];
            self.swap_buf.clear();
            self.swap_buf.reserve(self.state.len());
            self.swap_buf.extend(self.state.drain().map(|(idx, amp)| {
                let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
                let col = dest[row];
                let new_idx = idx.bitand(clear).bitor(scatter[col]);
                (new_idx, amp * scale[row])
            }));
            std::mem::swap(&mut self.state, &mut self.swap_buf);
        }
        if scale.iter().any(|c| c.norm_sqr() < 1.0 - 1e-12) {
            self.prune(epsilon, pruned_weight);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_fused_2q(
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
        let clear = K::bit(q0).bitor(K::bit(q1)).bitnot();
        let scatter = [
            K::ZERO,
            K::bit(q1),
            K::bit(q0),
            K::bit(q0).bitor(K::bit(q1)),
        ];
        let zero = Complex64::new(0.0, 0.0);
        self.swap_buf.clear();
        self.swap_buf.reserve(self.state.len() * 2);

        for (&idx, &amp) in &self.state {
            let row = idx.bit_at(q0) * 2 + idx.bit_at(q1);
            let base = idx.bitand(clear);

            for (col, mat_row) in mat.iter().enumerate() {
                let coeff = mat_row[row];
                if coeff == zero {
                    continue;
                }
                let dest = base.bitor(scatter[col]);
                *self.swap_buf.entry(dest).or_insert(zero) += coeff * amp;
            }
        }

        std::mem::swap(&mut self.state, &mut self.swap_buf);
        self.prune(epsilon, pruned_weight);
        Ok(())
    }

    /// Dense k-qubit unitary, row-major `2^k x 2^k` with `targets[0]` as the
    /// most significant index bit.
    fn apply_unitary(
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

        let clear = targets
            .iter()
            .fold(K::ZERO, |acc, &q| acc.bitor(K::bit(q)))
            .bitnot();
        let scatter: Vec<K> = (0..dim)
            .map(|row| {
                let mut bits = K::ZERO;
                for (i, &q) in targets.iter().enumerate() {
                    if (row >> (k - 1 - i)) & 1 == 1 {
                        bits = bits.bitor(K::bit(q));
                    }
                }
                bits
            })
            .collect();

        self.swap_buf.clear();
        self.swap_buf
            .reserve(self.state.len().saturating_mul(max_col_nnz.min(dim)));

        for (&idx, &amp) in &self.state {
            let mut col = 0usize;
            for &q in targets {
                col = (col << 1) | idx.bit_at(q);
            }
            let base = idx.bitand(clear);
            for (row, &row_bits) in scatter.iter().enumerate() {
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

    fn masked_prob(&self, mask: K, bit_set: bool) -> f64 {
        #[cfg(feature = "parallel")]
        if self.state.len() >= MIN_STATES_FOR_PAR {
            return self
                .state
                .par_iter()
                .filter(|&(&idx, _)| idx.has_bit(mask) == bit_set)
                .map(|(_, amp)| amp.norm_sqr())
                .sum();
        }
        self.state
            .iter()
            .filter(|&(&idx, _)| idx.has_bit(mask) == bit_set)
            .map(|(_, amp)| amp.norm_sqr())
            .sum()
    }

    fn apply_reset(&mut self, qubit: usize, rng: &mut ChaCha8Rng) {
        let mask = K::bit(qubit);
        let prob_one = self.masked_prob(mask, true);
        let outcome = rng.random::<f64>() < prob_one;
        let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);

        if !outcome {
            self.state.retain(|&idx, amp| {
                if !idx.has_bit(mask) {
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
                .filter(|(idx, _)| idx.has_bit(mask))
                .map(|(idx, amp)| (idx.bitxor(mask), amp * inv_norm)),
        );
        std::mem::swap(&mut self.state, &mut self.swap_buf);
    }

    fn apply_measure(
        &mut self,
        qubit: usize,
        classical_bit: usize,
        classical_bits: &mut [bool],
        rng: &mut ChaCha8Rng,
    ) {
        let mask = K::bit(qubit);
        let prob_one = self.masked_prob(mask, true);

        let outcome = rng.random::<f64>() < prob_one;
        classical_bits[classical_bit] = outcome;

        let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);

        self.state.retain(|&idx, amp| {
            let matches = idx.has_bit(mask) == outcome;
            if matches {
                *amp *= inv_norm;
            }
            matches
        });
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> [[Complex64; 2]; 2] {
        let mask = K::bit(qubit);
        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        let mut r = Complex64::new(0.0, 0.0);

        for (&idx, &amp) in &self.state {
            if !idx.has_bit(mask) {
                p0 += amp.norm_sqr();
                if let Some(&amp_one) = self.state.get(&idx.bitor(mask)) {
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

    fn reduced_density_matrix(&self, subsystem: &[usize], dim: usize) -> Vec<Complex64> {
        let named = subsystem
            .iter()
            .fold(K::ZERO, |mask, &q| mask.bitor(K::bit(q)));
        let clear = named.bitnot();
        let mut entries: Vec<(K, usize, Complex64)> = self
            .state
            .iter()
            .map(|(&idx, &amp)| {
                let t = subsystem
                    .iter()
                    .enumerate()
                    .fold(0, |t, (i, &q)| t | (idx.bit_at(q) << i));
                (idx.bitand(clear), t, amp)
            })
            .collect();
        entries.sort_unstable_by_key(|&(e, t, _)| (e, t));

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

    fn overlap_sq(&self, other: &Self) -> f64 {
        let mut inner = Complex64::new(0.0, 0.0);
        for (index, amp) in &self.state {
            if let Some(theirs) = other.state.get(index) {
                inner += amp.conj() * theirs;
            }
        }
        let left: f64 = self.state.values().map(Complex64::norm_sqr).sum();
        let right: f64 = other.state.values().map(Complex64::norm_sqr).sum();
        overlap::normalized(inner.norm_sqr(), left, right)
    }

    fn sample_basis_states(
        &self,
        num_qubits: usize,
        num_shots: usize,
        seed: u64,
    ) -> Result<BasisSamples> {
        let mut indices: Vec<K> = self.state.keys().copied().collect();
        indices.sort_unstable();
        let probs: Vec<f64> = indices
            .iter()
            .map(|idx| self.state[idx].norm_sqr())
            .collect();
        let cdf = crate::backend::sampling::build_cdf(&probs);

        let mut samples = BasisSamples::new(num_shots, num_qubits);
        let words_per_shot = samples.words_per_shot();
        let parallel = num_shots >= crate::backend::sampling::MIN_SHOTS_FOR_PAR
            && cdf.len() >= MIN_STATES_FOR_PAR;
        crate::backend::sampling::sample_in_shot_blocks(
            samples.words_mut(),
            words_per_shot,
            seed,
            parallel,
            |rng, block_words| {
                for shot_words in block_words.chunks_mut(words_per_shot) {
                    let r: f64 = rng.random();
                    let drawn = indices[crate::backend::sampling::sample_from_cdf(&cdf, r)];
                    drawn.write_sample_words(shot_words);
                }
            },
        );
        Ok(samples)
    }

    fn pauli_expectations(
        &self,
        observables: &[Vec<PauliTerm>],
        num_qubits: usize,
    ) -> Result<Vec<f64>> {
        let masks = observables
            .iter()
            .map(|observable| pauli_masks_key::<K>(observable, num_qubits))
            .collect::<Result<Vec<_>>>()?;

        let norm: f64 = self.state.values().map(|amp| amp.norm_sqr()).sum();
        if norm == 0.0 {
            return Ok(vec![0.0; masks.len()]);
        }

        let z_only: Vec<K> = masks
            .iter()
            .filter(|&&(xmask, _, _)| xmask == K::ZERO)
            .map(|&(_, zmask, _)| zmask)
            .collect();
        let general: Vec<(K, K)> = masks
            .iter()
            .filter(|&&(xmask, _, _)| xmask != K::ZERO)
            .map(|&(xmask, zmask, _)| (xmask, zmask))
            .collect();

        let mut z_sum = vec![0.0f64; z_only.len()];
        let mut g_sum = vec![Complex64::new(0.0, 0.0); general.len()];
        for (&idx, &amp) in &self.state {
            let parity_sign = |mask: K| {
                if idx.bitand(mask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                }
            };
            let norm_sqr = amp.norm_sqr();
            for (slot, &zmask) in z_sum.iter_mut().zip(&z_only) {
                *slot += norm_sqr * parity_sign(zmask);
            }
            for (slot, &(xmask, zmask)) in g_sum.iter_mut().zip(&general) {
                let Some(&partner) = self.state.get(&idx.bitxor(xmask)) else {
                    continue;
                };
                *slot += partner.conj() * amp * parity_sign(zmask);
            }
        }

        let (mut zi, mut gi) = (0, 0);
        Ok(masks
            .iter()
            .map(|&(xmask, _, num_y)| {
                if xmask == K::ZERO {
                    zi += 1;
                    z_sum[zi - 1] / norm
                } else {
                    gi += 1;
                    (g_sum[gi - 1] * crate::observable::i_pow(num_y)).re / norm
                }
            })
            .collect())
    }

    fn fill_probabilities(&self, probs: &mut [f64]) {
        for (&idx, amp) in &self.state {
            probs[idx.to_usize()] = amp.norm_sqr();
        }
    }

    fn fill_statevector(&self, sv: &mut [Complex64]) {
        for (&idx, &amp) in &self.state {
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

enum SparseStorage {
    U64(SparseState<u64>),
    U128(SparseState<u128>),
}

macro_rules! with_storage {
    ($storage:expr, $s:ident => $body:expr) => {
        match $storage {
            SparseStorage::U64($s) => $body,
            SparseStorage::U128($s) => $body,
        }
    };
}

/// Sparse state-vector backend, O(k) where k is the number of non-zero amplitudes.
pub struct SparseBackend {
    num_qubits: usize,
    storage: SparseStorage,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    epsilon: f64,
    pruned_weight: f64,
    /// Whether the threshold has exceeded the default since the last `init`,
    /// so lowering it mid-run cannot hide weight already discarded.
    raised: bool,
    /// `limits.sparse_entries()` read once at construction, so the per-gate
    /// growth check is a field compare.
    entry_cap: usize,
    limits: ResolvedLimits,
}

impl SparseBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            storage: SparseStorage::U64(SparseState::default()),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            epsilon: DEFAULT_EPSILON,
            pruned_weight: 0.0,
            raised: false,
            entry_cap: limits.sparse_entries(),
            limits: *limits,
        }
    }

    pub(crate) fn from_u64_entries(
        num_qubits: usize,
        num_classical_bits: usize,
        seed: u64,
        limits: &ResolvedLimits,
        entries: &[(u64, Complex64)],
    ) -> Result<Self> {
        limits.validate()?;
        check_index_width(num_qubits)?;
        let mut backend = Self::with_limits(seed, limits);
        backend.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut backend.classical_bits, num_classical_bits);
        let mut state = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
        for &(k, v) in entries {
            state.insert(k, v);
        }
        backend.storage = SparseStorage::U64(SparseState {
            state,
            swap_buf: FxHashMap::default(),
        });
        Ok(backend)
    }

    pub(crate) fn from_u128_entries(
        num_qubits: usize,
        num_classical_bits: usize,
        seed: u64,
        limits: &ResolvedLimits,
        entries: &[(u128, Complex64)],
    ) -> Result<Self> {
        limits.validate()?;
        check_index_width(num_qubits)?;
        let mut backend = Self::with_limits(seed, limits);
        backend.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut backend.classical_bits, num_classical_bits);
        let mut state = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
        for &(k, v) in entries {
            state.insert(k, v);
        }
        backend.storage = SparseStorage::U128(SparseState {
            state,
            swap_buf: FxHashMap::default(),
        });
        Ok(backend)
    }

    /// Number of nonzero amplitudes currently stored, the `k` in the O(k) cost
    /// of every gate walk.
    pub fn entry_count(&self) -> usize {
        with_storage!(&self.storage, s => s.state.len())
    }

    #[cfg(test)]
    pub(crate) fn set_prune_epsilon(&mut self, epsilon: f64) {
        assert!(
            (0.0..1.0).contains(&epsilon),
            "prune epsilon must lie in [0, 1)"
        );
        self.epsilon = epsilon;
        self.raised = self.raised || epsilon > DEFAULT_EPSILON;
    }

    #[cfg(test)]
    fn state_u64(&self) -> &FxHashMap<u64, Complex64> {
        match &self.storage {
            SparseStorage::U64(s) => &s.state,
            SparseStorage::U128(_) => panic!("expected u64 storage"),
        }
    }

    #[cfg(test)]
    fn state_u64_mut(&mut self) -> &mut FxHashMap<u64, Complex64> {
        match &mut self.storage {
            SparseStorage::U64(s) => &mut s.state,
            SparseStorage::U128(_) => panic!("expected u64 storage"),
        }
    }

    #[cfg(test)]
    fn state_u128(&self) -> &FxHashMap<u128, Complex64> {
        match &self.storage {
            SparseStorage::U128(s) => &s.state,
            SparseStorage::U64(_) => panic!("expected u128 storage"),
        }
    }

    #[cfg(test)]
    fn prune(&mut self) {
        let eps = self.epsilon;
        let pw = &mut self.pruned_weight;
        with_storage!(&mut self.storage, s => s.prune(eps, pw));
    }

    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let eps = self.epsilon;
        let pw = &mut self.pruned_weight;
        let cap = self.entry_cap;
        let limits = &self.limits;
        match gate {
            Gate::Rzz(theta) => {
                with_storage!(&mut self.storage, s => s.apply_rzz(targets[0], targets[1], *theta));
            }
            Gate::Cx => {
                with_storage!(&mut self.storage, s => s.apply_cx(targets[0], targets[1]));
            }
            Gate::Cz => {
                with_storage!(&mut self.storage, s => s.apply_cz(targets[0], targets[1]));
            }
            Gate::Swap => {
                with_storage!(&mut self.storage, s => s.apply_swap(targets[0], targets[1]));
            }
            Gate::Cu(mat) => {
                if let Some(phase) = gate.controlled_phase() {
                    with_storage!(&mut self.storage, s => s.apply_cu_phase(targets[0], targets[1], phase));
                } else {
                    with_storage!(&mut self.storage, s => s.apply_cu(targets[0], targets[1], **mat, eps, pw, cap, limits)?);
                }
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                if let Some(phase) = gate.controlled_phase() {
                    with_storage!(&mut self.storage, s => s.apply_mcu_phase(&targets[..num_ctrl], targets[num_ctrl], phase));
                } else {
                    with_storage!(&mut self.storage, s => s.apply_mcu(&targets[..num_ctrl], targets[num_ctrl], data.mat, eps, pw, cap, limits)?);
                }
            }
            Gate::BatchPhase(data) => {
                with_storage!(&mut self.storage, s => s.apply_batch_phase(targets[0], &data.phases));
            }
            Gate::BatchRzz(data) => {
                with_storage!(&mut self.storage, s => s.apply_batch_rzz(&data.edges));
            }
            Gate::DiagonalBatch(data) => {
                with_storage!(&mut self.storage, s => {
                    for (idx, amp) in s.state.iter_mut() {
                        *amp *= diag_entries_phase_key(*idx, &data.entries);
                    }
                });
            }
            Gate::MultiFused(data) => {
                with_storage!(&mut self.storage, s => {
                    for &(target, mat) in &data.gates {
                        s.apply_single_qubit(target, mat, eps, pw, cap, limits)?;
                    }
                });
            }
            Gate::Fused2q(mat) => {
                with_storage!(&mut self.storage, s => s.apply_fused_2q(targets[0], targets[1], mat, eps, pw, cap, limits)?);
            }
            Gate::Multi2q(data) => {
                with_storage!(&mut self.storage, s => {
                    for &(q0, q1, ref mat) in &data.gates {
                        s.apply_fused_2q(q0, q1, mat, eps, pw, cap, limits)?;
                    }
                });
            }
            Gate::Unitary(data) => {
                with_storage!(&mut self.storage, s => s.apply_unitary(targets, data.matrix(), eps, pw, cap, limits)?);
            }
            other => {
                debug_assert!(
                    targets.len() == 1,
                    "sparse dispatch_gate: unexpected multi-qubit gate {:?}",
                    other
                );
                let mat = other.matrix_2x2();
                with_storage!(&mut self.storage, s => s.apply_single_qubit(targets[0], mat, eps, pw, cap, limits)?);
            }
        }
        Ok(())
    }
}

impl crate::backend::sealed::Sealed for SparseBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::Sparse(self)
    }
}

impl Backend for SparseBackend {
    fn name(&self) -> &'static str {
        "sparse"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Sparse
    }

    /// At the default threshold pruning removes only numerical dust and the
    /// route is exact; a raised threshold can discard real weight, so the
    /// route reports `Approximate` whether or not this run pruned anything,
    /// the same convention the MPS backend uses for its bond cap.
    fn exactness(&self) -> crate::metadata::Exactness {
        if self.raised {
            crate::metadata::Exactness::Approximate {
                fidelity_lower_bound: Some((1.0 - self.pruned_weight).max(0.0)),
            }
        } else {
            crate::metadata::Exactness::Exact
        }
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        check_index_width(num_qubits)?;
        self.num_qubits = num_qubits;
        if num_qubits <= 64 {
            if !matches!(self.storage, SparseStorage::U64(_)) {
                self.storage = SparseStorage::U64(SparseState::default());
            }
        } else if !matches!(self.storage, SparseStorage::U128(_)) {
            self.storage = SparseStorage::U128(SparseState::default());
        }
        with_storage!(&mut self.storage, s => s.reset_to_zero());
        self.pruned_weight = 0.0;
        self.raised = self.epsilon > DEFAULT_EPSILON;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets)?,
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let cbits = &mut self.classical_bits;
                let rng = &mut self.rng;
                with_storage!(&mut self.storage, s => s.apply_measure(*qubit, *classical_bit, cbits, rng));
            }
            Instruction::Reset { qubit } => {
                let rng = &mut self.rng;
                with_storage!(&mut self.storage, s => s.apply_reset(*qubit, rng));
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("Sparse", label));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        let rng = &mut self.rng;
        with_storage!(&mut self.storage, s => s.apply_reset(qubit, rng));
        Ok(())
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        let eps = self.epsilon;
        let pw = &mut self.pruned_weight;
        let cap = self.entry_cap;
        let limits = &self.limits;
        with_storage!(&mut self.storage, s => s.apply_single_qubit(qubit, *matrix, eps, pw, cap, limits))
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        Ok(with_storage!(&self.storage, s => s.reduced_density_matrix_1q(qubit)))
    }

    /// Nonzeros sorted by their traced index, then an outer product within
    /// each run: `O(nnz log nnz)` for the sort plus `O(nnz * g)` products,
    /// `g` the largest run. The sort fixes the summation order, so the answer
    /// does not depend on map iteration order. Scaled to trace one.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        Ok(with_storage!(&self.storage, s => s.reduced_density_matrix(subsystem, dim)))
    }

    /// One pass over this map with a lookup in the other, `O(nnz)` and no
    /// width cap: only the basis states both hold carry weight into the inner
    /// product.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::Sparse(sparse) = other.backend_ref()
            && sparse.num_qubits == self.num_qubits
        {
            return Ok(match (&self.storage, &sparse.storage) {
                (SparseStorage::U64(a), SparseStorage::U64(b)) => a.overlap_sq(b),
                (SparseStorage::U128(a), SparseStorage::U128(b)) => a.overlap_sq(b),
                _ => unreachable!("matching qubit counts select the same sparse key width"),
            });
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        probs.resize(dim, 0.0f64);
        with_storage!(&self.storage, s => s.fill_probabilities(&mut probs));
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Samples from a CDF over the `k` stored amplitudes instead of `2^n`.
    ///
    /// Entries are sorted by basis index so the draw is a deterministic
    /// function of the state, not of map iteration order. Each block of
    /// `SHOTS_PER_STREAM` shots draws from its own ChaCha8 substream keyed on
    /// the seed and the block index (streams 2 and up). Blocks fill in parallel
    /// only when the CDF holds `MIN_STATES_FOR_PAR` entries; below that,
    /// fork-join dispatch costs more than the whole sequential pass. Either path
    /// walks the same partition, so the words are identical at any thread
    /// count. The bitstrings differ from the dense route's single-stream draws.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        with_storage!(&self.storage, s => s.sample_basis_states(self.num_qubits, num_shots, seed))
    }

    /// Every observable is accumulated in one walk of the stored amplitudes.
    /// A Z-only observable has `xmask == 0`, so its partner is the entry
    /// itself and it costs a popcount instead of a hash lookup; the two
    /// families are accumulated separately for that reason.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        with_storage!(&self.storage, s => s.pauli_expectations(observables, self.num_qubits))
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        let mut sv = Vec::new();
        reserve_dense_output(&mut sv, dim, self.name(), "statevector export")?;
        sv.resize(dim, Complex64::new(0.0, 0.0));
        with_storage!(&self.storage, s => s.fill_statevector(&mut sv));
        Ok(sv)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let side = schmidt::smaller_side(subsystem, self.num_qubits);
        schmidt::check_schmidt_side(self.name(), "Schmidt values", side.len(), &self.limits)?;
        let rho = self.reduced_density_matrix(&side)?;
        Ok(schmidt::schmidt_values_from_density(
            &rho,
            1usize << side.len(),
        ))
    }
}

#[cfg(test)]
#[path = "sparse_tests.rs"]
mod tests;
