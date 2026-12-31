//! Basis-state index keys for the sparse state-vector backend.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use num_complex::Complex64;
use smallvec::{SmallVec, smallvec};

use crate::error::{PrismError, Result};
use crate::gates::DiagEntry;
use crate::pauli::{PauliAxis, PauliTerm};

/// Computational basis index shared by `u64`, `u128`, and multi-word [`WideKey`].
pub(super) trait BasisKey: Clone + Eq + Hash + Ord + Send + Sync + 'static {
    fn zero(num_qubits: usize) -> Self;
    fn is_zero(&self) -> bool;
    fn bit(num_qubits: usize, q: usize) -> Self;
    fn from_usize_mask(num_qubits: usize, mask: usize) -> Self;
    fn bit_at(&self, q: usize) -> usize;
    fn has_bit(&self, q: usize) -> bool;
    fn has_all_bits(&self, mask: &Self) -> bool;
    fn bitand_count_ones(&self, mask: &Self) -> u32;
    fn or_bit_assign(&mut self, q: usize);
    fn xor_bit(&self, q: usize) -> Self;
    fn xor_bit_assign(&mut self, q: usize);
    /// Flip bit `q` when `flip` holds, without a branch on the data.
    fn xor_bit_if(&mut self, q: usize, flip: bool);
    fn xor_mask(&self, mask: &Self) -> Self;
    fn xor_mask_assign(&mut self, mask: &Self);
    fn and_not(&self, mask: &Self) -> Self;
    fn bitor(&self, rhs: &Self) -> Self;
    fn to_usize(&self) -> usize;
    fn write_sample_words(&self, dst: &mut [u64]);
}

impl BasisKey for u64 {
    #[inline(always)]
    fn zero(_num_qubits: usize) -> Self {
        0
    }

    #[inline(always)]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline(always)]
    fn bit(_num_qubits: usize, q: usize) -> Self {
        1u64 << q
    }

    #[inline(always)]
    fn from_usize_mask(_num_qubits: usize, mask: usize) -> Self {
        mask as u64
    }

    #[inline(always)]
    fn bit_at(&self, q: usize) -> usize {
        ((*self >> q) & 1) as usize
    }

    #[inline(always)]
    fn has_bit(&self, q: usize) -> bool {
        ((*self >> q) & 1) != 0
    }

    #[inline(always)]
    fn has_all_bits(&self, mask: &Self) -> bool {
        (*self & *mask) == *mask
    }

    #[inline(always)]
    fn bitand_count_ones(&self, mask: &Self) -> u32 {
        (*self & *mask).count_ones()
    }

    #[inline(always)]
    fn or_bit_assign(&mut self, q: usize) {
        *self |= 1u64 << q;
    }

    #[inline(always)]
    fn xor_bit(&self, q: usize) -> Self {
        *self ^ (1u64 << q)
    }

    #[inline(always)]
    fn xor_bit_assign(&mut self, q: usize) {
        *self ^= 1u64 << q;
    }

    #[inline(always)]
    fn xor_bit_if(&mut self, q: usize, flip: bool) {
        *self ^= u64::from(flip) << q;
    }

    #[inline(always)]
    fn xor_mask(&self, mask: &Self) -> Self {
        *self ^ *mask
    }

    #[inline(always)]
    fn xor_mask_assign(&mut self, mask: &Self) {
        *self ^= *mask;
    }

    #[inline(always)]
    fn and_not(&self, mask: &Self) -> Self {
        *self & !*mask
    }

    #[inline(always)]
    fn bitor(&self, rhs: &Self) -> Self {
        *self | *rhs
    }

    #[inline(always)]
    fn to_usize(&self) -> usize {
        *self as usize
    }

    #[inline(always)]
    fn write_sample_words(&self, dst: &mut [u64]) {
        dst[0] = *self;
    }
}

impl BasisKey for u128 {
    #[inline(always)]
    fn zero(_num_qubits: usize) -> Self {
        0
    }

    #[inline(always)]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline(always)]
    fn bit(_num_qubits: usize, q: usize) -> Self {
        1u128 << q
    }

    #[inline(always)]
    fn from_usize_mask(_num_qubits: usize, mask: usize) -> Self {
        mask as u128
    }

    #[inline(always)]
    fn bit_at(&self, q: usize) -> usize {
        ((*self >> q) & 1) as usize
    }

    #[inline(always)]
    fn has_bit(&self, q: usize) -> bool {
        ((*self >> q) & 1) != 0
    }

    #[inline(always)]
    fn has_all_bits(&self, mask: &Self) -> bool {
        (*self & *mask) == *mask
    }

    #[inline(always)]
    fn bitand_count_ones(&self, mask: &Self) -> u32 {
        (*self & *mask).count_ones()
    }

    #[inline(always)]
    fn or_bit_assign(&mut self, q: usize) {
        *self |= 1u128 << q;
    }

    #[inline(always)]
    fn xor_bit(&self, q: usize) -> Self {
        *self ^ (1u128 << q)
    }

    #[inline(always)]
    fn xor_bit_assign(&mut self, q: usize) {
        *self ^= 1u128 << q;
    }

    #[inline(always)]
    fn xor_bit_if(&mut self, q: usize, flip: bool) {
        *self ^= u128::from(flip) << q;
    }

    #[inline(always)]
    fn xor_mask(&self, mask: &Self) -> Self {
        *self ^ *mask
    }

    #[inline(always)]
    fn xor_mask_assign(&mut self, mask: &Self) {
        *self ^= *mask;
    }

    #[inline(always)]
    fn and_not(&self, mask: &Self) -> Self {
        *self & !*mask
    }

    #[inline(always)]
    fn bitor(&self, rhs: &Self) -> Self {
        *self | *rhs
    }

    #[inline(always)]
    fn to_usize(&self) -> usize {
        *self as usize
    }

    #[inline(always)]
    fn write_sample_words(&self, dst: &mut [u64]) {
        dst[0] = *self as u64;
        if dst.len() > 1 {
            dst[1] = (*self >> 64) as u64;
        }
    }
}

/// Multi-word basis key for circuits wider than 128 qubits.
///
/// Stores up to 256 bits (4 words) inline and spills to the heap beyond 256 qubits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct WideKey {
    words: SmallVec<[u64; 4]>,
}

impl WideKey {
    #[cfg(test)]
    pub(super) fn from_bits(num_qubits: usize, bits: &[usize]) -> Self {
        let mut key = Self::zero(num_qubits);
        for &q in bits {
            key.or_bit_assign(q);
        }
        key
    }

    #[cfg(test)]
    pub(super) fn words(&self) -> &[u64] {
        &self.words
    }
}

impl Hash for WideKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for &w in &self.words {
            state.write_u64(w);
        }
    }
}

impl Ord for WideKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.words
            .len()
            .cmp(&other.words.len())
            .then_with(|| self.words.iter().rev().cmp(other.words.iter().rev()))
    }
}

impl PartialOrd for WideKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl BasisKey for WideKey {
    #[inline]
    fn zero(num_qubits: usize) -> Self {
        Self {
            words: smallvec![0u64; num_qubits.div_ceil(64).max(1)],
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    fn bit(num_qubits: usize, q: usize) -> Self {
        let mut out = Self::zero(num_qubits);
        out.or_bit_assign(q);
        out
    }

    #[inline]
    fn from_usize_mask(num_qubits: usize, mask: usize) -> Self {
        let mut out = Self::zero(num_qubits);
        out.words[0] = mask as u64;
        out
    }

    #[inline(always)]
    fn bit_at(&self, q: usize) -> usize {
        ((self.words[q >> 6] >> (q & 63)) & 1) as usize
    }

    #[inline(always)]
    fn has_bit(&self, q: usize) -> bool {
        ((self.words[q >> 6] >> (q & 63)) & 1) != 0
    }

    #[inline]
    fn has_all_bits(&self, mask: &Self) -> bool {
        self.words
            .iter()
            .zip(&mask.words)
            .all(|(&a, &b)| (a & b) == b)
    }

    #[inline]
    fn bitand_count_ones(&self, mask: &Self) -> u32 {
        self.words
            .iter()
            .zip(&mask.words)
            .map(|(&a, &b)| (a & b).count_ones())
            .sum()
    }

    #[inline(always)]
    fn or_bit_assign(&mut self, q: usize) {
        self.words[q >> 6] |= 1u64 << (q & 63);
    }

    #[inline]
    fn xor_bit(&self, q: usize) -> Self {
        let mut out = self.clone();
        out.xor_bit_assign(q);
        out
    }

    #[inline(always)]
    fn xor_bit_assign(&mut self, q: usize) {
        self.words[q >> 6] ^= 1u64 << (q & 63);
    }

    #[inline(always)]
    fn xor_bit_if(&mut self, q: usize, flip: bool) {
        self.words[q >> 6] ^= u64::from(flip) << (q & 63);
    }

    #[inline]
    fn xor_mask(&self, mask: &Self) -> Self {
        let mut out = self.clone();
        out.xor_mask_assign(mask);
        out
    }

    #[inline]
    fn xor_mask_assign(&mut self, mask: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&mask.words) {
            *a ^= b;
        }
    }

    #[inline]
    fn and_not(&self, mask: &Self) -> Self {
        let mut out = self.clone();
        for (a, &b) in out.words.iter_mut().zip(&mask.words) {
            *a &= !b;
        }
        out
    }

    #[inline]
    fn bitor(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        for (a, &b) in out.words.iter_mut().zip(&rhs.words) {
            *a |= b;
        }
        out
    }

    #[inline(always)]
    fn to_usize(&self) -> usize {
        self.words[0] as usize
    }

    #[inline]
    fn write_sample_words(&self, dst: &mut [u64]) {
        let n = dst.len().min(self.words.len());
        dst[..n].copy_from_slice(&self.words[..n]);
    }
}

#[inline(always)]
pub(super) fn diag_entries_phase_key<K: BasisKey>(index: &K, entries: &[DiagEntry]) -> Complex64 {
    let mut combined = Complex64::new(1.0, 0.0);
    for entry in entries {
        match entry {
            DiagEntry::Phase1q { qubit, d0, d1 } => {
                combined *= if index.has_bit(*qubit) { *d1 } else { *d0 };
            }
            DiagEntry::Phase2q { q0, q1, phase } => {
                if index.has_bit(*q0) && index.has_bit(*q1) {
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

pub(super) fn pauli_masks_key<K: BasisKey>(
    observable: &[PauliTerm],
    num_qubits: usize,
) -> Result<(K, K, u32)> {
    let mut xmask = K::zero(num_qubits);
    let mut zmask = K::zero(num_qubits);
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
        match term.axis {
            PauliAxis::X => xmask.or_bit_assign(term.qubit),
            PauliAxis::Z => zmask.or_bit_assign(term.qubit),
            PauliAxis::Y => {
                xmask.or_bit_assign(term.qubit);
                zmask.or_bit_assign(term.qubit);
                num_y += 1;
            }
        }
    }
    Ok((xmask, zmask, num_y))
}
