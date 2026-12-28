//! Weighted Hermitian Pauli sum, inline Pauli key types, and zero-clone / parallel
//! backward rotation branching and truncation.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use super::astar::{BasisMasks, StepFilter};
use super::{PauliAxis, PauliInitialState, snap_trig_pair, snapped_sin_cos};
use crate::circuit::{SmallVec, smallvec};
use crate::engines::compiled::{PauliVec, flip_bit, get_bit};
use crate::gates::Gate;
use crate::hash::{FxBuildHasher, FxHashMap};

/// Minimum weighted-sum length before inner Clifford, channel, and threshold passes fan out
/// across Rayon threads.
#[cfg(feature = "parallel")]
pub(super) const PAR_TERMS_THRESHOLD: usize = 32_768;

/// Minimum weighted-sum length before rotation branching uses the 64-bucket parallel path.
#[cfg(feature = "parallel")]
const PAR_BRANCH_THRESHOLD: usize = 65_536;

/// Minimum weighted-sum length before budget truncation uses parallel exponent bucketing.
#[cfg(feature = "parallel")]
const PAR_TRUNC_THRESHOLD: usize = 32_768;

/// Fixed bucket count for deterministic parallel rotation pairing (must be a power of two).
#[cfg(feature = "parallel")]
const PAR_BUCKETS: usize = 64;

#[cfg(feature = "parallel")]
const PAR_BUCKET_SHIFT: u32 = 64 - PAR_BUCKETS.trailing_zeros();

#[inline(always)]
pub(super) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Pauli string as `x` and `z` words in the Hermitian Pauli convention
/// `P(x, z) = i^|x & z| X^x Z^z`: the term key of a [`WeightedPauliSum`].
pub(super) trait SpdKey: Clone + Eq + Hash + Send + Sync {
    fn from_words(x: &[u64], z: &[u64]) -> Self;
    fn x(&self) -> &[u64];
    fn z(&self) -> &[u64];
    fn words_mut(&mut self) -> (&mut [u64], &mut [u64]);
    fn cmp_key(&self, other: &Self) -> Ordering;
    fn fast_hash(&self) -> u64;
}

/// Pauli string on at most `64 * W` qubits, held inline so a term owns no heap block.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct InlinePauli<const W: usize> {
    x: [u64; W],
    z: [u64; W],
}

impl<const W: usize> Hash for InlinePauli<W> {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for w in 0..W {
            state.write_u64(self.x[w]);
            state.write_u64(self.z[w]);
        }
    }
}

impl<const W: usize> SpdKey for InlinePauli<W> {
    #[inline(always)]
    fn from_words(x: &[u64], z: &[u64]) -> Self {
        let mut key = Self {
            x: [0; W],
            z: [0; W],
        };
        key.x[..x.len()].copy_from_slice(x);
        key.z[..z.len()].copy_from_slice(z);
        key
    }

    #[inline(always)]
    fn x(&self) -> &[u64] {
        &self.x
    }

    #[inline(always)]
    fn z(&self) -> &[u64] {
        &self.z
    }

    #[inline(always)]
    fn words_mut(&mut self) -> (&mut [u64], &mut [u64]) {
        (&mut self.x, &mut self.z)
    }

    #[inline(always)]
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.x.cmp(&other.x).then_with(|| self.z.cmp(&other.z))
    }

    #[inline(always)]
    fn fast_hash(&self) -> u64 {
        if W == 1 {
            return mix64(self.x[0].wrapping_mul(0x517c_c1b7_2722_0a95) ^ self.z[0]);
        }
        let mut h = 0u64;
        for w in 0..W {
            h = (h.rotate_left(5) ^ self.x[w]).wrapping_mul(0x517c_c1b7_2722_0a95);
            h = (h.rotate_left(5) ^ self.z[w]).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        mix64(h)
    }
}

impl SpdKey for PauliVec {
    fn from_words(x: &[u64], z: &[u64]) -> Self {
        Self {
            x: x.to_vec(),
            z: z.to_vec(),
        }
    }

    #[inline(always)]
    fn x(&self) -> &[u64] {
        &self.x
    }

    #[inline(always)]
    fn z(&self) -> &[u64] {
        &self.z
    }

    #[inline(always)]
    fn words_mut(&mut self) -> (&mut [u64], &mut [u64]) {
        (&mut self.x, &mut self.z)
    }

    #[inline(always)]
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.x.cmp(&other.x).then_with(|| self.z.cmp(&other.z))
    }

    #[inline(always)]
    fn fast_hash(&self) -> u64 {
        let mut h = 0u64;
        for (&xw, &zw) in self.x.iter().zip(&self.z) {
            h = (h.rotate_left(5) ^ xw).wrapping_mul(0x517c_c1b7_2722_0a95);
            h = (h.rotate_left(5) ^ zw).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        mix64(h)
    }
}

/// Bind `$key` to the narrowest [`SpdKey`] for `$num_qubits` and evaluate `$body`, so the
/// key width is chosen once per run. Inline widths cover up to 512 qubits (`InlinePauli<1>`,
/// `<2>`, `<4>`, `<8>`) before falling back to heap words.
macro_rules! with_spd_key {
    ($num_qubits:expr, $key:ident => $body:expr) => {
        match usize::div_ceil($num_qubits, 64) {
            0 | 1 => {
                type $key = InlinePauli<1>;
                $body
            }
            2 => {
                type $key = InlinePauli<2>;
                $body
            }
            3 | 4 => {
                type $key = InlinePauli<4>;
                $body
            }
            5..=8 => {
                type $key = InlinePauli<8>;
                $body
            }
            _ => {
                type $key = crate::engines::compiled::PauliVec;
                $body
            }
        }
    };
}
pub(super) use with_spd_key;

pub(super) trait BranchFilter: Copy + Sync {
    const ACTIVE: bool;
    fn is_alive<K: SpdKey>(&self, p: &K) -> bool;
}

#[derive(Clone, Copy)]
pub(super) struct NoFilter;

impl BranchFilter for NoFilter {
    const ACTIVE: bool = false;

    #[inline(always)]
    fn is_alive<K: SpdKey>(&self, _p: &K) -> bool {
        true
    }
}

#[derive(Clone, Copy)]
pub(super) struct ActiveFilter<'a> {
    pub(super) filter: StepFilter<'a>,
    pub(super) basis: &'a BasisMasks,
}

impl BranchFilter for ActiveFilter<'_> {
    const ACTIVE: bool = true;

    #[inline(always)]
    fn is_alive<K: SpdKey>(&self, p: &K) -> bool {
        self.filter.is_alive(p, self.basis)
    }
}

/// Backward Clifford conjugation `C^dag P C` in place in the real Hermitian Pauli basis.
#[inline(always)]
fn hermitian_clifford_backward_in_place<K: SpdKey>(
    pauli: &mut K,
    coeff: &mut f64,
    gate: &Gate,
    targets: &[usize],
) {
    let (x, z) = pauli.words_mut();
    match gate {
        Gate::Id => {}
        Gate::X => {
            if get_bit(z, targets[0]) {
                *coeff = -*coeff;
            }
        }
        Gate::Y => {
            let q = targets[0];
            if get_bit(x, q) ^ get_bit(z, q) {
                *coeff = -*coeff;
            }
        }
        Gate::Z => {
            if get_bit(x, targets[0]) {
                *coeff = -*coeff;
            }
        }
        Gate::H => {
            let q = targets[0];
            let xb = get_bit(x, q);
            let zb = get_bit(z, q);
            if xb && zb {
                *coeff = -*coeff;
            }
            if xb != zb {
                flip_bit(x, q);
                flip_bit(z, q);
            }
        }
        Gate::S => {
            let q = targets[0];
            if get_bit(x, q) {
                if !get_bit(z, q) {
                    *coeff = -*coeff;
                }
                flip_bit(z, q);
            }
        }
        Gate::Sdg => {
            let q = targets[0];
            if get_bit(x, q) {
                if get_bit(z, q) {
                    *coeff = -*coeff;
                }
                flip_bit(z, q);
            }
        }
        Gate::SX => {
            let q = targets[0];
            if get_bit(z, q) {
                if get_bit(x, q) {
                    *coeff = -*coeff;
                }
                flip_bit(x, q);
            }
        }
        Gate::SXdg => {
            let q = targets[0];
            if get_bit(z, q) {
                if !get_bit(x, q) {
                    *coeff = -*coeff;
                }
                flip_bit(x, q);
            }
        }
        Gate::Cx => {
            let (c, t) = (targets[0], targets[1]);
            let xc = get_bit(x, c);
            let zt = get_bit(z, t);
            if xc && zt && (get_bit(x, t) == get_bit(z, c)) {
                *coeff = -*coeff;
            }
            if xc {
                flip_bit(x, t);
            }
            if zt {
                flip_bit(z, c);
            }
        }
        Gate::Cz => {
            let (a, b) = (targets[0], targets[1]);
            let xa = get_bit(x, a);
            let xb = get_bit(x, b);
            if xa && xb && (get_bit(z, a) != get_bit(z, b)) {
                *coeff = -*coeff;
            }
            if xb {
                flip_bit(z, a);
            }
            if xa {
                flip_bit(z, b);
            }
        }
        Gate::Swap => {
            let (a, b) = (targets[0], targets[1]);
            if get_bit(x, a) != get_bit(x, b) {
                flip_bit(x, a);
                flip_bit(x, b);
            }
            if get_bit(z, a) != get_bit(z, b) {
                flip_bit(z, a);
                flip_bit(z, b);
            }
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
        | Gate::Fused2q(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => {}
    }
}

/// Real sign `s(P, G) in {+1, -1}` satisfying `-i P G = s(P, G) (P xor G)` in the
/// Hermitian Pauli basis `P(x, z) = i^|x & z| X^x Z^z`.
#[inline(always)]
pub(super) fn hermitian_pauli_rot_sign<K: SpdKey>(
    pauli: &K,
    gx: &[u64],
    gz: &[u64],
    g_num_y: u32,
) -> f64 {
    let mut y_p = 0i32;
    let mut y_q = 0i32;
    let mut passed = 0u32;
    for (((&px, &pz), &gxw), &gzw) in pauli.x().iter().zip(pauli.z()).zip(gx).zip(gz) {
        y_p += (px & pz).count_ones() as i32;
        y_q += ((px ^ gxw) & (pz ^ gzw)).count_ones() as i32;
        passed += (pz & gxw).count_ones();
    }
    let exp = (y_p + g_num_y as i32 - y_q - 1 + 2 * (passed as i32)).rem_euclid(4);
    debug_assert!(exp == 0 || exp == 2);
    if exp == 0 { 1.0 } else { -1.0 }
}

/// Deterministic total order on weighted Pauli terms: ascending magnitude, then
/// lexicographic Pauli key order so tie-breaking is invariant across thread counts.
#[inline(always)]
pub(super) fn cmp_term_magnitude<K: SpdKey>(a: &(K, f64), b: &(K, f64)) -> Ordering {
    a.1.abs()
        .total_cmp(&b.1.abs())
        .then_with(|| a.0.cmp_key(&b.0))
}

/// Weighted Pauli sum held as a list of distinct Hermitian Pauli strings with real `f64`
/// coefficients.
///
/// Clifford conjugation is a bijection on Pauli strings, so a Clifford step
/// rewrites each term in place and never merges two. A rotation's flip
/// multiplies by its axis, which preserves anticommutation with that axis, so
/// the flip of an anticommuting term can land only on another anticommuting
/// term; those are the only terms a rotation hashes, through a flat reusable
/// index table that stores term indices without cloning keys.
pub(super) struct WeightedPauliSum<K> {
    pub(super) terms: Vec<(K, f64)>,
    pub(super) scratch_terms: Vec<(K, f64)>,
    pub(super) in_support: Vec<usize>,
    pub(super) partner: Vec<usize>,
    pub(super) probe: K,
    /// Open-addressed index table storing `u32` term/support indices (`u32::MAX` = empty),
    /// kept across rotations so pairing avoids cloning keys and avoids per-gate allocations.
    pub(super) buckets: Vec<u32>,
}

impl<K: SpdKey> WeightedPauliSum<K> {
    pub(super) fn new() -> Self {
        Self {
            terms: Vec::new(),
            scratch_terms: Vec::new(),
            in_support: Vec::new(),
            partner: Vec::new(),
            probe: K::from_words(&[], &[]),
            buckets: Vec::new(),
        }
    }

    /// Append a term whose Pauli string is not already in the sum.
    pub(super) fn insert(&mut self, pauli: K, coeff: f64) {
        self.terms.push((pauli, coeff));
    }

    /// Prepare `self.buckets` as a power-of-two table of at least `2 * count` empty slots,
    /// returning the slot bitmask.
    #[inline]
    pub(super) fn reset_buckets(&mut self, count: usize) -> usize {
        let cap = (count.saturating_mul(2)).max(16).next_power_of_two();
        if self.buckets.len() < cap {
            self.buckets.resize(cap, u32::MAX);
        }
        self.buckets[..cap].fill(u32::MAX);
        cap - 1
    }

    #[inline(always)]
    pub(super) fn conjugate_all_backward_phased(&mut self, gate: &Gate, targets: &[usize]) {
        #[cfg(feature = "parallel")]
        if self.terms.len() >= PAR_TERMS_THRESHOLD {
            self.terms.par_iter_mut().for_each(|(pauli, coeff)| {
                hermitian_clifford_backward_in_place(pauli, coeff, gate, targets);
            });
            return;
        }
        for (pauli, coeff) in self.terms.iter_mut() {
            hermitian_clifford_backward_in_place(pauli, coeff, gate, targets);
        }
    }

    /// Split every anticommuting term `P` into `cos P` and `flipped_coeff(P, c)` times its
    /// flip. A term whose flip is already present pairs with it and both update in place;
    /// an unpaired term appends its flip, or becomes it when `cos` is zero.
    #[inline(always)]
    fn branch_with<F: BranchFilter>(
        &mut self,
        sin: f64,
        cos: f64,
        anticommutes: impl Fn(&K) -> bool + Sync,
        flip: impl Fn(&mut K) + Sync,
        flipped_coeff: impl Fn(&K, f64) -> f64 + Sync,
        filter: F,
    ) {
        let (sin, cos) = snap_trig_pair(sin, cos);
        if sin == 0.0 {
            if cos != 1.0 {
                #[cfg(feature = "parallel")]
                if self.terms.len() >= PAR_TERMS_THRESHOLD {
                    self.terms.par_iter_mut().for_each(|(pauli, coeff)| {
                        if anticommutes(pauli) {
                            *coeff *= cos;
                        }
                    });
                } else {
                    for (pauli, coeff) in &mut self.terms {
                        if anticommutes(pauli) {
                            *coeff *= cos;
                        }
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (pauli, coeff) in &mut self.terms {
                    if anticommutes(pauli) {
                        *coeff *= cos;
                    }
                }
            }
            if F::ACTIVE {
                self.terms.retain(|(p, _)| filter.is_alive(p));
            }
            return;
        }
        if F::ACTIVE {
            // Drop dead commuting terms and anticommuting terms whose keep and flip are both dead
            // before hashing in_support.
            let mut i = 0;
            while i < self.terms.len() {
                if anticommutes(&self.terms[i].0) {
                    if !filter.is_alive(&self.terms[i].0) {
                        self.probe.clone_from(&self.terms[i].0);
                        flip(&mut self.probe);
                        if !filter.is_alive(&self.probe) {
                            self.terms.swap_remove(i);
                            continue;
                        }
                    }
                } else if !filter.is_alive(&self.terms[i].0) {
                    self.terms.swap_remove(i);
                    continue;
                }
                i += 1;
            }
        }

        #[cfg(feature = "parallel")]
        if self.terms.len() >= PAR_BRANCH_THRESHOLD {
            self.branch_with_parallel(cos, &anticommutes, &flip, &flipped_coeff, filter);
            return;
        }

        self.in_support.clear();
        self.in_support.extend(
            self.terms
                .iter()
                .enumerate()
                .filter(|(_, (pauli, _))| anticommutes(pauli))
                .map(|(i, _)| i),
        );

        let support_len = self.in_support.len();
        self.partner.clear();
        self.partner.resize(support_len, usize::MAX);
        if support_len > 1 {
            let mask = self.reset_buckets(support_len);
            // Single-pass involution pairing: each pair (j, i) with j < i matches when i
            // probes j, so neither key is cloned into the hash table and matched second
            // terms are never inserted.
            for k in 0..support_len {
                let i = self.in_support[k];
                self.probe.clone_from(&self.terms[i].0);
                flip(&mut self.probe);
                let mut slot = (self.probe.fast_hash() as usize) & mask;
                let mut found_k = usize::MAX;
                loop {
                    let entry = self.buckets[slot];
                    if entry == u32::MAX {
                        break;
                    }
                    let cand_k = entry as usize;
                    if self.terms[self.in_support[cand_k]].0 == self.probe {
                        found_k = cand_k;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
                if found_k != usize::MAX {
                    let j = self.in_support[found_k];
                    self.partner[found_k] = i;
                    self.partner[k] = j;
                } else {
                    let mut ins = (self.terms[i].0.fast_hash() as usize) & mask;
                    while self.buckets[ins] != u32::MAX {
                        ins = (ins + 1) & mask;
                    }
                    self.buckets[ins] = k as u32;
                }
            }
        }

        if !F::ACTIVE {
            for k in 0..support_len {
                let i = self.in_support[k];
                let j = self.partner[k];
                if j != usize::MAX {
                    if i < j {
                        let (ci, cj) = (self.terms[i].1, self.terms[j].1);
                        let from_j = flipped_coeff(&self.terms[j].0, cj);
                        let from_i = flipped_coeff(&self.terms[i].0, ci);
                        self.terms[i].1 = ci * cos + from_j;
                        self.terms[j].1 = cj * cos + from_i;
                    }
                } else if cos == 0.0 {
                    let (pauli, coeff) = &mut self.terms[i];
                    *coeff = flipped_coeff(pauli, *coeff);
                    flip(pauli);
                } else {
                    let mut pauli = self.terms[i].0.clone();
                    flip(&mut pauli);
                    let coeff = self.terms[i].1;
                    let flipped = flipped_coeff(&self.terms[i].0, coeff);
                    self.terms[i].1 = coeff * cos;
                    self.terms.push((pauli, flipped));
                }
            }
        } else {
            let mut any_dead = false;
            for k in 0..support_len {
                let idx = self.in_support[k];
                let j = self.partner[k];
                if j != usize::MAX {
                    if idx < j {
                        let (ci, cj) = (self.terms[idx].1, self.terms[j].1);
                        let i_alive = filter.is_alive(&self.terms[idx].0);
                        let j_alive = filter.is_alive(&self.terms[j].0);
                        if i_alive {
                            let from_j = flipped_coeff(&self.terms[j].0, cj);
                            self.terms[idx].1 = ci * cos + from_j;
                        } else {
                            self.terms[idx].1 = 0.0;
                            any_dead = true;
                        }
                        if j_alive {
                            let from_i = flipped_coeff(&self.terms[idx].0, ci);
                            self.terms[j].1 = cj * cos + from_i;
                        } else {
                            self.terms[j].1 = 0.0;
                            any_dead = true;
                        }
                    }
                } else {
                    let keep_alive = (cos != 0.0) && filter.is_alive(&self.terms[idx].0);
                    self.probe.clone_from(&self.terms[idx].0);
                    flip(&mut self.probe);
                    let flip_alive = filter.is_alive(&self.probe);
                    match (keep_alive, flip_alive) {
                        (true, true) => {
                            let coeff = self.terms[idx].1;
                            let flipped = flipped_coeff(&self.terms[idx].0, coeff);
                            self.terms[idx].1 = coeff * cos;
                            self.terms.push((self.probe.clone(), flipped));
                        }
                        (true, false) => {
                            self.terms[idx].1 *= cos;
                        }
                        (false, true) => {
                            let (pauli, coeff) = &mut self.terms[idx];
                            *coeff = flipped_coeff(pauli, *coeff);
                            std::mem::swap(pauli, &mut self.probe);
                        }
                        (false, false) => {
                            self.terms[idx].1 = 0.0;
                            any_dead = true;
                        }
                    }
                }
            }
            if any_dead {
                // Retain exact nonzeros and NaN so neither subnormal magnitudes nor non-finite
                // angles are silently dropped.
                self.terms.retain(|(_, c)| *c != 0.0);
            }
        }
    }

    /// Deterministic parallel rotation branching via `PAR_BUCKETS` involution-invariant
    /// buckets `((h(P) ^ h(flip(P))) >> PAR_BUCKET_SHIFT)`. Both halves of every pair
    /// land in the same bucket, all bucket term index sets are disjoint, and outputs are
    /// applied in fixed bucket order `0..PAR_BUCKETS`.
    #[cfg(feature = "parallel")]
    fn branch_with_parallel<F: BranchFilter>(
        &mut self,
        cos: f64,
        anticommutes: &(impl Fn(&K) -> bool + Sync),
        flip: &(impl Fn(&mut K) + Sync),
        flipped_coeff: &(impl Fn(&K, f64) -> f64 + Sync),
        filter: F,
    ) {
        let entries: Vec<(usize, u64, u64)> = self
            .terms
            .par_iter()
            .enumerate()
            .filter_map(|(i, (pauli, _))| {
                if !anticommutes(pauli) {
                    return None;
                }
                let h_self = pauli.fast_hash();
                let mut flipped = pauli.clone();
                flip(&mut flipped);
                let h_flip = flipped.fast_hash();
                Some((i, h_self, h_flip))
            })
            .collect();

        if entries.is_empty() {
            return;
        }

        let mut bucket_lists: Vec<Vec<(usize, u64, u64)>> =
            (0..PAR_BUCKETS).map(|_| Vec::new()).collect();
        for entry in entries {
            let b = ((entry.1 ^ entry.2) >> PAR_BUCKET_SHIFT) as usize;
            bucket_lists[b].push(entry);
        }

        let terms_ref = &self.terms;
        let bucket_outputs: Vec<_> = bucket_lists
            .into_par_iter()
            .map(|bucket| {
                let m = bucket.len();
                if m == 0 {
                    return (Vec::new(), Vec::new(), Vec::new(), false);
                }
                let cap = (m * 2).max(16).next_power_of_two();
                let mask = cap - 1;
                let mut table = vec![u32::MAX; cap];
                let mut paired = vec![false; m];
                let mut updates = Vec::with_capacity(m);
                let mut in_place_flips = Vec::new();
                let mut appends = Vec::new();
                let mut any_dead = false;
                let mut probe = terms_ref[bucket[0].0].0.clone();

                for k in 0..m {
                    let (i, h_self, h_flip) = bucket[k];
                    probe.clone_from(&terms_ref[i].0);
                    flip(&mut probe);
                    let mut slot = (h_flip as usize) & mask;
                    let mut found_k = usize::MAX;
                    loop {
                        let entry = table[slot];
                        if entry == u32::MAX {
                            break;
                        }
                        let cand_k = entry as usize;
                        if terms_ref[bucket[cand_k].0].0 == probe {
                            found_k = cand_k;
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    if found_k != usize::MAX {
                        paired[found_k] = true;
                        paired[k] = true;
                        let j = bucket[found_k].0;
                        let (cj, ci) = (terms_ref[j].1, terms_ref[i].1);
                        if !F::ACTIVE {
                            let from_i = flipped_coeff(&terms_ref[i].0, ci);
                            let from_j = flipped_coeff(&terms_ref[j].0, cj);
                            updates.push((j, cj * cos + from_i));
                            updates.push((i, ci * cos + from_j));
                        } else {
                            if filter.is_alive(&terms_ref[j].0) {
                                let from_i = flipped_coeff(&terms_ref[i].0, ci);
                                updates.push((j, cj * cos + from_i));
                            } else {
                                updates.push((j, 0.0));
                                any_dead = true;
                            }
                            if filter.is_alive(&terms_ref[i].0) {
                                let from_j = flipped_coeff(&terms_ref[j].0, cj);
                                updates.push((i, ci * cos + from_j));
                            } else {
                                updates.push((i, 0.0));
                                any_dead = true;
                            }
                        }
                    } else {
                        let mut ins = (h_self as usize) & mask;
                        while table[ins] != u32::MAX {
                            ins = (ins + 1) & mask;
                        }
                        table[ins] = k as u32;
                    }
                }

                for k in 0..m {
                    if paired[k] {
                        continue;
                    }
                    let i = bucket[k].0;
                    let ci = terms_ref[i].1;
                    if !F::ACTIVE {
                        if cos == 0.0 {
                            let mut flipped = terms_ref[i].0.clone();
                            let new_c = flipped_coeff(&terms_ref[i].0, ci);
                            flip(&mut flipped);
                            in_place_flips.push((i, flipped, new_c));
                        } else {
                            let mut flipped = terms_ref[i].0.clone();
                            flip(&mut flipped);
                            let new_c = flipped_coeff(&terms_ref[i].0, ci);
                            updates.push((i, ci * cos));
                            appends.push((flipped, new_c));
                        }
                    } else {
                        let keep_alive = (cos != 0.0) && filter.is_alive(&terms_ref[i].0);
                        probe.clone_from(&terms_ref[i].0);
                        flip(&mut probe);
                        let flip_alive = filter.is_alive(&probe);
                        match (keep_alive, flip_alive) {
                            (true, true) => {
                                let new_c = flipped_coeff(&terms_ref[i].0, ci);
                                updates.push((i, ci * cos));
                                appends.push((probe.clone(), new_c));
                            }
                            (true, false) => {
                                updates.push((i, ci * cos));
                            }
                            (false, true) => {
                                let new_c = flipped_coeff(&terms_ref[i].0, ci);
                                in_place_flips.push((i, probe.clone(), new_c));
                            }
                            (false, false) => {
                                updates.push((i, 0.0));
                                any_dead = true;
                            }
                        }
                    }
                }

                (updates, in_place_flips, appends, any_dead)
            })
            .collect();

        let total_appends: usize = bucket_outputs.iter().map(|(_, _, a, _)| a.len()).sum();
        self.terms.reserve(total_appends);
        let mut any_dead = false;
        for (updates, in_place_flips, appends, dead) in bucket_outputs {
            any_dead |= dead;
            for (idx, val) in updates {
                self.terms[idx].1 = val;
            }
            for (idx, key, val) in in_place_flips {
                self.terms[idx] = (key, val);
            }
            self.terms.extend(appends);
        }
        if any_dead {
            self.terms.retain(|(_, c)| *c != 0.0);
        }
    }

    /// Merge terms that share a Pauli string.
    pub(super) fn coalesce(&mut self) {
        let mut merged: FxHashMap<K, f64> =
            FxHashMap::with_capacity_and_hasher(self.terms.len(), FxBuildHasher);
        for (pauli, coeff) in self.terms.drain(..) {
            *merged.entry(pauli).or_insert(0.0) += coeff;
        }
        self.terms.extend(merged);
    }

    /// Split every in-support term under backward conjugation by a Z rotation:
    /// `X -> cos(theta) X - sin(theta) Y`, `Y -> cos(theta) Y + sin(theta) X`.
    #[inline(always)]
    pub(super) fn branch_z_rotation<F: BranchFilter>(
        &mut self,
        qubit: usize,
        sin: f64,
        cos: f64,
        filter: F,
    ) {
        self.branch_with(
            sin,
            cos,
            |pauli| get_bit(pauli.x(), qubit),
            |pauli| flip_bit(pauli.words_mut().1, qubit),
            |source, c| {
                if get_bit(source.z(), qubit) {
                    c * sin
                } else {
                    -c * sin
                }
            },
            filter,
        );
    }

    /// Two-qubit analogue of [`branch_z_rotation`](Self::branch_z_rotation) for `Rzz`.
    #[inline(always)]
    pub(super) fn branch_zz_rotation<F: BranchFilter>(
        &mut self,
        a: usize,
        b: usize,
        sin: f64,
        cos: f64,
        filter: F,
    ) {
        self.branch_with(
            sin,
            cos,
            |pauli| get_bit(pauli.x(), a) != get_bit(pauli.x(), b),
            |pauli| {
                let z = pauli.words_mut().1;
                flip_bit(z, a);
                flip_bit(z, b);
            },
            |source, c| {
                let has_y = (get_bit(source.x(), a) && get_bit(source.z(), a))
                    || (get_bit(source.x(), b) && get_bit(source.z(), b));
                if has_y { c * sin } else { -c * sin }
            },
            filter,
        );
    }

    /// X-axis analogue of [`branch_z_rotation`](Self::branch_z_rotation):
    /// `Z -> cos(theta) Z + sin(theta) Y`, `Y -> cos(theta) Y - sin(theta) Z`.
    #[inline(always)]
    pub(super) fn branch_x_rotation<F: BranchFilter>(
        &mut self,
        qubit: usize,
        sin: f64,
        cos: f64,
        filter: F,
    ) {
        self.branch_with(
            sin,
            cos,
            |pauli| get_bit(pauli.z(), qubit),
            |pauli| flip_bit(pauli.words_mut().0, qubit),
            |source, c| {
                if get_bit(source.x(), qubit) {
                    -c * sin
                } else {
                    c * sin
                }
            },
            filter,
        );
    }

    /// Y-axis analogue of [`branch_z_rotation`](Self::branch_z_rotation):
    /// `X -> cos(theta) X + sin(theta) Z`, `Z -> cos(theta) Z - sin(theta) X`.
    #[inline(always)]
    pub(super) fn branch_y_rotation<F: BranchFilter>(
        &mut self,
        qubit: usize,
        sin: f64,
        cos: f64,
        filter: F,
    ) {
        self.branch_with(
            sin,
            cos,
            |pauli| get_bit(pauli.x(), qubit) != get_bit(pauli.z(), qubit),
            |pauli| {
                let (x, z) = pauli.words_mut();
                flip_bit(x, qubit);
                flip_bit(z, qubit);
            },
            |source, c| {
                if get_bit(source.z(), qubit) {
                    -c * sin
                } else {
                    c * sin
                }
            },
            filter,
        );
    }

    /// Pauli-string analogue of [`branch_z_rotation`](Self::branch_z_rotation) for
    /// `exp(-i θ P / 2)` with `(px, pz)` the words of `P` and `num_y` its Y count.
    #[inline(always)]
    pub(super) fn branch_pauli_rotation<F: BranchFilter>(
        &mut self,
        px: &[u64],
        pz: &[u64],
        num_y: u32,
        sin: f64,
        cos: f64,
        filter: F,
    ) {
        self.branch_with(
            sin,
            cos,
            |pauli| {
                let overlap = (pauli.x().iter().zip(pauli.z()))
                    .zip(px.iter().zip(pz))
                    .fold(0, |acc, ((qx, qz), (px, pz))| acc ^ (qx & pz) ^ (qz & px));
                overlap.count_ones() & 1 == 1
            },
            |pauli| {
                let (x, z) = pauli.words_mut();
                for (w, p) in x.iter_mut().zip(px) {
                    *w ^= p;
                }
                for (w, p) in z.iter_mut().zip(pz) {
                    *w ^= p;
                }
            },
            |source, c| c * sin * hermitian_pauli_rot_sign(source, px, pz, num_y),
            filter,
        );
    }

    #[inline(always)]
    fn apply_backward_with<F: BranchFilter>(&mut self, gate: &Gate, targets: &[usize], filter: F) {
        match gate {
            Gate::T => {
                let (sin, cos) = snapped_sin_cos(std::f64::consts::FRAC_PI_4);
                self.branch_z_rotation(targets[0], sin, cos, filter);
            }
            Gate::Tdg => {
                let (sin, cos) = snapped_sin_cos(-std::f64::consts::FRAC_PI_4);
                self.branch_z_rotation(targets[0], sin, cos, filter);
            }
            Gate::Rz(theta) | Gate::P(theta) => {
                let (sin, cos) = snapped_sin_cos(*theta);
                self.branch_z_rotation(targets[0], sin, cos, filter);
            }
            Gate::Rzz(theta) => {
                let (sin, cos) = snapped_sin_cos(*theta);
                self.branch_zz_rotation(targets[0], targets[1], sin, cos, filter);
            }
            Gate::Rx(theta) => {
                let (sin, cos) = snapped_sin_cos(*theta);
                self.branch_x_rotation(targets[0], sin, cos, filter);
            }
            Gate::Ry(theta) => {
                let (sin, cos) = snapped_sin_cos(*theta);
                self.branch_y_rotation(targets[0], sin, cos, filter);
            }
            Gate::PauliRot(data) => {
                let Some((first, _)) = self.terms.first() else {
                    return;
                };
                let (px, pz, num_y) = pauli_rotation_words(first.x().len(), targets, data.axes());
                let (sin, cos) = snapped_sin_cos(data.theta());
                self.branch_pauli_rotation(&px, &pz, num_y, sin, cos, filter);
            }
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => {
                self.conjugate_all_backward_phased(gate, targets);
                if F::ACTIVE {
                    self.terms.retain(|(p, _)| filter.is_alive(p));
                }
            }
        }
    }

    /// Backward-apply one gate: a single discriminant match, so the Clifford
    /// path pays no rotation-probe chain per instruction. Angle cases mirror
    /// [`z_rotation_angle`] and [`zz_rotation_angle`].
    #[inline(always)]
    pub(super) fn apply_backward(&mut self, gate: &Gate, targets: &[usize]) {
        self.apply_backward_with(gate, targets, NoFilter);
    }

    pub(super) fn apply_backward_filtered(
        &mut self,
        gate: &Gate,
        targets: &[usize],
        filter: StepFilter<'_>,
        basis: &BasisMasks,
    ) {
        if !filter.is_active() {
            self.apply_backward_with(gate, targets, NoFilter);
        } else {
            self.apply_backward_with(gate, targets, ActiveFilter { filter, basis });
        }
    }

    #[inline(never)]
    pub(super) fn truncate(&mut self, epsilon: f64, discard: &mut SpdDiscardStats) {
        let threshold = epsilon.max(0.0);
        #[cfg(feature = "parallel")]
        if self.terms.len() >= PAR_TERMS_THRESHOLD {
            const CHUNK: usize = 4096;
            let src = std::mem::take(&mut self.terms);
            let chunks: Vec<_> = src
                .into_par_iter()
                .chunks(CHUNK)
                .map(|chunk| {
                    let mut kept = Vec::with_capacity(chunk.len());
                    let mut l1 = 0.0;
                    let mut l2_sq = 0.0;
                    for (k, c) in chunk {
                        if c.abs() < threshold {
                            l1 += c.abs();
                            l2_sq += c * c;
                        } else {
                            kept.push((k, c));
                        }
                    }
                    (kept, l1, l2_sq)
                })
                .collect();
            let total_kept: usize = chunks.iter().map(|(v, _, _)| v.len()).sum();
            self.terms.reserve(total_kept);
            for (kept, l1, l2_sq) in chunks {
                self.terms.extend(kept);
                discard.total_discarded += l1;
                discard.l2_discarded_sq += l2_sq;
            }
            return;
        }
        self.terms.retain(|(_, coeff)| {
            if coeff.abs() < threshold {
                discard.record_real(*coeff);
                false
            } else {
                true
            }
        });
    }

    /// Drop the smallest-magnitude surplus terms until at most `max_terms` remain,
    /// accumulating their L1 and L2 magnitudes into `discard`. Ties at the cut break
    /// deterministically by Pauli key order so surviving terms are invariant across runs
    /// and thread counts.
    #[inline(never)]
    pub(super) fn truncate_to_budget(&mut self, max_terms: usize, discard: &mut SpdDiscardStats) {
        let surplus = self.terms.len().saturating_sub(max_terms);
        if surplus == 0 {
            return;
        }
        #[cfg(feature = "parallel")]
        if self.terms.len() >= PAR_TRUNC_THRESHOLD {
            const CHUNK: usize = 4096;
            let src = std::mem::take(&mut self.terms);
            let local_hists: Vec<[usize; 2048]> = src
                .par_chunks(CHUNK)
                .map(|chunk| {
                    let mut h = [0usize; 2048];
                    for &(_, c) in chunk {
                        let bin = (c.abs().to_bits() >> 52) as usize;
                        h[bin] += 1;
                    }
                    h
                })
                .collect();
            let mut total_hist = [0usize; 2048];
            for h in &local_hists {
                for (dst, &cnt) in total_hist.iter_mut().zip(h) {
                    *dst += cnt;
                }
            }
            let mut below = 0usize;
            let mut b_cut = 0usize;
            for (b, &cnt) in total_hist.iter().enumerate() {
                if below + cnt >= surplus {
                    b_cut = b;
                    break;
                }
                below += cnt;
            }
            let rem_drop = surplus - below;
            let parts: Vec<_> = src
                .into_par_iter()
                .chunks(CHUNK)
                .map(|chunk| {
                    let mut above = Vec::new();
                    let mut boundary = Vec::new();
                    let mut l1 = 0.0;
                    let mut l2_sq = 0.0;
                    for (k, c) in chunk {
                        let bin = (c.abs().to_bits() >> 52) as usize;
                        if bin < b_cut {
                            l1 += c.abs();
                            l2_sq += c * c;
                        } else if bin > b_cut {
                            above.push((k, c));
                        } else {
                            boundary.push((k, c));
                        }
                    }
                    (above, boundary, l1, l2_sq)
                })
                .collect();
            let mut boundary_all = Vec::new();
            self.terms.reserve(max_terms);
            for (above, boundary, l1, l2_sq) in parts {
                self.terms.extend(above);
                boundary_all.extend(boundary);
                discard.total_discarded += l1;
                discard.l2_discarded_sq += l2_sq;
            }
            if rem_drop < boundary_all.len() {
                boundary_all.select_nth_unstable_by(rem_drop - 1, cmp_term_magnitude);
            }
            for (_, coeff) in boundary_all.drain(..rem_drop) {
                discard.record_real(coeff);
            }
            self.terms.extend(boundary_all);
            return;
        }
        self.terms
            .select_nth_unstable_by(max_terms, |a, b| cmp_term_magnitude(b, a));
        for (_, coeff) in self.terms.drain(max_terms..) {
            discard.record_real(coeff);
        }
    }

    pub(super) fn diagonal_expectation(&self) -> f64 {
        let mut sum = 0.0;
        for (pauli, coeff) in &self.terms {
            if pauli.x().iter().all(|&w| w == 0) {
                sum += *coeff;
            }
        }
        sum
    }

    pub(super) fn eval_initial_state(&self, state: &PauliInitialState) -> f64 {
        if matches!(state, PauliInitialState::Zero) {
            return self.diagonal_expectation();
        }
        let mut sum = 0.0;
        for (pauli, coeff) in &self.terms {
            let factor = state.eval_hermitian(pauli.x(), pauli.z());
            if factor != 0.0 {
                sum += *coeff * factor;
            }
        }
        sum
    }
}

/// Words of the Pauli string `axes[i]` on `targets[i]` over `num_words` words, and its Y
/// count.
pub(super) fn pauli_rotation_words(
    num_words: usize,
    targets: &[usize],
    axes: &[PauliAxis],
) -> (SmallVec<[u64; 2]>, SmallVec<[u64; 2]>, u32) {
    let mut x: SmallVec<[u64; 2]> = smallvec![0; num_words];
    let mut z: SmallVec<[u64; 2]> = smallvec![0; num_words];
    let mut num_y = 0;
    for (&q, axis) in targets.iter().zip(axes) {
        match axis {
            PauliAxis::X => flip_bit(&mut x, q),
            PauliAxis::Z => flip_bit(&mut z, q),
            PauliAxis::Y => {
                flip_bit(&mut x, q);
                flip_bit(&mut z, q);
                num_y += 1;
            }
        }
    }
    (x, z, num_y)
}

/// `U† P U` as weighted one-word Pauli strings in the letter convention of the Clifford
/// register, where `X`, `Y` and `Z` letters are Hermitian: `P` is the string `(x, z)` and `U`
/// the product of `exp(-i θ i^phase4 R)` over `rotations` given as `(R.x, R.z, phase4, θ)`,
/// the first applied first.
pub(crate) fn propagate_register_rotations(
    x: u64,
    z: u64,
    rotations: impl DoubleEndedIterator<Item = (u64, u64, u8, f64)>,
) -> Vec<(u64, u64, Complex64)> {
    let mut sum = WeightedPauliSum::<InlinePauli<1>>::new();
    sum.insert(InlinePauli { x: [x], z: [z] }, 1.0);
    for (rx, rz, phase4, theta) in rotations.rev() {
        // One rotation `E` sends `P` anticommuting with `R` to `cos 2θ P + i sin 2θ R P`.
        // Since `i^phase4 R` is Hermitian (`phase4` even), `i * i^phase4 * R * P` has real sign
        // in `{+1, -1}` in the Hermitian Pauli basis.
        let (sin, cos) = snapped_sin_cos(2.0 * theta);
        sum.branch_with(
            sin,
            cos,
            |p| ((p.x[0] & rz) ^ (p.z[0] & rx)).count_ones() & 1 == 1,
            |p| {
                p.x[0] ^= rx;
                p.z[0] ^= rz;
            },
            |source, c| {
                let quarter = 1
                    + u32::from(phase4)
                    + crate::engines::clifford_register::letter_phase(
                        rx,
                        rz,
                        source.x[0],
                        source.z[0],
                    );
                debug_assert!(quarter & 1 == 0);
                if (quarter & 3) == 0 {
                    c * sin
                } else {
                    -c * sin
                }
            },
            NoFilter,
        );
    }
    sum.terms
        .into_iter()
        .map(|(p, coeff)| (p.x[0], p.z[0], Complex64::new(coeff, 0.0)))
        .collect()
}

/// Accumulated L1 and L2 Frobenius weight dropped during Pauli pruning.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SpdDiscardStats {
    pub(super) total_discarded: f64,
    pub(super) l2_discarded_sq: f64,
}

impl SpdDiscardStats {
    #[inline(always)]
    pub(super) fn record_real(&mut self, coeff: f64) {
        self.total_discarded += coeff.abs();
        self.l2_discarded_sq += coeff * coeff;
    }

    #[inline(always)]
    pub(super) fn l2_discarded(&self) -> f64 {
        self.l2_discarded_sq.sqrt()
    }
}
