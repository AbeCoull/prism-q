//! Probability distributions over computational basis states.
//!
//! [`Probabilities`] serves dense vectors and lazily factored per-block
//! marginals through one interface.

use smallvec::SmallVec;

use crate::backend::simd::pack_masked_bits;

/// Marginal distribution of one independent subsystem: `mask` marks its global
/// qubit positions and `probs` holds its `2^k` entries.
#[derive(Debug, Clone)]
pub struct FactoredBlock {
    pub probs: Vec<f64>,
    pub mask: u64,
}

/// Distribution over basis states: a dense `2^n` vector, or the per-block
/// marginals of a decomposed run, multiplied on demand so the `2^n` Kronecker
/// product is built only when asked for.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Probabilities {
    /// Full probability vector of length 2^n.
    Dense(Vec<f64>),
    /// Lazy Kronecker product of independent block distributions.
    Factored {
        blocks: Vec<FactoredBlock>,
        total_qubits: usize,
    },
}

impl Probabilities {
    /// Number of basis states (`2^n`) when representable in `usize`, or `None`
    /// if `2^n` overflows `usize`.
    pub(crate) fn checked_len(&self) -> Option<usize> {
        match self {
            Probabilities::Dense(v) => Some(v.len()),
            Probabilities::Factored { total_qubits, .. } => u32::try_from(*total_qubits)
                .ok()
                .and_then(|bits| 1usize.checked_shl(bits)),
        }
    }

    /// Number of basis states (2^n).
    pub fn len(&self) -> usize {
        self.checked_len()
            .expect("number of basis states overflows usize")
    }

    /// Always false, a probability distribution has at least one state.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Per-qubit `(P(0), P(1))`, summed from the distribution already held.
    /// Query APIs can still choose faster direct marginal algorithms before
    /// producing a joint distribution.
    pub fn marginals(&self) -> Vec<(f64, f64)> {
        match self {
            Probabilities::Dense(v) => {
                let mut marginals = vec![(0.0f64, 0.0f64); v.len().ilog2() as usize];
                add_bit_marginals(v, &mut marginals);
                marginals
            }
            Probabilities::Factored {
                blocks,
                total_qubits,
            } => {
                let mut marginals = vec![(0.0f64, 0.0f64); *total_qubits];
                let mut local = Vec::new();
                for block in blocks {
                    local.clear();
                    local.resize(block.mask.count_ones() as usize, (0.0, 0.0));
                    add_bit_marginals(&block.probs, &mut local);
                    let mut mask = block.mask;
                    for &(p0, p1) in &local {
                        let marginal = &mut marginals[mask.trailing_zeros() as usize];
                        marginal.0 += p0;
                        marginal.1 += p1;
                        mask &= mask - 1;
                    }
                }
                marginals
            }
        }
    }

    /// Joint distribution over `qubits`, `2^k` entries with `qubits[0]` in the
    /// lowest bit, the index order [`ReducedDensityMatrix::data`] states.
    ///
    /// The factored arm sums each block over the qubits it holds and multiplies
    /// the block marginals into place, so the cost is `2^k` per block rather
    /// than the `2^n` a walk over the joint distribution would pay.
    ///
    /// # Panics
    /// Panics if a qubit index is out of range for the distribution.
    ///
    /// [`ReducedDensityMatrix::data`]: crate::sim::ReducedDensityMatrix::data
    pub fn subset_marginal(&self, qubits: &[usize]) -> Vec<f64> {
        let width = u32::try_from(qubits.len())
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
            .expect("subset marginal width overflows usize");
        match self {
            Probabilities::Dense(v) => {
                let total_qubits = v.len().ilog2() as usize;
                for &q in qubits {
                    assert!(
                        q < total_qubits,
                        "qubit {q} out of range for {total_qubits} qubits"
                    );
                }
                let mut out = vec![0.0f64; width];
                for (index, &p) in v.iter().enumerate() {
                    out[gather_bits(index, qubits)] += p;
                }
                out
            }
            Probabilities::Factored {
                blocks,
                total_qubits,
            } => {
                for &q in qubits {
                    assert!(
                        q < *total_qubits,
                        "qubit {q} out of range for {total_qubits} qubits"
                    );
                }
                let mut out = vec![1.0f64; width];
                for block in blocks {
                    let picks: Vec<(usize, usize)> = qubits
                        .iter()
                        .enumerate()
                        .filter(|&(_, &q)| q < u64::BITS as usize && (block.mask >> q) & 1 == 1)
                        .map(|(out_bit, &q)| (local_bit(block.mask, q), out_bit))
                        .collect();
                    if picks.is_empty() {
                        continue;
                    }
                    let mut block_marginal = vec![0.0f64; 1usize << picks.len()];
                    for (index, &p) in block.probs.iter().enumerate() {
                        let local = picks
                            .iter()
                            .enumerate()
                            .fold(0usize, |acc, (bit, &(source, _))| {
                                acc | (index >> source & 1) << bit
                            });
                        block_marginal[local] += p;
                    }
                    for (state, slot) in out.iter_mut().enumerate() {
                        let local = picks
                            .iter()
                            .enumerate()
                            .fold(0usize, |acc, (bit, &(_, source))| {
                                acc | (state >> source & 1) << bit
                            });
                        *slot *= block_marginal[local];
                    }
                }
                out
            }
        }
    }

    /// Probability of a single computational basis state. O(1) for dense,
    /// O(K) for factored where K is the number of independent blocks.
    ///
    /// # Panics
    /// Panics if `index >= self.len()`.
    pub fn get(&self, index: usize) -> f64 {
        match self {
            Probabilities::Dense(v) => v[index],
            Probabilities::Factored {
                blocks,
                total_qubits,
            } => {
                if *total_qubits < usize::BITS as usize {
                    let len = 1usize << *total_qubits;
                    assert!(
                        index < len,
                        "index out of bounds: the len is {len} but the index is {index}"
                    );
                }
                let mut p = 1.0;
                for block in blocks {
                    let local = pack_masked_bits(index, block.mask);
                    p *= block.probs[local];
                }
                p
            }
        }
    }

    /// Iterate over all basis-state probabilities in order. `Dense` iterates
    /// the slice; `Factored` computes each entry on the fly in O(K).
    pub fn iter(&self) -> ProbabilitiesIter<'_> {
        match self {
            Probabilities::Dense(v) => ProbabilitiesIter {
                inner: ProbabilitiesIterInner::Dense(v.iter().copied()),
            },
            Probabilities::Factored { blocks, .. } => ProbabilitiesIter {
                inner: ProbabilitiesIterInner::Factored {
                    blocks,
                    next: 0,
                    len: self
                        .checked_len()
                        .expect("number of basis states overflows usize"),
                },
            },
        }
    }

    /// Materialize the full probability vector: a clone for dense, O(K x 2^N)
    /// for factored. Prefer [`Probabilities::get`] for spot-checking.
    pub fn to_vec(&self) -> Vec<f64> {
        match self {
            Probabilities::Dense(v) => v.clone(),
            Probabilities::Factored { blocks, .. } => {
                let n = self
                    .checked_len()
                    .expect("number of basis states overflows usize");
                let mut result = vec![0.0f64; n];
                #[cfg(feature = "parallel")]
                {
                    const MIN_PAR_STATES: usize = 1 << 14;
                    if n >= MIN_PAR_STATES {
                        use rayon::prelude::*;
                        crate::backend::init_thread_pool();
                        result.par_iter_mut().enumerate().for_each(|(i, slot)| {
                            let mut p = 1.0;
                            for block in blocks {
                                let local = pack_masked_bits(i, block.mask);
                                p *= block.probs[local];
                            }
                            *slot = p;
                        });
                        return result;
                    }
                }
                for (i, slot) in result.iter_mut().enumerate() {
                    let mut p = 1.0;
                    for block in blocks {
                        let local = pack_masked_bits(i, block.mask);
                        p *= block.probs[local];
                    }
                    *slot = p;
                }
                result
            }
        }
    }
}

/// Longest vector whose marginals test every index bit of every entry: a fold costs more to
/// set up than these few entries take.
const MAX_BIT_TEST_LEN: usize = 8;

/// Index bits a marginal pass folds at a time.
const FOLD_BITS: usize = 12;

/// Entries from which a marginal pass splits its folds across workers.
#[cfg(feature = "parallel")]
const MIN_PAR_MARGINALS: usize = 1 << 20;

/// Fewest folds a worker takes at a time: one fold runs for about 2 us, and handing them out
/// singly cost 24 threads the whole gain.
#[cfg(feature = "parallel")]
const MIN_FOLDS_PER_TASK: usize = 64;

/// Working copy of one fold, inline for the short vectors of small blocks.
type FoldScratch = SmallVec<[f64; 32]>;

/// Add `(P(0), P(1))` of each index bit of `probs`, lowest first, to `marginals`.
fn add_bit_marginals(probs: &[f64], marginals: &mut [(f64, f64)]) {
    if probs.len() > MAX_BIT_TEST_LEN {
        return add_folded_marginals(probs, marginals);
    }
    for (idx, &p) in probs.iter().enumerate() {
        for (bit, marginal) in marginals.iter_mut().enumerate() {
            if (idx >> bit) & 1 == 0 {
                marginal.0 += p;
            } else {
                marginal.1 += p;
            }
        }
    }
}

/// [`add_bit_marginals`] with the low bits from folds of `2^FOLD_BITS` entries and the high
/// bits from the totals of those folds. The folds combine in index order, so the rounding is
/// a function of the length alone.
fn add_folded_marginals(probs: &[f64], marginals: &mut [(f64, f64)]) {
    let bits = marginals.len().min(FOLD_BITS);
    if bits == 0 {
        return;
    }
    let (low, high) = marginals.split_at_mut(bits);
    let fold = |scratch: &mut FoldScratch, chunk: &[f64], marginals: &mut [(f64, f64)]| {
        scratch.clear();
        scratch.extend_from_slice(chunk);
        scratch.resize(1 << bits, 0.0);
        fold_marginals(scratch, marginals)
    };

    #[cfg(feature = "parallel")]
    if probs.len() >= MIN_PAR_MARGINALS && !crate::backend::serial_kernels() {
        use rayon::prelude::*;
        crate::backend::init_thread_pool();
        let folds: Vec<_> = probs
            .par_chunks(1 << bits)
            .with_min_len(MIN_FOLDS_PER_TASK)
            .map_init(FoldScratch::new, |scratch, chunk| {
                let mut folded = [(0.0, 0.0); FOLD_BITS];
                let total = fold(scratch, chunk, &mut folded[..bits]);
                (folded, total)
            })
            .collect();
        for (folded, _) in &folds {
            for (sum, part) in low.iter_mut().zip(folded) {
                sum.0 += part.0;
                sum.1 += part.1;
            }
        }
        let totals: Vec<f64> = folds.iter().map(|&(_, total)| total).collect();
        return add_bit_marginals(&totals, high);
    }

    let mut scratch = FoldScratch::new();
    let mut totals = Vec::new();
    for chunk in probs.chunks(1 << bits) {
        let total = fold(&mut scratch, chunk, low);
        if !high.is_empty() {
            totals.push(total);
        }
    }
    add_bit_marginals(&totals, high);
}

/// Add the marginals of the `2^marginals.len()` entries of `scratch`, which is overwritten,
/// to `marginals` and return the sum of the entries.
fn fold_marginals(scratch: &mut [f64], marginals: &mut [(f64, f64)]) -> f64 {
    let mut len = scratch.len();
    for marginal in marginals.iter_mut().rev() {
        len /= 2;
        let (zeros, ones) = scratch[..2 * len].split_at_mut(len);
        marginal.0 += lane_sum(zeros);
        marginal.1 += lane_sum(ones);
        for (zero, one) in zeros.iter_mut().zip(ones) {
            *zero += *one;
        }
    }
    scratch[0]
}

/// Sum over eight running lanes, which the compiler can hold in vector registers.
fn lane_sum(values: &[f64]) -> f64 {
    let (blocks, rest) = values.as_chunks::<8>();
    let tail = rest.iter().fold(0.0, |sum, value| sum + value);
    if blocks.is_empty() {
        return tail;
    }
    let mut lanes = [0.0f64; 8];
    for block in blocks {
        for (lane, value) in lanes.iter_mut().zip(block) {
            *lane += value;
        }
    }
    lanes.iter().sum::<f64>() + tail
}

/// Pack the bits `index` holds at `qubits` into a dense index, `qubits[0]`
/// lowest.
fn gather_bits(index: usize, qubits: &[usize]) -> usize {
    qubits.iter().enumerate().fold(0usize, |acc, (bit, &q)| {
        assert!(q < usize::BITS as usize, "qubit index {q} overflows usize");
        acc | (index >> q & 1) << bit
    })
}

/// Position of global qubit `q` within a block's local index, which counts the
/// block's qubits below it.
fn local_bit(mask: u64, q: usize) -> usize {
    assert!(q < u64::BITS as usize, "qubit index {q} overflows u64");
    (mask & ((1u64 << q) - 1)).count_ones() as usize
}

/// Concrete iterator for [`Probabilities::iter`].
pub struct ProbabilitiesIter<'a> {
    inner: ProbabilitiesIterInner<'a>,
}

enum ProbabilitiesIterInner<'a> {
    Dense(std::iter::Copied<std::slice::Iter<'a, f64>>),
    Factored {
        blocks: &'a [FactoredBlock],
        next: usize,
        len: usize,
    },
}

impl Iterator for ProbabilitiesIter<'_> {
    type Item = f64;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            ProbabilitiesIterInner::Dense(iter) => iter.next(),
            ProbabilitiesIterInner::Factored { blocks, next, len } => {
                if *next >= *len {
                    return None;
                }
                let index = *next;
                *next += 1;
                let mut p = 1.0;
                for block in *blocks {
                    let local = pack_masked_bits(index, block.mask);
                    p *= block.probs[local];
                }
                Some(p)
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            ProbabilitiesIterInner::Dense(iter) => iter.size_hint(),
            ProbabilitiesIterInner::Factored { next, len, .. } => {
                let remaining = len.saturating_sub(*next);
                (remaining, Some(remaining))
            }
        }
    }
}

impl ExactSizeIterator for ProbabilitiesIter<'_> {}

/// Combine per-block probability vectors via Kronecker product.
///
/// Two-pass O(2^N) algorithm:
/// 1. In-place Kronecker product: single allocation, reverse-iteration expansion
/// 2. Bit permutation to map natural (block-sequential) bit positions
///    to global qubit positions (parallelized at ≥2^14 states)
pub(crate) fn merge_probabilities(
    blocks: &[(Vec<f64>, Vec<usize>)],
    total_qubits: usize,
) -> Vec<f64> {
    let n_states = 1usize << total_qubits;

    let mut result = vec![0.0f64; n_states];
    result[0] = 1.0;
    let mut cur_len = 1usize;

    for (probs, _) in blocks {
        let block_len = probs.len();
        let new_len = cur_len * block_len;
        for i in (0..cur_len).rev() {
            let r = result[i];
            for j in 0..block_len {
                result[i * block_len + j] = r * probs[j];
            }
        }
        cur_len = new_len;
    }
    debug_assert_eq!(cur_len, n_states);

    let mut natural_to_global = Vec::with_capacity(total_qubits);
    for (_probs, qubits) in blocks.iter().rev() {
        natural_to_global.extend_from_slice(qubits);
    }

    if natural_to_global.iter().enumerate().all(|(i, &g)| i == g) {
        return result;
    }

    let mut perm = vec![0usize; n_states];
    for (nat_bit, &global_bit) in natural_to_global.iter().enumerate() {
        let half = 1usize << nat_bit;
        for i in 0..half {
            perm[i | half] = perm[i] | (1 << global_bit);
        }
    }

    let mut permuted = vec![0.0f64; n_states];

    #[cfg(feature = "parallel")]
    {
        #[cfg(not(miri))]
        const MIN_PAR_PERM: usize = 1 << 14;
        #[cfg(miri)]
        const MIN_PAR_PERM: usize = 1 << 6;
        if n_states >= MIN_PAR_PERM {
            use rayon::prelude::*;
            let ptr = crate::backend::SendMutPtr(permuted.as_mut_ptr());
            result
                .par_iter()
                .zip(perm.par_iter())
                .for_each(|(&prob, &global_idx)| {
                    // SAFETY: perm is a bijection so each global_idx is in bounds and
                    // written once; no two Rayon tasks touch the same index.
                    unsafe {
                        ptr.store(global_idx, prob);
                    }
                });
            return permuted;
        }
    }

    for (nat_idx, &prob) in result.iter().enumerate() {
        permuted[perm[nat_idx]] = prob;
    }
    permuted
}

#[cfg(test)]
mod tests;

// `Factored` is constructed only below `usize::BITS` qubits (64 and above are refused
// at construction). `checked_len` must never overflow at any `total_qubits`, returning
// `None` from `usize::BITS` upward, and `len` and `iter().len()` must equal `2^n` across
// every admitted width without shift overflow.
#[cfg(kani)]
mod proofs {
    use super::Probabilities;

    #[kani::proof]
    #[kani::unwind(2)]
    fn factored_len_does_not_overflow() {
        let total_qubits: usize = kani::any();
        let probs = Probabilities::Factored {
            blocks: Vec::new(),
            total_qubits,
        };
        let checked = probs.checked_len();
        if total_qubits < usize::BITS as usize {
            let expected = 1usize << total_qubits;
            assert_eq!(checked, Some(expected));
            assert_eq!(probs.len(), expected);
        } else {
            assert_eq!(checked, None);
        }
    }

    #[kani::proof]
    #[kani::unwind(2)]
    fn factored_iter_len_does_not_overflow() {
        let total_qubits: u32 = kani::any();
        kani::assume(total_qubits < usize::BITS);
        let probs = Probabilities::Factored {
            blocks: Vec::new(),
            total_qubits: total_qubits as usize,
        };
        assert_eq!(probs.iter().len(), 1usize << total_qubits);
    }
}
