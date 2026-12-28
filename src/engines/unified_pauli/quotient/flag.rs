//! One observable and its rotations in coordinates adapted to the remaining flips.
//!
//! Before backward step `t` the state is supported on `F_t`, the GF(2) span of the X masks
//! of the rotations still to come. The spans shrink one dimension at a time, so a basis
//! `v_0, v_1, ...` taken in circuit order from the masks that enlarge the span makes every
//! `F_t` the span of a prefix `v_0..v_k`. Writing `|f> = |sum c_i v_i>` as `|c>` turns
//! `X^x Z^z` with `x` in the span into `X^c(x) Z^(z . v_i)`. A string then vanishes on the
//! state once it flips a coordinate at or past `k`, and two strings act alike exactly when
//! they agree below `k`, so passing from `F_t` to the next span tests and clears one bit.

use super::frame::{Angle, Frame, WordVec};
use super::gf2::{Echelon, dot, overlap};
use crate::backend::camps::prefix::SignedPauli;
use crate::circuit::smallvec;
use crate::engines::compiled::{flip_bit, get_bit};

/// One rotation of a [`Flagged`] problem.
#[derive(Clone, Debug)]
pub(in crate::engines::unified_pauli) struct FlagStep {
    pub(in crate::engines::unified_pauli) x: WordVec,
    pub(in crate::engines::unified_pauli) z: WordVec,
    /// Y count of the generator modulo 4, plus 2 when its sign is negative. The rotation
    /// kernels add it to an exponent of `i`, where 2 is that sign.
    pub(in crate::engines::unified_pauli) phase: u32,
    pub(in crate::engines::unified_pauli) angle: Angle,
    /// Coordinate no later step flips. Its generator then flips that coordinate alone.
    pub(in crate::engines::unified_pauli) closes: Option<usize>,
}

/// An observable and the rotations acting on it, last gate first.
#[derive(Clone, Debug)]
pub(in crate::engines::unified_pauli) struct Flagged {
    /// Coordinates in use, the rank of the X masks.
    pub(in crate::engines::unified_pauli) rank: usize,
    pub(in crate::engines::unified_pauli) x: WordVec,
    pub(in crate::engines::unified_pauli) z: WordVec,
    pub(in crate::engines::unified_pauli) negate: bool,
    pub(in crate::engines::unified_pauli) steps: Vec<FlagStep>,
    /// Steps to run before [`real_mask`](Self::real_mask) applies, `None` when it never does.
    pub(in crate::engines::unified_pauli) real_after: Option<usize>,
    /// `mu` of the antiunitary `Z^mu K` that commutes with every step from `real_after` on.
    pub(in crate::engines::unified_pauli) real_mask: WordVec,
}

/// Coordinates of X masks over a basis grown one independent mask at a time.
struct FlagBasis {
    words: usize,
    reduced: Echelon,
    /// The masks `v_i` themselves.
    masks: Vec<WordVec>,
}

impl FlagBasis {
    /// Rows of `reduced` carry the mask in their low words and its coordinates above them.
    fn new(words: usize, capacity: usize) -> Self {
        Self {
            words,
            reduced: Echelon::new(64 * words + capacity),
            masks: Vec::new(),
        }
    }

    /// Coordinates of `x`, or `None` when it is outside the span. Pivots stay in the mask
    /// words because every row holds an independent mask.
    fn coordinates(&mut self, x: &[u64], coord_words: usize) -> Option<WordVec> {
        let mut row = vec![0u64; self.reduced_words()];
        row[..self.words].copy_from_slice(x);
        self.reduced.reduce(&mut row);
        if row[..self.words].iter().any(|&w| w != 0) {
            return None;
        }
        let mut out: WordVec = smallvec![0; coord_words];
        for (o, w) in out.iter_mut().zip(&row[self.words..]) {
            *o = *w;
        }
        Some(out)
    }

    fn reduced_words(&self) -> usize {
        self.reduced.width()
    }

    /// Append `x` to the basis when it is independent, returning its index.
    fn extend(&mut self, x: &[u64]) -> Option<usize> {
        let mut row = vec![0u64; self.reduced_words()];
        row[..self.words].copy_from_slice(x);
        self.reduced.reduce(&mut row);
        if row[..self.words].iter().all(|&w| w == 0) {
            return None;
        }
        let index = self.masks.len();
        flip_bit(&mut row[self.words..], index);
        self.reduced.insert(&row);
        self.masks.push(WordVec::from_slice(x));
        Some(index)
    }

    /// `z . v_i` for the first `count` basis masks.
    fn restrict(&self, z: &[u64], count: usize, coord_words: usize) -> WordVec {
        let mut out: WordVec = smallvec![0; coord_words];
        for (i, mask) in self.masks[..count].iter().enumerate() {
            if dot(mask, z) {
                flip_bit(&mut out, i);
            }
        }
        out
    }
}

impl Flagged {
    /// Rewrite `observable` under the rotations `order` names, last gate first. `None` when
    /// no product of the X masks undoes the observable's flips, so its expectation is zero.
    pub(super) fn new(frame: &Frame, observable: &SignedPauli, order: &[usize]) -> Option<Self> {
        let words = observable.x.len();
        let bound = order.len().min(frame.num_qubits);
        let mut basis = FlagBasis::new(words, bound);
        let mut spans = Vec::with_capacity(order.len());
        for &i in order.iter().rev() {
            let opened = basis.extend(&frame.rotations[i].x);
            spans.push((opened, basis.masks.len()));
        }
        let rank = basis.masks.len();
        let coord_words = rank.div_ceil(64).max(1);
        let x = basis.coordinates(&observable.x, coord_words)?;
        let z = basis.restrict(&observable.z, rank, coord_words);
        let turns = 2 * u32::from(observable.phase4 == 2)
            + sign_turns(&observable.x, &observable.z, &x, &z);

        let mut steps = Vec::with_capacity(order.len());
        for (&i, (closes, span)) in order.iter().zip(spans.into_iter().rev()) {
            let rotation = &frame.rotations[i];
            let x = basis
                .coordinates(&rotation.x, coord_words)
                .expect("the basis spans every X mask");
            let z = basis.restrict(&rotation.z, span, coord_words);
            if x.iter().chain(&z).all(|&w| w == 0) {
                // Acts on the reachable subspace as a phase.
                continue;
            }
            let turns =
                2 * u32::from(rotation.negate) + sign_turns(&rotation.x, &rotation.z, &x, &z);
            steps.push(FlagStep {
                phase: (overlap(&x, &z) + turns) & 3,
                x,
                z,
                angle: rotation.angle.clone(),
                closes,
            });
        }
        let (real_after, real_mask) = real_suffix(&steps, coord_words);
        Some(Self {
            rank,
            x,
            z,
            negate: turns & 2 == 2,
            steps,
            real_after,
            real_mask,
        })
    }

    /// Upper bound on `log2` of the distinct strings alive before each step and at the end.
    ///
    /// The labels reachable after some steps form a coset of the span of their generators,
    /// restricted to the coordinates still open. Requiring the closed coordinates unflipped
    /// costs one dimension each, since every one of them is flipped by a generator already
    /// applied.
    pub(super) fn widths(&self) -> Vec<u32> {
        let words = self.x.len();
        let mut labels = Echelon::new(128 * words);
        let mut label = vec![0u64; 2 * words];
        let mut closed = 0;
        let mut widths = Vec::with_capacity(self.steps.len() + 1);
        widths.push(0);
        for step in &self.steps {
            label[..words].copy_from_slice(&step.x);
            label[words..].copy_from_slice(&step.z);
            labels.insert(&label);
            if let Some(bit) = step.closes {
                labels.drop_column(64 * words + bit);
                closed += 1;
            }
            widths.push((labels.rank() - closed) as u32);
        }
        widths
    }
}

/// Exponent of `i`, 0 or 2, between a Hermitian string and the Hermitian string of its
/// coordinates: `i^(|a & b| - |c(a) & c(b)|)`. Both counts have the parity of `a . b`.
fn sign_turns(x: &[u64], z: &[u64], cx: &[u64], cz: &[u64]) -> u32 {
    let turns = overlap(x, z).wrapping_sub(overlap(cx, cz)) & 3;
    debug_assert_eq!(turns & 1, 0, "restriction keeps the parity of the Y count");
    turns
}

/// Longest run of final steps that all commute with one antiunitary `Z^mu K`.
///
/// `Z^mu K` maps the Hermitian string `(a, b)` to `(-1)^(mu . a + a . b)` times itself and
/// commutes with its rotation when that sign is `-1`. A step that opens a coordinate flips
/// it alone, which fixes that bit of `mu`; every other step only tests the bits fixed so
/// far. The test holds on a set of steps closed towards the start of the circuit.
fn real_suffix(steps: &[FlagStep], words: usize) -> (Option<usize>, WordVec) {
    let mut mask: WordVec = smallvec![0; words];
    let mut start = steps.len();
    for (t, step) in steps.iter().enumerate().rev() {
        let even = !dot(&step.x, &step.z);
        if let Some(bit) = step.closes {
            if even {
                flip_bit(&mut mask, bit);
            }
        } else if dot(&mask, &step.x) != even {
            break;
        }
        start = t;
    }
    // With no step left the readout already drops every string that flips a coordinate.
    ((start < steps.len()).then_some(start), mask)
}

impl Flagged {
    /// Whether the string `(x, z)` has zero expectation because the antiunitary of
    /// [`real_mask`](Self::real_mask) negates it while fixing the state.
    #[inline(always)]
    pub(in crate::engines::unified_pauli) fn is_odd(&self, x: &[u64], z: &[u64]) -> bool {
        dot(&self.real_mask, x) ^ dot(x, z)
    }
}

/// Whether `x` flips `bit`.
#[inline(always)]
pub(in crate::engines::unified_pauli) fn flips(x: &[u64], bit: usize) -> bool {
    get_bit(x, bit)
}
