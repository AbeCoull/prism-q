//! Sums, intersections and coordinates of small subspaces of `GF(2)^n`.

use crate::engines::unified_pauli::quotient::gf2::{Echelon, lowest_bit, xor_into};

/// Subspace held as a list of independent packed rows. The rows keep their order, which
/// is the order of the index bits of a message over the space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Space {
    words: usize,
    dim: usize,
    rows: Vec<u64>,
}

impl Space {
    pub(super) fn empty(words: usize) -> Self {
        Self {
            words,
            dim: 0,
            rows: Vec::new(),
        }
    }

    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = &[u64]> {
        self.rows.chunks_exact(self.words)
    }

    /// Append a row the caller knows to be independent of the others.
    pub(super) fn push(&mut self, row: &[u64]) {
        debug_assert_eq!(row.len(), self.words);
        self.rows.extend_from_slice(row);
        self.dim += 1;
    }

    pub(super) fn extend(&mut self, other: &Self) {
        self.rows.extend_from_slice(&other.rows);
        self.dim += other.dim;
    }
}

/// Subspace arithmetic in one ambient dimension, counting the row words it touches.
pub(super) struct Algebra {
    words: usize,
    pub(super) work: u64,
}

impl Algebra {
    pub(super) fn new(cols: usize) -> Self {
        Self {
            words: cols.div_ceil(64).max(1),
            work: 0,
        }
    }

    pub(super) fn words(&self) -> usize {
        self.words
    }

    /// Echelon basis of rows `blocks` times the ambient width.
    pub(super) fn echelon(&self, blocks: usize) -> Echelon {
        Echelon::new(blocks * self.words * 64)
    }

    pub(super) fn settle(&mut self, basis: &Echelon) {
        self.work += basis.work();
    }

    pub(super) fn rank(&mut self, spaces: &[&Space]) -> usize {
        let mut basis = self.echelon(1);
        for row in spaces.iter().flat_map(|s| s.rows()) {
            basis.insert(row);
        }
        self.settle(&basis);
        basis.rank()
    }

    /// Rows of `extra` that complete the sum of `base` to the sum of both.
    pub(super) fn complement(&mut self, base: &[&Space], extra: &Space) -> Space {
        let mut basis = self.echelon(1);
        for row in base.iter().flat_map(|s| s.rows()) {
            basis.insert(row);
        }
        let mut out = Space::empty(self.words);
        for row in extra.rows() {
            if basis.insert(row) {
                out.push(row);
            }
        }
        self.settle(&basis);
        out
    }

    /// Intersection of the sum of `left` with the sum of `right`.
    ///
    /// Zassenhaus: in the row space of `[x | x]` over the left rows and `[y | 0]` over the
    /// right ones, the rows with an empty first half carry the intersection in the second.
    pub(super) fn meet(&mut self, left: &[&Space], right: &[&Space]) -> Space {
        let words = self.words;
        let mut basis = self.echelon(2);
        let mut row = vec![0u64; 2 * words];
        for y in right.iter().flat_map(|s| s.rows()) {
            row[..words].copy_from_slice(y);
            basis.insert(&row);
        }
        for x in left.iter().flat_map(|s| s.rows()) {
            row[..words].copy_from_slice(x);
            row[words..].copy_from_slice(x);
            basis.insert(&row);
        }
        self.settle(&basis);
        let mut out = Space::empty(words);
        for row in basis.rows() {
            if lowest_bit(row).is_some_and(|bit| bit >= words * 64) {
                out.push(&row[words..]);
            }
        }
        out
    }

    /// Coordinates over the rows of `basis`, which must be independent.
    pub(super) fn coordinates(&mut self, basis: &Space) -> Coordinates {
        assert!(basis.dim() <= 64, "coordinates of more than 64 rows");
        let words = self.words;
        let mut echelon = Echelon::new((words + 1) * 64);
        let mut row = vec![0u64; words + 1];
        for (i, form) in basis.rows().enumerate() {
            row[..words].copy_from_slice(form);
            row[words] = 1 << i;
            echelon.insert(&row);
        }
        self.settle(&echelon);
        Coordinates {
            words,
            echelon,
            row,
        }
    }
}

pub(super) struct Coordinates {
    words: usize,
    echelon: Echelon,
    row: Vec<u64>,
}

impl Coordinates {
    /// Which basis rows sum to `form`, one bit each. `form` must lie in their span.
    pub(super) fn of(&mut self, form: &[u64]) -> u64 {
        self.row[..self.words].copy_from_slice(form);
        self.row[self.words] = 0;
        let mut row = std::mem::take(&mut self.row);
        self.echelon.reduce(&mut row);
        debug_assert!(row[..self.words].iter().all(|&w| w == 0));
        let combination = row[self.words];
        self.row = row;
        combination
    }
}

/// Sum of the rows of `space` that `combination` selects.
pub(super) fn combine(space: &Space, combination: u64) -> Vec<u64> {
    let mut out = vec![0u64; space.words];
    for (i, row) in space.rows().enumerate() {
        if combination >> i & 1 == 1 {
            xor_into(&mut out, row);
        }
    }
    out
}
