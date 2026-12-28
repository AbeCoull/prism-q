//! Reduced row echelon basis over GF(2) that also gives up columns.

/// Row space held as a reduced row echelon basis: every row owns a pivot column no other
/// row touches, so inserting a vector and deleting a column each cost one pass over the
/// rows, and neither rebuilds the basis.
#[derive(Clone)]
pub(super) struct Echelon {
    words: usize,
    rows: Vec<u64>,
    pivots: Vec<u32>,
    /// Row owning each pivot column, `u32::MAX` elsewhere.
    row_of: Vec<u32>,
    pivot_mask: Vec<u64>,
    scratch: Vec<u64>,
    /// Row words touched so far, the unit search budgets are counted in.
    work: u64,
}

impl Echelon {
    pub(super) fn new(cols: usize) -> Self {
        let words = cols.div_ceil(64).max(1);
        Self {
            words,
            rows: Vec::new(),
            pivots: Vec::new(),
            row_of: vec![u32::MAX; cols],
            pivot_mask: vec![0; words],
            scratch: vec![0; words],
            work: 0,
        }
    }

    pub(super) fn rank(&self) -> usize {
        self.pivots.len()
    }

    /// Words in one row.
    pub(super) fn width(&self) -> usize {
        self.words
    }

    pub(super) fn work(&self) -> u64 {
        self.work
    }

    pub(super) fn row(&self, i: usize) -> &[u64] {
        &self.rows[i * self.words..(i + 1) * self.words]
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = &[u64]> {
        self.rows.chunks_exact(self.words)
    }

    /// Row owning `col` as its pivot.
    pub(super) fn pivot_row(&self, col: usize) -> Option<&[u64]> {
        let row = self.row_of[col];
        (row != u32::MAX).then(|| self.row(row as usize))
    }

    /// Clear every pivot column of `v`, leaving zero exactly when `v` is in the row space.
    pub(super) fn reduce(&mut self, v: &mut [u64]) {
        for w in 0..self.words {
            // XORing a row in changes no other pivot column, so the hits are fixed upfront.
            let mut hits = v[w] & self.pivot_mask[w];
            while hits != 0 {
                let col = w * 64 + hits.trailing_zeros() as usize;
                hits &= hits - 1;
                let start = self.row_of[col] as usize * self.words;
                xor_into(v, &self.rows[start..start + self.words]);
                self.work += self.words as u64;
            }
        }
    }

    /// Add `v` to the row space, returning whether the rank grew.
    pub(super) fn insert(&mut self, v: &[u64]) -> bool {
        let mut row = std::mem::take(&mut self.scratch);
        row.copy_from_slice(v);
        self.reduce(&mut row);
        let grew = self.adopt(&row);
        self.scratch = row;
        grew
    }

    /// Add a vector whose pivot columns are already clear.
    fn adopt(&mut self, row: &[u64]) -> bool {
        let Some(col) = lowest_bit(row) else {
            return false;
        };
        let (word, bit) = (col / 64, 1u64 << (col % 64));
        for other in self.rows.chunks_exact_mut(self.words) {
            if other[word] & bit != 0 {
                xor_into(other, row);
                self.work += self.words as u64;
            }
        }
        self.work += self.pivots.len() as u64;
        self.row_of[col] = self.pivots.len() as u32;
        self.pivots.push(col as u32);
        self.pivot_mask[word] |= bit;
        self.rows.extend_from_slice(row);
        true
    }

    /// Delete column `col` from every row, returning whether the rank fell.
    pub(super) fn drop_column(&mut self, col: usize) -> bool {
        let (word, bit) = (col / 64, 1u64 << (col % 64));
        self.work += self.pivots.len() as u64;
        let owner = self.row_of[col];
        if owner == u32::MAX {
            for row in self.rows.chunks_exact_mut(self.words) {
                row[word] &= !bit;
            }
            return false;
        }
        let mut row = std::mem::take(&mut self.scratch);
        row.copy_from_slice(self.row(owner as usize));
        row[word] &= !bit;
        self.remove_row(owner as usize);
        let kept = self.adopt(&row);
        self.scratch = row;
        !kept
    }

    fn remove_row(&mut self, i: usize) {
        let col = self.pivots[i] as usize;
        self.pivot_mask[col / 64] &= !(1u64 << (col % 64));
        self.row_of[col] = u32::MAX;
        let last = self.pivots.len() - 1;
        self.pivots.swap_remove(i);
        if i != last {
            self.row_of[self.pivots[i] as usize] = i as u32;
            self.rows
                .copy_within(last * self.words..(last + 1) * self.words, i * self.words);
        }
        self.rows.truncate(last * self.words);
    }
}

#[inline(always)]
pub(super) fn xor_into(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

/// Parity of `a & b`.
#[inline(always)]
pub(super) fn dot(a: &[u64], b: &[u64]) -> bool {
    let folded = a.iter().zip(b).fold(0u64, |acc, (x, y)| acc ^ (x & y));
    folded.count_ones() & 1 == 1
}

/// Bits set in both `a` and `b`.
#[inline(always)]
pub(super) fn overlap(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x & y).count_ones()).sum()
}

pub(super) fn lowest_bit(v: &[u64]) -> Option<usize> {
    v.iter()
        .position(|&w| w != 0)
        .map(|w| w * 64 + v[w].trailing_zeros() as usize)
}

pub(crate) fn set_bits(v: &[u64]) -> impl Iterator<Item = usize> + '_ {
    v.iter().enumerate().flat_map(|(w, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            (rest != 0).then(|| {
                let bit = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                w * 64 + bit
            })
        })
    })
}
