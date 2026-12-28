//! Reduced row echelon basis over GF(2).

/// Row space held as a reduced row echelon basis: every row owns a pivot column no other
/// row touches, so inserting a vector costs one pass over the rows.
pub(super) struct Echelon {
    words: usize,
    rows: Vec<u64>,
    pivots: Vec<u32>,
    /// Row owning each pivot column, `u32::MAX` elsewhere.
    row_of: Vec<u32>,
    pivot_mask: Vec<u64>,
    scratch: Vec<u64>,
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
        }
    }

    /// Words in one row.
    pub(super) fn width(&self) -> usize {
        self.words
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
            }
        }
        self.row_of[col] = self.pivots.len() as u32;
        self.pivots.push(col as u32);
        self.pivot_mask[word] |= bit;
        self.rows.extend_from_slice(row);
        true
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

fn lowest_bit(v: &[u64]) -> Option<usize> {
    v.iter()
        .position(|&w| w != 0)
        .map(|w| w * 64 + v[w].trailing_zeros() as usize)
}
