//! Sparse parity structures for compiled sampling: the GF(2) system mapping
//! random bits to measurement flips, plus derived evaluation orders.

/// CSR matrix over GF(2) mapping random-bit columns to measurement rows.
#[derive(Debug, Clone)]
pub struct SparseParity {
    pub(crate) col_indices: Vec<u32>,
    pub(crate) row_offsets: Vec<u32>,
    pub(crate) num_rows: usize,
    pub(crate) non_det_rows: Vec<u32>,
}

impl SparseParity {
    pub(crate) fn from_flip_rows(flip_rows: &[Vec<u64>], num_measurements: usize) -> Self {
        let num_rows = num_measurements;
        let m_words = num_rows.div_ceil(64);
        let tail_mask = match num_rows % 64 {
            0 => u64::MAX,
            tail => (1u64 << tail) - 1,
        };
        let mut row_offsets = vec![0u32; num_rows + 1];
        for row in flip_rows {
            for (w, &word) in row[..m_words].iter().enumerate() {
                let mut bits = if w + 1 == m_words {
                    word & tail_mask
                } else {
                    word
                };
                while bits != 0 {
                    row_offsets[w * 64 + bits.trailing_zeros() as usize + 1] += 1;
                    bits &= bits - 1;
                }
            }
        }
        for m in 0..num_rows {
            row_offsets[m + 1] += row_offsets[m];
        }
        let mut col_indices = vec![0u32; row_offsets[num_rows] as usize];
        let mut cursor = row_offsets[..num_rows].to_vec();
        for (j, row) in flip_rows.iter().enumerate() {
            for (w, &word) in row[..m_words].iter().enumerate() {
                let mut bits = if w + 1 == m_words {
                    word & tail_mask
                } else {
                    word
                };
                while bits != 0 {
                    let m = w * 64 + bits.trailing_zeros() as usize;
                    col_indices[cursor[m] as usize] = j as u32;
                    cursor[m] += 1;
                    bits &= bits - 1;
                }
            }
        }

        let non_det_rows: Vec<u32> = (0..num_rows as u32)
            .filter(|&m| row_offsets[m as usize + 1] != row_offsets[m as usize])
            .collect();

        Self {
            col_indices,
            row_offsets,
            num_rows,
            non_det_rows,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_flip_rows_by_probe(flip_rows: &[Vec<u64>], num_measurements: usize) -> Self {
        let num_rows = num_measurements;
        let rank = flip_rows.len();
        let mut row_offsets = Vec::with_capacity(num_rows + 1);
        let mut col_indices = Vec::new();

        for m in 0..num_rows {
            row_offsets.push(col_indices.len() as u32);
            let w = m / 64;
            let bit = m % 64;
            for (j, row) in flip_rows.iter().enumerate().take(rank) {
                if (row[w] >> bit) & 1 != 0 {
                    col_indices.push(j as u32);
                }
            }
        }
        row_offsets.push(col_indices.len() as u32);

        let non_det_rows: Vec<u32> = (0..num_rows as u32)
            .filter(|&m| row_offsets[m as usize + 1] != row_offsets[m as usize])
            .collect();

        Self {
            col_indices,
            row_offsets,
            num_rows,
            non_det_rows,
        }
    }

    #[inline(always)]
    pub(crate) fn row_weight(&self, row: usize) -> usize {
        (self.row_offsets[row + 1] - self.row_offsets[row]) as usize
    }

    pub(crate) fn row_cols(&self, row: usize) -> &[u32] {
        let start = self.row_offsets[row] as usize;
        let end = self.row_offsets[row + 1] as usize;
        &self.col_indices[start..end]
    }

    pub(crate) fn stats(&self) -> ParityStats {
        if self.num_rows == 0 {
            return ParityStats {
                min_weight: 0,
                max_weight: 0,
                mean_weight: 0.0,
                total_weight: 0,
                num_deterministic: 0,
            };
        }
        let mut min_w = usize::MAX;
        let mut max_w = 0usize;
        let mut total = 0usize;
        let mut num_det = 0usize;
        for r in 0..self.num_rows {
            let w = self.row_weight(r);
            min_w = min_w.min(w);
            max_w = max_w.max(w);
            total += w;
            if w == 0 {
                num_det += 1;
            }
        }
        ParityStats {
            min_weight: min_w,
            max_weight: max_w,
            mean_weight: total as f64 / self.num_rows as f64,
            total_weight: total,
            num_deterministic: num_det,
        }
    }

    pub(crate) fn find_blocks(&self, rank: usize) -> Option<Vec<Vec<usize>>> {
        if self.num_rows <= 1 || rank == 0 {
            return None;
        }
        let mut parent: Vec<usize> = (0..self.num_rows).collect();
        let mut size: Vec<usize> = vec![1; self.num_rows];
        let mut components = self.num_rows;
        let mut first_row = vec![usize::MAX; rank];
        for m in 0..self.num_rows {
            for &c in self.row_cols(m) {
                let first = &mut first_row[c as usize];
                if *first == usize::MAX {
                    *first = m;
                } else if union_rows(&mut parent, &mut size, *first, m) {
                    components -= 1;
                    if components == 1 {
                        return None;
                    }
                }
            }
        }

        blocks_by_root(&mut parent)
    }

    #[cfg(test)]
    pub(crate) fn find_blocks_by_column_lists(&self, rank: usize) -> Option<Vec<Vec<usize>>> {
        if self.num_rows <= 1 || rank == 0 {
            return None;
        }

        let mut col_to_rows: Vec<Vec<usize>> = vec![Vec::new(); rank];
        for m in 0..self.num_rows {
            for &c in self.row_cols(m) {
                col_to_rows[c as usize].push(m);
            }
        }

        let mut parent: Vec<usize> = (0..self.num_rows).collect();
        let mut size: Vec<usize> = vec![1; self.num_rows];
        for rows in &col_to_rows {
            for i in 1..rows.len() {
                union_rows(&mut parent, &mut size, rows[0], rows[i]);
            }
        }

        blocks_by_root(&mut parent)
    }

    pub(crate) fn compile_detection_events(&self, pairs: &[(usize, usize)]) -> SparseParity {
        let num_events = pairs.len();
        let mut row_offsets = Vec::with_capacity(num_events + 1);
        let mut col_indices = Vec::new();

        for &(m_a, m_b) in pairs {
            row_offsets.push(col_indices.len() as u32);
            let cols_a = self.row_cols(m_a);
            let cols_b = self.row_cols(m_b);
            let sym_diff = sorted_symmetric_difference(cols_a, cols_b);
            col_indices.extend_from_slice(&sym_diff);
        }
        row_offsets.push(col_indices.len() as u32);

        let non_det_rows: Vec<u32> = (0..num_events as u32)
            .filter(|&m| row_offsets[m as usize + 1] != row_offsets[m as usize])
            .collect();

        SparseParity {
            col_indices,
            row_offsets,
            num_rows: num_events,
            non_det_rows,
        }
    }
}

fn find_root(parent: &mut [usize], x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    let mut cur = x;
    while parent[cur] != root {
        let next = parent[cur];
        parent[cur] = root;
        cur = next;
    }
    root
}

/// Join the sets holding `a` and `b`; false when they already share one.
fn union_rows(parent: &mut [usize], size: &mut [usize], a: usize, b: usize) -> bool {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra == rb {
        return false;
    }
    if size[ra] < size[rb] {
        parent[ra] = rb;
        size[rb] += size[ra];
    } else {
        parent[rb] = ra;
        size[ra] += size[rb];
    }
    true
}

/// Rows grouped by set, blocks ordered by their first row; `None` for a single set.
fn blocks_by_root(parent: &mut [usize]) -> Option<Vec<Vec<usize>>> {
    let num_rows = parent.len();
    let mut block_of_root = vec![usize::MAX; num_rows];
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for m in 0..num_rows {
        let root = find_root(parent, m);
        if block_of_root[root] == usize::MAX {
            block_of_root[root] = blocks.len();
            blocks.push(Vec::new());
        }
        blocks[block_of_root[root]].push(m);
    }
    (blocks.len() > 1).then_some(blocks)
}

/// Symmetric difference of two ascending lists, ascending.
pub(crate) fn sorted_symmetric_difference<T: Ord + Copy>(a: &[T], b: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Row-weight statistics of a parity matrix; a row's weight is the number of
/// random bits whose XOR determines that measurement.
#[derive(Debug, Clone)]
pub struct ParityStats {
    pub min_weight: usize,
    pub max_weight: usize,
    pub mean_weight: f64,
    pub total_weight: usize,
    /// Rows with zero weight (fixed outcomes).
    pub num_deterministic: usize,
}

#[derive(Debug, Clone)]
pub struct ParityBlock {
    pub meas_indices: Vec<usize>,
    pub sparse: SparseParity,
    pub block_rank: usize,
    pub ref_bits_packed: Vec<u64>,
}

/// Measurement blocks sharing no random bits, sampled independently in
/// parallel.
#[derive(Debug, Clone)]
pub struct ParityBlocks {
    pub blocks: Vec<ParityBlock>,
    pub direct_scatter: bool,
}

impl ParityBlocks {
    pub(crate) fn build(
        global_sparse: &SparseParity,
        block_meas: Vec<Vec<usize>>,
        rank: usize,
        ref_bits: &[u64],
    ) -> Self {
        let mut blocks = Vec::with_capacity(block_meas.len());
        for meas_indices in block_meas {
            let mut col_set: Vec<u32> = Vec::new();
            for &m in &meas_indices {
                for &c in global_sparse.row_cols(m) {
                    col_set.push(c);
                }
            }
            col_set.sort_unstable();
            col_set.dedup();
            let block_rank = col_set.len();

            let mut col_remap = vec![0u32; rank];
            for (new_idx, &old_idx) in col_set.iter().enumerate() {
                col_remap[old_idx as usize] = new_idx as u32;
            }

            let num_rows = meas_indices.len();
            let mut row_offsets = Vec::with_capacity(num_rows + 1);
            let mut col_indices = Vec::new();
            for &m in &meas_indices {
                row_offsets.push(col_indices.len() as u32);
                for &c in global_sparse.row_cols(m) {
                    col_indices.push(col_remap[c as usize]);
                }
            }
            row_offsets.push(col_indices.len() as u32);

            let non_det_rows: Vec<u32> = (0..num_rows as u32)
                .filter(|&m| row_offsets[m as usize + 1] != row_offsets[m as usize])
                .collect();

            let sparse = SparseParity {
                col_indices,
                row_offsets,
                num_rows,
                non_det_rows,
            };

            let ref_words = num_rows.div_ceil(64);
            let mut block_ref = vec![0u64; ref_words];
            for (local_m, &global_m) in meas_indices.iter().enumerate() {
                let ref_bit = (ref_bits[global_m / 64] >> (global_m % 64)) & 1;
                if ref_bit != 0 {
                    block_ref[local_m / 64] |= 1u64 << (local_m % 64);
                }
            }

            blocks.push(ParityBlock {
                meas_indices,
                sparse,
                block_rank,
                ref_bits_packed: block_ref,
            });
        }
        ParityBlocks {
            blocks,
            direct_scatter: false,
        }
    }

    pub(crate) fn from_blocks_if_useful(blocks: Vec<ParityBlock>) -> Option<Self> {
        if blocks.len() < MIN_BLOCKS_FOR_PARALLEL {
            return None;
        }
        if blocks
            .iter()
            .any(|block| block.meas_indices.len() < MIN_BLOCK_MEASUREMENTS)
        {
            return None;
        }
        Some(Self {
            blocks,
            direct_scatter: false,
        })
    }
}

pub(crate) fn row_weight(row: &[u64]) -> u32 {
    row.iter().map(|w| w.count_ones()).sum()
}

const MIN_BLOCKS_FOR_PARALLEL: usize = 2;
const MIN_BLOCK_MEASUREMENTS: usize = 2;

pub(crate) fn build_parity_blocks_if_useful(
    sparse: &SparseParity,
    rank: usize,
    ref_bits: &[u64],
) -> Option<ParityBlocks> {
    // A fixed outcome is a block of one row, which MIN_BLOCK_MEASUREMENTS rejects.
    if sparse.non_det_rows.len() < sparse.num_rows {
        return None;
    }
    let block_meas = sparse.find_blocks(rank)?;

    if block_meas.len() < MIN_BLOCKS_FOR_PARALLEL {
        return None;
    }
    if block_meas.iter().any(|b| b.len() < MIN_BLOCK_MEASUREMENTS) {
        return None;
    }

    Some(ParityBlocks::build(sparse, block_meas, rank, ref_bits))
}

const MAX_RANK_FOR_WEIGHT_MIN: usize = 500;
const MAX_WEIGHT_MIN_ROUNDS: usize = 5;

/// Greedy basis change: XOR one flip row into another when that lowers its
/// weight. Elementary row operations preserve the sampled distribution.
/// Returns total weight (before, after).
pub(crate) fn minimize_flip_row_weight(flip_rows: &mut [Vec<u64>]) -> (usize, usize) {
    let rank = flip_rows.len();
    let total: usize = flip_rows.iter().map(|r| row_weight(r) as usize).sum();
    if rank <= 1 || rank > MAX_RANK_FOR_WEIGHT_MIN {
        return (total, total);
    }
    let words = flip_rows[0].len();
    let mut flat: Vec<u64> = Vec::with_capacity(rank * words);
    for row in flip_rows.iter() {
        flat.extend_from_slice(row);
    }
    let after = match words {
        1 => minimize_flat::<1>(&mut flat, rank),
        2 => minimize_flat::<2>(&mut flat, rank),
        3 => minimize_flat::<3>(&mut flat, rank),
        4 => minimize_flat::<4>(&mut flat, rank),
        _ => minimize_flat_dyn(&mut flat, rank, words),
    };
    for (row, src) in flip_rows.iter_mut().zip(flat.chunks_exact(words)) {
        row.copy_from_slice(src);
    }
    (total, after)
}

/// [`minimize_flip_row_weight`] over `rank` contiguous rows of `W` words, so the
/// inner scan reads one flat slice instead of chasing a pointer per row.
fn minimize_flat<const W: usize>(flat: &mut [u64], rank: usize) -> usize {
    let rows = flat.as_chunks_mut::<W>().0;
    let mut weights: Vec<u32> = rows.iter().map(|r| row_weight(r)).collect();
    let mut overlaps: Option<ColumnRows> = None;
    for _round in 0..MAX_WEIGHT_MIN_ROUNDS {
        if overlaps.is_none() {
            overlaps = ColumnRows::build_if_worthwhile(rows.as_flattened(), &weights, W);
        }
        let mut improved = false;
        for i in 0..rank {
            let wi = weights[i];
            if wi == 0 {
                continue;
            }
            let ri = rows[i];
            let mut best_j = usize::MAX;
            let mut best_w = wi;
            let mut consider = |j: usize, rj: &[u64; W]| {
                let mut xor_w = 0u32;
                for w in 0..W {
                    xor_w += (ri[w] ^ rj[w]).count_ones();
                }
                if xor_w < best_w && j != i {
                    best_w = xor_w;
                    best_j = j;
                }
            };
            match overlaps.as_mut().filter(|o| wi as usize <= o.limit) {
                Some(o) => for_each_set_bit(o.rows_overlapping(&ri), |j| consider(j, &rows[j])),
                None => {
                    for (j, rj) in rows.iter().enumerate() {
                        consider(j, rj);
                    }
                }
            }
            if best_j != usize::MAX {
                let rj = rows[best_j];
                if let Some(o) = overlaps.as_mut() {
                    o.toggle(&rj, i);
                }
                for w in 0..W {
                    rows[i][w] ^= rj[w];
                }
                weights[i] = best_w;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    weights.iter().map(|&w| w as usize).sum()
}

fn minimize_flat_dyn(flat: &mut [u64], rank: usize, words: usize) -> usize {
    let mut weights: Vec<u32> = flat.chunks_exact(words).map(row_weight).collect();
    let mut overlaps: Option<ColumnRows> = None;
    for _round in 0..MAX_WEIGHT_MIN_ROUNDS {
        if overlaps.is_none() {
            overlaps = ColumnRows::build_if_worthwhile(flat, &weights, words);
        }
        let mut improved = false;
        for i in 0..rank {
            let wi = weights[i];
            if wi == 0 {
                continue;
            }
            let ri = &flat[i * words..(i + 1) * words];
            let mut best_j = usize::MAX;
            let mut best_w = wi;
            let mut consider = |j: usize, rj: &[u64]| {
                let xor_w: u32 = ri.iter().zip(rj).map(|(&a, &b)| (a ^ b).count_ones()).sum();
                if xor_w < best_w && j != i {
                    best_w = xor_w;
                    best_j = j;
                }
            };
            match overlaps.as_mut().filter(|o| wi as usize <= o.limit) {
                Some(o) => for_each_set_bit(o.rows_overlapping(ri), |j| {
                    consider(j, &flat[j * words..(j + 1) * words]);
                }),
                None => {
                    for (j, rj) in flat.chunks_exact(words).enumerate() {
                        consider(j, rj);
                    }
                }
            }
            if best_j != usize::MAX {
                if let Some(o) = overlaps.as_mut() {
                    o.toggle(&flat[best_j * words..(best_j + 1) * words], i);
                }
                for w in 0..words {
                    flat[i * words + w] ^= flat[best_j * words + w];
                }
                weights[i] = best_w;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    weights.iter().map(|&w| w as usize).sum()
}

#[cfg(test)]
thread_local! {
    pub(crate) static COLUMN_INDEX_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static NARROWED_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// For each column, the set of rows holding a bit in it. A row sharing no column with
/// row `i` XORs it to a weight no lower than its own, so the greedy scan for row `i`
/// can visit only the rows this index lists for its columns, in ascending order, and
/// pick the same row the full scan picks.
struct ColumnRows {
    /// The largest row weight whose scan the index serves.
    limit: usize,
    row_words: usize,
    masks: Vec<u64>,
    candidates: Vec<u64>,
}

impl ColumnRows {
    /// Build the index over `flat` when one round of full scans over the rows it narrows
    /// outweighs zeroing the masks and toggling every set bit, counted twice to cover the
    /// rows that improve later.
    ///
    /// A row narrows when gathering its candidates costs at most a quarter of a full scan
    /// and its expected overlaps, bounded by its weight times the total weight over the
    /// column count, stay under the rank: a candidate costs more to visit than a row of
    /// the contiguous scan. Weights only fall, so the limit stays safe for later rounds.
    fn build_if_worthwhile(flat: &[u64], weights: &[u32], words: usize) -> Option<Self> {
        let rank = weights.len();
        let row_words = rank.div_ceil(64);
        let scan = rank * words;
        let total: usize = weights.iter().map(|&w| w as usize).sum();
        let cost = 8 * total + 8 * words * row_words;
        let mut saved = 0;
        for &w in weights {
            let w = w as usize;
            if w != 0 && 4 * w * row_words <= scan && w * total <= 64 * scan {
                saved += scan;
                if saved >= cost {
                    break;
                }
            }
        }
        if saved < cost {
            return None;
        }
        #[cfg(test)]
        COLUMN_INDEX_BUILDS.with(|n| n.set(n.get() + 1));
        let mut index = Self {
            limit: (scan / (4 * row_words)).min(64 * scan / total),
            row_words,
            masks: vec![0u64; words * 64 * row_words],
            candidates: vec![0u64; row_words],
        };
        for (i, row) in flat.chunks_exact(words).enumerate() {
            index.toggle(row, i);
        }
        Some(index)
    }

    /// Flip row `i`'s membership in every column set in `diff`.
    #[inline]
    fn toggle(&mut self, diff: &[u64], i: usize) {
        let bit = 1u64 << (i % 64);
        let word = i / 64;
        for_each_set_bit(diff, |c| self.masks[c * self.row_words + word] ^= bit);
    }

    /// The rows sharing a column with `row`, as a bit set over rows.
    fn rows_overlapping(&mut self, row: &[u64]) -> &[u64] {
        #[cfg(test)]
        NARROWED_SCANS.with(|n| n.set(n.get() + 1));
        let Self {
            row_words,
            masks,
            candidates,
            ..
        } = self;
        candidates.fill(0);
        for_each_set_bit(row, |c| {
            let mask = &masks[c * *row_words..(c + 1) * *row_words];
            for (o, &m) in candidates.iter_mut().zip(mask) {
                *o |= m;
            }
        });
        candidates
    }
}

#[inline]
pub(crate) fn for_each_set_bit(words: &[u64], mut f: impl FnMut(usize)) {
    for (w, &word) in words.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            f(w * 64 + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
    }
}

#[inline]
pub(crate) fn measurement_tail_mask(num_measurements: usize) -> u64 {
    let tail = num_measurements % 64;
    if tail == 0 {
        u64::MAX
    } else {
        (1u64 << tail) - 1
    }
}

#[inline]
pub(crate) fn shot_tail_mask(num_shots: usize) -> u64 {
    let tail = num_shots % 64;
    if tail == 0 {
        u64::MAX
    } else {
        (1u64 << tail) - 1
    }
}

#[cfg(test)]
mod tests;
