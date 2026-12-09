//! Group lookup tables, tiled XOR sweeps, Gray-code enumeration, and multinomial counts.

use std::sync::OnceLock;

use rand::Rng;
use rand_chacha::ChaCha8Rng;

use super::parity::SparseParity;
use super::rng::{Xoshiro256PlusPlus, binomial_sample};
use super::xor_words;

/// Rows in one flip table group, so one random byte selects a group's entry.
pub(crate) const LUT_GROUP_SIZE: usize = 8;
pub(super) const LUT_MIN_RANK: usize = 8;

/// Largest flip table built. Past it, sampling XORs the flip rows each random byte selects
/// straight from the rows, drawing the same bytes, so the shots do not change.
pub(super) const MAX_FLIP_LUT_BYTES: usize = 16 << 20;

/// Shot-major shots a sampler draws before it builds the flip table. Filling a group's
/// 256 entries costs about what 64 shots spend XORing its rows directly, and both draw the
/// same bytes, so the shots do not change.
pub(super) const MIN_SHOTS_FOR_FLIP_LUT: usize = 64;

pub(super) struct FlipLut {
    data: Vec<u64>,
    m_words: usize,
}

/// XOR table over `num_rows` rows of `m_words` words, `row(i)` giving row `i`. Entry `byte`
/// of group `g`, at word `((g << LUT_GROUP_SIZE) + byte) * m_words`, holds the XOR of the
/// rows of that group of [`LUT_GROUP_SIZE`] which the set bits of `byte` select.
pub(crate) fn build_xor_group_table<'a>(
    num_rows: usize,
    m_words: usize,
    row: impl Fn(usize) -> &'a [u64],
) -> Vec<u64> {
    let num_full_groups = num_rows / LUT_GROUP_SIZE;
    let remainder_size = num_rows % LUT_GROUP_SIZE;
    let total_groups = num_full_groups + usize::from(remainder_size > 0);
    let entries_per_group = 1 << LUT_GROUP_SIZE;

    let mut data = vec![0u64; total_groups * entries_per_group * m_words];

    for g in 0..total_groups {
        let group_start = g * LUT_GROUP_SIZE;
        let k = if g < num_full_groups {
            LUT_GROUP_SIZE
        } else {
            remainder_size
        };
        let lut_offset = g * entries_per_group * m_words;

        for byte in 1..(1usize << k) {
            let lowest = byte & byte.wrapping_neg();
            let src_row = row(group_start + lowest.trailing_zeros() as usize);
            let prev = byte ^ lowest;

            let dst_start = lut_offset + byte * m_words;
            let src_start = lut_offset + prev * m_words;

            for w in 0..m_words {
                data[dst_start + w] = data[src_start + w] ^ src_row[w];
            }
        }
    }
    data
}

impl FlipLut {
    pub(super) fn build(flip_rows: &[Vec<u64>], m_words: usize) -> Self {
        let data = build_xor_group_table(flip_rows.len(), m_words, |i| &flip_rows[i]);
        Self { data, m_words }
    }

    pub(super) fn table_bytes(rank: usize, m_words: usize) -> usize {
        rank.div_ceil(LUT_GROUP_SIZE) * (1 << LUT_GROUP_SIZE) * m_words * size_of::<u64>()
    }

    #[inline(always)]
    pub(super) fn lookup(&self, group: usize, byte: usize) -> &[u64] {
        let offset = (group * (1 << LUT_GROUP_SIZE) + byte) * self.m_words;
        &self.data[offset..offset + self.m_words]
    }
}

/// The flip rows in groups of `LUT_GROUP_SIZE`, each group XORed in by one random byte:
/// through the table when it fits `MAX_FLIP_LUT_BYTES`, else row by row.
#[derive(Clone, Copy)]
pub(super) struct FlipGroups<'a> {
    pub(super) table: Option<&'a FlipLut>,
    rows: &'a [Vec<u64>],
    num_full_groups: usize,
    remainder_size: usize,
}

impl<'a> FlipGroups<'a> {
    /// Build the table on the first call that needs it.
    pub(super) fn new(
        lut: &'a OnceLock<Option<FlipLut>>,
        rows: &'a [Vec<u64>],
        m_words: usize,
    ) -> Self {
        let table = lut.get_or_init(|| {
            (FlipLut::table_bytes(rows.len(), m_words) <= MAX_FLIP_LUT_BYTES)
                .then(|| FlipLut::build(rows, m_words))
        });
        Self {
            table: table.as_ref(),
            rows,
            num_full_groups: rows.len() / LUT_GROUP_SIZE,
            remainder_size: rows.len() % LUT_GROUP_SIZE,
        }
    }

    /// The table only if an earlier call built it, else the rows.
    pub(super) fn existing(lut: &'a OnceLock<Option<FlipLut>>, rows: &'a [Vec<u64>]) -> Self {
        Self {
            table: lut.get().and_then(Option::as_ref),
            rows,
            num_full_groups: rows.len() / LUT_GROUP_SIZE,
            remainder_size: rows.len() % LUT_GROUP_SIZE,
        }
    }

    pub(super) fn total_groups(&self) -> usize {
        self.num_full_groups + usize::from(self.remainder_size > 0)
    }

    #[inline(always)]
    pub(super) fn xor_into(&self, dst: &mut [u64], group: usize, byte: usize) {
        match self.table {
            Some(table) => xor_words(dst, table.lookup(group, byte)),
            None => self.xor_rows(dst, group, byte),
        }
    }

    #[inline(always)]
    pub(super) fn xor_rows(&self, dst: &mut [u64], group: usize, byte: usize) {
        let mut bits = byte;
        while bits != 0 {
            let row = group * LUT_GROUP_SIZE + bits.trailing_zeros() as usize;
            xor_words(dst, &self.rows[row]);
            bits &= bits - 1;
        }
    }
}

/// Draw one random byte per flip group of a single shot, a full `u64` for every eight
/// groups, and hand each group's byte to `xor`.
#[inline(always)]
pub(super) fn draw_flip_groups(
    rng: &mut ChaCha8Rng,
    lut: &FlipGroups<'_>,
    mut xor: impl FnMut(usize, usize),
) {
    let mut rand_buf = 0u64;
    let mut rand_pos = 8usize;
    for g in 0..lut.num_full_groups {
        if rand_pos >= 8 {
            rand_buf = rng.next_u64();
            rand_pos = 0;
        }
        let byte = (rand_buf & 0xFF) as usize;
        rand_buf >>= 8;
        rand_pos += 1;
        xor(g, byte);
    }
    if lut.remainder_size > 0 {
        if rand_pos >= 8 {
            rand_buf = rng.next_u64();
        }
        let mask = (1u64 << lut.remainder_size) - 1;
        xor(lut.num_full_groups, (rand_buf & mask) as usize);
    }
}

/// Write one random byte per flip group for each of the first `num_shots` shots of `buf`,
/// eight bytes per `next_u64` draw in order, then mask each shot's remainder group byte to
/// the rows that group holds.
#[inline]
pub(super) fn fill_group_bytes(
    buf: &mut [u8],
    num_shots: usize,
    lut: &FlipGroups<'_>,
    mut next_u64: impl FnMut() -> u64,
) {
    let bytes_per_shot = lut.total_groups();
    let total_bytes = num_shots * bytes_per_shot;
    let full_chunks = total_bytes / 8;
    let tail = full_chunks * 8;
    for i in 0..full_chunks {
        let r = next_u64();
        buf[i * 8..(i + 1) * 8].copy_from_slice(&r.to_le_bytes());
    }
    if tail < total_bytes {
        let r = next_u64();
        let bytes = r.to_le_bytes();
        buf[tail..total_bytes].copy_from_slice(&bytes[..total_bytes - tail]);
    }
    if lut.remainder_size > 0 {
        let remainder_mask = (1u8 << lut.remainder_size) - 1;
        let last_group = lut.num_full_groups;
        for s in 0..num_shots {
            buf[s * bytes_per_shot + last_group] &= remainder_mask;
        }
    }
}

/// XOR into `dst`, the shot-major rows of the shots from `first_shot` on, the flip groups
/// each shot's bytes in `rand_buf` select, every group over a tile of `max_batch` shots
/// before the next.
#[inline(always)]
pub(super) fn xor_tiles(
    dst: &mut [u64],
    first_shot: usize,
    rand_buf: &[u8],
    lut: &FlipGroups<'_>,
    m_words: usize,
    max_batch: usize,
) {
    let shots = dst.len() / m_words;
    let bytes_per_shot = lut.total_groups();
    for tile_start in (0..shots).step_by(max_batch) {
        let tile_end = (tile_start + max_batch).min(shots);
        for g in 0..bytes_per_shot {
            for s in tile_start..tile_end {
                let byte = rand_buf[(first_shot + s) * bytes_per_shot + g] as usize;
                let base = s * m_words;
                lut.xor_into(&mut dst[base..base + m_words], g, byte);
            }
        }
    }
}

/// The reference bits XOR the flip rows `key` selects, bit `j` of `key` choosing row `j`:
/// through `lut` a byte per flip group, else row by row.
#[inline]
pub(super) fn outcome_for_key(
    ref_bits: &[u64],
    lut: Option<FlipGroups<'_>>,
    flip_rows: &[Vec<u64>],
    key: usize,
) -> Vec<u64> {
    let mut outcome = ref_bits.to_vec();
    if let Some(lut) = lut {
        for g in 0..lut.total_groups() {
            let byte = (key >> (g * 8)) & 0xFF;
            lut.xor_into(&mut outcome, g, byte);
        }
    } else {
        for (j, row) in flip_rows.iter().enumerate() {
            if (key >> j) & 1 != 0 {
                xor_words(&mut outcome, row);
            }
        }
    }
    outcome
}

/// Split `total_shots` over `num_outcomes` equally likely keys with one binomial draw per
/// key in key order, stopping once no shots remain, and hand each drawn key its count.
#[inline]
pub(super) fn for_each_multinomial_count(
    rng: &mut Xoshiro256PlusPlus,
    total_shots: usize,
    num_outcomes: usize,
    mut f: impl FnMut(usize, usize),
) {
    let mut remaining = total_shots;
    for key in 0..num_outcomes {
        if remaining == 0 {
            break;
        }
        let outcomes_left = num_outcomes - key;
        let count = if outcomes_left == 1 {
            remaining
        } else {
            binomial_sample(rng, remaining, 1.0 / outcomes_left as f64)
        };
        f(key, count);
        remaining -= count;
    }
}

pub(super) fn gray_code_exact_counts(
    sparse: &SparseParity,
    rank: usize,
    ref_bits: &[u64],
    num_measurements: usize,
) -> std::collections::HashMap<Vec<u64>, u64> {
    use std::collections::HashMap;

    let m_words = num_measurements.div_ceil(64);
    let mut meas_vec = ref_bits[..m_words].to_vec();
    let total: u64 = 1u64 << rank;

    let mut col_words: Vec<Vec<u64>> = Vec::with_capacity(rank);
    for col in 0..rank {
        let mut cw = vec![0u64; m_words];
        for m in 0..num_measurements {
            let start = sparse.row_offsets[m] as usize;
            let end = sparse.row_offsets[m + 1] as usize;
            for &c in &sparse.col_indices[start..end] {
                if c as usize == col {
                    cw[m / 64] |= 1u64 << (m % 64);
                }
            }
        }
        col_words.push(cw);
    }

    let mut counts: HashMap<Vec<u64>, u64> = HashMap::new();
    *counts.entry(meas_vec.clone()).or_insert(0) += 1;

    for step in 1..total {
        let bit_to_flip = step.trailing_zeros() as usize;
        let col = &col_words[bit_to_flip];
        for (mw, cw) in meas_vec.iter_mut().zip(col.iter()) {
            *mw ^= cw;
        }
        *counts.entry(meas_vec.clone()).or_insert(0) += 1;
    }

    counts
}

pub(super) const MAX_RANK_FOR_GRAY_CODE: usize = 25;
pub(super) const MAX_RANK_FOR_MULTINOMIAL: usize = 22;
pub(super) const MIN_SHOTS_PER_OUTCOME_MULTINOMIAL: usize = 8;
/// Outcome count (`1 << rank`) from which multinomial counts build outcomes on the pool.
/// The binomial draws stay serial in key order, so counts do not depend on the pool size.
#[cfg(feature = "parallel")]
pub(super) const MIN_KEYS_FOR_PAR_MULTINOMIAL: usize = 1 << 13;
pub(super) const MAX_RANK_FOR_RANK_SPACE: usize = 20;
pub(super) const MIN_SHOTS_PER_OUTCOME: usize = 4;
pub(super) const MAX_LUT_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// Whether `shots` uniform draws over the `2^rank` outcomes are expected to repeat less
/// than half a time (`shots^2 <= 2^rank`), so a count can skip the typed map.
pub(super) fn shots_mostly_distinct(rank: usize, shots: usize) -> bool {
    rank >= 128 || (shots as u128).saturating_mul(shots as u128) <= 1u128 << rank
}
