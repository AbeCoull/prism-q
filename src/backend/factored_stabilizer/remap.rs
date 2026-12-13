//! Bit-run remapping and uniform-shift row copies for cluster merges and splits.

use smallvec::SmallVec;

/// Stretches of local qubits that keep their spacing in the merged order, as
/// `(start, len, shift)`: local bits `start..start + len` land at `start + shift`.
/// Merged qubit lists are sorted, so a run only breaks where the other
/// cluster's qubits interleave, and a run count near the smaller cluster's
/// width is the norm.
pub(super) fn position_runs(positions: &[usize]) -> SmallVec<[(usize, usize, usize); 8]> {
    let mut runs = SmallVec::new();
    let mut start = 0;
    while start < positions.len() {
        let shift = positions[start] - start;
        let mut end = start + 1;
        while end < positions.len() && positions[end] - end == shift {
            end += 1;
        }
        runs.push((start, end - start, shift));
        start = end;
    }
    runs
}

/// OR bits `start..start + len` of `src` into `dst` at `start + shift`, a word
/// at a time. Every moved bit must fit in `dst`.
pub(super) fn or_shifted_bits(
    src: &[u64],
    start: usize,
    len: usize,
    shift: usize,
    dst: &mut [u64],
) {
    let end = start + len;
    let (dw_off, sh) = (shift / 64, shift % 64);
    let mut bit = start;
    while bit < end {
        let w = bit / 64;
        let lo = bit % 64;
        let hi = (end - w * 64).min(64);
        let chunk = src[w] & ((u64::MAX >> (64 - (hi - lo))) << lo);
        let dw = w + dw_off;
        dst[dw] |= chunk << sh;
        if sh != 0 {
            let spill = chunk >> (64 - sh);
            if spill != 0 {
                dst[dw + 1] |= spill;
            }
        }
        bit = w * 64 + hi;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn remap_row(
    src_xz: &[u64],
    src_stride: usize,
    src_row: usize,
    runs: &[(usize, usize, usize)],
    src_nw: usize,
    dst_xz: &mut [u64],
    dst_stride: usize,
    dst_row: usize,
    dst_nw: usize,
) {
    let src_base = src_row * src_stride;
    let dst_base = dst_row * dst_stride;
    let (src_x, src_z) = src_xz[src_base..src_base + 2 * src_nw].split_at(src_nw);
    let (dst_x, dst_z) = dst_xz[dst_base..dst_base + 2 * dst_nw].split_at_mut(dst_nw);
    for &(start, len, shift) in runs {
        or_shifted_bits(src_x, start, len, shift, dst_x);
        or_shifted_bits(src_z, start, len, shift, dst_z);
    }
}

/// Maximal stretches of consecutive values in sorted `positions`, as
/// `(start, len, to)`: values `start..start + len` sit at indices `to..to + len`.
pub(super) fn consecutive_runs(positions: &[usize]) -> SmallVec<[(usize, usize, usize); 8]> {
    let mut runs = SmallVec::new();
    let mut to = 0;
    while to < positions.len() {
        let start = positions[to];
        let mut len = 1;
        while to + len < positions.len() && positions[to + len] == start + len {
            len += 1;
        }
        runs.push((start, len, to));
        to += len;
    }
    runs
}

/// OR bits `start..start + len` of `src` into `dst` at `to..to + len`, one
/// destination word at a time.
pub(super) fn or_bit_run(src: &[u64], start: usize, len: usize, dst: &mut [u64], to: usize) {
    let mut done = 0;
    while done < len {
        let at = to + done;
        let take = (64 - at % 64).min(len - done);
        let from = start + done;
        let (w, off) = (from / 64, from % 64);
        let mut chunk = src[w] >> off;
        if off + take > 64 {
            chunk |= src[w + 1] << (64 - off);
        }
        chunk &= u64::MAX >> (64 - take);
        dst[at / 64] |= chunk << (at % 64);
        done += take;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn copy_rows_zero_shift(
    src_xz: &[u64],
    src_stride: usize,
    src_nw: usize,
    src_row_start: usize,
    row_count: usize,
    dst_xz: &mut [u64],
    dst_stride: usize,
    dst_nw: usize,
    dst_row_start: usize,
) {
    if src_nw == dst_nw {
        let len = row_count * src_stride;
        let src_off = src_row_start * src_stride;
        let dst_off = dst_row_start * dst_stride;
        dst_xz[dst_off..dst_off + len].copy_from_slice(&src_xz[src_off..src_off + len]);
        return;
    }
    for r in 0..row_count {
        let sb = (src_row_start + r) * src_stride;
        let db = (dst_row_start + r) * dst_stride;
        dst_xz[db..db + src_nw].copy_from_slice(&src_xz[sb..sb + src_nw]);
        dst_xz[db + dst_nw..db + dst_nw + src_nw]
            .copy_from_slice(&src_xz[sb + src_nw..sb + 2 * src_nw]);
    }
}

#[inline(always)]
fn copy_shifted_words(src_half: &[u64], dst_half: &mut [u64], shift: usize) {
    let dw_off = shift / 64;
    let sh = shift % 64;
    if sh == 0 {
        dst_half[dw_off..dw_off + src_half.len()].copy_from_slice(src_half);
        return;
    }
    let rsh = 64 - sh;
    let mut carry = 0u64;
    for (i, &w) in src_half.iter().enumerate() {
        dst_half[dw_off + i] |= (w << sh) | carry;
        carry = w >> rsh;
    }
    if carry != 0 {
        dst_half[dw_off + src_half.len()] |= carry;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn copy_rows_uniform_shift(
    src_xz: &[u64],
    src_stride: usize,
    src_nw: usize,
    src_row_start: usize,
    row_count: usize,
    shift: usize,
    dst_xz: &mut [u64],
    dst_stride: usize,
    dst_nw: usize,
    dst_row_start: usize,
) {
    for r in 0..row_count {
        let sb = (src_row_start + r) * src_stride;
        let db = (dst_row_start + r) * dst_stride;
        let (src_x, src_z) = src_xz[sb..sb + 2 * src_nw].split_at(src_nw);
        let (dst_x, dst_z) = dst_xz[db..db + 2 * dst_nw].split_at_mut(dst_nw);
        copy_shifted_words(src_x, dst_x, shift);
        copy_shifted_words(src_z, dst_z, shift);
    }
}
