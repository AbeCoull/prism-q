//! Tiled bit-reversal permutation for QFT chunks.

use super::*;

#[inline(always)]
pub(crate) fn reverse_low_bits(x: usize, bits: usize) -> usize {
    if bits == 0 {
        return 0;
    }
    x.reverse_bits() >> (usize::BITS as usize - bits)
}

/// Bits per side of the square tiles the bit reversal transposes: 32 rows of 32
/// amplitudes, so a tile pair takes 32 KiB.
const BITREV_TILE_BITS: usize = 5;

#[inline(always)]
fn bit_reverse_tile_row_offset(row_stride: usize, a: usize, tile: usize) -> usize {
    a * row_stride + (tile << BITREV_TILE_BITS)
}

/// Move tile `b` of a `bits`-bit state to tile `reverse(b)` and back, viewing an index
/// as `(a, b, c)` with `a` the high and `c` the low [`BITREV_TILE_BITS`] bits.
/// Amplitude `(a, b, c)` moves to `(rev(c), rev(b), rev(a))`, so every row read or
/// written is a contiguous run. Out of line, so its 32 KiB of tiles live only while a
/// task runs instead of in every frame of Rayon's recursive split.
///
/// # Safety
///
/// `state` must be valid for `1 << bits` amplitudes, `bits >= 2 * BITREV_TILE_BITS`,
/// and no other thread may access tile `b` or its reverse during the call.
#[inline(never)]
unsafe fn bit_reverse_tile_pair(state: *mut Complex64, bits: usize, b: usize) {
    const Q: usize = BITREV_TILE_BITS;
    const SIDE: usize = 1 << Q;
    let rb = reverse_low_bits(b, bits - 2 * Q);
    let row_stride = 1usize << (bits - Q);
    let rev: [usize; SIDE] = std::array::from_fn(|x| reverse_low_bits(x, Q));
    let mut tile_b = [Complex64::new(0.0, 0.0); SIDE * SIDE];
    let mut tile_rb = [Complex64::new(0.0, 0.0); SIDE * SIDE];
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        for a in 0..SIDE {
            std::ptr::copy_nonoverlapping(
                state.add(bit_reverse_tile_row_offset(row_stride, a, b)),
                tile_b.as_mut_ptr().add(a * SIDE),
                SIDE,
            );
            if rb != b {
                std::ptr::copy_nonoverlapping(
                    state.add(bit_reverse_tile_row_offset(row_stride, a, rb)),
                    tile_rb.as_mut_ptr().add(a * SIDE),
                    SIDE,
                );
            }
        }
        for a in 0..SIDE {
            let out_rb = state.add(bit_reverse_tile_row_offset(row_stride, a, rb));
            for c in 0..SIDE {
                *out_rb.add(c) = tile_b[rev[c] * SIDE + rev[a]];
            }
            if rb != b {
                let out_b = state.add(bit_reverse_tile_row_offset(row_stride, a, b));
                for c in 0..SIDE {
                    *out_b.add(c) = tile_rb[rev[c] * SIDE + rev[a]];
                }
            }
        }
    }
}

#[inline]
pub(super) fn apply_bit_reverse_permutation(state: &mut [Complex64], bits: usize) {
    let len = state.len();
    debug_assert_eq!(len, 1usize << bits);
    if len <= 2 {
        return;
    }
    if bits < 2 * BITREV_TILE_BITS {
        for i in 0..len {
            let j = reverse_low_bits(i, bits);
            if j > i {
                state.swap(i, j);
            }
        }
        return;
    }

    let middle = bits - 2 * BITREV_TILE_BITS;
    let owns_pair = move |&b: &usize| reverse_low_bits(b, middle) >= b;

    #[cfg(feature = "parallel")]
    if bits >= kernel_parallel_qubits() {
        let ptr = SendPtr(state.as_mut_ptr());
        (0..1usize << middle)
            .into_par_iter()
            .filter(owns_pair)
            .for_each(move |b| {
                // SAFETY: reversal of the middle bits is an involution, so the pairs
                // `{b, reverse(b)}` with `b <= reverse(b)` partition the tiles and each
                // task owns its pair. Tiles are disjoint sets of rows of the state.
                unsafe { bit_reverse_tile_pair(ptr.as_complex_ptr(), bits, b) }
            });
        return;
    }

    let ptr = state.as_mut_ptr();
    for b in (0..1usize << middle).filter(owns_pair) {
        // SAFETY: `ptr` spans the whole state, borrowed mutably for this loop alone.
        unsafe { bit_reverse_tile_pair(ptr, bits, b) }
    }
}

/// Reverse the low `bits` index bits within every `2^bits` chunk of `state`.
pub(super) fn apply_bit_reverse_chunks(state: &mut [Complex64], bits: usize) {
    #[cfg(test)]
    crate::backend::statevector::sweeps::tick();
    let chunk = 1usize << bits;
    if state.len() == chunk {
        apply_bit_reverse_permutation(state, bits);
        return;
    }
    #[cfg(feature = "parallel")]
    if state.len() >= 1usize << kernel_parallel_qubits() {
        state
            .par_chunks_mut(chunk.max(MIN_PAR_ELEMS))
            .for_each(|task| {
                for c in task.chunks_mut(chunk) {
                    apply_bit_reverse_permutation(c, bits);
                }
            });
        return;
    }
    for c in state.chunks_mut(chunk) {
        apply_bit_reverse_permutation(c, bits);
    }
}

#[cfg(kani)]
mod bit_reverse_index_proofs {
    use super::{BITREV_TILE_BITS, bit_reverse_tile_row_offset, reverse_low_bits};

    #[kani::proof]
    fn bit_reverse_tile_pair_indices_are_disjoint_and_in_bounds() {
        const Q: usize = BITREV_TILE_BITS;
        const SIDE: usize = 1 << Q;

        let bits: usize = kani::any();
        let max_bits = usize::BITS as usize - 4;
        kani::assume((2 * Q..=max_bits).contains(&bits));

        let middle = bits - 2 * Q;
        let num_tiles = 1usize << middle;
        let row_stride = 1usize << (bits - Q);
        let state_len = 1usize << bits;

        let b1: usize = kani::any();
        let b2: usize = kani::any();
        kani::assume(b1 < num_tiles && b2 < num_tiles);
        let rb1 = reverse_low_bits(b1, middle);
        let rb2 = reverse_low_bits(b2, middle);
        kani::assume(rb1 >= b1 && rb2 >= b2);

        // Middle-bit reversal is an involution on `0..num_tiles`.
        assert!(rb1 < num_tiles && rb2 < num_tiles);
        assert_eq!(reverse_low_bits(rb1, middle), b1);
        assert_eq!(reverse_low_bits(rb2, middle), b2);

        let a1: usize = kani::any();
        let c1: usize = kani::any();
        let a2: usize = kani::any();
        let c2: usize = kani::any();
        kani::assume(a1 < SIDE && c1 < SIDE && a2 < SIDE && c2 < SIDE);

        let use_rb1: bool = kani::any();
        let use_rb2: bool = kani::any();
        let t1 = if use_rb1 { rb1 } else { b1 };
        let t2 = if use_rb2 { rb2 } else { b2 };

        let row1 = bit_reverse_tile_row_offset(row_stride, a1, t1);
        let row2 = bit_reverse_tile_row_offset(row_stride, a2, t2);
        assert!(row1 + SIDE <= state_len);
        assert!(row2 + SIDE <= state_len);

        let idx1 = row1 + c1;
        let idx2 = row2 + c2;
        assert!(idx1 < state_len && idx2 < state_len);

        // Distinct scheduled tasks own disjoint tile pairs and disjoint indices.
        if b1 != b2 {
            assert_ne!(t1, t2);
            assert_ne!(idx1, idx2);
        } else if t1 != t2 || a1 != a2 || c1 != c2 {
            assert_ne!(idx1, idx2);
        }

        // Transpose write maps `(rev(c), b, rev(a))` to `(a, rb, c) = reverse(src)`.
        let src = bit_reverse_tile_row_offset(row_stride, reverse_low_bits(c1, Q), b1)
            + reverse_low_bits(a1, Q);
        let dst = bit_reverse_tile_row_offset(row_stride, a1, rb1) + c1;
        assert!(src < state_len && dst < state_len);
        assert_eq!(reverse_low_bits(src, bits), dst);
        assert_eq!(reverse_low_bits(dst, bits), src);
    }
}

#[cfg(test)]
mod bit_reverse_index_tests {
    use super::{BITREV_TILE_BITS, bit_reverse_tile_row_offset, reverse_low_bits};

    #[test]
    fn bit_reverse_tile_pairs_partition_all_indices_in_bounds() {
        const Q: usize = BITREV_TILE_BITS;
        const SIDE: usize = 1 << Q;

        for bits in [10usize, 11, 12, 13, 14] {
            let middle = bits - 2 * Q;
            let num_tiles = 1usize << middle;
            let row_stride = 1usize << (bits - Q);
            let state_len = 1usize << bits;
            let mut seen = vec![false; state_len];

            for b in 0..num_tiles {
                let rb = reverse_low_bits(b, middle);
                assert_eq!(reverse_low_bits(rb, middle), b);
                if rb < b {
                    continue;
                }
                let tiles = if rb == b { [b, b] } else { [b, rb] };
                let count = if rb == b { 1 } else { 2 };
                for &tile in &tiles[..count] {
                    for a in 0..SIDE {
                        let row = bit_reverse_tile_row_offset(row_stride, a, tile);
                        assert!(row + SIDE <= state_len);
                        for c in 0..SIDE {
                            let idx = row + c;
                            assert!(
                                !seen[idx],
                                "duplicate index {idx} at bits {bits}, b {b}, tile {tile}"
                            );
                            seen[idx] = true;
                        }
                    }
                }
                for a in 0..SIDE {
                    for c in 0..SIDE {
                        let src =
                            bit_reverse_tile_row_offset(row_stride, reverse_low_bits(c, Q), b)
                                + reverse_low_bits(a, Q);
                        let dst = bit_reverse_tile_row_offset(row_stride, a, rb) + c;
                        assert_eq!(reverse_low_bits(src, bits), dst);
                    }
                }
            }
            assert!(seen.iter().all(|&s| s), "missed index at bits {bits}");
        }
    }
}
