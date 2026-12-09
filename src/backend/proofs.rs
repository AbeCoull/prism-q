//! Kani proofs and exhaustive unit tests for backend bit-index and sample helpers.

// Inputs whose image keeps every bit: the top bit of `val` is clear and `bit_pos + 1` is
// still a valid shift.
#[cfg(kani)]
mod insert_zero_bit_proofs {
    use super::super::insert_zero_bit;

    const BITS: usize = usize::BITS as usize;

    fn any_in_range() -> (usize, usize) {
        let val: usize = kani::any();
        let bit_pos: usize = kani::any();
        kani::assume(bit_pos < BITS - 1);
        kani::assume(val >> (BITS - 1) == 0);
        (val, bit_pos)
    }

    #[kani::proof]
    fn insert_zero_bit_clears_the_bit_and_removes_back() {
        let (val, bit_pos) = any_in_range();
        let out = insert_zero_bit(val, bit_pos);
        assert_eq!((out >> bit_pos) & 1, 0);
        let low = (1usize << bit_pos) - 1;
        assert_eq!((out & low) | ((out >> (bit_pos + 1)) << bit_pos), val);
    }

    #[kani::proof]
    fn insert_zero_bit_is_strictly_monotone() {
        let (a, bit_pos) = any_in_range();
        let b: usize = kani::any();
        kani::assume(b >> (BITS - 1) == 0);
        kani::assume(a < b);
        assert!(insert_zero_bit(a, bit_pos) < insert_zero_bit(b, bit_pos));
    }
}

#[cfg(kani)]
mod basis_samples_proofs {
    use super::super::BasisSamples;

    #[kani::proof]
    fn basis_samples_bit_index_in_bounds_and_disjoint() {
        let num_shots: usize = kani::any();
        let num_qubits: usize = kani::any();
        kani::assume((1..=256).contains(&num_shots));
        kani::assume((1..=256).contains(&num_qubits));

        let words_per_shot = num_qubits.div_ceil(64).max(1);
        let total_words = num_shots * words_per_shot;

        let s1: usize = kani::any();
        let s2: usize = kani::any();
        let q1: usize = kani::any();
        let q2: usize = kani::any();
        kani::assume(s1 < num_shots && s2 < num_shots);
        kani::assume(q1 < num_qubits && q2 < num_qubits);

        let w1 = s1 * words_per_shot + q1 / 64;
        let b1 = q1 % 64;
        let w2 = s2 * words_per_shot + q2 / 64;
        let b2 = q2 % 64;

        assert!(w1 < total_words && w2 < total_words);
        assert!(b1 < 64 && b2 < 64);
        assert_eq!((w1, b1) == (w2, b2), (s1, q1) == (s2, q2));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn basis_samples_set_bit_roundtrip() {
        let num_shots: usize = kani::any();
        let num_qubits: usize = kani::any();
        kani::assume((1..=2).contains(&num_shots));
        kani::assume((1..=130).contains(&num_qubits));

        let s1: usize = kani::any();
        let s2: usize = kani::any();
        let q1: usize = kani::any();
        let q2: usize = kani::any();
        kani::assume(s1 < num_shots && s2 < num_shots);
        kani::assume(q1 < num_qubits && q2 < num_qubits);

        let mut samples = BasisSamples::new(num_shots, num_qubits);
        samples.set(s1, q1);
        assert!(samples.bit(s1, q1));
        assert_eq!(samples.bit(s2, q2), (s1, q1) == (s2, q2));
    }
}

// Rust mirrors of the CUDA device index helpers in `src/gpu/kernels/dense.cu`
// (`expand_2q`, `insert_zero_bits`, and `apply_multi_1q_tiled`'s pair map).
// Lives outside `src/gpu/` so `cargo kani --no-default-features` proves it
// without CUDA.
#[cfg(any(kani, test))]
mod gpu_index_proofs {
    use super::super::insert_zero_bit;

    /// Mirror of `expand_2q` in `src/gpu/kernels/dense.cu`.
    fn gpu_expand_2q(k: u64, q0: u32, q1: u32) -> u64 {
        let lo_q = q0.min(q1);
        let hi_q = q0.max(q1);
        let lo_mask = (1u64 << lo_q) - 1;
        let lo = k & lo_mask;
        let mid_hi = (k >> lo_q) << 1;
        let base = (mid_hi << lo_q) | lo;
        let hi_mask = (1u64 << hi_q) - 1;
        let low = base & hi_mask;
        let high = base >> hi_q;
        (high << (hi_q + 1)) | low
    }

    /// Mirror of `insert_zero_bits` in `src/gpu/kernels/dense.cu`.
    fn gpu_insert_zero_bits(mut idx: u64, sorted: &[u32]) -> u64 {
        for &bit in sorted {
            let mask_lo = (1u64 << bit) - 1;
            let lo = idx & mask_lo;
            let hi = idx >> bit;
            idx = (hi << (bit + 1)) | lo;
        }
        idx
    }

    /// Mirror of the tiled 1q pair index in `apply_multi_1q_tiled` (`src/gpu/kernels/dense.cu`).
    fn gpu_tiled_1q_pair(k: u32, t: u32) -> (u32, u32) {
        let mask = (1u32 << t) - 1;
        let i0 = ((k & !mask) << 1) | (k & mask);
        let i1 = i0 | (1u32 << t);
        (i0, i1)
    }

    #[cfg(kani)]
    #[kani::proof]
    fn gpu_expand_2q_matches_chained_insert_zero_bit() {
        let n: u32 = kani::any();
        kani::assume((2..=60).contains(&n));
        let q0: u32 = kani::any();
        let q1: u32 = kani::any();
        kani::assume(q0 < n && q1 < n && q0 != q1);

        let pairs = 1u64 << (n - 2);
        let k1: u64 = kani::any();
        let k2: u64 = kani::any();
        kani::assume(k1 < pairs && k2 < pairs);

        let idx1 = gpu_expand_2q(k1, q0, q1);
        let idx2 = gpu_expand_2q(k2, q0, q1);
        let lo = q0.min(q1) as usize;
        let hi = q0.max(q1) as usize;
        let chained = insert_zero_bit(insert_zero_bit(k1 as usize, lo), hi) as u64;

        assert_eq!(idx1, chained);
        assert_eq!((idx1 >> q0) & 1, 0);
        assert_eq!((idx1 >> q1) & 1, 0);
        let b0 = 1u64 << q0;
        let b1 = 1u64 << q1;
        assert!((idx1 | b0 | b1) < (1u64 << n));
        assert_eq!(idx1 == idx2, k1 == k2);
    }

    #[cfg(kani)]
    fn remove_zero_bit_u64(val: u64, bit: u32) -> u64 {
        let mask = (1u64 << bit) - 1;
        (val & mask) | ((val >> (bit + 1)) << bit)
    }

    #[cfg(kani)]
    fn prove_gpu_insert_zero_bits<const K: usize>() {
        let n: u32 = kani::any();
        kani::assume((K as u32) <= n && n <= 60);

        let mut sorted = [0u32; K];
        let mut mask = 0u64;
        for i in 0..K {
            sorted[i] = kani::any();
            kani::assume(sorted[i] < n);
            if i > 0 {
                kani::assume(sorted[i - 1] < sorted[i]);
            }
            mask |= 1u64 << sorted[i];
        }

        let iters = 1u64 << (n - K as u32);
        let k: u64 = kani::any();
        kani::assume(k < iters);

        let idx = gpu_insert_zero_bits(k, &sorted);
        let mut chained = k as usize;
        for &bit in &sorted {
            chained = insert_zero_bit(chained, bit as usize);
        }

        assert_eq!(idx, chained as u64);
        assert_eq!(idx & mask, 0);
        assert!((idx | mask) < (1u64 << n));

        // Exact left inverse proves injectivity across all thread indices `k`.
        let mut recovered = idx;
        for i in (0..K).rev() {
            recovered = remove_zero_bit_u64(recovered, sorted[i]);
        }
        assert_eq!(recovered, k);
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(3)]
    fn gpu_insert_zero_bits_k1() {
        prove_gpu_insert_zero_bits::<1>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(4)]
    fn gpu_insert_zero_bits_k2() {
        prove_gpu_insert_zero_bits::<2>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(5)]
    fn gpu_insert_zero_bits_k3() {
        prove_gpu_insert_zero_bits::<3>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(6)]
    fn gpu_insert_zero_bits_k4() {
        prove_gpu_insert_zero_bits::<4>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(7)]
    fn gpu_insert_zero_bits_k5() {
        prove_gpu_insert_zero_bits::<5>();
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::unwind(7)]
    fn gpu_insert_zero_bits_k5_ozaki_pad_and_offset() {
        let n: u32 = kani::any();
        kani::assume((5..=60).contains(&n));
        let mut mask: u64 = 0;
        for _ in 0..5 {
            let bit: u32 = kani::any();
            kani::assume(bit < n);
            mask |= 1u64 << bit;
        }
        let orig = mask;
        let mut padded = mask;
        for q in 0..5 {
            if padded.count_ones() == 5 {
                break;
            }
            padded |= 1u64 << q;
        }
        assert_eq!(padded.count_ones(), 5);
        assert_eq!(padded & orig, orig);

        let mut qs = [0u32; 5];
        let mut m = padded;
        for slot in &mut qs {
            let q = m.trailing_zeros();
            assert!(q < n);
            *slot = q;
            m &= m - 1;
        }
        for i in 1..5 {
            assert!(qs[i - 1] < qs[i]);
        }

        let groups = 1u64 << (n - 5);
        let g: u64 = kani::any();
        let k1: u32 = kani::any();
        let k2: u32 = kani::any();
        kani::assume(g < groups && k1 < 32 && k2 < 32);

        let base = gpu_insert_zero_bits(g, &qs);
        let mut off1 = 0u64;
        let mut off2 = 0u64;
        for i in 0..5 {
            if ((k1 >> i) & 1) != 0 {
                off1 |= 1u64 << qs[i];
            }
            if ((k2 >> i) & 1) != 0 {
                off2 |= 1u64 << qs[i];
            }
        }
        let idx1 = base | off1;
        let idx2 = base | off2;
        assert!(idx1 < (1u64 << n) && idx2 < (1u64 << n));
        assert_eq!(idx1 == idx2, k1 == k2);
    }

    #[cfg(kani)]
    #[kani::proof]
    fn gpu_tiled_1q_pair_partitions_tile() {
        let tile_bits: u32 = kani::any();
        kani::assume((1..=12).contains(&tile_bits));
        let t: u32 = kani::any();
        kani::assume(t < tile_bits);

        let half = 1u32 << (tile_bits - 1);
        let k1: u32 = kani::any();
        let k2: u32 = kani::any();
        kani::assume(k1 < half && k2 < half);

        let (i0, i1) = gpu_tiled_1q_pair(k1, t);
        let (j0, j1) = gpu_tiled_1q_pair(k2, t);
        let tile_size = 1u32 << tile_bits;

        assert_eq!(i0, insert_zero_bit(k1 as usize, t as usize) as u32);
        assert!(i0 < i1 && i1 < tile_size);
        assert_eq!((i0 >> t) & 1, 0);
        assert_eq!((i1 >> t) & 1, 1);
        if k1 != k2 {
            assert_ne!(i0, j0);
            assert_ne!(i0, j1);
            assert_ne!(i1, j0);
            assert_ne!(i1, j1);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn gpu_expand_2q_is_exhaustive_bijection() {
            for n in 2u32..=6 {
                let dim = 1usize << n;
                let pairs = 1u64 << (n - 2);
                for q0 in 0..n {
                    for q1 in 0..n {
                        if q0 == q1 {
                            continue;
                        }
                        let mut seen = vec![false; dim];
                        for k in 0..pairs {
                            let idx = gpu_expand_2q(k, q0, q1);
                            let chained = insert_zero_bit(
                                insert_zero_bit(k as usize, q0.min(q1) as usize),
                                q0.max(q1) as usize,
                            ) as u64;
                            assert_eq!(idx, chained);
                            for c in [
                                idx,
                                idx | (1u64 << q0),
                                idx | (1u64 << q1),
                                idx | (1u64 << q0) | (1u64 << q1),
                            ] {
                                let ci = c as usize;
                                assert!(ci < dim);
                                assert!(!seen[ci]);
                                seen[ci] = true;
                            }
                        }
                        assert!(seen.iter().all(|&s| s));
                    }
                }
            }
        }

        #[test]
        fn gpu_insert_zero_bits_matches_chained_up_to_5_bits() {
            for n in 1u32..=6 {
                for mask in 1u32..(1u32 << n) {
                    if mask.count_ones() > 5 {
                        continue;
                    }
                    let sorted: Vec<u32> = (0..n).filter(|&b| (mask >> b) & 1 == 1).collect();
                    let count = sorted.len() as u32;
                    let iters = 1u64 << (n - count);
                    for k in 0..iters {
                        let got = gpu_insert_zero_bits(k, &sorted);
                        let expected = sorted
                            .iter()
                            .fold(k as usize, |acc, &b| insert_zero_bit(acc, b as usize))
                            as u64;
                        assert_eq!(got, expected);
                        assert_eq!(got & u64::from(mask), 0);
                        assert!((got | u64::from(mask)) < (1u64 << n));
                    }
                }
            }
        }

        #[test]
        fn gpu_tiled_1q_pair_partitions_every_tile_width() {
            for tile_bits in 1u32..=11 {
                let tile_size = 1usize << tile_bits;
                let half = 1u32 << (tile_bits - 1);
                for t in 0..tile_bits {
                    let mut seen = vec![false; tile_size];
                    for k in 0..half {
                        let (i0, i1) = gpu_tiled_1q_pair(k, t);
                        assert!(i0 < i1 && (i1 as usize) < tile_size);
                        assert!(!seen[i0 as usize] && !seen[i1 as usize]);
                        seen[i0 as usize] = true;
                        seen[i1 as usize] = true;
                    }
                    assert!(seen.iter().all(|&s| s));
                }
            }
        }
    }
}
