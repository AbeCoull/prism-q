//! Kani proofs and exhaustive small-width tests for dense-unitary gather indexing
//! (`unitary_offsets`, `sorted_unitary_targets`, and `insert_zero_bit` base expansion).

use super::{sorted_unitary_targets, unitary_offsets};
use crate::backend::insert_zero_bit;

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn remove_zero_bit(val: usize, bit: usize) -> usize {
        let mask = (1usize << bit) - 1;
        (val & mask) | ((val >> (bit + 1)) << bit)
    }

    fn any_targets<const K: usize>() -> (usize, [usize; K], usize) {
        let n: usize = kani::any();
        kani::assume(K <= n && n <= 60);

        let mut targets = [0usize; K];
        let mut target_mask = 0usize;
        for slot in &mut targets {
            let t: usize = kani::any();
            kani::assume(t < n);
            let bit = 1usize << t;
            kani::assume((target_mask & bit) == 0);
            target_mask |= bit;
            *slot = t;
        }
        (n, targets, target_mask)
    }

    fn prove_unitary_offsets<const K: usize>() {
        let (n, targets, target_mask) = any_targets::<K>();
        let offsets = unitary_offsets(&targets);
        let dim = 1usize << K;

        let m1: usize = kani::any();
        let m2: usize = kani::any();
        kani::assume(m1 < dim && m2 < dim);

        let o1 = offsets[m1];
        let o2 = offsets[m2];
        assert!(o1 < (1usize << n));
        assert!(o2 < (1usize << n));
        assert_eq!(o1 & !target_mask, 0);
        assert_eq!(o2 & !target_mask, 0);
        assert_eq!(o1 == o2, m1 == m2);

        for (i, &t) in targets.iter().enumerate() {
            assert_eq!((o1 >> t) & 1, (m1 >> (K - 1 - i)) & 1);
        }
    }

    fn prove_unitary_base_plus_offsets<const K: usize>() {
        let (n, targets, target_mask) = any_targets::<K>();
        let offsets = unitary_offsets(&targets);
        let sorted = sorted_unitary_targets(&targets);

        let mut sorted_mask = 0usize;
        for s in 0..K {
            assert!(sorted[s] < n);
            if s + 1 < K {
                assert!(sorted[s] < sorted[s + 1]);
            }
            sorted_mask |= 1usize << sorted[s];
        }
        assert_eq!(sorted_mask, target_mask);

        let num_bases = 1usize << (n - K);
        let dim = 1usize << K;
        let i: usize = kani::any();
        let m: usize = kani::any();
        kani::assume(i < num_bases && m < dim);

        let mut base = i;
        for &q in &sorted[..K] {
            base = insert_zero_bit(base, q);
        }
        assert_eq!(base & target_mask, 0);

        let off = offsets[m];
        let idx = base + off;
        assert_eq!(idx, base | off);
        assert!(idx < (1usize << n));

        // Exact left inverse of `(i, m) -> base(i) + offsets[m]` proves every
        // `(base, offset)` pair addresses a distinct amplitude.
        let mut recovered_m = 0usize;
        for (pos, &t) in targets.iter().enumerate() {
            recovered_m |= ((idx >> t) & 1) << (K - 1 - pos);
        }
        assert_eq!(recovered_m, m);

        let mut recovered_i = idx & !target_mask;
        for s in (0..K).rev() {
            recovered_i = remove_zero_bit(recovered_i, sorted[s]);
        }
        assert_eq!(recovered_i, i);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn unitary_offsets_k1() {
        prove_unitary_offsets::<1>();
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn unitary_offsets_k2() {
        prove_unitary_offsets::<2>();
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn unitary_offsets_k3() {
        prove_unitary_offsets::<3>();
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn unitary_offsets_k4() {
        prove_unitary_offsets::<4>();
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn unitary_base_plus_offsets_k1() {
        prove_unitary_base_plus_offsets::<1>();
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn unitary_base_plus_offsets_k2() {
        prove_unitary_base_plus_offsets::<2>();
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn unitary_base_plus_offsets_k3() {
        prove_unitary_base_plus_offsets::<3>();
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn unitary_base_plus_offsets_k4() {
        prove_unitary_base_plus_offsets::<4>();
    }
}

#[cfg(test)]
mod tests {
    use super::super::MAX_UNITARY_QUBITS;
    use super::*;

    fn visit_permutations(n: usize, k: usize, cur: &mut Vec<usize>, f: &mut impl FnMut(&[usize])) {
        if cur.len() == k {
            f(cur);
            return;
        }
        for q in 0..n {
            if !cur.contains(&q) {
                cur.push(q);
                visit_permutations(n, k, cur, f);
                cur.pop();
            }
        }
    }

    #[test]
    fn unitary_offsets_exhaustive_bijection_through_4q() {
        for k in 1..=MAX_UNITARY_QUBITS {
            for n in k..=(k + 2).min(6) {
                let dim = 1usize << k;
                let state_len = 1usize << n;
                let num_bases = state_len >> k;
                let mut cur = Vec::with_capacity(k);
                visit_permutations(n, k, &mut cur, &mut |targets| {
                    let offsets = unitary_offsets(targets);
                    let sorted = sorted_unitary_targets(targets);
                    assert!(sorted[..k].windows(2).all(|w| w[0] < w[1]));

                    let mut target_mask = 0usize;
                    for &t in targets {
                        target_mask |= 1usize << t;
                    }
                    let mut seen = vec![false; state_len];
                    for i in 0..num_bases {
                        let mut base = i;
                        for &q in &sorted[..k] {
                            base = insert_zero_bit(base, q);
                        }
                        assert_eq!(base & target_mask, 0);
                        for (m, &off) in offsets[..dim].iter().enumerate() {
                            assert_eq!(off & !target_mask, 0);
                            for (pos, &t) in targets.iter().enumerate() {
                                assert_eq!((off >> t) & 1, (m >> (k - 1 - pos)) & 1);
                            }
                            let idx = base + off;
                            assert!(idx < state_len);
                            assert!(!seen[idx], "duplicate index {idx} for targets={targets:?}");
                            seen[idx] = true;
                        }
                    }
                    assert!(seen.iter().all(|&s| s));
                });
            }
        }
    }
}
