//! Kani proofs and exhaustive small-width tests for dense-unitary gather indexing
//! (`unitary_offsets`, `sorted_unitary_targets`, and `insert_zero_bit` base expansion).

use super::{MAX_UNITARY_QUBITS, sorted_unitary_targets, unitary_offsets};
use crate::backend::insert_zero_bit;

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_targets() -> (usize, usize, [usize; MAX_UNITARY_QUBITS], usize) {
        let k: usize = kani::any();
        kani::assume((1..=MAX_UNITARY_QUBITS).contains(&k));
        let n: usize = kani::any();
        kani::assume(k <= n && n <= 60);

        let mut targets = [0usize; MAX_UNITARY_QUBITS];
        let mut target_mask = 0usize;
        let mut i = 0;
        while i < k {
            let t: usize = kani::any();
            kani::assume(t < n);
            let bit = 1usize << t;
            kani::assume((target_mask & bit) == 0);
            target_mask |= bit;
            targets[i] = t;
            i += 1;
        }
        (k, n, targets, target_mask)
    }

    #[kani::proof]
    fn unitary_offsets_are_distinct_and_in_bounds() {
        let (k, n, targets, target_mask) = any_targets();
        let offsets = unitary_offsets(&targets[..k]);
        let dim = 1usize << k;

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

        let mut i = 0;
        while i < k {
            assert_eq!((o1 >> targets[i]) & 1, (m1 >> (k - 1 - i)) & 1);
            i += 1;
        }
    }

    #[kani::proof]
    fn unitary_base_plus_offsets_disjoint_and_in_bounds() {
        let (k, n, targets, target_mask) = any_targets();
        let offsets = unitary_offsets(&targets[..k]);
        let sorted = sorted_unitary_targets(&targets[..k]);

        let mut s = 0;
        while s + 1 < k {
            assert!(sorted[s] < sorted[s + 1]);
            s += 1;
        }
        assert!(sorted[k - 1] < n);

        let num_bases = 1usize << (n - k);
        let dim = 1usize << k;
        let i1: usize = kani::any();
        let i2: usize = kani::any();
        let m1: usize = kani::any();
        let m2: usize = kani::any();
        kani::assume(i1 < num_bases && i2 < num_bases);
        kani::assume(m1 < dim && m2 < dim);

        let mut base1 = i1;
        let mut base2 = i2;
        let mut j = 0;
        while j < k {
            base1 = insert_zero_bit(base1, sorted[j]);
            base2 = insert_zero_bit(base2, sorted[j]);
            j += 1;
        }

        assert_eq!(base1 & target_mask, 0);
        assert_eq!(base2 & target_mask, 0);

        let idx1 = base1 + offsets[m1];
        let idx2 = base2 + offsets[m2];
        assert_eq!(idx1, base1 | offsets[m1]);
        assert_eq!(idx2, base2 | offsets[m2]);
        assert!(idx1 < (1usize << n));
        assert!(idx2 < (1usize << n));
        assert_eq!(idx1 == idx2, i1 == i2 && m1 == m2);
    }
}

#[cfg(test)]
mod tests {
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
