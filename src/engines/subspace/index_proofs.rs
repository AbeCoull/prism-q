//! Kani proofs and unit tests for U(1) subspace combinadic ranking and pair tables.

use super::kernels::{
    CombinadicTable, binom_u128, build_insert_pairs, build_pair_table, build_remove_pairs,
    generate_masks,
};

fn check_binom_identities(n: usize, k: usize) {
    let c = binom_u128(n, k).expect("binomial coefficient fits in u128");
    let sym = binom_u128(n, n - k).expect("symmetric coefficient fits in u128");
    assert_eq!(c, sym);
    if k == 0 || k == n {
        assert_eq!(c, 1);
    } else {
        let left = binom_u128(n - 1, k - 1).expect("left Pascal term");
        let right = binom_u128(n - 1, k).expect("right Pascal term");
        assert_eq!(c, left + right);
    }
}

fn check_combinadic_bijection(m: usize, k: usize) {
    let table = CombinadicTable::new(m, k);
    let masks = generate_masks(m, k);
    let expected = binom_u128(m, k).unwrap() as usize;
    assert_eq!(masks.len(), expected);
    assert_eq!(table.choose(m, k), expected);

    let limit = 1u32 << m;
    for (idx, &mask) in masks.iter().enumerate() {
        assert!(mask < limit);
        assert_eq!(mask.count_ones() as usize, k);
        assert_eq!(table.rank(mask, k), idx);
        if idx > 0 {
            assert!(masks[idx - 1] < mask);
        }
    }
}

fn check_pair_table_distinct_in_bounds(m: usize, k: usize, p: usize, q: usize) {
    assert!(p != q && p < m && q < m);
    let table = CombinadicTable::new(m, k);
    let masks = generate_masks(m, k);
    let pairs = build_pair_table(&masks, &table, k, p, q);
    let dim = masks.len();
    assert_eq!(pairs.len(), binom_u128(m - 2, k - 1).unwrap() as usize);

    let mut seen = [false; 64];
    assert!(dim <= seen.len());
    for &(i0, i1) in &pairs {
        let a = i0 as usize;
        let b = i1 as usize;
        assert!(a < dim && b < dim && a != b);
        assert!(!seen[a], "duplicate i0 in pair table");
        assert!(!seen[b], "duplicate i1 in pair table");
        seen[a] = true;
        seen[b] = true;
        assert_eq!(masks[a] & (1u32 << p), 0);
        assert_ne!(masks[a] & (1u32 << q), 0);
        assert_eq!(masks[a] ^ (1u32 << p) ^ (1u32 << q), masks[b]);
    }
}

fn check_insert_remove_pairs_inverse(m: usize, k_lo: usize, bit: usize) {
    assert!(k_lo < m && bit < m);
    let table = CombinadicTable::new(m, k_lo + 1);
    let masks_lo = generate_masks(m, k_lo);
    let masks_hi = generate_masks(m, k_lo + 1);
    let ins = build_insert_pairs(&masks_lo, &table, k_lo, bit);
    let rem = build_remove_pairs(&masks_hi, &table, k_lo + 1, bit);

    let expected_pairs = binom_u128(m - 1, k_lo).unwrap() as usize;
    assert_eq!(ins.len(), expected_pairs);
    assert_eq!(rem.len(), expected_pairs);
    let mut seen_lo = [false; 64];
    let mut seen_hi = [false; 64];
    for &(i_lo, i_hi) in &ins {
        let lo = i_lo as usize;
        let hi = i_hi as usize;
        assert!(lo < masks_lo.len() && hi < masks_hi.len());
        assert!(!seen_lo[lo]);
        assert!(!seen_hi[hi]);
        seen_lo[lo] = true;
        seen_hi[hi] = true;
        assert_eq!(masks_lo[lo] & (1u32 << bit), 0);
        assert_eq!(masks_lo[lo] | (1u32 << bit), masks_hi[hi]);
    }
    let mut seen_rem_lo = [false; 64];
    let mut seen_rem_hi = [false; 64];
    for &(i_hi, i_lo) in &rem {
        let hi = i_hi as usize;
        let lo = i_lo as usize;
        assert!(hi < masks_hi.len() && lo < masks_lo.len());
        assert!(!seen_rem_hi[hi]);
        assert!(!seen_rem_lo[lo]);
        seen_rem_hi[hi] = true;
        seen_rem_lo[lo] = true;
        assert_ne!(masks_hi[hi] & (1u32 << bit), 0);
        assert_eq!(masks_hi[hi] & !(1u32 << bit), masks_lo[lo]);
        assert!(seen_lo[lo] && seen_hi[hi]);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(14)]
    fn subspace_binom_u128_pascal_and_symmetry() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        kani::assume(n <= 12);
        kani::assume(k <= n);
        check_binom_identities(n, k);
    }

    #[kani::proof]
    #[kani::unwind(22)]
    fn subspace_combinadic_rank_bijection_and_monotone() {
        let m: usize = kani::any();
        let k: usize = kani::any();
        kani::assume((1..=5).contains(&m));
        kani::assume(k <= m);
        check_combinadic_bijection(m, k);
    }

    #[kani::proof]
    #[kani::unwind(22)]
    fn subspace_build_pair_table_distinct_in_bounds() {
        let m: usize = kani::any();
        let k: usize = kani::any();
        let p: usize = kani::any();
        let q: usize = kani::any();
        kani::assume((2..=5).contains(&m));
        kani::assume((1..m).contains(&k));
        kani::assume(p < m && q < m && p != q);
        check_pair_table_distinct_in_bounds(m, k, p, q);
    }

    #[kani::proof]
    #[kani::unwind(22)]
    fn subspace_insert_remove_pairs_distinct_and_inverse() {
        let m: usize = kani::any();
        let k_lo: usize = kani::any();
        let bit: usize = kani::any();
        kani::assume((1..=5).contains(&m));
        kani::assume(k_lo < m);
        kani::assume(bit < m);
        check_insert_remove_pairs_inverse(m, k_lo, bit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subspace_combinadic_and_pair_proof_invariants() {
        for n in 0..=20 {
            for k in 0..=n {
                check_binom_identities(n, k);
            }
        }
        for m in 1..=6 {
            for k in 0..=m {
                check_combinadic_bijection(m, k);
            }
            for k in 1..m {
                for p in 0..m {
                    for q in 0..m {
                        if p != q {
                            check_pair_table_distinct_in_bounds(m, k, p, q);
                        }
                    }
                }
            }
            for k_lo in 0..m {
                for bit in 0..m {
                    check_insert_remove_pairs_inverse(m, k_lo, bit);
                }
            }
        }
    }
}
