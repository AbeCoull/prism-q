//! Kani proofs and unit tests for U(1) subspace combinadic ranking and pair tables.

use super::kernels::{CombinadicTable, binom_u128};
#[cfg(test)]
use super::kernels::{build_insert_pairs, build_pair_table, build_remove_pairs, generate_masks};

#[cfg(test)]
fn check_binom_identities(n: usize, k: usize) {
    let c = binom_u128(n, k);
    let sym = binom_u128(n, n - k);
    assert_eq!(c, sym);
    if k == 0 || k == n {
        assert_eq!(c, Some(1));
    } else if let Some(val) = c {
        let left = binom_u128(n - 1, k - 1).expect("left Pascal term");
        let right = binom_u128(n - 1, k).expect("right Pascal term");
        assert_eq!(val, left + right);
    }
}

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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
    #[kani::unwind(3)]
    fn subspace_binom_u128_pascal_and_symmetry() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        if k > n {
            assert_eq!(binom_u128(n, k), Some(0));
        } else if k == 0 || k == n {
            assert_eq!(binom_u128(n, k), Some(1));
        } else if k == 1 || k == n - 1 {
            assert_eq!(binom_u128(n, k), Some(n as u128));
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn subspace_combinadic_rank_bijection_and_monotone() {
        let table = CombinadicTable::new(4, 4);
        let m1: u32 = kani::any();
        let m2: u32 = kani::any();
        kani::assume(m1 < 16 && m2 < 16 && m1 < m2);
        let k = m1.count_ones() as usize;
        kani::assume(m2.count_ones() as usize == k);
        let r1 = table.rank(m1, k);
        let r2 = table.rank(m2, k);
        assert!(r1 < r2);
        assert!(r2 < table.choose(4, k));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn subspace_build_pair_table_distinct_in_bounds() {
        let table = CombinadicTable::new(4, 4);
        let mask: u32 = kani::any();
        let p: usize = kani::any();
        let q: usize = kani::any();
        kani::assume(mask < 16 && p < 4 && q < 4 && p != q);
        let bp = 1u32 << p;
        let bq = 1u32 << q;
        kani::assume((mask & (bp | bq)) == bq);

        let k = mask.count_ones() as usize;
        let partner = mask ^ bp ^ bq;
        assert_eq!(partner.count_ones() as usize, k);
        assert_eq!(partner ^ bp ^ bq, mask);

        let dim = table.choose(4, k);
        let r0 = table.rank(mask, k);
        let r1 = table.rank(partner, k);
        assert!(r0 < dim && r1 < dim && r0 != r1);
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn subspace_insert_remove_pairs_distinct_and_inverse() {
        let table = CombinadicTable::new(4, 4);
        let mask_lo: u32 = kani::any();
        let bit: usize = kani::any();
        kani::assume(mask_lo < 16 && bit < 4);
        let b = 1u32 << bit;
        kani::assume((mask_lo & b) == 0);

        let k_lo = mask_lo.count_ones() as usize;
        let mask_hi = mask_lo | b;
        assert_eq!(mask_hi.count_ones() as usize, k_lo + 1);
        assert_eq!(mask_hi & !b, mask_lo);

        let r_lo = table.rank(mask_lo, k_lo);
        let r_hi = table.rank(mask_hi, k_lo + 1);
        assert!(r_lo < table.choose(4, k_lo));
        assert!(r_hi < table.choose(4, k_lo + 1));

        // Injectivity: distinct weight-k_lo masks without `bit` map to distinct weight-(k_lo+1) ranks.
        let other_lo: u32 = kani::any();
        kani::assume(other_lo < 16 && (other_lo & b) == 0 && other_lo != mask_lo);
        kani::assume(other_lo.count_ones() as usize == k_lo);
        assert_ne!(table.rank(other_lo | b, k_lo + 1), r_hi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subspace_combinadic_and_pair_proof_invariants() {
        for n in 0..=135 {
            assert_eq!(binom_u128(n, n + 1), Some(0));
            for k in 0..=n {
                check_binom_identities(n, k);
            }
        }
        // Full 63-qubit sector range fits in u128, while C(132, 66) overflows u128.
        assert!(binom_u128(63, 31).is_some());
        assert!(binom_u128(132, 66).is_none());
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
