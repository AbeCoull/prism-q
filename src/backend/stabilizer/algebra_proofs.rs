//! Kani proofs and unit tests for stabilizer Clifford tableau algebra and bit transforms.

use super::super::simd::rowmul_words_scalar;
use super::{
    QubitBit, cx_row, cz_row, h_row, s_row, sdg_row, swap_row, sx_row, sxdg_row, x_row, y_row,
    z_row,
};

fn rows_anticommute(r1: &[u64], r2: &[u64], nw: usize) -> bool {
    let mut parity = 0u32;
    for w in 0..nw {
        parity ^= ((r1[w] & r2[nw + w]) ^ (r1[nw + w] & r2[w])).count_ones() & 1;
    }
    parity == 1
}

fn check_1q_orders_and_relations(row_init: [u64; 2], phase_init: bool, q: usize) {
    let a = QubitBit::of(q);
    let nw = 1;

    // Involutions: H^2 = X^2 = Y^2 = Z^2 = I
    let (mut r, mut p) = (row_init, phase_init);
    h_row(&mut r, &mut p, nw, a);
    h_row(&mut r, &mut p, nw, a);
    assert_eq!((r, p), (row_init, phase_init));

    let mut p = phase_init;
    x_row(&row_init, &mut p, nw, a);
    x_row(&row_init, &mut p, nw, a);
    assert_eq!(p, phase_init);

    let mut p = phase_init;
    y_row(&row_init, &mut p, nw, a);
    y_row(&row_init, &mut p, nw, a);
    assert_eq!(p, phase_init);

    let mut p = phase_init;
    z_row(&row_init, &mut p, nw, a);
    z_row(&row_init, &mut p, nw, a);
    assert_eq!(p, phase_init);

    // S * Sdg = I, S^2 = Z
    let (mut r, mut p) = (row_init, phase_init);
    s_row(&mut r, &mut p, nw, a);
    sdg_row(&mut r, &mut p, nw, a);
    assert_eq!((r, p), (row_init, phase_init));

    let (mut r1, mut p1) = (row_init, phase_init);
    s_row(&mut r1, &mut p1, nw, a);
    s_row(&mut r1, &mut p1, nw, a);
    let (r2, mut p2) = (row_init, phase_init);
    z_row(&r2, &mut p2, nw, a);
    assert_eq!((r1, p1), (r2, p2));

    // SX * SXdg = I, SX^2 = X
    let (mut r, mut p) = (row_init, phase_init);
    sx_row(&mut r, &mut p, nw, a);
    sxdg_row(&mut r, &mut p, nw, a);
    assert_eq!((r, p), (row_init, phase_init));

    let (mut r1, mut p1) = (row_init, phase_init);
    sx_row(&mut r1, &mut p1, nw, a);
    sx_row(&mut r1, &mut p1, nw, a);
    let (r2, mut p2) = (row_init, phase_init);
    x_row(&r2, &mut p2, nw, a);
    assert_eq!((r1, p1), (r2, p2));

    // Clifford conjugation identities: H Z H = X, H X H = Z, H S H = SX (up to global phase)
    let (mut r1, mut p1) = (row_init, phase_init);
    h_row(&mut r1, &mut p1, nw, a);
    s_row(&mut r1, &mut p1, nw, a);
    h_row(&mut r1, &mut p1, nw, a);
    let (mut r2, mut p2) = (row_init, phase_init);
    sx_row(&mut r2, &mut p2, nw, a);
    assert_eq!((r1, p1), (r2, p2));
    let (mut r1, mut p1) = (row_init, phase_init);
    h_row(&mut r1, &mut p1, nw, a);
    z_row(&r1, &mut p1, nw, a);
    h_row(&mut r1, &mut p1, nw, a);
    let (r2, mut p2) = (row_init, phase_init);
    x_row(&r2, &mut p2, nw, a);
    assert_eq!((r1, p1), (r2, p2));

    let (mut r1, mut p1) = (row_init, phase_init);
    h_row(&mut r1, &mut p1, nw, a);
    x_row(&r1, &mut p1, nw, a);
    h_row(&mut r1, &mut p1, nw, a);
    let (r2, mut p2) = (row_init, phase_init);
    z_row(&r2, &mut p2, nw, a);
    assert_eq!((r1, p1), (r2, p2));

    // Locality: bits outside a.mask remain untouched by H, S, SX
    let other_mask = !a.mask;
    let (mut r, mut p) = (row_init, phase_init);
    h_row(&mut r, &mut p, nw, a);
    assert_eq!(r[0] & other_mask, row_init[0] & other_mask);
    assert_eq!(r[1] & other_mask, row_init[1] & other_mask);
}

fn check_2q_orders_and_relations(row_init: [u64; 4], phase_init: bool, q0: usize, q1: usize) {
    let nw = 2;
    let a = QubitBit::of(q0);
    let b = QubitBit::of(q1);

    // CX^2 = I, CZ^2 = I, SWAP^2 = I
    let (mut r, mut p) = (row_init, phase_init);
    cx_row(&mut r, &mut p, nw, a, b);
    cx_row(&mut r, &mut p, nw, a, b);
    assert_eq!((r, p), (row_init, phase_init));

    let (mut r, mut p) = (row_init, phase_init);
    cz_row(&mut r, &mut p, nw, a, b);
    cz_row(&mut r, &mut p, nw, a, b);
    assert_eq!((r, p), (row_init, phase_init));

    let mut r = row_init;
    swap_row(&mut r, nw, a, b);
    swap_row(&mut r, nw, a, b);
    assert_eq!(r, row_init);

    // CZ symmetry: CZ(a, b) == CZ(b, a)
    let (mut r1, mut p1) = (row_init, phase_init);
    cz_row(&mut r1, &mut p1, nw, a, b);
    let (mut r2, mut p2) = (row_init, phase_init);
    cz_row(&mut r2, &mut p2, nw, b, a);
    assert_eq!((r1, p1), (r2, p2));

    // H_b CX(a, b) H_b == CZ(a, b)
    let (mut r1, mut p1) = (row_init, phase_init);
    h_row(&mut r1, &mut p1, nw, b);
    cx_row(&mut r1, &mut p1, nw, a, b);
    h_row(&mut r1, &mut p1, nw, b);
    let (mut r2, mut p2) = (row_init, phase_init);
    cz_row(&mut r2, &mut p2, nw, a, b);
    assert_eq!((r1, p1), (r2, p2));

    // CX(a, b) CX(b, a) CX(a, b) == SWAP(a, b)
    let (mut r1, mut p1) = (row_init, phase_init);
    cx_row(&mut r1, &mut p1, nw, a, b);
    cx_row(&mut r1, &mut p1, nw, b, a);
    cx_row(&mut r1, &mut p1, nw, a, b);
    let (mut r2, p2) = (row_init, phase_init);
    swap_row(&mut r2, nw, a, b);
    assert_eq!((r1, p1), (r2, p2));
}

fn check_symplectic_1q_preservation(r1: [u64; 2], r2: [u64; 2], q: usize) {
    let nw = 1;
    let a = QubitBit::of(q);
    let orig = rows_anticommute(&r1, &r2, nw);

    macro_rules! check_gate {
        ($op:expr) => {{
            let (mut x1, mut p1) = (r1, false);
            let (mut x2, mut p2) = (r2, false);
            $op(&mut x1, &mut p1);
            $op(&mut x2, &mut p2);
            assert_eq!(rows_anticommute(&x1, &x2, nw), orig);
        }};
    }

    check_gate!(|r: &mut [u64; 2], p: &mut bool| h_row(r, p, nw, a));
    check_gate!(|r: &mut [u64; 2], p: &mut bool| s_row(r, p, nw, a));
    check_gate!(|r: &mut [u64; 2], p: &mut bool| sdg_row(r, p, nw, a));
    check_gate!(|r: &mut [u64; 2], p: &mut bool| sx_row(r, p, nw, a));
    check_gate!(|r: &mut [u64; 2], p: &mut bool| sxdg_row(r, p, nw, a));
}

fn check_symplectic_cx_preservation(r1: [u64; 2], r2: [u64; 2], q0: usize, q1: usize) {
    let nw = 1;
    let a = QubitBit::of(q0);
    let b = QubitBit::of(q1);
    let orig = rows_anticommute(&r1, &r2, nw);
    let (mut x1, mut p1) = (r1, false);
    let (mut x2, mut p2) = (r2, false);
    cx_row(&mut x1, &mut p1, nw, a, b);
    cx_row(&mut x2, &mut p2, nw, a, b);
    assert_eq!(rows_anticommute(&x1, &x2, nw), orig);
}

fn check_symplectic_cz_preservation(r1: [u64; 2], r2: [u64; 2], q0: usize, q1: usize) {
    let nw = 1;
    let a = QubitBit::of(q0);
    let b = QubitBit::of(q1);
    let orig = rows_anticommute(&r1, &r2, nw);
    let (mut x1, mut p1) = (r1, false);
    let (mut x2, mut p2) = (r2, false);
    cz_row(&mut x1, &mut p1, nw, a, b);
    cz_row(&mut x2, &mut p2, nw, a, b);
    assert_eq!(rows_anticommute(&x1, &x2, nw), orig);
}

fn check_symplectic_swap_preservation(r1: [u64; 2], r2: [u64; 2], q0: usize, q1: usize) {
    let nw = 1;
    let a = QubitBit::of(q0);
    let b = QubitBit::of(q1);
    let orig = rows_anticommute(&r1, &r2, nw);
    let mut x1 = r1;
    let mut x2 = r2;
    swap_row(&mut x1, nw, a, b);
    swap_row(&mut x2, nw, a, b);
    assert_eq!(rows_anticommute(&x1, &x2, nw), orig);
}

fn check_rowmul_self_inverse_and_parity(x1: [u64; 2], z1: [u64; 2], x2: [u64; 2], z2: [u64; 2]) {
    // P * P = +I (zero X, zero Z, phase_sum == 0 mod 4)
    let mut dx = x1;
    let mut dz = z1;
    let self_sum = rowmul_words_scalar(&mut dx, &mut dz, &x1, &z1, 0);
    assert!(dx[0] == 0 && dx[1] == 0);
    assert!(dz[0] == 0 && dz[1] == 0);
    assert_eq!(self_sum & 3, 0);

    // Commutation parity: sum is odd iff anticommuting
    let mut r1 = [x1[0], x1[1], z1[0], z1[1]];
    let r2 = [x2[0], x2[1], z2[0], z2[1]];
    let anti = rows_anticommute(&r1, &r2, 2);
    let (dx_slice, dz_slice) = r1.split_at_mut(2);
    let sum_ab = rowmul_words_scalar(dx_slice, dz_slice, &x2, &z2, 0);
    assert_eq!((sum_ab & 1) == 1, anti);
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn stabilizer_rowops_1q_orders_and_relations() {
        let row: [u64; 2] = kani::any();
        let phase: bool = kani::any();
        let q: usize = kani::any();
        kani::assume(q < 64);
        check_1q_orders_and_relations(row, phase, q);
    }

    #[kani::proof]
    fn stabilizer_rowops_2q_orders_and_relations() {
        let row: [u64; 4] = kani::any();
        let phase: bool = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume(q0 < 128 && q1 < 128 && q0 != q1);
        check_2q_orders_and_relations(row, phase, q0, q1);
    }

    #[kani::proof]
    fn stabilizer_rowops_1q_preserve_symplectic_commutation() {
        let r1: [u64; 2] = kani::any();
        let r2: [u64; 2] = kani::any();
        let q: usize = kani::any();
        kani::assume(q < 64);
        check_symplectic_1q_preservation(r1, r2, q);
    }

    #[kani::proof]
    fn stabilizer_rowops_cx_preserves_symplectic_commutation() {
        let r1: [u64; 2] = kani::any();
        let r2: [u64; 2] = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume(q0 < 64 && q1 < 64 && q0 != q1);
        check_symplectic_cx_preservation(r1, r2, q0, q1);
    }

    #[kani::proof]
    fn stabilizer_rowops_cz_preserves_symplectic_commutation() {
        let r1: [u64; 2] = kani::any();
        let r2: [u64; 2] = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume(q0 < 64 && q1 < 64 && q0 != q1);
        check_symplectic_cz_preservation(r1, r2, q0, q1);
    }

    #[kani::proof]
    fn stabilizer_rowops_swap_preserves_symplectic_commutation() {
        let r1: [u64; 2] = kani::any();
        let r2: [u64; 2] = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume(q0 < 64 && q1 < 64 && q0 != q1);
        check_symplectic_swap_preservation(r1, r2, q0, q1);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn stabilizer_rowmul_self_inverse_and_commutation_parity() {
        check_rowmul_self_inverse_and_parity(kani::any(), kani::any(), kani::any(), kani::any());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn stabilizer_algebra_proof_invariants() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..128 {
            let q0 = rng.random_range(0..64);
            let mut q1 = rng.random_range(0..64);
            if q1 == q0 {
                q1 = (q0 + 1) % 64;
            }
            let r1 = [rng.random(), rng.random()];
            let r2 = [rng.random(), rng.random()];
            check_1q_orders_and_relations(r1, rng.random(), q0);
            check_symplectic_1q_preservation(r1, r2, q0);
            check_symplectic_cx_preservation(r1, r2, q0, q1);
            check_symplectic_cz_preservation(r1, r2, q0, q1);
            check_symplectic_swap_preservation(r1, r2, q0, q1);

            let q0_wide = rng.random_range(0..128);
            let mut q1_wide = rng.random_range(0..128);
            if q1_wide == q0_wide {
                q1_wide = (q0_wide + 64) % 128;
            }
            let rw = [rng.random(), rng.random(), rng.random(), rng.random()];
            check_2q_orders_and_relations(rw, rng.random(), q0_wide, q1_wide);

            check_rowmul_self_inverse_and_parity(
                [rng.random(), rng.random()],
                [rng.random(), rng.random()],
                [rng.random(), rng.random()],
                [rng.random(), rng.random()],
            );
        }
    }
}
