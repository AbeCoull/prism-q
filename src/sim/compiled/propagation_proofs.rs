//! Kani proofs and unit-test mirrors for the AVX2 and NEON `batch_propagate_*` kernels.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(clippy::needless_range_loop)]
mod scalar_ref {
    pub(super) fn h<const N: usize>(
        xq: &mut [u64; N],
        zq: &mut [u64; N],
        sign: &mut [u64; N],
        m_words: usize,
    ) {
        for w in 0..m_words {
            sign[w] ^= xq[w] & zq[w];
        }
        xq[..m_words].swap_with_slice(&mut zq[..m_words]);
    }

    pub(super) fn s<const N: usize>(
        xq: &[u64; N],
        zq: &mut [u64; N],
        sign: &mut [u64; N],
        m_words: usize,
        negate_z: bool,
    ) {
        if negate_z {
            for w in 0..m_words {
                sign[w] ^= xq[w] & !zq[w];
                zq[w] ^= xq[w];
            }
        } else {
            for w in 0..m_words {
                sign[w] ^= xq[w] & zq[w];
                zq[w] ^= xq[w];
            }
        }
    }

    pub(super) fn sign_xor2<const N: usize>(
        dst: &mut [u64; N],
        a: &[u64; N],
        b: &[u64; N],
        m_words: usize,
    ) {
        for w in 0..m_words {
            dst[w] ^= a[w] ^ b[w];
        }
    }

    pub(super) fn sx<const N: usize>(
        xq: &mut [u64; N],
        zq: &[u64; N],
        sign: &mut [u64; N],
        m_words: usize,
        negate_x: bool,
    ) {
        if negate_x {
            for w in 0..m_words {
                sign[w] ^= !xq[w] & zq[w];
                xq[w] ^= zq[w];
            }
        } else {
            for w in 0..m_words {
                sign[w] ^= xq[w] & zq[w];
                xq[w] ^= zq[w];
            }
        }
    }

    pub(super) fn cx<const N: usize>(
        x_ctrl: &[u64; N],
        z_ctrl: &mut [u64; N],
        x_tgt: &mut [u64; N],
        z_tgt: &[u64; N],
        sign: &mut [u64; N],
        m_words: usize,
    ) {
        for w in 0..m_words {
            sign[w] ^= x_ctrl[w] & z_tgt[w] & !(z_ctrl[w] ^ x_tgt[w]);
            x_tgt[w] ^= x_ctrl[w];
            z_ctrl[w] ^= z_tgt[w];
        }
    }

    pub(super) fn cz<const N: usize>(
        x0: &[u64; N],
        z0: &mut [u64; N],
        x1: &[u64; N],
        z1: &mut [u64; N],
        sign: &mut [u64; N],
        m_words: usize,
    ) {
        for w in 0..m_words {
            sign[w] ^= x0[w] & x1[w] & (z0[w] ^ z1[w]);
            z0[w] ^= x1[w];
            z1[w] ^= x0[w];
        }
    }

    pub(super) fn swap<const N: usize>(
        x0: &mut [u64; N],
        z0: &mut [u64; N],
        x1: &mut [u64; N],
        z1: &mut [u64; N],
        m_words: usize,
    ) {
        x0[..m_words].swap_with_slice(&mut x1[..m_words]);
        z0[..m_words].swap_with_slice(&mut z1[..m_words]);
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_words_eq<const N: usize>(got: &[u64; N], want: &[u64; N]) {
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g, w);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::super::{
        batch_propagate_cx_avx2, batch_propagate_cz_avx2, batch_propagate_h_avx2,
        batch_propagate_s_avx2, batch_propagate_sign_xor2_avx2, batch_propagate_swap_avx2,
        batch_propagate_sx_avx2,
    };
    use super::{assert_words_eq, scalar_ref};

    pub(super) fn check_h<const N: usize>(
        mut xq: [u64; N],
        mut zq: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wx, mut wz, mut ws) = (xq, zq, sign);
        scalar_ref::h(&mut wx, &mut wz, &mut ws, m_words);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe { batch_propagate_h_avx2(&mut xq, &mut zq, &mut sign, m_words) };
        assert_words_eq(&xq, &wx);
        assert_words_eq(&zq, &wz);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_s<const N: usize>(
        mut xq: [u64; N],
        mut zq: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
        negate_z: bool,
    ) {
        assert!(m_words <= N);
        let (wx, mut wz, mut ws) = (xq, zq, sign);
        scalar_ref::s(&wx, &mut wz, &mut ws, m_words, negate_z);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe { batch_propagate_s_avx2(&mut xq, &mut zq, &mut sign, m_words, negate_z) };
        assert_words_eq(&xq, &wx);
        assert_words_eq(&zq, &wz);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_sign_xor2<const N: usize>(
        mut dst: [u64; N],
        a: [u64; N],
        b: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let mut wd = dst;
        scalar_ref::sign_xor2(&mut wd, &a, &b, m_words);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe { batch_propagate_sign_xor2_avx2(&mut dst, &a, &b, m_words) };
        assert_words_eq(&dst, &wd);
    }

    pub(super) fn check_sx<const N: usize>(
        mut xq: [u64; N],
        zq: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
        negate_x: bool,
    ) {
        assert!(m_words <= N);
        let (mut wx, mut ws) = (xq, sign);
        scalar_ref::sx(&mut wx, &zq, &mut ws, m_words, negate_x);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe { batch_propagate_sx_avx2(&mut xq, &zq, &mut sign, m_words, negate_x) };
        assert_words_eq(&xq, &wx);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_cx<const N: usize>(
        x_ctrl: [u64; N],
        mut z_ctrl: [u64; N],
        mut x_tgt: [u64; N],
        z_tgt: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wzc, mut wxt, mut ws) = (z_ctrl, x_tgt, sign);
        scalar_ref::cx(&x_ctrl, &mut wzc, &mut wxt, &z_tgt, &mut ws, m_words);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe {
            batch_propagate_cx_avx2(&x_ctrl, &mut z_ctrl, &mut x_tgt, &z_tgt, &mut sign, m_words);
        }
        assert_words_eq(&z_ctrl, &wzc);
        assert_words_eq(&x_tgt, &wxt);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_cz<const N: usize>(
        x0: [u64; N],
        mut z0: [u64; N],
        x1: [u64; N],
        mut z1: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wz0, mut wz1, mut ws) = (z0, z1, sign);
        scalar_ref::cz(&x0, &mut wz0, &x1, &mut wz1, &mut ws, m_words);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe {
            batch_propagate_cz_avx2(&x0, &mut z0, &x1, &mut z1, &mut sign, m_words);
        }
        assert_words_eq(&z0, &wz0);
        assert_words_eq(&z1, &wz1);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_swap<const N: usize>(
        mut x0: [u64; N],
        mut z0: [u64; N],
        mut x1: [u64; N],
        mut z1: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wx0, mut wz0, mut wx1, mut wz1) = (x0, z0, x1, z1);
        scalar_ref::swap(&mut wx0, &mut wz0, &mut wx1, &mut wz1, m_words);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; all slices have N >= m_words.
        unsafe {
            batch_propagate_swap_avx2(&mut x0, &mut z0, &mut x1, &mut z1, m_words);
        }
        assert_words_eq(&x0, &wx0);
        assert_words_eq(&z0, &wz0);
        assert_words_eq(&x1, &wx1);
        assert_words_eq(&z1, &wz1);
    }

    #[cfg(kani)]
    mod proofs {
        use super::{check_cx, check_cz, check_h, check_s, check_sign_xor2, check_swap, check_sx};

        fn any_m_le_5() -> usize {
            let m: usize = kani::any();
            kani::assume(m <= 5);
            m
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_h() {
            check_h::<0>(kani::any(), kani::any(), kani::any(), 0);
            check_h::<3>(kani::any(), kani::any(), kani::any(), 3);
            check_h::<5>(kani::any(), kani::any(), kani::any(), 5);
            check_h::<5>(kani::any(), kani::any(), kani::any(), any_m_le_5());
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_s() {
            check_s::<0>(kani::any(), kani::any(), kani::any(), 0, kani::any());
            check_s::<3>(kani::any(), kani::any(), kani::any(), 3, kani::any());
            check_s::<5>(kani::any(), kani::any(), kani::any(), 5, kani::any());
            check_s::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_5(),
                kani::any(),
            );
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_sign_xor2() {
            check_sign_xor2::<0>(kani::any(), kani::any(), kani::any(), 0);
            check_sign_xor2::<3>(kani::any(), kani::any(), kani::any(), 3);
            check_sign_xor2::<5>(kani::any(), kani::any(), kani::any(), 5);
            check_sign_xor2::<5>(kani::any(), kani::any(), kani::any(), any_m_le_5());
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_sx() {
            check_sx::<0>(kani::any(), kani::any(), kani::any(), 0, kani::any());
            check_sx::<3>(kani::any(), kani::any(), kani::any(), 3, kani::any());
            check_sx::<5>(kani::any(), kani::any(), kani::any(), 5, kani::any());
            check_sx::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_5(),
                kani::any(),
            );
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_cx() {
            check_cx::<0>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                0,
            );
            check_cx::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                3,
            );
            check_cx::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                5,
            );
            check_cx::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_5(),
            );
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_cz() {
            check_cz::<0>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                0,
            );
            check_cz::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                3,
            );
            check_cz::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                5,
            );
            check_cz::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_5(),
            );
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn batch_propagate_avx2_swap() {
            check_swap::<0>(kani::any(), kani::any(), kani::any(), kani::any(), 0);
            check_swap::<3>(kani::any(), kani::any(), kani::any(), kani::any(), 3);
            check_swap::<5>(kani::any(), kani::any(), kani::any(), kani::any(), 5);
            check_swap::<5>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_5(),
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{check_cx, check_cz, check_h, check_s, check_sign_xor2, check_swap, check_sx};
        use rand::{RngExt, SeedableRng};

        fn run_width<const N: usize>(rng: &mut rand_chacha::ChaCha8Rng) {
            for _ in 0..16 {
                check_h::<N>(rng.random(), rng.random(), rng.random(), N);
                check_s::<N>(rng.random(), rng.random(), rng.random(), N, false);
                check_s::<N>(rng.random(), rng.random(), rng.random(), N, true);
                check_sign_xor2::<N>(rng.random(), rng.random(), rng.random(), N);
                check_sx::<N>(rng.random(), rng.random(), rng.random(), N, false);
                check_sx::<N>(rng.random(), rng.random(), rng.random(), N, true);
                check_cx::<N>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    N,
                );
                check_cz::<N>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    N,
                );
                check_swap::<N>(rng.random(), rng.random(), rng.random(), rng.random(), N);
            }
        }

        #[test]
        fn batch_propagate_avx2_matches_scalar_all_widths() {
            if !crate::backend::word_ops::has_avx2() {
                return;
            }
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
            run_width::<0>(&mut rng);
            run_width::<1>(&mut rng);
            run_width::<2>(&mut rng);
            run_width::<3>(&mut rng);
            run_width::<4>(&mut rng);
            run_width::<5>(&mut rng);
            run_width::<7>(&mut rng);
            run_width::<8>(&mut rng);
            run_width::<9>(&mut rng);
            run_width::<13>(&mut rng);

            for m in 0..=9 {
                check_h::<9>(rng.random(), rng.random(), rng.random(), m);
                check_s::<9>(rng.random(), rng.random(), rng.random(), m, false);
                check_s::<9>(rng.random(), rng.random(), rng.random(), m, true);
                check_sign_xor2::<9>(rng.random(), rng.random(), rng.random(), m);
                check_sx::<9>(rng.random(), rng.random(), rng.random(), m, false);
                check_sx::<9>(rng.random(), rng.random(), rng.random(), m, true);
                check_cx::<9>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    m,
                );
                check_cz::<9>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    m,
                );
                check_swap::<9>(rng.random(), rng.random(), rng.random(), rng.random(), m);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::super::{
        batch_propagate_cx_neon, batch_propagate_cz_neon, batch_propagate_h_neon,
        batch_propagate_s_neon, batch_propagate_sign_xor2_neon, batch_propagate_swap_neon,
        batch_propagate_sx_neon,
    };
    use super::{assert_words_eq, scalar_ref};

    pub(super) fn check_h<const N: usize>(
        mut xq: [u64; N],
        mut zq: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wx, mut wz, mut ws) = (xq, zq, sign);
        scalar_ref::h(&mut wx, &mut wz, &mut ws, m_words);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe { batch_propagate_h_neon(&mut xq, &mut zq, &mut sign, m_words) };
        assert_words_eq(&xq, &wx);
        assert_words_eq(&zq, &wz);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_s<const N: usize>(
        mut xq: [u64; N],
        mut zq: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
        negate_z: bool,
    ) {
        assert!(m_words <= N);
        let (wx, mut wz, mut ws) = (xq, zq, sign);
        scalar_ref::s(&wx, &mut wz, &mut ws, m_words, negate_z);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe { batch_propagate_s_neon(&mut xq, &mut zq, &mut sign, m_words, negate_z) };
        assert_words_eq(&xq, &wx);
        assert_words_eq(&zq, &wz);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_sign_xor2<const N: usize>(
        mut dst: [u64; N],
        a: [u64; N],
        b: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let mut wd = dst;
        scalar_ref::sign_xor2(&mut wd, &a, &b, m_words);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe { batch_propagate_sign_xor2_neon(&mut dst, &a, &b, m_words) };
        assert_words_eq(&dst, &wd);
    }

    pub(super) fn check_sx<const N: usize>(
        mut xq: [u64; N],
        zq: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
        negate_x: bool,
    ) {
        assert!(m_words <= N);
        let (mut wx, mut ws) = (xq, sign);
        scalar_ref::sx(&mut wx, &zq, &mut ws, m_words, negate_x);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe { batch_propagate_sx_neon(&mut xq, &zq, &mut sign, m_words, negate_x) };
        assert_words_eq(&xq, &wx);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_cx<const N: usize>(
        x_ctrl: [u64; N],
        mut z_ctrl: [u64; N],
        mut x_tgt: [u64; N],
        z_tgt: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wzc, mut wxt, mut ws) = (z_ctrl, x_tgt, sign);
        scalar_ref::cx(&x_ctrl, &mut wzc, &mut wxt, &z_tgt, &mut ws, m_words);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe {
            batch_propagate_cx_neon(&x_ctrl, &mut z_ctrl, &mut x_tgt, &z_tgt, &mut sign, m_words);
        }
        assert_words_eq(&z_ctrl, &wzc);
        assert_words_eq(&x_tgt, &wxt);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_cz<const N: usize>(
        x0: [u64; N],
        mut z0: [u64; N],
        x1: [u64; N],
        mut z1: [u64; N],
        mut sign: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wz0, mut wz1, mut ws) = (z0, z1, sign);
        scalar_ref::cz(&x0, &mut wz0, &x1, &mut wz1, &mut ws, m_words);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe {
            batch_propagate_cz_neon(&x0, &mut z0, &x1, &mut z1, &mut sign, m_words);
        }
        assert_words_eq(&z0, &wz0);
        assert_words_eq(&z1, &wz1);
        assert_words_eq(&sign, &ws);
    }

    pub(super) fn check_swap<const N: usize>(
        mut x0: [u64; N],
        mut z0: [u64; N],
        mut x1: [u64; N],
        mut z1: [u64; N],
        m_words: usize,
    ) {
        assert!(m_words <= N);
        let (mut wx0, mut wz0, mut wx1, mut wz1) = (x0, z0, x1, z1);
        scalar_ref::swap(&mut wx0, &mut wz0, &mut wx1, &mut wz1, m_words);
        // SAFETY: NEON is baseline on aarch64; all slices have N >= m_words.
        unsafe {
            batch_propagate_swap_neon(&mut x0, &mut z0, &mut x1, &mut z1, m_words);
        }
        assert_words_eq(&x0, &wx0);
        assert_words_eq(&z0, &wz0);
        assert_words_eq(&x1, &wx1);
        assert_words_eq(&z1, &wz1);
    }

    #[cfg(kani)]
    mod proofs {
        use super::{check_cx, check_cz, check_h, check_s, check_sign_xor2, check_swap, check_sx};

        fn any_m_le_3() -> usize {
            let m: usize = kani::any();
            kani::assume(m <= 3);
            m
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_h() {
            check_h::<0>(kani::any(), kani::any(), kani::any(), 0);
            check_h::<1>(kani::any(), kani::any(), kani::any(), 1);
            check_h::<3>(kani::any(), kani::any(), kani::any(), 3);
            check_h::<3>(kani::any(), kani::any(), kani::any(), any_m_le_3());
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_s() {
            check_s::<0>(kani::any(), kani::any(), kani::any(), 0, kani::any());
            check_s::<1>(kani::any(), kani::any(), kani::any(), 1, kani::any());
            check_s::<3>(kani::any(), kani::any(), kani::any(), 3, kani::any());
            check_s::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_3(),
                kani::any(),
            );
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_sign_xor2() {
            check_sign_xor2::<0>(kani::any(), kani::any(), kani::any(), 0);
            check_sign_xor2::<1>(kani::any(), kani::any(), kani::any(), 1);
            check_sign_xor2::<3>(kani::any(), kani::any(), kani::any(), 3);
            check_sign_xor2::<3>(kani::any(), kani::any(), kani::any(), any_m_le_3());
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_sx() {
            check_sx::<0>(kani::any(), kani::any(), kani::any(), 0, kani::any());
            check_sx::<1>(kani::any(), kani::any(), kani::any(), 1, kani::any());
            check_sx::<3>(kani::any(), kani::any(), kani::any(), 3, kani::any());
            check_sx::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_3(),
                kani::any(),
            );
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_cx() {
            check_cx::<0>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                0,
            );
            check_cx::<1>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                1,
            );
            check_cx::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                3,
            );
            check_cx::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_3(),
            );
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_cz() {
            check_cz::<0>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                0,
            );
            check_cz::<1>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                1,
            );
            check_cz::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                3,
            );
            check_cz::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_3(),
            );
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn batch_propagate_neon_swap() {
            check_swap::<0>(kani::any(), kani::any(), kani::any(), kani::any(), 0);
            check_swap::<1>(kani::any(), kani::any(), kani::any(), kani::any(), 1);
            check_swap::<3>(kani::any(), kani::any(), kani::any(), kani::any(), 3);
            check_swap::<3>(
                kani::any(),
                kani::any(),
                kani::any(),
                kani::any(),
                any_m_le_3(),
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{check_cx, check_cz, check_h, check_s, check_sign_xor2, check_swap, check_sx};
        use rand::{RngExt, SeedableRng};

        fn run_width<const N: usize>(rng: &mut rand_chacha::ChaCha8Rng) {
            for _ in 0..16 {
                check_h::<N>(rng.random(), rng.random(), rng.random(), N);
                check_s::<N>(rng.random(), rng.random(), rng.random(), N, false);
                check_s::<N>(rng.random(), rng.random(), rng.random(), N, true);
                check_sign_xor2::<N>(rng.random(), rng.random(), rng.random(), N);
                check_sx::<N>(rng.random(), rng.random(), rng.random(), N, false);
                check_sx::<N>(rng.random(), rng.random(), rng.random(), N, true);
                check_cx::<N>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    N,
                );
                check_cz::<N>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    N,
                );
                check_swap::<N>(rng.random(), rng.random(), rng.random(), rng.random(), N);
            }
        }

        #[test]
        fn batch_propagate_neon_matches_scalar_all_widths() {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
            run_width::<0>(&mut rng);
            run_width::<1>(&mut rng);
            run_width::<2>(&mut rng);
            run_width::<3>(&mut rng);
            run_width::<4>(&mut rng);
            run_width::<5>(&mut rng);
            run_width::<7>(&mut rng);
            run_width::<8>(&mut rng);
            run_width::<9>(&mut rng);
            run_width::<13>(&mut rng);

            for m in 0..=5 {
                check_h::<5>(rng.random(), rng.random(), rng.random(), m);
                check_s::<5>(rng.random(), rng.random(), rng.random(), m, false);
                check_s::<5>(rng.random(), rng.random(), rng.random(), m, true);
                check_sign_xor2::<5>(rng.random(), rng.random(), rng.random(), m);
                check_sx::<5>(rng.random(), rng.random(), rng.random(), m, false);
                check_sx::<5>(rng.random(), rng.random(), rng.random(), m, true);
                check_cx::<5>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    m,
                );
                check_cz::<5>(
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    rng.random(),
                    m,
                );
                check_swap::<5>(rng.random(), rng.random(), rng.random(), rng.random(), m);
            }
        }
    }
}
