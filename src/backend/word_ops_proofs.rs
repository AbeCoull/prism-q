//! Kani proofs and unit-test mirrors for the SIMD `xor_words` kernels.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn xor_words_scalar<const N: usize>(dst: &mut [u64; N], src: &[u64; N], len: usize) {
    for (d, &s) in dst[..len].iter_mut().zip(&src[..len]) {
        *d ^= s;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::xor_words_scalar;

    /// Check `xor_words_avx2` against scalar XOR on exact `N`-word buffers, covering the
    /// first `len` words and asserting trailing words stay unchanged.
    pub(super) fn check_prefix<const N: usize>(mut dst: [u64; N], src: [u64; N], len: usize) {
        assert!(len <= N);
        let mut want = dst;
        xor_words_scalar(&mut want, &src, len);
        // SAFETY: AVX2 detected by the caller or modeled by Kani; both arrays hold at
        // least `len` u64 words.
        unsafe { super::super::xor_words_avx2(dst.as_mut_ptr(), src.as_ptr(), len) };
        for (g, w) in dst.iter().zip(&want) {
            assert_eq!(g, w);
        }
    }

    pub(super) fn check<const N: usize>(dst: [u64; N], src: [u64; N]) {
        check_prefix(dst, src, N);
    }

    #[cfg(kani)]
    mod proofs {
        #[kani::proof]
        #[kani::unwind(2)]
        fn xor_words_avx2_nw0() {
            super::check::<0>(kani::any(), kani::any());
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn xor_words_avx2_nw3() {
            super::check::<3>(kani::any(), kani::any());
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn xor_words_avx2_nw5() {
            super::check::<5>(kani::any(), kani::any());
        }

        #[kani::proof]
        #[kani::unwind(8)]
        fn xor_words_avx2_prefix() {
            let len: usize = kani::any();
            kani::assume(len <= 5);
            super::check_prefix::<5>(kani::any(), kani::any(), len);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{check, check_prefix};
        use rand::{RngExt, SeedableRng};

        fn run_width<const N: usize>(rng: &mut rand_chacha::ChaCha8Rng) {
            for pat in [0u64, !0u64, 0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA] {
                check([pat; N], [!pat; N]);
            }
            for _ in 0..32 {
                check::<N>(rng.random(), rng.random());
            }
        }

        #[test]
        fn xor_words_avx2_matches_scalar_all_widths() {
            if !super::super::super::has_avx2() {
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
            run_width::<17>(&mut rng);

            for len in 0..=9 {
                check_prefix::<9>(rng.random(), rng.random(), len);
            }

            // Mismatched slice lengths must XOR only `dst.len().min(src.len())` words.
            let src: Vec<u64> = (0..13).map(|_| rng.random()).collect();
            let mut dst: Vec<u64> = (0..9).map(|_| rng.random()).collect();
            let expected: Vec<u64> = dst.iter().zip(&src).map(|(d, s)| d ^ s).collect();
            super::super::super::xor_words(&mut dst, &src);
            assert_eq!(dst, expected);

            let mut wide_dst: Vec<u64> = (0..13).map(|_| rng.random()).collect();
            let tail_before = wide_dst[9..].to_vec();
            let expected_head: Vec<u64> = wide_dst[..9]
                .iter()
                .zip(&src[..9])
                .map(|(d, s)| d ^ s)
                .collect();
            super::super::super::xor_words(&mut wide_dst, &src[..9]);
            assert_eq!(&wide_dst[..9], &expected_head[..]);
            assert_eq!(&wide_dst[9..], &tail_before[..]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::xor_words_scalar;

    /// Check `xor_words_neon` against scalar XOR on exact `N`-word buffers, covering the
    /// first `len` words and asserting trailing words stay unchanged.
    pub(super) fn check_prefix<const N: usize>(mut dst: [u64; N], src: [u64; N], len: usize) {
        assert!(len <= N);
        let mut want = dst;
        xor_words_scalar(&mut want, &src, len);
        // SAFETY: NEON is baseline on aarch64; both arrays hold at least `len` u64 words.
        unsafe { super::super::xor_words_neon(dst.as_mut_ptr(), src.as_ptr(), len) };
        for (g, w) in dst.iter().zip(&want) {
            assert_eq!(g, w);
        }
    }

    pub(super) fn check<const N: usize>(dst: [u64; N], src: [u64; N]) {
        check_prefix(dst, src, N);
    }

    #[cfg(kani)]
    mod proofs {
        #[kani::proof]
        #[kani::unwind(2)]
        fn xor_words_neon_nw0() {
            super::check::<0>(kani::any(), kani::any());
        }

        #[kani::proof]
        #[kani::unwind(4)]
        fn xor_words_neon_nw1() {
            super::check::<1>(kani::any(), kani::any());
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn xor_words_neon_nw3() {
            super::check::<3>(kani::any(), kani::any());
        }

        #[kani::proof]
        #[kani::unwind(6)]
        fn xor_words_neon_prefix() {
            let len: usize = kani::any();
            kani::assume(len <= 3);
            super::check_prefix::<3>(kani::any(), kani::any(), len);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{check, check_prefix};
        use rand::{RngExt, SeedableRng};

        fn run_width<const N: usize>(rng: &mut rand_chacha::ChaCha8Rng) {
            for pat in [0u64, !0u64, 0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA] {
                check([pat; N], [!pat; N]);
            }
            for _ in 0..32 {
                check::<N>(rng.random(), rng.random());
            }
        }

        #[test]
        fn xor_words_neon_matches_scalar_all_widths() {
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
            run_width::<17>(&mut rng);

            for len in 0..=5 {
                check_prefix::<5>(rng.random(), rng.random(), len);
            }
        }
    }
}
