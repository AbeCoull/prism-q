//! Bulk XOR over bit-packed u64 words with AVX-512/AVX2/NEON dispatch, plus the cached
//! runtime checks shared by the SIMD word kernels.

#[inline(always)]
pub(crate) fn xor_words(dst: &mut [u64], src: &[u64]) {
    let len = dst.len().min(src.len());

    #[cfg(target_arch = "x86_64")]
    if len >= 4 && has_avx2() {
        // SAFETY: AVX2 detected; slices provide valid pointers for len u64 values.
        unsafe { xor_words_ptr(dst.as_mut_ptr(), src.as_ptr(), len) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if len >= 2 {
        // SAFETY: NEON is baseline on aarch64; slices provide valid pointers
        // for len u64 values.
        unsafe { xor_words_ptr(dst.as_mut_ptr(), src.as_ptr(), len) };
        return;
    }

    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

#[inline(always)]
pub(crate) unsafe fn xor_words_ptr(dst: *mut u64, src: *const u64, len: usize) {
    #[cfg(target_arch = "x86_64")]
    match word_tier() {
        WordTier::Avx512 if len >= 8 => {
            // SAFETY: AVX-512F detected; the caller guarantees both pointers are valid
            // for len u64 values.
            unsafe { xor_words_avx512(dst, src, len) };
            return;
        }
        WordTier::Avx512 | WordTier::Avx2 => {
            // SAFETY: AVX2 detected; the caller guarantees both pointers are valid
            // for len u64 values.
            unsafe { xor_words_avx2(dst, src, len) };
            return;
        }
        WordTier::Scalar => {}
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; the caller guarantees both pointers
        // are valid for len u64 values.
        unsafe { xor_words_neon(dst, src, len) };
        return;
    }

    #[allow(unreachable_code)]
    for i in 0..len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { *dst.add(i) ^= *src.add(i) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_words_avx2(dst: *mut u64, src: *const u64, len: usize) {
    use std::arch::x86_64::*;

    let chunks = len / 4;
    for i in 0..chunks {
        let off = i * 4;
        // SAFETY: same contract as the enclosing unsafe fn.
        // Unaligned loads and stores serve arbitrary slice alignment.
        unsafe {
            let d = _mm256_loadu_si256(dst.add(off) as *const __m256i);
            let s = _mm256_loadu_si256(src.add(off) as *const __m256i);
            _mm256_storeu_si256(dst.add(off) as *mut __m256i, _mm256_xor_si256(d, s));
        }
    }
    let tail = chunks * 4;
    for i in tail..len {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { *dst.add(i) ^= *src.add(i) };
    }
}

/// Eight words per step, the last partial step under a lane mask.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn xor_words_avx512(dst: *mut u64, src: *const u64, len: usize) {
    use std::arch::x86_64::*;

    let full = len & !7;
    for off in (0..full).step_by(8) {
        // SAFETY: same contract as the enclosing unsafe fn.
        // Unaligned loads and stores serve arbitrary slice alignment.
        unsafe {
            let d = _mm512_loadu_si512(dst.add(off) as *const __m512i);
            let s = _mm512_loadu_si512(src.add(off) as *const __m512i);
            _mm512_storeu_si512(dst.add(off) as *mut __m512i, _mm512_xor_si512(d, s));
        }
    }
    if full < len {
        let k: __mmask8 = (1u8 << (len - full)) - 1;
        // SAFETY: same contract as the enclosing unsafe fn. The mask covers only the
        // words below len, and masked-off lanes are neither read nor written.
        unsafe {
            let d = _mm512_maskz_loadu_epi64(k, dst.add(full) as *const i64);
            let s = _mm512_maskz_loadu_epi64(k, src.add(full) as *const i64);
            _mm512_mask_storeu_epi64(dst.add(full) as *mut i64, k, _mm512_xor_si512(d, s));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn xor_words_neon(dst: *mut u64, src: *const u64, len: usize) {
    use std::arch::aarch64::*;

    let chunks = len / 2;
    for i in 0..chunks {
        let off = i * 2;
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            let d = vld1q_u64(dst.add(off));
            let s = vld1q_u64(src.add(off));
            vst1q_u64(dst.add(off), veorq_u64(d, s));
        }
    }
    if len & 1 != 0 {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { *dst.add(len - 1) ^= *src.add(len - 1) };
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| is_x86_feature_detected!("avx2"))
}

/// Whether this CPU can run the AVX-512 word kernels: `avx512f` with
/// `avx512vpopcntdq`, which leaves Skylake-SP and Cascade Lake on AVX2.
#[cfg(target_arch = "x86_64")]
pub(crate) fn avx512_detected() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq")
    })
}

/// Widest x86 tier the word kernels dispatch to, read once per process.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WordTier {
    Scalar,
    Avx2,
    Avx512,
}

/// Resolve the word SIMD tier from hardware feature flags and `PRISM_AVX512` (`0` or
/// `false` disables AVX-512).
#[cfg(target_arch = "x86_64")]
pub(crate) fn resolve_word_tier(avx512_hw: bool, avx2_hw: bool, avx512_enabled: bool) -> WordTier {
    if avx512_hw && avx2_hw && avx512_enabled {
        WordTier::Avx512
    } else if avx2_hw {
        WordTier::Avx2
    } else {
        WordTier::Scalar
    }
}

/// Return the cached [`WordTier`] for dispatch, enabling AVX-512 automatically when
/// `avx512f` and `avx512vpopcntdq` are detected unless `PRISM_AVX512=0` or `false`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn word_tier() -> WordTier {
    static CACHED: std::sync::OnceLock<WordTier> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        resolve_word_tier(
            avx512_detected(),
            has_avx2(),
            crate::env_knobs::bool_knob("PRISM_AVX512", true),
        )
    })
}

/// Whether an AVX-512 test can run here. `PRISM_REQUIRE_AVX512=1` (or `true`) makes a host
/// without the features fail rather than skip, for runs under an emulator meant to provide them.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn avx512_test_host() -> bool {
    let detected = avx512_detected();
    assert!(
        detected || !crate::env_knobs::bool_knob("PRISM_REQUIRE_AVX512", false),
        "PRISM_REQUIRE_AVX512 is set but this CPU lacks avx512f with avx512vpopcntdq"
    );
    detected
}

#[cfg(any(kani, test))]
#[path = "word_ops_proofs.rs"]
mod proofs;

#[cfg(test)]
mod tests {
    use super::*;

    // Dispatcher and the AVX2 kernel must both equal a plain scalar XOR. The
    // length is not a multiple of the SIMD stride, so the remainder loop runs too.
    #[test]
    fn xor_words_matches_scalar_reference() {
        let src: Vec<u64> = (0..37)
            .map(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1))
            .collect();
        let dst0: Vec<u64> = (0..37)
            .map(|i| 0xD1B5_4A32_D192_ED03u64.wrapping_add(i))
            .collect();
        let expected: Vec<u64> = dst0.iter().zip(&src).map(|(d, s)| d ^ s).collect();

        let mut dst = dst0.clone();
        xor_words(&mut dst, &src);
        assert_eq!(dst, expected, "xor_words dispatcher");

        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let mut dst = dst0.clone();
            // SAFETY: equal lengths; avx2 verified above.
            unsafe { xor_words_avx2(dst.as_mut_ptr(), src.as_ptr(), src.len()) };
            assert_eq!(dst, expected, "xor_words_avx2 kernel");
        }
    }

    // Every length from one full step to three, so each masked tail width runs.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn xor_words_avx512_matches_scalar() {
        if !avx512_test_host() {
            return;
        }
        for len in 8..=24 {
            let src: Vec<u64> = (0..len as u64)
                .map(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1))
                .collect();
            let mut dst: Vec<u64> = (0..len as u64)
                .map(|i| 0xD1B5_4A32_D192_ED03u64.wrapping_add(i))
                .collect();
            let expected: Vec<u64> = dst.iter().zip(&src).map(|(d, s)| d ^ s).collect();
            // SAFETY: equal lengths; AVX-512F detected above.
            unsafe { xor_words_avx512(dst.as_mut_ptr(), src.as_ptr(), len) };
            assert_eq!(dst, expected, "{len} words");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn resolve_word_tier_covers_all_cases() {
        let cases = [
            (true, true, None, WordTier::Avx512),
            (true, true, Some("1"), WordTier::Avx512),
            (true, true, Some("true"), WordTier::Avx512),
            (true, true, Some("TRUE"), WordTier::Avx512),
            (true, true, Some("0"), WordTier::Avx2),
            (true, true, Some("false"), WordTier::Avx2),
            (true, true, Some("FALSE"), WordTier::Avx2),
            (true, true, Some("bogus"), WordTier::Avx512),
            (true, false, None, WordTier::Scalar),
            (false, true, None, WordTier::Avx2),
            (false, true, Some("1"), WordTier::Avx2),
            (false, true, Some("0"), WordTier::Avx2),
            (false, true, Some("false"), WordTier::Avx2),
            (false, false, None, WordTier::Scalar),
        ];

        for (avx512_hw, avx2_hw, env_val, expected) in cases {
            let enabled =
                crate::env_knobs::parse_bool_knob("PRISM_AVX512", env_val.map(str::to_owned), true);
            assert_eq!(
                resolve_word_tier(avx512_hw, avx2_hw, enabled),
                expected,
                "avx512_hw={avx512_hw}, avx2_hw={avx2_hw}, env_val={env_val:?}"
            );
        }

        assert_eq!(
            word_tier(),
            resolve_word_tier(
                avx512_detected(),
                has_avx2(),
                crate::env_knobs::bool_knob("PRISM_AVX512", true),
            )
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn require_avx512_knob_distinguishes_false_from_true() {
        let required = |raw: Option<&str>| {
            crate::env_knobs::parse_bool_knob("PRISM_REQUIRE_AVX512", raw.map(str::to_owned), false)
        };
        assert!(!required(None));
        assert!(!required(Some("0")));
        assert!(!required(Some("false")));
        assert!(!required(Some("FALSE")));
        assert!(required(Some("1")));
        assert!(required(Some("true")));
        assert!(required(Some("TRUE")));
    }
}
