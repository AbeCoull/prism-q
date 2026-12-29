//! Three-qubit in-register AVX2+FMA fusion for consecutive low-bit tile ops on qubits `{0, 1, 2}`.
//!
//! Holds 8 complex amplitudes (`tile[base..base + 8]`) in 4 `ymm` registers for one load
//! and one store per 8-amplitude block across an entire run of `1q`, `Cx`, and `Swap` gates.

use num_complex::Complex64;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::gate2q_structured::apply_2x2_block_avx2;

/// One operation on tile qubits `{0, 1, 2}` executed inside the 4-register block.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Reg3qOp {
    Gate1q { q: u8, m: [[Complex64; 2]; 2] },
    Cx { control: u8, target: u8 },
    Swap { lo: u8, hi: u8 },
}

/// Apply `ops` acting strictly on tile qubits `{0, 1, 2}` to `tile` (length a multiple of 8).
pub(crate) fn apply_reg3q_tile(tile: &mut [Complex64], ops: &[Reg3qOp]) {
    debug_assert!(tile.len().is_multiple_of(8));
    if ops.is_empty() || tile.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: AVX2 detected, along with FMA; `tile.len()` is a multiple of 8 Complex64s.
        unsafe {
            apply_reg3q_tile_avx2(tile, ops);
        }
        return;
    }
    apply_reg3q_tile_scalar(tile, ops);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_reg3q_tile_avx2(tile: &mut [Complex64], ops: &[Reg3qOp]) {
    let base = tile.as_mut_ptr() as *mut f64;
    let blocks = tile.len() / 8;
    // SAFETY: same contract as the enclosing unsafe fn; `blocks * 16` f64s lie within `tile`.
    unsafe {
        for blk in 0..blocks {
            let ptr = base.add(blk * 16);
            let mut r0 = _mm256_loadu_pd(ptr);
            let mut r1 = _mm256_loadu_pd(ptr.add(4));
            let mut r2 = _mm256_loadu_pd(ptr.add(8));
            let mut r3 = _mm256_loadu_pd(ptr.add(12));

            for op in ops {
                match *op {
                    Reg3qOp::Gate1q { q, m } => {
                        let r00 = _mm256_set1_pd(m[0][0].re);
                        let i00 = _mm256_set1_pd(m[0][0].im);
                        let r01 = _mm256_set1_pd(m[0][1].re);
                        let i01 = _mm256_set1_pd(m[0][1].im);
                        let r10 = _mm256_set1_pd(m[1][0].re);
                        let i10 = _mm256_set1_pd(m[1][0].im);
                        let r11 = _mm256_set1_pd(m[1][1].re);
                        let i11 = _mm256_set1_pd(m[1][1].im);
                        match q {
                            0 => {
                                let lo0 = _mm256_permute2f128_pd(r0, r1, 0x20);
                                let hi0 = _mm256_permute2f128_pd(r0, r1, 0x31);
                                let (o0, o1) = apply_2x2_block_avx2(
                                    lo0, hi0, r00, i00, r01, i01, r10, i10, r11, i11,
                                );
                                r0 = _mm256_permute2f128_pd(o0, o1, 0x20);
                                r1 = _mm256_permute2f128_pd(o0, o1, 0x31);

                                let lo1 = _mm256_permute2f128_pd(r2, r3, 0x20);
                                let hi1 = _mm256_permute2f128_pd(r2, r3, 0x31);
                                let (o2, o3) = apply_2x2_block_avx2(
                                    lo1, hi1, r00, i00, r01, i01, r10, i10, r11, i11,
                                );
                                r2 = _mm256_permute2f128_pd(o2, o3, 0x20);
                                r3 = _mm256_permute2f128_pd(o2, o3, 0x31);
                            }
                            1 => {
                                (r0, r1) = apply_2x2_block_avx2(
                                    r0, r1, r00, i00, r01, i01, r10, i10, r11, i11,
                                );
                                (r2, r3) = apply_2x2_block_avx2(
                                    r2, r3, r00, i00, r01, i01, r10, i10, r11, i11,
                                );
                            }
                            2 => {
                                (r0, r2) = apply_2x2_block_avx2(
                                    r0, r2, r00, i00, r01, i01, r10, i10, r11, i11,
                                );
                                (r1, r3) = apply_2x2_block_avx2(
                                    r1, r3, r00, i00, r01, i01, r10, i10, r11, i11,
                                );
                            }
                            _ => unreachable!("reg3q qubit out of range"),
                        }
                    }
                    Reg3qOp::Cx { control, target } => match (control, target) {
                        (2, 1) => std::mem::swap(&mut r2, &mut r3),
                        (1, 2) => std::mem::swap(&mut r1, &mut r3),
                        (2, 0) => {
                            r2 = _mm256_permute2f128_pd(r2, r2, 0x01);
                            r3 = _mm256_permute2f128_pd(r3, r3, 0x01);
                        }
                        (1, 0) => {
                            r1 = _mm256_permute2f128_pd(r1, r1, 0x01);
                            r3 = _mm256_permute2f128_pd(r3, r3, 0x01);
                        }
                        (0, 2) => {
                            let n0 = _mm256_blend_pd::<0b1100>(r0, r2);
                            let n2 = _mm256_blend_pd::<0b1100>(r2, r0);
                            let n1 = _mm256_blend_pd::<0b1100>(r1, r3);
                            let n3 = _mm256_blend_pd::<0b1100>(r3, r1);
                            r0 = n0;
                            r2 = n2;
                            r1 = n1;
                            r3 = n3;
                        }
                        (0, 1) => {
                            let n0 = _mm256_blend_pd::<0b1100>(r0, r1);
                            let n1 = _mm256_blend_pd::<0b1100>(r1, r0);
                            let n2 = _mm256_blend_pd::<0b1100>(r2, r3);
                            let n3 = _mm256_blend_pd::<0b1100>(r3, r2);
                            r0 = n0;
                            r1 = n1;
                            r2 = n2;
                            r3 = n3;
                        }
                        _ => unreachable!("invalid reg3q Cx pair"),
                    },
                    Reg3qOp::Swap { lo, hi } => match (lo, hi) {
                        (1, 2) => std::mem::swap(&mut r1, &mut r2),
                        (0, 1) => {
                            let n0 = _mm256_permute2f128_pd(r0, r1, 0x20);
                            let n1 = _mm256_permute2f128_pd(r0, r1, 0x31);
                            let n2 = _mm256_permute2f128_pd(r2, r3, 0x20);
                            let n3 = _mm256_permute2f128_pd(r2, r3, 0x31);
                            r0 = n0;
                            r1 = n1;
                            r2 = n2;
                            r3 = n3;
                        }
                        (0, 2) => {
                            let n0 = _mm256_permute2f128_pd(r0, r2, 0x20);
                            let n2 = _mm256_permute2f128_pd(r0, r2, 0x31);
                            let n1 = _mm256_permute2f128_pd(r1, r3, 0x20);
                            let n3 = _mm256_permute2f128_pd(r1, r3, 0x31);
                            r0 = n0;
                            r2 = n2;
                            r1 = n1;
                            r3 = n3;
                        }
                        _ => unreachable!("invalid reg3q Swap pair"),
                    },
                }
            }

            _mm256_storeu_pd(ptr, r0);
            _mm256_storeu_pd(ptr.add(4), r1);
            _mm256_storeu_pd(ptr.add(8), r2);
            _mm256_storeu_pd(ptr.add(12), r3);
        }
    }
}

fn apply_reg3q_tile_scalar(tile: &mut [Complex64], ops: &[Reg3qOp]) {
    for blk in tile.as_chunks_mut::<8>().0 {
        for op in ops {
            match *op {
                Reg3qOp::Gate1q { q, m } => {
                    let bit = 1usize << q;
                    for i in 0..8 {
                        if i & bit == 0 {
                            let (a, b) = (blk[i], blk[i | bit]);
                            blk[i] = m[0][0] * a + m[0][1] * b;
                            blk[i | bit] = m[1][0] * a + m[1][1] * b;
                        }
                    }
                }
                Reg3qOp::Cx { control, target } => {
                    let cb = 1usize << control;
                    let tb = 1usize << target;
                    for i in 0..8 {
                        if (i & cb) != 0 && (i & tb) == 0 {
                            blk.swap(i, i | tb);
                        }
                    }
                }
                Reg3qOp::Swap { lo, hi } => {
                    let lb = 1usize << lo;
                    let hb = 1usize << hi;
                    for i in 0..8 {
                        if (i & lb) != 0 && (i & hb) == 0 {
                            blk.swap(i, i ^ lb ^ hb);
                        }
                    }
                }
            }
        }
    }
}
