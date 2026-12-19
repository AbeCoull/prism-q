//! Kani proofs and unit tests for hyper tableau AVX2 kernels and index helpers.

use super::hyper_tableau::{
    MAX_QUBITS, eval_classical_condition, two_slices_mut, working_set_bytes,
};
use crate::circuit::ClassicalCondition;

#[cfg(target_arch = "x86_64")]
mod avx2_equiv {
    use super::super::hyper_tableau::avx2;

    fn assert_eq4(a: &[u64; 4], b: &[u64; 4]) {
        for r in 0..4 {
            assert_eq!(a[r], b[r]);
        }
    }

    pub(super) fn check_pauli(x: [u64; 4], z: [u64; 4], phase: [u64; 4], mask: u64) {
        let mut px_s = phase;
        for r in 0..4 {
            px_s[r] ^= z[r] & mask;
        }
        let mut px_v = phase;
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_x(&z, &mut px_v, mask) };
        assert_eq4(&px_v, &px_s);
        for r in 0..4 {
            assert_eq!(px_v[r] & !mask, phase[r] & !mask);
        }

        let mut pz_s = phase;
        for r in 0..4 {
            pz_s[r] ^= x[r] & mask;
        }
        let mut pz_v = phase;
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_z(&x, &mut pz_v, mask) };
        assert_eq4(&pz_v, &pz_s);
        for r in 0..4 {
            assert_eq!(pz_v[r] & !mask, phase[r] & !mask);
        }

        let mut py_s = phase;
        for r in 0..4 {
            py_s[r] ^= (x[r] ^ z[r]) & mask;
        }
        let mut py_v = phase;
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_y(&x, &z, &mut py_v, mask) };
        assert_eq4(&py_v, &py_s);
        for r in 0..4 {
            assert_eq!(py_v[r] & !mask, phase[r] & !mask);
        }
    }

    pub(super) fn check_1q_clifford(x: [u64; 4], z: [u64; 4], phase: [u64; 4], mask: u64) {
        // H
        let (mut hx_s, mut hz_s, mut hp_s) = (x, z, phase);
        for r in 0..4 {
            let (xr, zr) = (hx_s[r], hz_s[r]);
            hp_s[r] ^= (xr & zr) & mask;
            let diff = (xr ^ zr) & mask;
            hx_s[r] = xr ^ diff;
            hz_s[r] = zr ^ diff;
        }
        let (mut hx_v, mut hz_v, mut hp_v) = (x, z, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_h(&mut hx_v, &mut hz_v, &mut hp_v, mask) };
        assert_eq4(&hx_v, &hx_s);
        assert_eq4(&hz_v, &hz_s);
        assert_eq4(&hp_v, &hp_s);
        for r in 0..4 {
            assert_eq!(hx_v[r] & !mask, x[r] & !mask);
            assert_eq!(hz_v[r] & !mask, z[r] & !mask);
            assert_eq!(hp_v[r] & !mask, phase[r] & !mask);
        }

        // S
        let (mut sz_s, mut sp_s) = (z, phase);
        for r in 0..4 {
            let xm = x[r] & mask;
            sp_s[r] ^= xm & sz_s[r];
            sz_s[r] ^= xm;
        }
        let (mut sz_v, mut sp_v) = (z, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_s(&x, &mut sz_v, &mut sp_v, mask) };
        assert_eq4(&sz_v, &sz_s);
        assert_eq4(&sp_v, &sp_s);

        // Sdg
        let (mut dz_s, mut dp_s) = (z, phase);
        for r in 0..4 {
            let xm = x[r] & mask;
            dp_s[r] ^= xm & !dz_s[r];
            dz_s[r] ^= xm;
        }
        let (mut dz_v, mut dp_v) = (z, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_sdg(&x, &mut dz_v, &mut dp_v, mask) };
        assert_eq4(&dz_v, &dz_s);
        assert_eq4(&dp_v, &dp_s);

        // SX
        let (mut sx_s, mut sxp_s) = (x, phase);
        for r in 0..4 {
            let zm = z[r] & mask;
            sxp_s[r] ^= !sx_s[r] & zm;
            sx_s[r] ^= zm;
        }
        let (mut sx_v, mut sxp_v) = (x, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_sx(&mut sx_v, &z, &mut sxp_v, mask) };
        assert_eq4(&sx_v, &sx_s);
        assert_eq4(&sxp_v, &sxp_s);

        // SXdg
        let (mut sdx_s, mut sdxp_s) = (x, phase);
        for r in 0..4 {
            let zm = z[r] & mask;
            sdxp_s[r] ^= sdx_s[r] & zm;
            sdx_s[r] ^= zm;
        }
        let (mut sdx_v, mut sdxp_v) = (x, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_sxdg(&mut sdx_v, &z, &mut sdxp_v, mask) };
        assert_eq4(&sdx_v, &sdx_s);
        assert_eq4(&sdxp_v, &sdxp_s);
    }

    pub(super) fn check_2q_clifford(
        xc: [u64; 4],
        xt: [u64; 4],
        zc: [u64; 4],
        zt: [u64; 4],
        phase: [u64; 4],
        mask: u64,
    ) {
        // CX
        let (mut xt_s, mut zc_s, mut p_s) = (xt, zc, phase);
        for r in 0..4 {
            let xcm = xc[r] & mask;
            let ztm = zt[r] & mask;
            p_s[r] ^= xcm & zt[r] & !(xt_s[r] ^ zc_s[r]);
            xt_s[r] ^= xcm;
            zc_s[r] ^= ztm;
        }
        let (mut xt_v, mut zc_v, mut p_v) = (xt, zc, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_cx(&xc, &mut xt_v, &mut zc_v, &zt, &mut p_v, mask) };
        assert_eq4(&xt_v, &xt_s);
        assert_eq4(&zc_v, &zc_s);
        assert_eq4(&p_v, &p_s);

        // CZ
        let (mut za_s, mut zb_s, mut cp_s) = (zc, zt, phase);
        for r in 0..4 {
            let xam = xc[r] & mask;
            let xbm = xt[r] & mask;
            cp_s[r] ^= xam & xt[r] & (za_s[r] ^ zb_s[r]);
            za_s[r] ^= xbm;
            zb_s[r] ^= xam;
        }
        let (mut za_v, mut zb_v, mut cp_v) = (zc, zt, phase);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_cz(&xc, &xt, &mut za_v, &mut zb_v, &mut cp_v, mask) };
        assert_eq4(&za_v, &za_s);
        assert_eq4(&zb_v, &zb_s);
        assert_eq4(&cp_v, &cp_s);

        // SWAP
        let (mut sxa_s, mut sxb_s, mut sza_s, mut szb_s) = (xc, xt, zc, zt);
        for r in 0..4 {
            let dx = (sxa_s[r] ^ sxb_s[r]) & mask;
            let dz = (sza_s[r] ^ szb_s[r]) & mask;
            sxa_s[r] ^= dx;
            sxb_s[r] ^= dx;
            sza_s[r] ^= dz;
            szb_s[r] ^= dz;
        }
        let (mut sxa_v, mut sxb_v, mut sza_v, mut szb_v) = (xc, xt, zc, zt);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe { avx2::apply_swap(&mut sxa_v, &mut sxb_v, &mut sza_v, &mut szb_v, mask) };
        assert_eq4(&sxa_v, &sxa_s);
        assert_eq4(&sxb_v, &sxb_s);
        assert_eq4(&sza_v, &sza_s);
        assert_eq4(&szb_v, &szb_s);
    }

    pub(super) fn check_rowmul_sweep(
        sx: u64,
        sz: u64,
        row_mask: [u64; 4],
        dx: [u64; 4],
        dz: [u64; 4],
        acc_lo: [u64; 4],
        acc_hi: [u64; 4],
    ) {
        let (mut dx_s, mut dz_s, mut lo_s, mut hi_s) = (dx, dz, acc_lo, acc_hi);
        for r in 0..4 {
            let rm = row_mask[r];
            let x1 = sx & rm;
            let z1 = sz & rm;
            let x2 = dx_s[r];
            let z2 = dz_s[r];
            let x3 = x1 ^ x2;
            let z3 = z1 ^ z2;
            dx_s[r] = x3;
            dz_s[r] = z3;
            let y1 = x1 & z1;
            let y2 = x2 & z2;
            let y3 = x3 & z3;
            let lo_q = y1 ^ y2 ^ y3;
            let hi_q = ((y1 & y2) | (!(y1 | y2) & y3)) ^ (z1 & x2);
            let carry = lo_s[r] & lo_q;
            lo_s[r] ^= lo_q;
            hi_s[r] ^= hi_q ^ carry;
        }
        let (mut dx_v, mut dz_v, mut lo_v, mut hi_v) = (dx, dz, acc_lo, acc_hi);
        // SAFETY: AVX2 detected by caller or modeled by Kani; slices have length 4.
        unsafe {
            avx2::rowmul_qubit_sweep(
                sx, sz, &row_mask, &mut dx_v, &mut dz_v, &mut lo_v, &mut hi_v,
            );
        }
        assert_eq4(&dx_v, &dx_s);
        assert_eq4(&dz_v, &dz_s);
        assert_eq4(&lo_v, &lo_s);
        assert_eq4(&hi_v, &hi_s);
        for r in 0..4 {
            let inactive = !row_mask[r];
            assert_eq!(dx_v[r] & inactive, dx[r] & inactive);
            assert_eq!(dz_v[r] & inactive, dz[r] & inactive);
            assert_eq!(lo_v[r] & inactive, acc_lo[r] & inactive);
            assert_eq!(hi_v[r] & inactive, acc_hi[r] & inactive);
        }
    }
}

fn check_two_slices_mut(n: usize, stride: usize, a: usize, b: usize) {
    let mut buf = [0u64; 32];
    let used = n * stride;
    for (i, slot) in buf[..used].iter_mut().enumerate() {
        *slot = i as u64 + 1;
    }
    let (sa, sb) = two_slices_mut(&mut buf[..used], stride, a, b);
    assert_eq!(sa.len(), stride);
    assert_eq!(sb.len(), stride);
    assert_eq!(sa[0], (a * stride) as u64 + 1);
    assert_eq!(sb[0], (b * stride) as u64 + 1);
    sa[0] = 0xAA;
    sb[0] = 0xBB;
    assert_eq!(buf[a * stride], 0xAA);
    assert_eq!(buf[b * stride], 0xBB);
}

fn check_eval_condition_partition(
    cbits: &[u64; 4],
    active: u64,
    offset: usize,
    size: usize,
    value: u64,
) {
    let bit_one = eval_classical_condition(&ClassicalCondition::BitIsOne(offset), cbits, active);
    let bit_zero = eval_classical_condition(&ClassicalCondition::BitIsZero(offset), cbits, active);
    assert_eq!(bit_one & bit_zero, 0);
    assert_eq!(bit_one | bit_zero, active);

    let eq = eval_classical_condition(
        &ClassicalCondition::RegisterEquals {
            offset,
            size,
            value,
        },
        cbits,
        active,
    );
    let neq = eval_classical_condition(
        &ClassicalCondition::RegisterNotEquals {
            offset,
            size,
            value,
        },
        cbits,
        active,
    );
    assert_eq!(eq & neq, 0);
    assert_eq!(eq | neq, active);
    assert_eq!(eq & !active, 0);
    assert_eq!(neq & !active, 0);
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[kani::proof]
    #[kani::unwind(6)]
    fn hyper_tableau_avx2_apply_pauli() {
        avx2_equiv::check_pauli(kani::any(), kani::any(), kani::any(), kani::any());
    }

    #[cfg(target_arch = "x86_64")]
    #[kani::proof]
    #[kani::unwind(6)]
    fn hyper_tableau_avx2_apply_1q_clifford() {
        avx2_equiv::check_1q_clifford(kani::any(), kani::any(), kani::any(), kani::any());
    }

    #[cfg(target_arch = "x86_64")]
    #[kani::proof]
    #[kani::unwind(6)]
    fn hyper_tableau_avx2_apply_2q_clifford() {
        avx2_equiv::check_2q_clifford(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[kani::proof]
    #[kani::unwind(6)]
    fn hyper_tableau_avx2_rowmul_qubit_sweep() {
        avx2_equiv::check_rowmul_sweep(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
        );
    }

    #[kani::proof]
    #[kani::unwind(34)]
    fn hyper_tableau_two_slices_mut_disjoint_in_bounds() {
        let n: usize = kani::any();
        let stride: usize = kani::any();
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume((2..=8).contains(&n));
        kani::assume((1..=4).contains(&stride));
        kani::assume(a < n && b < n && a != b);
        check_two_slices_mut(n, stride, a, b);
    }

    #[kani::proof]
    fn hyper_tableau_working_set_bytes_no_overflow() {
        let n: usize = kani::any();
        kani::assume((1..=MAX_QUBITS).contains(&n));
        let bytes = working_set_bytes(n);
        assert!(bytes > 0);
        if n > 1 {
            assert!(bytes > working_set_bytes(n - 1));
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn hyper_tableau_eval_classical_condition_partitions_active() {
        let cbits: [u64; 4] = kani::any();
        let active: u64 = kani::any();
        let offset: usize = kani::any();
        let size: usize = kani::any();
        let value: u64 = kani::any();
        kani::assume(offset < 4);
        kani::assume(size <= 4 - offset);
        check_eval_condition_partition(&cbits, active, offset, size, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn hyper_tableau_proof_helpers_hold() {
        for n in 2..=8 {
            for stride in 1..=4 {
                for a in 0..n {
                    for b in 0..n {
                        if a != b {
                            check_two_slices_mut(n, stride, a, b);
                        }
                    }
                }
            }
        }
        let mut prev = 0;
        for n in 1..=MAX_QUBITS {
            let b = working_set_bytes(n);
            assert!(b > prev);
            prev = b;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for _ in 0..64 {
            let cbits = [rng.random(), rng.random(), rng.random(), rng.random()];
            let active = rng.random();
            for offset in 0..4 {
                for size in 0..=(4 - offset) {
                    let value = rng.random::<u64>() & 0x1F;
                    check_eval_condition_partition(&cbits, active, offset, size, value);
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let next_arr = |r: &mut ChaCha8Rng| [r.random(), r.random(), r.random(), r.random()];
            for _ in 0..64 {
                let mask = rng.random();
                avx2_equiv::check_pauli(
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    mask,
                );
                avx2_equiv::check_1q_clifford(
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    mask,
                );
                avx2_equiv::check_2q_clifford(
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    mask,
                );
                let sx = rng.random();
                let sz = rng.random();
                avx2_equiv::check_rowmul_sweep(
                    sx,
                    sz,
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                    next_arr(&mut rng),
                );
            }
        }
    }
}
