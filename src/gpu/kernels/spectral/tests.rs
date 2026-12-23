const G16_MOD: [u32; 16] = [
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191,
];
const G16_INV_MS: [u32; 16] = [
    71, 133, 203, 181, 187, 147, 164, 88, 130, 123, 90, 43, 48, 43, 152, 54,
];
const G16_W0: [u32; 16] = [
    0x0000_0000,
    0x0101_0101,
    0x8eac_040c,
    0xd010_5198,
    0xf390_1095,
    0x010f_ef01,
    0x09a3_e202,
    0x328a_7012,
    0xef3b_3fb8,
    0xa265_7f70,
    0x89c2_024c,
    0xad7f_64b4,
    0x2029_2a74,
    0x3fac_d51e,
    0x0153_9095,
    0x02ae_3da8,
];
const G16_W1: [u32; 16] = [
    0x0000_0000,
    0x0101_0101,
    0xeecc_652f,
    0x465f_df5c,
    0x3901_0953,
    0xef01_0fef,
    0xa0ab_6179,
    0x4651_4e02,
    0x3130_11e2,
    0x7549_4dd0,
    0x3840_4978,
    0x53b7_342b,
    0xa217_27e1,
    0x4f44_df83,
    0x6f6b_70bf,
    0x22d9_2182,
];
const G16_W2: [u32; 16] = [
    0x0000_0000,
    0x0101_0101,
    0x51f5_e1a4,
    0x7d73_4041,
    0x9010_953f,
    0x0fef_010f,
    0x75d3_0336,
    0x08ca_29c0,
    0xb3fb_8744,
    0xc67c_0d88,
    0x0809_2f11,
    0x3de0_7479,
    0x3b2d_066e,
    0x725a_f6e7,
    0x8f40_feac,
    0xc506_b39a,
];
const G16_W3: [u32; 16] = [
    0x0100_0000,
    0x0101_0101,
    0x0103_091b,
    0x0105_197f,
    0x0109_53f3,
    0x010f_ef01,
    0x0112_358e,
    0x0119_4538,
    0x011e_2ef3,
    0x0120_b470,
    0x0125_e227,
    0x0136_98df,
    0x0149_539e,
    0x014c_ab88,
    0x0153_9094,
    0x0157_1ed3,
];
// Matches `SPECTRAL_G16_M_MANT` (`0x1.24579354eab85p-1`) and `SPECTRAL_G16_M_EXP = 126`.
const G16_M_MANT: f64 = f64::from_bits(0x3fe2_4579_354e_ab85);
const G16_M_EXP: i32 = 126;

fn crt128_reconstruct(x: i128) -> f64 {
    let mut sum_hi = 0u64;
    let mut sum_lo = 0u64;
    for s in 0..16 {
        let mi = i128::from(G16_MOD[s]);
        let r = x.rem_euclid(mi) as u64;
        let u = (r * u64::from(G16_INV_MS[s])) % u64::from(G16_MOD[s]);
        let p0 = u * u64::from(G16_W0[s]) + (sum_lo & 0xFFFF_FFFF);
        let p1 = u * u64::from(G16_W1[s]) + (sum_lo >> 32) + (p0 >> 32);
        sum_lo = (p1 << 32) | (p0 & 0xFFFF_FFFF);
        let p2 = u * u64::from(G16_W2[s]) + (p1 >> 32);
        sum_hi = sum_hi
            .wrapping_add((u * u64::from(G16_W3[s])) << 32)
            .wrapping_add(p2);
    }
    let neg = (sum_hi >> 63) != 0;
    let (mut hi, mut lo) = (sum_hi, sum_lo);
    if neg {
        lo = (!lo).wrapping_add(1);
        hi = (!hi).wrapping_add(u64::from(lo == 0));
    }
    if hi == 0 && lo == 0 {
        return 0.0;
    }
    let (top, shift) = if hi != 0 {
        let lz = hi.leading_zeros() as i32;
        let top = if lz == 0 {
            hi
        } else {
            (hi << lz) | (lo >> (64 - lz))
        };
        (top, 64 - lz)
    } else {
        let lz = lo.leading_zeros() as i32;
        (lo << lz, -lz)
    };
    let val = (top as f64) * G16_M_MANT;
    let exp_adj = G16_M_EXP + shift - 128;
    let signed = if neg { -val } else { val };
    signed * 2.0_f64.powi(exp_adj)
}

const G16_BARRETT64: [u64; 16] = [
    0x0100_0000_0000_0000,
    0x0101_0101_0101_0101,
    0x0103_091b_51f5_e1a4,
    0x0105_197f_7d73_4041,
    0x0109_53f3_9010_953f,
    0x010f_ef01_0fef_010f,
    0x0112_358e_75d3_0336,
    0x0119_4538_08ca_29c0,
    0x011e_2ef3_b3fb_8744,
    0x0120_b470_c67c_0d88,
    0x0125_e227_0809_2f11,
    0x0136_98df_3de0_7479,
    0x0149_539e_3b2d_066e,
    0x014c_ab88_725a_f6e7,
    0x0153_9094_8f40_feac,
    0x0157_1ed3_c506_b39a,
];
const G16_BARRETT32: [u32; 16] = [
    0x0100_0000,
    0x0101_0101,
    0x0103_091b,
    0x0105_197f,
    0x0109_53f3,
    0x010f_ef01,
    0x0112_358e,
    0x0119_4538,
    0x011e_2ef3,
    0x0120_b470,
    0x0125_e227,
    0x0136_98df,
    0x0149_539e,
    0x014c_ab88,
    0x0153_9094,
    0x0157_1ed3,
];

#[test]
fn g16_crt128_constants_round_trip() {
    for s in 0..16 {
        let m = u128::from(G16_MOD[s]);
        assert_eq!(G16_BARRETT64[s], ((1u128 << 64) / m) as u64);
        assert_eq!(
            G16_BARRETT32[s],
            ((1u64 << 32) / u64::from(G16_MOD[s])) as u32
        );
        // Verify Barrett reduction matches exact modulo across extreme signed 40-bit inputs.
        for &c_val in &[
            0i64,
            1,
            -1,
            i64::from(G16_MOD[s]),
            -i64::from(G16_MOD[s]),
            1i64 << 35,
            -(1i64 << 35),
            (1i64 << 38) - 1,
            -((1i64 << 38) - 1),
        ] {
            let neg = c_val < 0;
            let ac = c_val.unsigned_abs();
            let q = ((u128::from(ac) * u128::from(G16_BARRETT64[s])) >> 64) as u64;
            let mut r = (ac - q * u64::from(G16_MOD[s])) as u32;
            if r >= G16_MOD[s] {
                r -= G16_MOD[s];
            }
            if neg && r != 0 {
                r = G16_MOD[s] - r;
            }
            assert_eq!(r, c_val.rem_euclid(i64::from(G16_MOD[s])) as u32);
            let prod = r * G16_INV_MS[s];
            let q2 = ((u64::from(prod) * u64::from(G16_BARRETT32[s])) >> 32) as u32;
            let mut u = prod - q2 * G16_MOD[s];
            if u >= G16_MOD[s] {
                u -= G16_MOD[s];
            }
            assert_eq!(u, prod % G16_MOD[s]);
        }
    }
    assert_eq!(crt128_reconstruct(0), 0.0);
    for x in [
        1i128,
        -1,
        1 << 52,
        -(1 << 52),
        1 << 104,
        -(1 << 104),
        (1i128 << 122) - 1,
        -((1i128 << 122) - 1),
    ] {
        let got = crt128_reconstruct(x);
        let expected = x as f64;
        let abs_err = (got - expected).abs();
        // Fixed rounding of `w_s = round(2^128 / m_s)` bounds additive integer error <= 300.
        let tol = 300.0_f64.max(expected.abs() * 1e-15);
        assert!(
            abs_err <= tol,
            "CRT128 mismatch for x={x}: got={got}, expected={expected}, abs_err={abs_err}"
        );
    }
}
