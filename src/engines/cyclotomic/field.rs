//! 31-bit NTT prime fields and Montgomery arithmetic embedding `Z[w_16, 1/2]` into `F_p`.

/// Verified 31-bit NTT primes (`p < 2^31`, `16 | (p - 1)`) with primitive roots.
pub(crate) const PRIMES: [(u32, u32); 3] = [
    (998_244_353, 3),    // 119 * 2^23 + 1
    (2_113_929_217, 5),  // 63 * 2^25 + 1
    (2_013_265_921, 31), // 15 * 2^27 + 1
];

/// Montgomery parameters and cyclotomic root constants for one prime `p < 2^31`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrimeField {
    pub(crate) p: u32,
    /// `-p^{-1} mod 2^32`, satisfying `p.wrapping_mul(p_inv_neg) == u32::MAX`.
    pub(crate) p_inv_neg: u32,
    /// `2^32 mod p` (Montgomery representation of `1`).
    pub(crate) mont_one: u32,
    /// `2^64 mod p` (for converting standard residues into Montgomery form).
    pub(crate) r2: u32,
    /// Primitive 16th root of unity `w_16 = e^{i pi / 8}` in Montgomery form.
    pub(crate) w16: u32,
    /// Primitive 8th root of unity `w_8 = w_16^2 = e^{i pi / 4}` in Montgomery form.
    pub(crate) w8: u32,
    /// Conjugate `w_8^7 = e^{-i pi / 4}` in Montgomery form.
    pub(crate) w8_inv: u32,
    /// Imaginary unit `i = w_8^2` in Montgomery form.
    pub(crate) imag: u32,
    /// `-i = w_8^6` in Montgomery form.
    pub(crate) neg_imag: u32,
    /// `1 / sqrt(2) = (w_8 + w_8^7) / 2` in Montgomery form.
    pub(crate) inv_sqrt2: u32,
    /// `(1 + i) / 2 = w_8 / sqrt(2)` in Montgomery form (diagonal entry of `SX`).
    pub(crate) sx_diag: u32,
    /// `(1 - i) / 2 = w_8^7 / sqrt(2)` in Montgomery form (anti-diagonal entry of `SX`).
    pub(crate) sx_off: u32,
}

impl PrimeField {
    pub(crate) fn for_index(idx: usize) -> Self {
        let (p, g) = PRIMES[idx];
        Self::new(p, g)
    }

    pub(crate) fn new(p: u32, primitive_root: u32) -> Self {
        debug_assert!(p < (1u32 << 31));
        debug_assert!((p - 1).is_multiple_of(16));

        let p_inv_neg = compute_neg_inv_mod_2_32(p);
        let mont_one = ((1u64 << 32) % u64::from(p)) as u32;
        let r2 = ((1u128 << 64) % u128::from(p)) as u32;

        let w16_std = pow_mod(primitive_root, (p - 1) / 16, p);
        let w8_std = mul_mod(w16_std, w16_std, p);
        let w8_inv_std = pow_mod(w8_std, 7, p);
        let imag_std = mul_mod(w8_std, w8_std, p);
        let neg_imag_std = if imag_std == 0 { 0 } else { p - imag_std };
        let sqrt2_std = add_mod(w8_std, w8_inv_std, p);
        let inv2_std = p.div_ceil(2);
        let inv_sqrt2_std = mul_mod(sqrt2_std, inv2_std, p);
        let sx_diag_std = mul_mod(w8_std, inv_sqrt2_std, p);
        let sx_off_std = mul_mod(w8_inv_std, inv_sqrt2_std, p);

        let mut field = Self {
            p,
            p_inv_neg,
            mont_one,
            r2,
            w16: 0,
            w8: 0,
            w8_inv: 0,
            imag: 0,
            neg_imag: 0,
            inv_sqrt2: 0,
            sx_diag: 0,
            sx_off: 0,
        };
        field.w16 = field.to_mont(w16_std);
        field.w8 = field.to_mont(w8_std);
        field.w8_inv = field.to_mont(w8_inv_std);
        field.imag = field.to_mont(imag_std);
        field.neg_imag = field.to_mont(neg_imag_std);
        field.inv_sqrt2 = field.to_mont(inv_sqrt2_std);
        field.sx_diag = field.to_mont(sx_diag_std);
        field.sx_off = field.to_mont(sx_off_std);
        field
    }

    #[inline(always)]
    pub(crate) fn add(&self, a: u32, b: u32) -> u32 {
        add_mod(a, b, self.p)
    }

    #[inline(always)]
    pub(crate) fn sub(&self, a: u32, b: u32) -> u32 {
        sub_mod(a, b, self.p)
    }

    #[inline(always)]
    pub(crate) fn neg(&self, a: u32) -> u32 {
        if a == 0 { 0 } else { self.p - a }
    }

    #[inline(always)]
    pub(crate) fn mont_mul(&self, a: u32, b: u32) -> u32 {
        let t = u64::from(a) * u64::from(b);
        let m = (t as u32).wrapping_mul(self.p_inv_neg);
        let u = ((t + u64::from(m) * u64::from(self.p)) >> 32) as u32;
        if u >= self.p { u - self.p } else { u }
    }

    #[inline(always)]
    pub(crate) fn to_mont(self, x: u32) -> u32 {
        self.mont_mul(x % self.p, self.r2)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn decode_mont(self, x: u32) -> u32 {
        let t = u64::from(x);
        let m = (t as u32).wrapping_mul(self.p_inv_neg);
        let u = ((t + u64::from(m) * u64::from(self.p)) >> 32) as u32;
        if u >= self.p { u - self.p } else { u }
    }

    /// Montgomery representation of `w_16^k` for any signed step `k`.
    pub(crate) fn w16_pow(&self, k: i32) -> u32 {
        let step = k.rem_euclid(16) as u32;
        let mut acc = self.mont_one;
        for _ in 0..step {
            acc = self.mont_mul(acc, self.w16);
        }
        acc
    }

    /// Montgomery representation of `w_8^k` for any signed step `k`.
    pub(crate) fn w8_pow(&self, k: i32) -> u32 {
        self.w16_pow(k.rem_euclid(8) * 2)
    }

    /// Montgomery representation of `cos(k * pi / 4)` for `k in Z`.
    pub(crate) fn cos_quarter_pi(&self, k: i32) -> u32 {
        match k.rem_euclid(8) {
            0 => self.mont_one,
            1 | 7 => self.inv_sqrt2,
            2 | 6 => 0,
            3 | 5 => self.neg(self.inv_sqrt2),
            4 => self.neg(self.mont_one),
            _ => unreachable!(),
        }
    }

    /// Montgomery representation of `sin(k * pi / 4)` for `k in Z`.
    pub(crate) fn sin_quarter_pi(&self, k: i32) -> u32 {
        self.cos_quarter_pi(k - 2)
    }

    /// Whether a Montgomery scalar `c` satisfies `c^16 == 1 (mod p)`.
    pub(crate) fn is_16th_root_of_unity(&self, c_mont: u32) -> bool {
        if c_mont == 0 {
            return false;
        }
        let mut x = c_mont;
        for _ in 0..4 {
            x = self.mont_mul(x, x);
        }
        x == self.mont_one
    }
}

#[inline(always)]
fn add_mod(a: u32, b: u32, p: u32) -> u32 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

#[inline(always)]
fn sub_mod(a: u32, b: u32, p: u32) -> u32 {
    if a >= b { a - b } else { a + p - b }
}

#[inline(always)]
fn mul_mod(a: u32, b: u32, p: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) % u64::from(p)) as u32
}

pub(crate) fn pow_mod(mut base: u32, mut exp: u32, p: u32) -> u32 {
    let mut acc = 1u32;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod(acc, base, p);
        }
        base = mul_mod(base, base, p);
        exp >>= 1;
    }
    acc
}

/// Iterative inversion mod `2^32` returning `-p^{-1} mod 2^32`.
fn compute_neg_inv_mod_2_32(p: u32) -> u32 {
    let mut inv = 1u32;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(inv)));
    }
    inv.wrapping_neg()
}
