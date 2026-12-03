//! Chained-Cat stabilizer decomposition and FastNorm sequential Born sampling for
//! terminal Clifford+T circuits past the split register cap.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;
use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::clifford_register::{
    ProductGauge, RegisterGate, RegisterPauli, bit, diagonalize_plan, measured_rows,
};
use crate::circuit::Circuit;
use crate::error::Result;
use crate::limits::ResolvedLimits;

/// Default equatorial samples `L` per sequential FastNorm step.
pub(in crate::sim) const DEFAULT_FASTNORM_SAMPLES: usize = 64;

/// Default remaining register width at which sampling switches to exact dense contraction.
pub(in crate::sim) const DEFAULT_FASTNORM_TAIL_QUBITS: usize = 8;

/// Maximum exact tail width supported by the stack contraction buffer (`2^10` amplitudes).
const MAX_TAIL_QUBITS: usize = 10;

/// Maximum active T count accepted by the Chained-Cat FastNorm fallback.
pub(in crate::sim) const MAX_FASTNORM_T: usize = 32;

/// Maximum stabilizer terms accepted by the Chained-Cat FastNorm fallback.
pub(in crate::sim) const MAX_FASTNORM_TERMS: usize = 16_384;

/// Maximum qubits held inside a compact Q-form stabilizer state (covers `t <= 32` plus
/// temporary ancillas during `cat_6` chaining).
const MAX_QFORM_QUBITS: usize = 40;

const PHASE4_LUT: [Complex64; 4] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 1.0),
    Complex64::new(-1.0, 0.0),
    Complex64::new(0.0, -1.0),
];

/// Configuration for [`FastNormSampler`].
#[derive(Clone, Copy, Debug)]
pub(in crate::sim) struct FastNormConfig {
    /// Equatorial stabilizer samples `L` used to estimate each conditional norm.
    pub(in crate::sim) num_samples: usize,
    /// Remaining qubit count at or below which sampling switches to exact dense contraction.
    pub(in crate::sim) tail_qubits: usize,
}

impl Default for FastNormConfig {
    fn default() -> Self {
        Self {
            num_samples: DEFAULT_FASTNORM_SAMPLES,
            tail_qubits: DEFAULT_FASTNORM_TAIL_QUBITS,
        }
    }
}

/// Exact number of stabilizer terms in the Chained-Cat decomposition of `|T>^{\otimes t}`.
///
/// Uses `|cat_{4l+2}>` of rank `3^l` from chaining `l` copies of `|cat_6>`, giving
/// `2 * 3^l` terms for `t = 4l + 2` and `t = 4l + 1`, and `4 * 3^{l-1}` terms for
/// `t = 4l` and `t = 4l - 1`. Returns `None` on `usize` overflow.
pub(in crate::sim) fn chained_cat_term_count(t: usize) -> Option<usize> {
    if t == 0 {
        return Some(1);
    }
    if t <= 2 {
        return Some(2);
    }
    match t % 4 {
        1 => {
            let l = (t - 1) / 4;
            3usize.checked_pow(l as u32)?.checked_mul(2)
        }
        2 => {
            let l = (t - 2) / 4;
            3usize.checked_pow(l as u32)?.checked_mul(2)
        }
        3 => {
            let l = (t + 1) / 4;
            3usize.checked_pow((l - 1) as u32)?.checked_mul(4)
        }
        0 => {
            let l = t / 4;
            3usize.checked_pow((l - 1) as u32)?.checked_mul(4)
        }
        _ => unreachable!(),
    }
}

/// Stabilizer state in Bravyi-Gosset quadratic form on up to `MAX_QFORM_QUBITS` qubits:
/// `coeff * 2^(-dim/2) * sum_{y in F2^dim} i^(l1.y + 2 l2.y + 2 y^T Q y) |h ^ G y>`.
#[derive(Clone)]
pub(in crate::sim) struct QState {
    coeff: Complex64,
    h: u64,
    l1: u64,
    l2: u64,
    g: [u64; MAX_QFORM_QUBITS],
    q: [u64; MAX_QFORM_QUBITS],
    dim: u8,
}

impl QState {
    fn basis(coeff: Complex64, h: u64) -> Self {
        Self {
            coeff,
            h,
            l1: 0,
            l2: 0,
            g: [0u64; MAX_QFORM_QUBITS],
            q: [0u64; MAX_QFORM_QUBITS],
            dim: 0,
        }
    }

    #[inline(always)]
    fn dim(&self) -> usize {
        usize::from(self.dim)
    }

    #[inline(always)]
    fn get_l(&self, a: usize) -> u8 {
        (((self.l1 >> a) & 1) + 2 * ((self.l2 >> a) & 1)) as u8
    }

    #[inline(always)]
    fn set_l(&mut self, a: usize, val: u8) {
        let mask = 1u64 << a;
        if val & 1 != 0 {
            self.l1 |= mask;
        } else {
            self.l1 &= !mask;
        }
        if val & 2 != 0 {
            self.l2 |= mask;
        } else {
            self.l2 &= !mask;
        }
    }

    /// Replace `g[dst]` with `g[dst] ^ g[src]` via the variable substitution
    /// `y_src <- y_src ^ y_dst`, keeping the quantum state unchanged.
    fn xor_basis(&mut self, dst: usize, src: usize) {
        debug_assert_ne!(dst, src);
        self.g[dst] ^= self.g[src];
        let l_src = self.get_l(src);
        let l_dst = self.get_l(dst);
        let q_sd = ((self.q[src] >> dst) & 1) as u8;
        self.set_l(dst, (l_dst + l_src + 2 * q_sd) & 3);
        let diff = (self.q[src] & !(1u64 << dst)) ^ (u64::from(l_src & 1) << src);
        self.q[dst] ^= diff;
        let mut bits = diff;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.q[c] ^= 1u64 << dst;
        }
    }

    /// Swap basis coordinates `a` and `b`, preserving the quantum state.
    fn swap_basis(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        self.g.swap(a, b);
        let la = self.get_l(a);
        let lb = self.get_l(b);
        self.set_l(a, lb);
        self.set_l(b, la);
        let qa = self.q[a];
        let qb = self.q[b];
        let d = self.dim();
        for c in 0..d {
            if c == a || c == b {
                continue;
            }
            let ba = (self.q[c] >> a) & 1;
            let bb = (self.q[c] >> b) & 1;
            if ba != bb {
                self.q[c] ^= (1u64 << a) | (1u64 << b);
            }
        }
        let ab = (qa >> b) & 1;
        self.q[a] = (qb & !((1u64 << a) | (1u64 << b))) | (ab << b);
        self.q[b] = (qa & !((1u64 << a) | (1u64 << b))) | (ab << a);
    }

    /// Eliminate qubit bit `q` from all basis vectors except the last (`dim - 1`).
    /// Returns `true` if a pivot was found (now at `dim - 1`), `false` if bit `q` is constant.
    fn pivot_bit_to_last(&mut self, q: usize) -> bool {
        let d = self.dim();
        let bit_mask = 1u64 << q;
        let Some(piv) = (0..d).find(|&a| self.g[a] & bit_mask != 0) else {
            return false;
        };
        for a in (piv + 1)..d {
            if self.g[a] & bit_mask != 0 {
                self.xor_basis(a, piv);
            }
        }
        self.swap_basis(piv, d - 1);
        true
    }

    fn apply_x(&mut self, q: usize) {
        self.h ^= 1u64 << q;
    }

    fn apply_z(&mut self, q: usize) {
        if (self.h >> q) & 1 != 0 {
            self.coeff = -self.coeff;
        }
        let d = self.dim();
        let bit_mask = 1u64 << q;
        for a in 0..d {
            if self.g[a] & bit_mask != 0 {
                self.l2 ^= 1u64 << a;
            }
        }
    }

    /// Multiply by `i^(h_bit ^ (m . y))` (when `dagger` is false) or `(-i)^(h_bit ^ (m . y))`.
    fn apply_phase_mask(&mut self, h_bit: bool, m: u64, dagger: bool) {
        let add_l: u8 = match (h_bit, dagger) {
            (false, false) => 1,
            (true, false) => {
                self.coeff *= Complex64::new(0.0, 1.0);
                3
            }
            (false, true) => 3,
            (true, true) => {
                self.coeff *= Complex64::new(0.0, -1.0);
                1
            }
        };
        let mut bits = m;
        while bits != 0 {
            let a = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let next = (self.get_l(a) + add_l) & 3;
            self.set_l(a, next);
            self.q[a] ^= m & !(1u64 << a);
        }
    }

    fn apply_s(&mut self, q: usize) {
        let m = self.support_mask(q);
        self.apply_phase_mask((self.h >> q) & 1 != 0, m, false);
    }

    fn apply_sdg(&mut self, q: usize) {
        let m = self.support_mask(q);
        self.apply_phase_mask((self.h >> q) & 1 != 0, m, true);
    }

    #[inline]
    fn support_mask(&self, q: usize) -> u64 {
        let d = self.dim();
        let bit_mask = 1u64 << q;
        let mut m = 0u64;
        for a in 0..d {
            if self.g[a] & bit_mask != 0 {
                m |= 1u64 << a;
            }
        }
        m
    }

    fn apply_cx(&mut self, ctrl: usize, tgt: usize) {
        let cm = 1u64 << ctrl;
        let tm = 1u64 << tgt;
        if self.h & cm != 0 {
            self.h ^= tm;
        }
        let d = self.dim();
        for a in 0..d {
            if self.g[a] & cm != 0 {
                self.g[a] ^= tm;
            }
        }
    }

    fn apply_cx_fan(&mut self, controls: u64, tgt: usize) {
        let tm = 1u64 << tgt;
        if (self.h & controls).count_ones() & 1 == 1 {
            self.h ^= tm;
        }
        let d = self.dim();
        for a in 0..d {
            if (self.g[a] & controls).count_ones() & 1 == 1 {
                self.g[a] ^= tm;
            }
        }
    }

    #[cfg(test)]
    fn apply_cz(&mut self, p: usize, q: usize) {
        let hp = (self.h >> p) & 1 != 0;
        let hq = (self.h >> q) & 1 != 0;
        let mp = self.support_mask(p);
        let mq = self.support_mask(q);
        if hp && hq {
            self.coeff = -self.coeff;
        }
        if hp {
            self.l2 ^= mq;
        }
        if hq {
            self.l2 ^= mp;
        }
        self.l2 ^= mp & mq;
        let mut bits = mp;
        while bits != 0 {
            let a = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.q[a] ^= mq & !(1u64 << a);
        }
        let mut bits = mq;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            self.q[b] ^= mp & !(1u64 << b);
        }
    }

    fn apply_h(&mut self, q: usize) {
        let bit_mask = 1u64 << q;
        if !self.pivot_bit_to_last(q) {
            let d = self.dim();
            debug_assert!(d < MAX_QFORM_QUBITS);
            let hq = (self.h >> q) & 1;
            self.h &= !bit_mask;
            self.g[d] = bit_mask;
            self.q[d] = 0;
            self.set_l(d, (2 * hq) as u8);
            self.dim += 1;
            return;
        }
        let d = self.dim();
        let last = d - 1;
        let g_rest = self.g[last] & !bit_mask;
        if g_rest != 0 {
            // Check whether g_rest lies in span(g[0..last]).
            let mut basis_vec = [0u64; MAX_QFORM_QUBITS];
            let mut basis_piv = [0u32; MAX_QFORM_QUBITS];
            let mut basis_src = [0u64; MAX_QFORM_QUBITS];
            let mut rank = 0usize;
            for a in 0..last {
                let mut v = self.g[a];
                let mut src = 1u64 << a;
                for r in 0..rank {
                    if (v >> basis_piv[r]) & 1 != 0 {
                        v ^= basis_vec[r];
                        src ^= basis_src[r];
                    }
                }
                debug_assert_ne!(v, 0, "QState basis vectors are linearly independent");
                basis_vec[rank] = v;
                basis_piv[rank] = v.trailing_zeros();
                basis_src[rank] = src;
                rank += 1;
            }
            let mut rem = g_rest;
            let mut combo = 0u64;
            for r in 0..rank {
                if (rem >> basis_piv[r]) & 1 != 0 {
                    rem ^= basis_vec[r];
                    combo ^= basis_src[r];
                }
            }
            if rem != 0 {
                // Independent: dimension increases by 1 with new coordinate `z` at index `d`.
                debug_assert!(d < MAX_QFORM_QUBITS);
                let hq = (self.h >> q) & 1;
                self.h &= !bit_mask;
                self.g[last] = g_rest;
                self.g[d] = bit_mask;
                self.set_l(d, (2 * hq) as u8);
                self.q[d] = 1u64 << last;
                self.q[last] |= 1u64 << d;
                self.dim += 1;
                return;
            }
            let mut bits = combo;
            while bits != 0 {
                let a = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.xor_basis(last, a);
            }
        }
        debug_assert_eq!(self.g[last], bit_mask);
        let hq = (self.h >> q) & 1;
        let l_last = self.get_l(last);
        let sub_mask = (1u64 << last) - 1;
        let row_last = self.q[last] & sub_mask;
        if l_last & 1 == 0 {
            // Dimension decreases by 1: z is fixed to l2_last ^ (row_last . y).
            let l2_last = (l_last >> 1) & 1;
            if l2_last != 0 {
                self.h |= bit_mask;
            } else {
                self.h &= !bit_mask;
            }
            let mut bits = row_last;
            while bits != 0 {
                let a = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.g[a] |= bit_mask;
            }
            if hq != 0 {
                if l2_last != 0 {
                    self.coeff = -self.coeff;
                }
                self.l2 ^= row_last;
            }
            self.drop_last();
        } else {
            // Dimension stays the same: coordinate `last` becomes `z`.
            let l2_last = (l_last >> 1) & 1;
            self.coeff *= Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
            self.h &= !bit_mask;
            self.g[last] = bit_mask;
            self.q[last] = 0;
            for c in 0..last {
                self.q[c] &= !(1u64 << last);
            }
            self.set_l(last, (2 * hq) as u8);
            self.apply_phase_mask(l2_last != 0, row_last | (1u64 << last), true);
        }
    }

    #[inline]
    fn drop_last(&mut self) {
        let last = self.dim() - 1;
        let keep = (1u64 << last) - 1;
        self.l1 &= keep;
        self.l2 &= keep;
        self.g[last] = 0;
        self.q[last] = 0;
        for c in 0..last {
            self.q[c] &= keep;
        }
        self.dim -= 1;
    }

    /// Project qubit `q` onto `|outcome>` in place. Returns `false` if the state vanishes.
    fn project_z(&mut self, q: usize, outcome: bool) -> bool {
        let bit_mask = 1u64 << q;
        if !self.pivot_bit_to_last(q) {
            return ((self.h & bit_mask) != 0) == outcome;
        }
        self.project_pivoted_last(q, outcome);
        true
    }

    /// Project qubit `q` onto `|outcome>` when bit `q` has already been pivoted to `dim - 1`.
    #[inline]
    fn project_pivoted_last(&mut self, q: usize, outcome: bool) {
        let last = self.dim() - 1;
        let hq = (self.h >> q) & 1 != 0;
        let y_val = outcome ^ hq;
        self.coeff *= FRAC_1_SQRT_2;
        if y_val {
            self.h ^= self.g[last];
            self.coeff *= PHASE4_LUT[usize::from(self.get_l(last))];
            self.l2 ^= self.q[last];
        }
        self.drop_last();
    }

    /// Clear qubit `q` from the bitmasks (shifting qubits above `q` down by one) after `q`
    /// has been postselected to `|0>`.
    fn remove_zero_qubit(&mut self, q: usize) {
        let drop_bit = |word: u64| -> u64 {
            let low = word & ((1u64 << q) - 1);
            let high = (word >> (q + 1)) << q;
            low | high
        };
        self.h = drop_bit(self.h);
        for a in 0..self.dim() {
            self.g[a] = drop_bit(self.g[a]);
        }
    }

    /// Tensor product `self (qubits 0..n_a) ⊗ other (qubits n_a..n_a+n_b)`.
    fn tensor(&self, n_a: usize, other: &Self) -> Self {
        let d_a = self.dim();
        let d_b = other.dim();
        debug_assert!(d_a + d_b <= MAX_QFORM_QUBITS);
        let mut out = Self {
            coeff: self.coeff * other.coeff,
            h: self.h | (other.h << n_a),
            l1: self.l1 | (other.l1 << d_a),
            l2: self.l2 | (other.l2 << d_a),
            g: [0u64; MAX_QFORM_QUBITS],
            q: [0u64; MAX_QFORM_QUBITS],
            dim: (d_a + d_b) as u8,
        };
        for a in 0..d_a {
            out.g[a] = self.g[a];
            out.q[a] = self.q[a];
        }
        for b in 0..d_b {
            out.g[d_a + b] = other.g[b] << n_a;
            out.q[d_a + b] = other.q[b] << d_a;
        }
        out
    }

    /// Add this state's amplitudes into `amps` over qubits `shift..(shift + rem_qubits)`.
    fn accumulate_shifted(&self, shift: usize, rem_qubits: usize, amps: &mut [Complex64]) {
        let d = self.dim();
        debug_assert!(d <= rem_qubits);
        let mask = (1u64 << rem_qubits) - 1;
        let h_shifted = (self.h >> shift) & mask;
        let scale = self.coeff * pow2_half(-(d as i32));
        if d == 0 {
            amps[h_shifted as usize] += scale;
            return;
        }
        let mut g_shifted = [0u64; MAX_TAIL_QUBITS + 1];
        for (dst, &src) in g_shifted.iter_mut().zip(&self.g[..d]) {
            *dst = (src >> shift) & mask;
        }
        let mut x = h_shifted;
        let mut y = 0u64;
        let mut phase4 = 0u32;
        amps[x as usize] += scale;
        let limit = 1usize << d;
        for step in 1..limit {
            let bit_idx = step.trailing_zeros() as usize;
            let bit_m = 1u64 << bit_idx;
            let adding = (y & bit_m) == 0;
            let l_a = u32::from(self.get_l(bit_idx));
            let cross = ((self.q[bit_idx] & y).count_ones() & 1) * 2;
            if adding {
                phase4 = (phase4 + l_a + cross) & 3;
            } else {
                phase4 = (phase4 + 4 - l_a + cross) & 3;
            }
            y ^= bit_m;
            x ^= g_shifted[bit_idx];
            amps[x as usize] += scale * PHASE4_LUT[phase4 as usize];
        }
    }

    /// Dense statevector expansion for small validation circuits.
    #[cfg(test)]
    pub(in crate::sim) fn accumulate_dense(&self, n_qubits: usize, amps: &mut [Complex64]) {
        let d = self.dim();
        let mask = (1u64 << n_qubits) - 1;
        let scale = self.coeff * pow2_half(-(d as i32));
        let mut x = self.h & mask;
        let mut y = 0u64;
        let mut phase4 = 0u32;
        amps[x as usize] += scale;
        for step in 1..(1usize << d) {
            let bit_idx = step.trailing_zeros() as usize;
            let bit_m = 1u64 << bit_idx;
            let adding = (y & bit_m) == 0;
            let l_a = u32::from(self.get_l(bit_idx));
            let cross = ((self.q[bit_idx] & y).count_ones() & 1) * 2;
            if adding {
                phase4 = (phase4 + l_a + cross) & 3;
            } else {
                phase4 = (phase4 + 4 - l_a + cross) & 3;
            }
            y ^= bit_m;
            x ^= self.g[bit_idx] & mask;
            amps[x as usize] += scale * PHASE4_LUT[phase4 as usize];
        }
    }
}

/// `2^(half_exp / 2)` without integer shift overflow.
#[inline(always)]
fn pow2_half(half_exp: i32) -> f64 {
    let whole = half_exp.div_euclid(2);
    let base = 2.0_f64.powi(whole);
    if half_exp.rem_euclid(2) != 0 {
        base * std::f64::consts::SQRT_2
    } else {
        base
    }
}

/// Base decomposition of `|cat_2> = (|00> + i|11>) / sqrt(2)`.
fn cat2_terms() -> Vec<QState> {
    let mut s = QState::basis(Complex64::new(1.0, 0.0), 0);
    s.g[0] = 0b11;
    s.l1 = 1;
    s.dim = 1;
    vec![s]
}

/// Base decomposition of `|cat_3>` (2 terms).
fn cat3_terms() -> Vec<QState> {
    let t0 = QState::basis(Complex64::new(0.5, -0.5), 0);
    let mut t1 = QState::basis(Complex64::new(0.0, 1.0), 0);
    t1.g[0] = 0b011;
    t1.g[1] = 0b101;
    t1.dim = 2;
    vec![t0, t1]
}

/// Base decomposition of `|cat_4>` (2 terms).
fn cat4_terms() -> Vec<QState> {
    let mut t0 = QState::basis(Complex64::new(0.5, -0.5), 0);
    t0.g[0] = 0b1111;
    t0.l1 = 1;
    t0.l2 = 1;
    t0.dim = 1;

    let mut t1 = QState::basis(Complex64::new(0.0, 1.0), 0);
    t1.g[0] = 0b0011;
    t1.g[1] = 0b0101;
    t1.g[2] = 0b1001;
    t1.dim = 3;
    vec![t0, t1]
}

/// Base decomposition of `|cat_6>` (3 terms).
fn cat6_terms() -> Vec<QState> {
    let mut t0 = QState::basis(Complex64::new(-0.5, 0.5), 0);
    for a in 0..5 {
        t0.g[a] = (1u64 << a) | (1u64 << 5);
    }
    t0.dim = 5;

    let mut t1 = t0.clone();
    t1.coeff = Complex64::new(-0.5, -0.5);
    t1.l2 = 0b11111;
    for a in 0..5 {
        t1.q[a] = 0b11111 ^ (1u64 << a);
    }

    let mut t2 = QState::basis(Complex64::new(0.5, 0.0), 0);
    t2.g[0] = 0b11_1111;
    t2.l1 = 1;
    t2.l2 = 1;
    t2.dim = 1;

    vec![t0, t1, t2]
}

/// Chain `|cat_a>` and `|cat_b>` into `|cat_{a+b-2}> = 2 <Phi|_{a-1, a} (|cat_a> ⊗ |cat_b>)`,
/// where `|Phi> = (|00> + i|11>) / sqrt(2)`.
fn chain_cat(left: &[QState], n_left: usize, right: &[QState], n_right: usize) -> Vec<QState> {
    debug_assert!(n_left + n_right <= MAX_QFORM_QUBITS);
    let p = n_left - 1;
    let q = n_left;
    let mut out = Vec::with_capacity(left.len() * right.len());
    for l in left {
        for r in right {
            let mut state = l.tensor(n_left, r);
            state.apply_cx(p, q);
            if !state.project_z(q, false) {
                continue;
            }
            state.apply_sdg(p);
            state.apply_h(p);
            if !state.project_z(p, false) {
                continue;
            }
            state.coeff *= 2.0;
            state.remove_zero_qubit(q);
            state.remove_zero_qubit(p);
            out.push(state);
        }
    }
    out
}

/// Project the last qubit of `|cat_m>` onto `<0|` and scale by `sqrt(2)` to obtain `|cat_{m-1}>`.
fn drop_cat_qubit(terms: &[QState], m: usize) -> Vec<QState> {
    let last = m - 1;
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        let mut s = term.clone();
        if s.project_z(last, false) {
            s.coeff *= std::f64::consts::SQRT_2;
            s.remove_zero_qubit(last);
            out.push(s);
        }
    }
    out
}

/// Build the Chained-Cat stabilizer decomposition of `|cat_m>` for `m >= 2`.
fn build_cat_state(m: usize) -> Vec<QState> {
    match m {
        2 => cat2_terms(),
        3 => cat3_terms(),
        4 => cat4_terms(),
        5 => drop_cat_qubit(&cat6_terms(), 6),
        6 => cat6_terms(),
        _ => match m % 4 {
            2 => {
                let mut cur = cat6_terms();
                let mut cur_n = 6;
                let c6 = cat6_terms();
                while cur_n < m {
                    cur = chain_cat(&cur, cur_n, &c6, 6);
                    cur_n += 4;
                }
                debug_assert_eq!(cur_n, m);
                cur
            }
            0 => {
                let mut cur = cat4_terms();
                let mut cur_n = 4;
                let c6 = cat6_terms();
                while cur_n < m {
                    cur = chain_cat(&cur, cur_n, &c6, 6);
                    cur_n += 4;
                }
                debug_assert_eq!(cur_n, m);
                cur
            }
            1 | 3 => {
                let even = build_cat_state(m + 1);
                drop_cat_qubit(&even, m + 1)
            }
            _ => unreachable!(),
        },
    }
}

/// Chained-Cat stabilizer decomposition of `|T>^{\otimes t}` where
/// `|T> = (|0> + exp(i pi/4) |1>) / sqrt(2)`.
pub(in crate::sim) fn chained_cat_magic_states(t: usize) -> Vec<QState> {
    if t == 0 {
        return vec![QState::basis(Complex64::new(1.0, 0.0), 0)];
    }
    if t == 1 {
        let t0 = QState::basis(Complex64::new(FRAC_1_SQRT_2, 0.0), 0);
        let t1 = QState::basis(Complex64::new(0.5, 0.5), 1);
        return vec![t0, t1];
    }
    let cat = build_cat_state(t);
    let odd_scale = Complex64::new(0.5, -0.5);
    let mut out = Vec::with_capacity(cat.len() * 2);
    for term in cat {
        let mut odd = term.clone();
        odd.apply_x(0);
        odd.apply_s(0);
        odd.coeff *= odd_scale;

        let mut even = term;
        even.coeff *= FRAC_1_SQRT_2;

        out.push(even);
        out.push(odd);
    }
    out
}

/// Operations compiled once from the product gauge and measurement diagonalization, then
/// applied to each Chained-Cat stabilizer term.
#[derive(Clone, Copy)]
enum QOp {
    H(usize),
    S(usize),
    Sdg(usize),
    X(usize),
    Z(usize),
    Cx(usize, usize),
    CxFan { controls: u64, target: usize },
    ProjectZeroScaleSqrt2(usize),
}

impl QState {
    fn apply_ops(&mut self, ops: &[QOp]) -> bool {
        for &op in ops {
            match op {
                QOp::H(q) => self.apply_h(q),
                QOp::S(q) => self.apply_s(q),
                QOp::Sdg(q) => self.apply_sdg(q),
                QOp::X(q) => self.apply_x(q),
                QOp::Z(q) => self.apply_z(q),
                QOp::Cx(c, t) => self.apply_cx(c, t),
                QOp::CxFan { controls, target } => self.apply_cx_fan(controls, target),
                QOp::ProjectZeroScaleSqrt2(a) => {
                    if !self.project_z(a, false) {
                        return false;
                    }
                    self.coeff *= std::f64::consts::SQRT_2;
                    // Bit `a` is now 0 on h and every g[i]; clear mask explicitly.
                    debug_assert_eq!((self.h >> a) & 1, 0);
                }
            }
        }
        true
    }
}

/// Random equatorial stabilizer state `2^(-m/2) sum_x i^(theta(x)) |x>` over a subset of
/// qubits given by `rem_mask`.
struct EquatorialState {
    a1: u64,
    a2: u64,
    /// `m_mat[r]` is row `r` of the symmetric binary matrix `M_theta = B + diag(a1)`.
    m_mat: [u64; MAX_QFORM_QUBITS],
    /// `b_mat[r]` is row `r` of the strictly off-diagonal symmetric matrix `B`.
    b_mat: [u64; MAX_QFORM_QUBITS],
}

impl EquatorialState {
    fn sample<R: Rng>(rng: &mut R, start_q: usize, end_q: usize) -> Self {
        let rem_mask = if end_q == 64 {
            !0u64 << start_q
        } else {
            ((1u64 << end_q) - 1) & !((1u64 << start_q) - 1)
        };
        let a1 = rng.next_u64() & rem_mask;
        let a2 = rng.next_u64() & rem_mask;
        let mut b_mat = [0u64; MAX_QFORM_QUBITS];
        for r in start_q..end_q {
            let upper_mask = rem_mask & !((1u64 << (r + 1)) - 1);
            let upper = rng.next_u64() & upper_mask;
            b_mat[r] |= upper;
            let mut bits = upper;
            while bits != 0 {
                let s = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                b_mat[s] |= 1u64 << r;
            }
        }
        let mut m_mat = b_mat;
        for (r, row) in m_mat.iter_mut().enumerate().take(end_q).skip(start_q) {
            *row |= a1 & (1u64 << r);
        }
        Self {
            a1,
            a2,
            m_mat,
            b_mat,
        }
    }

    #[inline(always)]
    fn mat_vec(&self, x: u64) -> u64 {
        let mut acc = 0u64;
        let mut bits = x;
        while bits != 0 {
            let r = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            acc ^= self.m_mat[r];
        }
        acc
    }

    /// Evaluate `theta(x) mod 4`.
    #[inline(always)]
    fn eval(&self, x: u64) -> u32 {
        let lin1 = (x & self.a1).count_ones();
        let lin2 = 2 * ((x & self.a2).count_ones() & 1);
        let mut quad_twice = 0u32;
        let mut bits = x;
        while bits != 0 {
            let r = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            quad_twice += (self.b_mat[r] & x).count_ones();
        }
        // Each unordered pair {r, s} with r < s was counted twice in `quad_twice`.
        (lin1 + lin2 + 2 * ((quad_twice >> 1) & 1)) & 3
    }
}

/// Evaluate `2^(-d/2) * sum_{y in F2^d} (-1)^(c . y + y^T Q y)` simultaneously for `N`
/// linear vectors sharing `Q` on the variable subset `alive`.
fn eval_real_quad_batch<const N: usize>(
    q: &mut [u64; MAX_QFORM_QUBITS],
    mut alive: u64,
    mut cs: [u64; N],
    d: usize,
) -> [f64; N] {
    let mut signs = [1i8; N];
    let mut pairs = 0usize;
    let mut scan = alive;
    while scan != 0 {
        let a = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let row_a = q[a] & alive;
        if row_a == 0 {
            continue;
        }
        let b = row_a.trailing_zeros() as usize;
        alive &= !((1u64 << a) | (1u64 << b));
        scan &= !(1u64 << b);

        let mask_a = row_a & alive;
        let mask_b = q[b] & alive;

        if mask_a != 0 {
            let both = mask_a & mask_b;
            for c in &mut cs {
                if (*c >> b) & 1 != 0 {
                    *c ^= mask_a;
                }
                *c ^= both;
            }
            if mask_b != 0 {
                let mut bits = mask_a;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    q[k] ^= mask_b & !(1u64 << k);
                }
                let mut bits = mask_b;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    q[j] ^= mask_a & !(1u64 << j);
                }
            }
        }
        if mask_b != 0 {
            for c in &mut cs {
                if (*c >> a) & 1 != 0 {
                    *c ^= mask_b;
                }
            }
        }
        pairs += 1;
        for (c, sign) in cs.iter().zip(&mut signs) {
            if ((*c >> a) & (*c >> b) & 1) != 0 {
                *sign = -*sign;
            }
        }
    }
    let free = alive.count_ones() as usize;
    let mag = pow2_half(2 * (pairs + free) as i32 - d as i32);
    let mut out = [0.0f64; N];
    for i in 0..N {
        if cs[i] & alive == 0 {
            out[i] = f64::from(signs[i]) * mag;
        }
    }
    out
}

/// Evaluate `2^(-d/2) * sum_{y in F2^d} i^(l1.y + 2 l2.y + 2 y^T Q y)` for a single `l2`.
fn eval_quad_sum_single(
    d: usize,
    q: &mut [u64; MAX_QFORM_QUBITS],
    mut l1: u64,
    mut l2: u64,
) -> Complex64 {
    if d == 0 {
        return Complex64::new(1.0, 0.0);
    }
    let mask = (1u64 << d) - 1;
    l1 &= mask;
    l2 &= mask;
    if l1 != 0 {
        let p = l1.trailing_zeros() as usize;
        let mut rest = l1 & !(1u64 << p);
        while rest != 0 {
            let a = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let q_pa = (q[p] >> a) & 1;
            let flip = ((l2 >> p) & 1) ^ q_pa ^ 1;
            l2 ^= flip << a;
            let diff = (q[p] & !(1u64 << a)) ^ (1u64 << p);
            q[a] ^= diff;
            let mut bits = diff;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                q[c] ^= 1u64 << a;
            }
        }
        let alive = mask & !(1u64 << p);
        let row_p = q[p] & alive;
        let [r0, r1] = eval_real_quad_batch(q, alive, [l2 & alive, (l2 ^ row_p) & alive], d);
        let im = if (l2 >> p) & 1 != 0 { -r1 } else { r1 };
        Complex64::new(r0, im)
    } else {
        let [r0] = eval_real_quad_batch(q, mask, [l2], d);
        Complex64::new(r0, 0.0)
    }
}

/// Evaluate `2^(-d/2) * sum_{y in F2^d} i^(l1.y + 2 l2.y + 2 y^T Q y)` for two linear
/// vectors `(l2_a, l2_b)` sharing `(Q, l1)`.
pub(in crate::sim) fn eval_quad_sum_pair(
    d: usize,
    q: &mut [u64; MAX_QFORM_QUBITS],
    mut l1: u64,
    mut l2_a: u64,
    mut l2_b: u64,
) -> (Complex64, Complex64) {
    if d == 0 {
        return (Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0));
    }
    let mask = (1u64 << d) - 1;
    l1 &= mask;
    l2_a &= mask;
    l2_b &= mask;
    if l1 != 0 {
        let p = l1.trailing_zeros() as usize;
        let mut rest = l1 & !(1u64 << p);
        while rest != 0 {
            let a = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let q_pa = (q[p] >> a) & 1;
            let flip_a = ((l2_a >> p) & 1) ^ q_pa ^ 1;
            let flip_b = ((l2_b >> p) & 1) ^ q_pa ^ 1;
            l2_a ^= flip_a << a;
            l2_b ^= flip_b << a;
            let diff = (q[p] & !(1u64 << a)) ^ (1u64 << p);
            q[a] ^= diff;
            let mut bits = diff;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                q[c] ^= 1u64 << a;
            }
        }
        let alive = mask & !(1u64 << p);
        let row_p = q[p] & alive;
        let [r0, r1, r2, r3] = eval_real_quad_batch(
            q,
            alive,
            [
                l2_a & alive,
                (l2_a ^ row_p) & alive,
                l2_b & alive,
                (l2_b ^ row_p) & alive,
            ],
            d,
        );
        let im_a = if (l2_a >> p) & 1 != 0 { -r1 } else { r1 };
        let im_b = if (l2_b >> p) & 1 != 0 { -r3 } else { r3 };
        (Complex64::new(r0, im_a), Complex64::new(r2, im_b))
    } else {
        let [r0, r1] = eval_real_quad_batch(q, mask, [l2_a, l2_b], d);
        (Complex64::new(r0, 0.0), Complex64::new(r1, 0.0))
    }
}

/// Compute `2^(m/2) * <theta | state>` on the remaining qubits `rem_mask` (single branch).
fn equatorial_overlap_single(state: &QState, theta: &EquatorialState, rem_mask: u64) -> Complex64 {
    let d = state.dim();
    let h = state.h & rem_mask;
    let th_h = theta.eval(h);
    let base_phase = PHASE4_LUT[((4 - th_h) & 3) as usize];
    if d == 0 {
        return state.coeff * base_phase;
    }
    let m_h = theta.mat_vec(h);
    let mut m_g = [0u64; MAX_QFORM_QUBITS];
    let mut q_tilde = [0u64; MAX_QFORM_QUBITS];
    let mut l1_tilde = 0u64;
    let mut l2_tilde = 0u64;
    let sub_mask = (1u64 << d) - 1;
    for c in 0..d {
        let gc = state.g[c] & rem_mask;
        m_g[c] = theta.mat_vec(gc);
        let th_g = theta.eval(gc);
        let diff = (u32::from(state.get_l(c)) + 4 - th_g) & 3;
        l1_tilde |= u64::from(diff & 1) << c;
        let h_cross = (gc & m_h).count_ones() & 1;
        l2_tilde |= u64::from(((diff >> 1) & 1) ^ h_cross) << c;
        q_tilde[c] = state.q[c] & sub_mask;
    }
    for c in 0..d {
        let gc = state.g[c] & rem_mask;
        let mut gram = 0u64;
        for c2 in (c + 1)..d {
            if (gc & m_g[c2]).count_ones() & 1 != 0 {
                gram |= 1u64 << c2;
                q_tilde[c2] ^= 1u64 << c;
            }
        }
        q_tilde[c] ^= gram;
    }
    let sum = eval_quad_sum_single(d, &mut q_tilde, l1_tilde, l2_tilde);
    state.coeff * base_phase * sum
}

/// Compute `(2^(m/2) <theta | state_0>, 2^(m/2) <theta | state_1>)` for a state whose
/// bit `q` has already been pivoted to basis index `dim - 1`, sharing `G^T M_theta G` and
/// the symplectic reduction between the `b = 0` and `b = 1` projections.
fn equatorial_overlap_both(
    state: &QState,
    q_bit: usize,
    theta: &EquatorialState,
    rem_mask: u64,
) -> (Complex64, Complex64) {
    let d_sub = state.dim() - 1;
    let sub_mask = if d_sub == 0 { 0 } else { (1u64 << d_sub) - 1 };
    let g_piv = state.g[d_sub] & rem_mask;
    let h_a = state.h & rem_mask;
    let m_ha = theta.mat_vec(h_a);
    let m_gpiv = theta.mat_vec(g_piv);
    let th_ha = theta.eval(h_a);
    let th_gpiv = theta.eval(g_piv);
    let th_hb = (th_ha + th_gpiv + 2 * ((h_a & m_gpiv).count_ones() & 1)) & 3;

    let coeff_a = state.coeff * FRAC_1_SQRT_2;
    let coeff_b = coeff_a * PHASE4_LUT[usize::from(state.get_l(d_sub))];
    let phase_a = PHASE4_LUT[((4 - th_ha) & 3) as usize];
    let phase_b = PHASE4_LUT[((4 - th_hb) & 3) as usize];

    let (va, vb) = if d_sub == 0 {
        (coeff_a * phase_a, coeff_b * phase_b)
    } else {
        let mut m_g = [0u64; MAX_QFORM_QUBITS];
        let mut q_tilde = [0u64; MAX_QFORM_QUBITS];
        let mut l1_tilde = 0u64;
        let mut l2_a = 0u64;
        let mut gpiv_cross = 0u64;
        for c in 0..d_sub {
            let gc = state.g[c] & rem_mask;
            m_g[c] = theta.mat_vec(gc);
            let th_g = theta.eval(gc);
            let diff = (u32::from(state.get_l(c)) + 4 - th_g) & 3;
            l1_tilde |= u64::from(diff & 1) << c;
            let ha_cross = (gc & m_ha).count_ones() & 1;
            l2_a |= u64::from(((diff >> 1) & 1) ^ ha_cross) << c;
            gpiv_cross |= u64::from((gc & m_gpiv).count_ones() & 1) << c;
            q_tilde[c] = state.q[c] & sub_mask;
        }
        let l2_b = l2_a ^ (state.q[d_sub] & sub_mask) ^ gpiv_cross;
        for c in 0..d_sub {
            let gc = state.g[c] & rem_mask;
            let mut gram = 0u64;
            for c2 in (c + 1)..d_sub {
                if (gc & m_g[c2]).count_ones() & 1 != 0 {
                    gram |= 1u64 << c2;
                    q_tilde[c2] ^= 1u64 << c;
                }
            }
            q_tilde[c] ^= gram;
        }
        let (sa, sb) = eval_quad_sum_pair(d_sub, &mut q_tilde, l1_tilde, l2_a, l2_b);
        (coeff_a * phase_a * sa, coeff_b * phase_b * sb)
    };
    if (state.h >> q_bit) & 1 == 0 {
        (va, vb)
    } else {
        (vb, va)
    }
}

#[derive(Clone, Copy)]
enum BranchKind {
    OnlyZero,
    OnlyOne,
    Both,
}

/// Terminal Clifford+T Born sampler backed by Chained-Cat stabilizer decomposition and
/// FastNorm sequential estimation.
pub(in crate::sim) struct FastNormSampler {
    /// Compiled `k`-qubit Q-form stabilizer terms for the diagonalized register state.
    terms: Vec<QState>,
    /// Total active register qubits (`k`).
    register_width: usize,
    /// Independent measured register rows (`r <= k`), placed at qubits `0..r`.
    measured_rank: usize,
    /// Classical bit keys XORed when uniform coin row `i` draws 1.
    coin_keys: Vec<Vec<u64>>,
    /// Classical bit keys XORed when measured register qubit `j` draws 1 (`len == r`).
    reg_keys: Vec<Vec<u64>>,
    /// Base classical bit vector (fixed rows and diagonalization sign flips).
    base: Vec<u64>,
    num_classical_bits: usize,
    config: FastNormConfig,
}

/// Memory budget derived from `limits`, ignoring overrides that only tighten
/// `max_statevector_qubits` because stabilizer-rank paths bypass the dense statevector cap.
fn fastnorm_memory_budget(limits: &ResolvedLimits) -> u128 {
    let sv_bytes = 16u128 << limits.statevector_qubits.value.min(60);
    let sparse_bytes = 64u128 << limits.sparse_qubits.value.min(58);
    sv_bytes.max(sparse_bytes)
}

/// Estimated RAM in bytes for a Chained-Cat expansion with `chi` terms.
pub(in crate::sim) fn estimate_fastnorm_bytes(chi: usize) -> u128 {
    (chi as u128) * (std::mem::size_of::<QState>() as u128)
}

impl FastNormSampler {
    /// Check without building Q-form terms whether `circuit` (lowered to Clifford+T,
    /// terminal measurements only, no resets) fits the FastNorm term and memory budgets.
    pub(in crate::sim) fn can_compile(circuit: &Circuit, limits: &ResolvedLimits) -> bool {
        let mut measures = Vec::new();
        let Ok(Some(gauge)) =
            ProductGauge::walk(circuit, MAX_FASTNORM_T, MAX_FASTNORM_T, &mut measures)
        else {
            return false;
        };
        let t_eff = gauge.register.width + gauge.excess.len();
        if t_eff > MAX_FASTNORM_T {
            return false;
        }
        let Some(chi) = chained_cat_term_count(t_eff) else {
            return false;
        };
        chi <= MAX_FASTNORM_TERMS && estimate_fastnorm_bytes(chi) <= fastnorm_memory_budget(limits)
    }

    /// Compile `circuit` (already lowered to Clifford+T) with default FastNorm settings,
    /// returning `Ok(None)` when the active T count, term count, or memory budget declines.
    pub(in crate::sim) fn compile(
        circuit: &Circuit,
        limits: &ResolvedLimits,
    ) -> Result<Option<Self>> {
        Self::compile_with_config(circuit, limits, FastNormConfig::default())
    }

    /// Compile `circuit` with explicit FastNorm parameters.
    pub(in crate::sim) fn compile_with_config(
        circuit: &Circuit,
        limits: &ResolvedLimits,
        config: FastNormConfig,
    ) -> Result<Option<Self>> {
        debug_assert!(config.num_samples >= 1);
        debug_assert!(config.tail_qubits <= MAX_TAIL_QUBITS);

        let mut measures = Vec::new();
        let Some(gauge) =
            ProductGauge::walk(circuit, MAX_FASTNORM_T, MAX_FASTNORM_T, &mut measures)?
        else {
            return Ok(None);
        };
        let k = gauge.register.width;
        let e = gauge.excess.len();
        let t_eff = k + e;
        if t_eff > MAX_FASTNORM_T {
            return Ok(None);
        }
        let Some(chi) = chained_cat_term_count(t_eff) else {
            return Ok(None);
        };
        if chi > MAX_FASTNORM_TERMS || estimate_fastnorm_bytes(chi) > fastnorm_memory_budget(limits)
        {
            return Ok(None);
        }

        let words = circuit.num_classical_bits.div_ceil(64).max(1);
        let measured = measured_rows(&gauge.register.prefix, &gauge.register.slot, &measures);

        let mut writer = vec![usize::MAX; circuit.num_classical_bits];
        for &(q, cb) in &measures {
            writer[cb] = measured.row_of_qubit[q];
        }
        let row_keys: Vec<Vec<u64>> = measured
            .inverse
            .iter()
            .map(|column| {
                let mut key = vec![0u64; words];
                for (cb, &row) in writer.iter().enumerate() {
                    if row != usize::MAX && bit(column, row) {
                        key[cb >> 6] |= 1u64 << (cb & 63);
                    }
                }
                key
            })
            .collect();

        let mut coin_keys = Vec::new();
        let mut base = vec![0u64; words];
        let mut reg_rows: Vec<(usize, RegisterPauli)> = Vec::new();
        for (r, &is_uniform) in measured.uniform.iter().enumerate() {
            if is_uniform {
                coin_keys.push(row_keys[r].clone());
            } else {
                reg_rows.push((r, gauge.register.restrict(&measured.rows[r])));
            }
        }

        // GF(2) reduction of register rows, mirroring TerminalSampler::reduce.
        let mut row_keys_mut = row_keys;
        let mut independent: Vec<usize> = Vec::new();
        for column in 0..2 * k {
            let has = |p: &RegisterPauli| {
                let word = if column < k { p.x } else { p.z };
                (word >> (column % k.max(1))) & 1 == 1
            };
            let Some(pivot) =
                (0..reg_rows.len()).find(|&i| !independent.contains(&i) && has(&reg_rows[i].1))
            else {
                continue;
            };
            independent.push(pivot);
            let pivot_pauli = reg_rows[pivot].1;
            let pivot_row = reg_rows[pivot].0;
            for (i, (r, pauli)) in reg_rows.iter_mut().enumerate() {
                if i != pivot && has(pauli) {
                    *pauli = pauli.mul(pivot_pauli);
                    let src = row_keys_mut[*r].clone();
                    for (d, s) in row_keys_mut[pivot_row].iter_mut().zip(&src) {
                        *d ^= s;
                    }
                }
            }
        }
        for (i, &(r, p)) in reg_rows.iter().enumerate() {
            if !independent.contains(&i) {
                debug_assert!(p.x == 0 && p.z == 0 && p.phase4 & 1 == 0);
                if p.phase4 == 2 {
                    for (b, s) in base.iter_mut().zip(&row_keys_mut[r]) {
                        *b ^= s;
                    }
                }
            }
        }

        let mut diag_rows: Vec<RegisterPauli> =
            independent.iter().map(|&i| reg_rows[i].1).collect();
        let measured_rank = diag_rows.len();
        let (diag_gates, pivots, flips) = diagonalize_plan(&mut diag_rows, measured_rank, k);

        let mut reg_keys = Vec::with_capacity(measured_rank);
        for ((&i, flip), _) in independent.iter().zip(&flips).zip(&pivots) {
            let key = &row_keys_mut[reg_rows[i].0];
            if *flip {
                for (b, s) in base.iter_mut().zip(key) {
                    *b ^= s;
                }
            }
            reg_keys.push(key.clone());
        }

        if measured_rank == 0 {
            return Ok(Some(Self {
                terms: Vec::new(),
                register_width: k,
                measured_rank: 0,
                coin_keys,
                reg_keys,
                base,
                num_classical_bits: circuit.num_classical_bits,
                config,
            }));
        }

        // Permute register slots so measured pivots sit on qubits 0..measured_rank.
        let mut perm = vec![usize::MAX; k];
        for (new_idx, &old_pivot) in pivots.iter().enumerate() {
            perm[old_pivot] = new_idx;
        }
        let mut next_free = measured_rank;
        for slot in &mut perm {
            if *slot == usize::MAX {
                *slot = next_free;
                next_free += 1;
            }
        }

        let ops = build_compiled_ops(&gauge, &diag_gates, &perm);
        let raw_terms = chained_cat_magic_states(t_eff);

        #[cfg(feature = "parallel")]
        let terms: Vec<QState> = if raw_terms.len() >= 64 {
            use rayon::prelude::*;
            raw_terms
                .into_par_iter()
                .filter_map(|mut term| term.apply_ops(&ops).then_some(term))
                .collect()
        } else {
            raw_terms
                .into_iter()
                .filter_map(|mut term| term.apply_ops(&ops).then_some(term))
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let terms: Vec<QState> = raw_terms
            .into_iter()
            .filter_map(|mut term| term.apply_ops(&ops).then_some(term))
            .collect();

        Ok(Some(Self {
            terms,
            register_width: k,
            measured_rank,
            coin_keys,
            reg_keys,
            base,
            num_classical_bits: circuit.num_classical_bits,
            config,
        }))
    }

    #[cfg(test)]
    pub(in crate::sim) fn term_count(&self) -> usize {
        self.terms.len()
    }

    #[cfg(test)]
    pub(in crate::sim) fn register_width(&self) -> usize {
        self.register_width
    }

    #[cfg(test)]
    pub(in crate::sim) fn estimated_memory_bytes(&self) -> usize {
        self.terms.len() * std::mem::size_of::<QState>()
    }

    /// Draw `num_shots` classical bitstrings using one deterministic ChaCha8 substream per
    /// shot (`stream = shot_idx + 2`), independent of thread count and total shot count.
    pub(in crate::sim) fn sample(&self, num_shots: usize, seed: u64) -> Vec<Vec<bool>> {
        let mut shots = vec![Vec::new(); num_shots];

        #[cfg(feature = "parallel")]
        if num_shots >= 2 && self.measured_rank > 0 {
            use rayon::prelude::*;
            shots.par_iter_mut().enumerate().for_each(|(idx, out)| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(idx as u64 + 2);
                *out = self.sample_one(&mut rng);
            });
            return shots;
        }

        for (idx, out) in shots.iter_mut().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(idx as u64 + 2);
            *out = self.sample_one(&mut rng);
        }
        shots
    }

    fn sample_one(&self, rng: &mut ChaCha8Rng) -> Vec<bool> {
        let mut key = self.base.clone();
        for coin_key in &self.coin_keys {
            if rng.next_u64() & 1 == 1 {
                for (k, c) in key.iter_mut().zip(coin_key) {
                    *k ^= c;
                }
            }
        }
        if self.measured_rank > 0 {
            let reg_bits = self.sample_register_bits(rng);
            for (j, reg_key) in self.reg_keys.iter().enumerate() {
                if (reg_bits >> j) & 1 == 1 {
                    for (k, r) in key.iter_mut().zip(reg_key) {
                        *k ^= r;
                    }
                }
            }
        }
        (0..self.num_classical_bits)
            .map(|cb| (key[cb >> 6] >> (cb & 63)) & 1 == 1)
            .collect()
    }

    /// Sequentially sample bits `0..self.measured_rank` of the `k`-qubit register state.
    fn sample_register_bits(&self, rng: &mut ChaCha8Rng) -> u64 {
        let k = self.register_width;
        let r = self.measured_rank;
        let mut cur = self.terms.clone();
        let mut next = Vec::with_capacity(cur.len());
        let mut kinds = Vec::with_capacity(cur.len());
        let mut outcome_bits = 0u64;

        for q in 0..r {
            let rem = k - q;
            if rem <= self.config.tail_qubits {
                let tail = sample_dense_tail(&cur, q, rem, rng);
                let take = r - q;
                let take_mask = (1u64 << take) - 1;
                outcome_bits |= (tail & take_mask) << q;
                return outcome_bits;
            }

            // Prepare every active term in place for bit q so the b=0/b=1 FastNorm step
            // shares G^T M_theta G and the winning projection costs O(1) per term.
            kinds.clear();
            let mut has_zero = false;
            let mut has_one = false;
            for term in &mut cur {
                if term.pivot_bit_to_last(q) {
                    kinds.push(BranchKind::Both);
                    has_zero = true;
                    has_one = true;
                } else if (term.h >> q) & 1 == 0 {
                    kinds.push(BranchKind::OnlyZero);
                    has_zero = true;
                } else {
                    kinds.push(BranchKind::OnlyOne);
                    has_one = true;
                }
            }

            let chosen = if !has_zero {
                true
            } else if !has_one {
                false
            } else if q + 1 == k {
                // Single qubit left: exact norm without random equatorial states.
                let mut a0 = Complex64::new(0.0, 0.0);
                let mut a1 = Complex64::new(0.0, 0.0);
                for (term, &kind) in cur.iter().zip(&kinds) {
                    match kind {
                        BranchKind::OnlyZero => a0 += term.coeff,
                        BranchKind::OnlyOne => a1 += term.coeff,
                        BranchKind::Both => {
                            let c0 = term.coeff * FRAC_1_SQRT_2;
                            let c1 = c0 * PHASE4_LUT[usize::from(term.get_l(0))];
                            if (term.h >> q) & 1 == 0 {
                                a0 += c0;
                                a1 += c1;
                            } else {
                                a0 += c1;
                                a1 += c0;
                            }
                        }
                    }
                }
                let p0 = a0.norm_sqr();
                let p1 = a1.norm_sqr();
                let total = p0 + p1;
                if total <= 0.0 {
                    rng.random_bool(0.5)
                } else {
                    rng.random::<f64>() < (p1 / total).clamp(0.0, 1.0)
                }
            } else {
                let rem_mask = ((1u64 << k) - 1) & !((1u64 << (q + 1)) - 1);
                let mut p0 = 0.0f64;
                let mut p1 = 0.0f64;
                for _ in 0..self.config.num_samples {
                    let theta = EquatorialState::sample(rng, q + 1, k);
                    let mut sum0 = Complex64::new(0.0, 0.0);
                    let mut sum1 = Complex64::new(0.0, 0.0);
                    for (term, &kind) in cur.iter().zip(&kinds) {
                        match kind {
                            BranchKind::OnlyZero => {
                                sum0 += equatorial_overlap_single(term, &theta, rem_mask);
                            }
                            BranchKind::OnlyOne => {
                                sum1 += equatorial_overlap_single(term, &theta, rem_mask);
                            }
                            BranchKind::Both => {
                                let (v0, v1) = equatorial_overlap_both(term, q, &theta, rem_mask);
                                sum0 += v0;
                                sum1 += v1;
                            }
                        }
                    }
                    p0 += sum0.norm_sqr();
                    p1 += sum1.norm_sqr();
                }
                let total = p0 + p1;
                if total <= 0.0 {
                    rng.random_bool(0.5)
                } else {
                    rng.random::<f64>() < (p1 / total).clamp(0.0, 1.0)
                }
            };

            if chosen {
                outcome_bits |= 1u64 << q;
            }

            // Project onto the chosen bit and rescale so surviving norms stay O(1).
            next.clear();
            let mut max_abs = 0.0f64;
            for (mut term, &kind) in cur.drain(..).zip(&kinds) {
                match (kind, chosen) {
                    (BranchKind::OnlyZero, false) | (BranchKind::OnlyOne, true) => {
                        term.h &= !(1u64 << q);
                        max_abs = max_abs.max(term.coeff.norm());
                        next.push(term);
                    }
                    (BranchKind::Both, b) => {
                        term.project_pivoted_last(q, b);
                        term.h &= !(1u64 << q);
                        max_abs = max_abs.max(term.coeff.norm());
                        next.push(term);
                    }
                    _ => {}
                }
            }
            if max_abs > 0.0 && !(1e-6..=1e6).contains(&max_abs) {
                let inv = 1.0 / max_abs;
                for term in &mut next {
                    term.coeff *= inv;
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }

        outcome_bits
    }

    /// Exact classical distribution over `2^num_classical_bits` entries for small validation
    /// circuits (`k <= 16`).
    #[cfg(test)]
    pub(in crate::sim) fn exact_distribution(&self) -> Vec<f64> {
        let k = self.register_width;
        assert!(k <= 16 && self.num_classical_bits <= 16);
        let r = self.measured_rank;
        let reg_dist = if r == 0 {
            vec![1.0f64]
        } else {
            let mut amps = vec![Complex64::new(0.0, 0.0); 1 << k];
            for term in &self.terms {
                term.accumulate_dense(k, &mut amps);
            }
            let mut d = vec![0.0f64; 1 << r];
            let r_mask = (1usize << r) - 1;
            for (idx, a) in amps.iter().enumerate() {
                d[idx & r_mask] += a.norm_sqr();
            }
            d
        };
        let base_idx = self.base[0] as usize;
        let mut dist = vec![0.0f64; 1 << self.num_classical_bits];
        let coin_weight = 0.5_f64.powi(self.coin_keys.len() as i32);
        for (reg_bits, &p) in reg_dist.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            let mut key = base_idx;
            for (j, rk) in self.reg_keys.iter().enumerate() {
                if (reg_bits >> j) & 1 == 1 {
                    key ^= rk[0] as usize;
                }
            }
            for c_mask in 0..(1usize << self.coin_keys.len()) {
                let mut ckey = key;
                for (ci, ck) in self.coin_keys.iter().enumerate() {
                    if (c_mask >> ci) & 1 == 1 {
                        ckey ^= ck[0] as usize;
                    }
                }
                dist[ckey] += p * coin_weight;
            }
        }
        dist
    }
}

/// Exact dense contraction of the remaining `rem <= MAX_TAIL_QUBITS` qubits into a stack
/// buffer, returning a sampled `rem`-bit outcome.
fn sample_dense_tail(terms: &[QState], shift: usize, rem: usize, rng: &mut ChaCha8Rng) -> u64 {
    let dim = 1usize << rem;
    let mut amps = [Complex64::new(0.0, 0.0); 1 << MAX_TAIL_QUBITS];
    let slice = &mut amps[..dim];
    for term in terms {
        term.accumulate_shifted(shift, rem, slice);
    }
    let mut total = 0.0f64;
    let mut cum = [0.0f64; 1 << MAX_TAIL_QUBITS];
    for (c, a) in cum[..dim].iter_mut().zip(slice.iter()) {
        total += a.norm_sqr();
        *c = total;
    }
    if total <= 0.0 {
        return rng.next_u64() & ((1u64 << rem) - 1);
    }
    let draw = rng.random::<f64>() * total;
    let idx = cum[..dim].partition_point(|&c| c <= draw).min(dim - 1);
    idx as u64
}

/// Compile anchor Cliffords, excess magic-state injection gadgets, and measurement
/// diagonalization into one flat operation list on qubits `0..(k + e)`.
fn build_compiled_ops(
    gauge: &ProductGauge,
    diag_gates: &[RegisterGate],
    perm: &[usize],
) -> Vec<QOp> {
    let k = gauge.register.width;
    let mut ops = Vec::with_capacity(k * 4 + gauge.excess.len() * 16 + diag_gates.len());

    // Anchors: each starts in |T>, mapped to {H, Z H, S H, Sdg H} |T>.
    for (old_b, &[_, one]) in gauge.anchors.iter().enumerate() {
        let q = perm[old_b];
        ops.push(QOp::H(q));
        if one.im == 0.0 {
            if one.re > 0.0 {
                ops.push(QOp::S(q));
            } else {
                ops.push(QOp::Sdg(q));
            }
        } else if one.im > 0.0 {
            ops.push(QOp::Z(q));
        }
    }

    // Excess rotations exp(-i theta R) via ancilla a = k + j in |T>, postselected on <0|.
    for (j, &(mut pauli, theta)) in gauge.excess.iter().enumerate() {
        let anc = k + j;
        if theta < 0.0 {
            pauli.phase4 = (pauli.phase4 + 2) & 3;
        }
        let mut px = 0u64;
        let mut pz = 0u64;
        for (old_b, &new_b) in perm.iter().enumerate() {
            if (pauli.x >> old_b) & 1 != 0 {
                px |= 1u64 << new_b;
            }
            if (pauli.z >> old_b) & 1 != 0 {
                pz |= 1u64 << new_b;
            }
        }
        let support = px | pz;
        if support == 0 {
            // Pure scalar phase: just postselect ancilla on <0| (projects |T> to 1/sqrt(2)).
            ops.push(QOp::ProjectZeroScaleSqrt2(anc));
            continue;
        }
        let pivot = support.trailing_zeros() as usize;
        // Map R -> (+-1) Z_pivot with V_R.
        let mut basis_ops: Vec<QOp> = Vec::new();
        let mut x_bits = px;
        while x_bits != 0 {
            let b = x_bits.trailing_zeros() as usize;
            x_bits &= x_bits - 1;
            if (pz >> b) & 1 != 0 {
                basis_ops.push(QOp::Sdg(b));
            }
            basis_ops.push(QOp::H(b));
        }
        let controls = support & !(1u64 << pivot);
        if controls != 0 {
            basis_ops.push(QOp::CxFan {
                controls,
                target: pivot,
            });
        }
        ops.extend_from_slice(&basis_ops);
        ops.push(QOp::Cx(pivot, anc));
        if pauli.phase4 == 2 {
            ops.push(QOp::X(anc));
        }
        // Undo V_R in reverse.
        for &op in basis_ops.iter().rev() {
            match op {
                QOp::Sdg(b) => ops.push(QOp::S(b)),
                other => ops.push(other),
            }
        }
        ops.push(QOp::ProjectZeroScaleSqrt2(anc));
    }

    // Diagonalizing Clifford W on the register, remapped through `perm`.
    for gate in diag_gates {
        match *gate {
            RegisterGate::H(b) => ops.push(QOp::H(perm[b])),
            RegisterGate::Sdg(b) => ops.push(QOp::Sdg(perm[b])),
            RegisterGate::CxFan { controls, target } => {
                let mut remapped = 0u64;
                let mut rest = controls;
                while rest != 0 {
                    let b = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    remapped |= 1u64 << perm[b];
                }
                ops.push(QOp::CxFan {
                    controls: remapped,
                    target: perm[target],
                });
            }
        }
    }

    ops
}

#[cfg(test)]
mod tests;
