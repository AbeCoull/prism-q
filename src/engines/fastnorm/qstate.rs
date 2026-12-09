//! Bravyi-Gosset quadratic-form stabilizer state (`QState`) and Clifford operations.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;

use super::{MAX_QFORM_QUBITS, MAX_TAIL_QUBITS, PHASE4_LUT};

/// Stabilizer state in Bravyi-Gosset quadratic form on up to `MAX_QFORM_QUBITS` qubits:
/// `coeff * 2^(-dim/2) * sum_{y in F2^dim} i^(l1.y + 2 l2.y + 2 y^T Q y) |h ^ G y>`.
#[derive(Clone)]
pub(crate) struct QState {
    pub(super) coeff: Complex64,
    pub(super) h: u64,
    pub(super) l1: u64,
    pub(super) l2: u64,
    pub(super) g: [u64; MAX_QFORM_QUBITS],
    pub(super) q: [u64; MAX_QFORM_QUBITS],
    pub(super) dim: u8,
}

impl QState {
    pub(super) fn basis(coeff: Complex64, h: u64) -> Self {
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
    pub(super) fn dim(&self) -> usize {
        usize::from(self.dim)
    }

    #[inline(always)]
    pub(super) fn get_l(&self, a: usize) -> u8 {
        (((self.l1 >> a) & 1) + 2 * ((self.l2 >> a) & 1)) as u8
    }

    #[inline(always)]
    pub(super) fn set_l(&mut self, a: usize, val: u8) {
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
    pub(super) fn xor_basis(&mut self, dst: usize, src: usize) {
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
    pub(super) fn swap_basis(&mut self, a: usize, b: usize) {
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
    pub(super) fn pivot_bit_to_last(&mut self, q: usize) -> bool {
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

    pub(super) fn apply_x(&mut self, q: usize) {
        self.h ^= 1u64 << q;
    }

    pub(super) fn apply_z(&mut self, q: usize) {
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
    pub(super) fn apply_phase_mask(&mut self, h_bit: bool, m: u64, dagger: bool) {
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

    pub(super) fn apply_s(&mut self, q: usize) {
        let m = self.support_mask(q);
        self.apply_phase_mask((self.h >> q) & 1 != 0, m, false);
    }

    pub(super) fn apply_sdg(&mut self, q: usize) {
        let m = self.support_mask(q);
        self.apply_phase_mask((self.h >> q) & 1 != 0, m, true);
    }

    #[inline]
    pub(super) fn support_mask(&self, q: usize) -> u64 {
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

    pub(super) fn apply_cx(&mut self, ctrl: usize, tgt: usize) {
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

    pub(super) fn apply_cx_fan(&mut self, controls: u64, tgt: usize) {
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
    pub(super) fn apply_cz(&mut self, p: usize, q: usize) {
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

    pub(super) fn apply_h(&mut self, q: usize) {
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
    pub(super) fn drop_last(&mut self) {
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
    pub(super) fn project_z(&mut self, q: usize, outcome: bool) -> bool {
        let bit_mask = 1u64 << q;
        if !self.pivot_bit_to_last(q) {
            return ((self.h & bit_mask) != 0) == outcome;
        }
        self.project_pivoted_last(q, outcome);
        true
    }

    /// Project qubit `q` onto `|outcome>` when bit `q` has already been pivoted to `dim - 1`.
    #[inline]
    pub(super) fn project_pivoted_last(&mut self, q: usize, outcome: bool) {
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
    pub(super) fn remove_zero_qubit(&mut self, q: usize) {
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
    pub(super) fn tensor(&self, n_a: usize, other: &Self) -> Self {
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
    pub(super) fn accumulate_shifted(
        &self,
        shift: usize,
        rem_qubits: usize,
        amps: &mut [Complex64],
    ) {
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
    pub(crate) fn accumulate_dense(&self, n_qubits: usize, amps: &mut [Complex64]) {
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
pub(super) fn pow2_half(half_exp: i32) -> f64 {
    let whole = half_exp.div_euclid(2);
    let base = 2.0_f64.powi(whole);
    if half_exp.rem_euclid(2) != 0 {
        base * std::f64::consts::SQRT_2
    } else {
        base
    }
}

/// Operations compiled once from the product gauge and measurement diagonalization, then
/// applied to each Chained-Cat stabilizer term.
#[derive(Clone, Copy)]
pub(super) enum QOp {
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
    pub(super) fn apply_ops(&mut self, ops: &[QOp]) -> bool {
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
