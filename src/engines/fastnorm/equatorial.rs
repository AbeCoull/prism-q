//! Random equatorial stabilizer states and quadratic-form overlap evaluation.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;
use rand::Rng;

use super::qstate::{QState, pow2_half};
use super::{MAX_QFORM_QUBITS, PHASE4_LUT};

/// Random equatorial stabilizer state `2^(-m/2) sum_x i^(theta(x)) |x>` over a subset of
/// qubits given by `rem_mask`.
pub(super) struct EquatorialState {
    a1: u64,
    a2: u64,
    /// `m_mat[r]` is row `r` of the symmetric binary matrix `M_theta = B + diag(a1)`.
    m_mat: [u64; MAX_QFORM_QUBITS],
    /// `b_mat[r]` is row `r` of the strictly off-diagonal symmetric matrix `B`.
    b_mat: [u64; MAX_QFORM_QUBITS],
}

impl EquatorialState {
    pub(super) fn sample<R: Rng>(rng: &mut R, start_q: usize, end_q: usize) -> Self {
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
pub(super) fn eval_quad_sum_single(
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
pub(crate) fn eval_quad_sum_pair(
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
pub(super) fn equatorial_overlap_single(
    state: &QState,
    theta: &EquatorialState,
    rem_mask: u64,
) -> Complex64 {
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
pub(super) fn equatorial_overlap_both(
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
