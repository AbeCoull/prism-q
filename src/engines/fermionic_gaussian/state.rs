//! Log-scaled pivoted-Thouless fermionic Gaussian branch representation,
//! pole-free `O(n^2)` 2-mode updates, pivot maintenance (`||Z||_inf <= 2.0`),
//! Majorana covariance tracking, exact 1-mode projectors, and single-branch
//! Renyi-2 purity.

use num_complex::Complex64;

use super::overlap::overlap_log;
use super::pfaffian::{LogComplex, PfaffianScratch, pfaffian_parlett_reid_in_place};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Maximum allowed `max_{p,q} |Z_{pq}|` invariant before triggering a `G=I` 2-bit pivot flip.
pub const MAX_Z_BOUND: f64 = 2.0;

/// Bitstring over `n` modes stored in packed `u64` words (bit `k` = mode `k`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BitString {
    pub n: usize,
    pub words: Vec<u64>,
}

impl BitString {
    pub fn zeros(n: usize) -> Self {
        let num_words = n.div_ceil(64);
        Self {
            n,
            words: vec![0u64; num_words],
        }
    }

    pub fn from_usize(n: usize, mask: usize) -> Self {
        let mut bs = Self::zeros(n);
        if !bs.words.is_empty() {
            bs.words[0] = mask as u64;
        }
        bs
    }

    pub fn from_bools(bits: &[bool]) -> Self {
        let mut bs = Self::zeros(bits.len());
        for (k, &b) in bits.iter().enumerate() {
            if b {
                bs.set(k, true);
            }
        }
        bs
    }

    #[inline]
    pub fn get(&self, k: usize) -> bool {
        debug_assert!(k < self.n);
        ((self.words[k >> 6] >> (k & 63)) & 1) != 0
    }

    #[inline]
    pub fn set(&mut self, k: usize, val: bool) {
        debug_assert!(k < self.n);
        let bit = 1u64 << (k & 63);
        if val {
            self.words[k >> 6] |= bit;
        } else {
            self.words[k >> 6] &= !bit;
        }
    }

    #[inline]
    pub fn flip(&mut self, k: usize) {
        debug_assert!(k < self.n);
        self.words[k >> 6] ^= 1u64 << (k & 63);
    }

    #[inline]
    pub fn popcount(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn parity(&self) -> bool {
        (self.popcount() & 1) == 1
    }

    /// Convert to `usize` for `n <= 64` (qubit 0 = LSB, matching `StatevectorBackend`).
    #[inline]
    pub fn to_usize(&self) -> usize {
        if self.words.is_empty() {
            0
        } else {
            self.words[0] as usize
        }
    }

    /// Exact JW pivot-flip sign `(-1)^{x_p + sum_{p < k < q} x_k}` for `p < q`.
    #[inline]
    pub fn pivot_flip_jw_sign(&self, p: usize, q: usize) -> f64 {
        debug_assert!(p < q && q < self.n);
        let mut ones = 0usize;
        for k in p..q {
            ones += usize::from(self.get(k));
        }
        if (ones & 1) == 1 { -1.0 } else { 1.0 }
    }

    /// Exact JW pivot sign `s_JW(self, other) = (-1)^{sum_{k in D} sum_{j < k} self_j}`
    /// where `D = {k : self_k != other_k}`.
    #[inline]
    pub fn jw_pivot_sign(&self, other: &BitString) -> f64 {
        debug_assert_eq!(self.n, other.n);
        let mut prefix_ones = 0usize;
        let mut parity = 0usize;
        for k in 0..self.n {
            let bk = self.get(k);
            if bk != other.get(k) {
                parity ^= prefix_ones;
            }
            prefix_ones += usize::from(bk);
        }
        if (parity & 1) == 1 { -1.0 } else { 1.0 }
    }
}

/// Reusable scratch buffers for branch updates to avoid per-gate allocations.
#[derive(Debug, Clone, Default)]
pub struct BranchScratch {
    pub row_p: Vec<Complex64>,
    pub row_q: Vec<Complex64>,
    pub gamma_rows: Vec<f64>,
    pub pf: PfaffianScratch,
}

impl BranchScratch {
    pub fn with_qubits(n: usize) -> Self {
        Self {
            row_p: vec![ZERO; n],
            row_q: vec![ZERO; n],
            gamma_rows: vec![0.0; 8 * n],
            pf: PfaffianScratch::with_capacity(2 * n),
        }
    }

    pub fn ensure(&mut self, n: usize) {
        if self.row_p.len() < n {
            self.row_p.resize(n, ZERO);
            self.row_q.resize(n, ZERO);
        }
        if self.gamma_rows.len() < 8 * n {
            self.gamma_rows.resize(8 * n, 0.0);
        }
    }
}

/// A single log-scaled pivoted-Thouless fermionic Gaussian state:
/// `|phi> = alpha * exp((1/2) sum_{p,q} Z_{pq} c_tilde_p^dag c_tilde_q^dag) |x>`.
///
/// Maintains `||Z||_inf <= 2.0` and the `2n x 2n` real skew-symmetric Majorana
/// covariance `Gamma` (`Gamma[2j, 2j+1] = <Z_j>`).
#[derive(Debug, Clone)]
pub struct GaussianBranch {
    pub n: usize,
    pub pivot: BitString,
    pub log_abs_alpha: f64,
    pub phase_alpha: Complex64,
    /// Row-major `n x n` skew-symmetric Thouless matrix `Z = -Z^T`.
    pub z: Vec<Complex64>,
    /// Row-major `2n x 2n` real skew-symmetric Majorana covariance `Gamma = -Gamma^T`.
    pub gamma: Vec<f64>,
}

impl GaussianBranch {
    /// Computational basis state `|x>` (exact unit norm, `Z = 0`).
    pub fn basis_state(pivot: BitString) -> Self {
        let n = pivot.n;
        let m = 2 * n;
        let mut gamma = vec![0.0f64; m * m];
        for j in 0..n {
            let z_exp = if pivot.get(j) { -1.0 } else { 1.0 };
            gamma[(2 * j) * m + (2 * j + 1)] = z_exp;
            gamma[(2 * j + 1) * m + (2 * j)] = -z_exp;
        }
        Self {
            n,
            pivot,
            log_abs_alpha: 0.0,
            phase_alpha: ONE,
            z: vec![ZERO; n * n],
            gamma,
        }
    }

    /// `O(1)` lookup of `<Z_j>` from Majorana covariance `Gamma_{2j, 2j+1}`.
    #[inline]
    pub fn magnetization(&self, j: usize) -> f64 {
        let m = 2 * self.n;
        self.gamma[(2 * j) * m + (2 * j + 1)].clamp(-1.0, 1.0)
    }

    /// Maximum entry magnitude `max_{p,q} |Z_{pq}|`.
    pub fn max_abs_z(&self) -> f64 {
        let mut max_n2 = 0.0f64;
        let n = self.n;
        for p in 0..n {
            let row = &self.z[p * n..p * n + n];
            for &val in &row[(p + 1)..n] {
                let n2 = val.norm_sqr();
                if n2 > max_n2 {
                    max_n2 = n2;
                }
            }
        }
        max_n2.sqrt()
    }

    #[inline]
    pub fn scale_alpha_complex(&mut self, factor: Complex64) {
        let r = factor.norm();
        if r == 0.0 {
            self.log_abs_alpha = f64::NEG_INFINITY;
            self.phase_alpha = ZERO;
        } else {
            self.log_abs_alpha += r.ln();
            let p = self.phase_alpha * (factor / r);
            let pn = p.norm();
            self.phase_alpha = if pn > 0.0 { p / pn } else { ONE };
        }
    }

    /// Exact rank-1 single-qubit diagonal unitary `diag(e0, e1)` on qubit `q`.
    pub fn apply_diag_1q(&mut self, q: usize, e0: Complex64, e1: Complex64) {
        let n = self.n;
        let bit = self.pivot.get(q);
        let eq = if bit { e1 } else { e0 };
        self.scale_alpha_complex(eq);

        let ratio = if bit { e0 / e1 } else { e1 / e0 };
        if (ratio - ONE).norm_sqr() > 1e-30 {
            let row_q = q * n;
            for a in 0..n {
                if a != q {
                    let val = self.z[row_q + a] * ratio;
                    self.z[row_q + a] = val;
                    self.z[a * n + q] = -val;
                }
            }
        }

        // Update Gamma via 2x2 rotation on (2q, 2q+1) with phi = arg(e1 / e0).
        let phase_ratio = e1 / e0;
        let phi = phase_ratio.im.atan2(phase_ratio.re);
        let c = phi.cos();
        let s = phi.sin();
        if s.abs() > 1e-16 || (c - 1.0).abs() > 1e-16 {
            let m = 2 * n;
            let i0 = 2 * q;
            let i1 = 2 * q + 1;
            let r0 = i0 * m;
            let r1 = i1 * m;
            for col in 0..m {
                if col == i0 || col == i1 {
                    continue;
                }
                let g0 = self.gamma[r0 + col];
                let g1 = self.gamma[r1 + col];
                let n0 = c * g0 - s * g1;
                let n1 = s * g0 + c * g1;
                self.gamma[r0 + col] = n0;
                self.gamma[r1 + col] = n1;
                self.gamma[col * m + i0] = -n0;
                self.gamma[col * m + i1] = -n1;
            }
        }
    }

    /// Exact rank-1 Pauli `Z_q` gate.
    #[inline]
    pub fn apply_z(&mut self, q: usize) {
        self.apply_diag_1q(q, ONE, -ONE);
    }

    /// Exact rank-1 `Rz(theta) = diag(e^{-i theta/2}, e^{i theta/2})`.
    #[inline]
    pub fn apply_rz(&mut self, q: usize, theta: f64) {
        let e0 = Complex64::from_polar(1.0, -0.5 * theta);
        let e1 = Complex64::from_polar(1.0, 0.5 * theta);
        self.apply_diag_1q(q, e0, e1);
    }

    /// Exact rank-1 Pauli `X_q` (improper Bogoliubov, flips global fermion parity).
    pub fn apply_x(&mut self, q: usize) {
        let n = self.n;
        self.pivot.flip(q);
        // Z'[a, b] = Z[a, b] * sigma_a * sigma_b, where sigma_j = -1 iff j <= q.
        for a in 0..=q {
            let row_a = a * n;
            for b in (q + 1)..n {
                let v = -self.z[row_a + b];
                self.z[row_a + b] = v;
                self.z[b * n + a] = -v;
            }
        }
        // Majorana diagonal O: +1 on 0..=2q, -1 on (2q+1)..2n.
        let m = 2 * n;
        let split = 2 * q + 1;
        for a in 0..split {
            let row_a = a * m;
            for b in split..m {
                let v = -self.gamma[row_a + b];
                self.gamma[row_a + b] = v;
                self.gamma[b * m + a] = -v;
            }
        }
    }

    /// Exact `G = I` 2-bit pivot flip on `(p, q)` (`p < q`, requires `Z[p, q] != 0`),
    /// mapping `Z_{pq} -> -1 / Z_{pq}` in `O(n^2)` without changing the quantum state.
    pub fn pivot_flip_pair(&mut self, p: usize, q: usize, scratch: &mut BranchScratch) {
        debug_assert!(p < q && q < self.n);
        let n = self.n;
        scratch.ensure(n);

        let z = self.z[p * n + q];
        debug_assert!(z.norm_sqr() > 0.0, "cannot pivot flip zero Z_pq");

        let s_flip = self.pivot.pivot_flip_jw_sign(p, q);
        self.pivot.flip(p);
        self.pivot.flip(q);

        self.scale_alpha_complex(z * s_flip);
        let inv_z = ONE / z;

        let rp = &mut scratch.row_p[..n];
        let rq = &mut scratch.row_q[..n];
        rp.copy_from_slice(&self.z[p * n..p * n + n]);
        rq.copy_from_slice(&self.z[q * n..q * n + n]);

        // Z'_{ab} = Z_{ab} - (1/z) (Z_{pa} Z_{qb} - Z_{qa} Z_{pb}) for a, b not in {p, q}.
        for a in 0..n {
            if a == p || a == q {
                continue;
            }
            let rpa = rp[a] * inv_z;
            let rqa = rq[a] * inv_z;
            if rpa == ZERO && rqa == ZERO {
                continue;
            }
            let row_a = a * n;
            for b in (a + 1)..n {
                if b == p || b == q {
                    continue;
                }
                let delta = rpa * rq[b] - rqa * rp[b];
                let val = self.z[row_a + b] - delta;
                self.z[row_a + b] = val;
                self.z[b * n + a] = -val;
            }
        }

        // Z'_{pa} = +Z_{qa} / z, Z'_{qa} = -Z_{pa} / z.
        for a in 0..n {
            if a == p || a == q {
                continue;
            }
            let new_pa = rq[a] * inv_z;
            let new_qa = -rp[a] * inv_z;
            self.z[p * n + a] = new_pa;
            self.z[a * n + p] = -new_pa;
            self.z[q * n + a] = new_qa;
            self.z[a * n + q] = -new_qa;
        }

        let new_z = -inv_z;
        self.z[p * n + q] = new_z;
        self.z[q * n + p] = -new_z;
    }

    /// Enforce global pivot health invariant `max_{p,q} |Z_{pq}| <= 2.0` via exact
    /// `G = I` 2-bit pivot flips. Each flip multiplies `|alpha|` by `|Z_{pq}| > 2.0`,
    /// guaranteeing finite termination.
    pub fn maintain_pivot_bound(&mut self, scratch: &mut BranchScratch) {
        let n = self.n;
        let bound_sq = MAX_Z_BOUND * MAX_Z_BOUND;
        let max_iters = 4 * n + 16;
        for _ in 0..max_iters {
            let mut max_n2 = bound_sq;
            let mut best = None;
            for p in 0..n {
                let row = &self.z[p * n..p * n + n];
                for (q, &val) in row.iter().enumerate().skip(p + 1) {
                    let n2 = val.norm_sqr();
                    if n2 > max_n2 {
                        max_n2 = n2;
                        best = Some((p, q));
                    }
                }
            }
            match best {
                Some((p, q)) => self.pivot_flip_pair(p, q, scratch),
                None => break,
            }
        }
    }

    /// Exact pole-free `O(n^2)` 2-mode fermionic Gaussian update on `(p < q)`.
    ///
    /// `g00` is the even 2x2 block in `{|00>_f, |11>_f}`, `h00` is the odd 2x2 block
    /// in `{|10>_f, |01>_f}` (satisfying `det(g00) == det(h00)`), and `ortho` is the
    /// 4x4 real orthogonal Majorana matrix `O` on `[2p, 2p+1, 2q, 2q+1]`.
    pub fn apply_two_mode_gaussian(
        &mut self,
        p: usize,
        q: usize,
        g00: &[[Complex64; 2]; 2],
        h00: &[[Complex64; 2]; 2],
        ortho: &[[f64; 4]; 4],
        scratch: &mut BranchScratch,
    ) {
        debug_assert!(p < q && q < self.n);
        let n = self.n;
        scratch.ensure(n);

        // Particle-hole transform (g00, h00) -> local (g, h) in (c_tilde_p, c_tilde_q).
        let (mut g, mut h) = match (self.pivot.get(p), self.pivot.get(q)) {
            (false, false) => (*g00, *h00),
            (true, true) => (
                [[g00[1][1], -g00[1][0]], [-g00[0][1], g00[0][0]]],
                [[h00[1][1], -h00[1][0]], [-h00[0][1], h00[0][0]]],
            ),
            (true, false) => (
                [[h00[0][0], -h00[0][1]], [-h00[1][0], h00[1][1]]],
                [[g00[0][0], -g00[0][1]], [-g00[1][0], g00[1][1]]],
            ),
            (false, true) => (
                [[h00[1][1], h00[1][0]], [h00[0][1], h00[0][0]]],
                [[g00[1][1], g00[1][0]], [g00[0][1], g00[0][0]]],
            ),
        };

        let z = self.z[p * n + q];
        let d0 = g[0][0] + g[0][1] * z;
        let d1 = g[1][0] + g[1][1] * z;

        let (denom, num) = if d1.norm_sqr() > d0.norm_sqr() {
            let s_flip = self.pivot.pivot_flip_jw_sign(p, q);
            self.pivot.flip(p);
            self.pivot.flip(q);
            g = [
                [g[1][0] * s_flip, g[1][1] * s_flip],
                [-g[0][0] * s_flip, -g[0][1] * s_flip],
            ];
            h = [
                [h[1][0] * s_flip, h[1][1] * s_flip],
                [-h[0][0] * s_flip, -h[0][1] * s_flip],
            ];
            (d1 * s_flip, -d0 * s_flip)
        } else {
            (d0, d1)
        };

        self.scale_alpha_complex(denom);
        let inv_denom = ONE / denom;
        let schur_coeff = g[0][1] * inv_denom;

        let rp = &mut scratch.row_p[..n];
        let rq = &mut scratch.row_q[..n];
        rp.copy_from_slice(&self.z[p * n..p * n + n]);
        rq.copy_from_slice(&self.z[q * n..q * n + n]);

        if schur_coeff.norm_sqr() > 0.0 {
            for a in 0..n {
                if a == p || a == q {
                    continue;
                }
                let rpa = rp[a] * schur_coeff;
                let rqa = rq[a] * schur_coeff;
                if rpa == ZERO && rqa == ZERO {
                    continue;
                }
                let row_a = a * n;
                for b in (a + 1)..n {
                    if b == p || b == q {
                        continue;
                    }
                    let delta = rpa * rq[b] - rqa * rp[b];
                    let val = self.z[row_a + b] - delta;
                    self.z[row_a + b] = val;
                    self.z[b * n + a] = -val;
                }
            }
        }

        let h00_d = h[0][0] * inv_denom;
        let h01_d = h[0][1] * inv_denom;
        let h10_d = h[1][0] * inv_denom;
        let h11_d = h[1][1] * inv_denom;

        for a in 0..n {
            if a == p || a == q {
                continue;
            }
            let rpa = rp[a];
            let rqa = rq[a];
            let new_pa = h00_d * rpa + h01_d * rqa;
            let new_qa = h10_d * rpa + h11_d * rqa;
            self.z[p * n + a] = new_pa;
            self.z[a * n + p] = -new_pa;
            self.z[q * n + a] = new_qa;
            self.z[a * n + q] = -new_qa;
        }

        let new_z = num * inv_denom;
        self.z[p * n + q] = new_z;
        self.z[q * n + p] = -new_z;

        self.maintain_pivot_bound(scratch);
        self.apply_gamma_4x4(p, q, ortho, scratch);
    }

    /// `O(n)` Majorana covariance congruence `Gamma' = O Gamma O^T` on `[2p, 2p+1, 2q, 2q+1]`.
    fn apply_gamma_4x4(
        &mut self,
        p: usize,
        q: usize,
        ortho: &[[f64; 4]; 4],
        scratch: &mut BranchScratch,
    ) {
        let m = 2 * self.n;
        let idx = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1];

        // 4x4 diagonal block G_sub' = O G_sub O^T.
        let mut g_sub = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                g_sub[r][c] = self.gamma[idx[r] * m + idx[c]];
            }
        }
        let mut tmp = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += ortho[r][k] * g_sub[k][c];
                }
                tmp[r][c] = sum;
            }
        }
        let mut g_new = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += tmp[r][k] * ortho[c][k];
                }
                g_new[r][c] = sum;
            }
        }

        // Off-block rows: for every col not in idx, new_r = sum_k O[r, k] Gamma[idx[k], col].
        let buf = &mut scratch.gamma_rows[..4 * m];
        for r in 0..4 {
            let src = &self.gamma[idx[r] * m..idx[r] * m + m];
            buf[r * m..(r + 1) * m].copy_from_slice(src);
        }

        for col in 0..m {
            if col == idx[0] || col == idx[1] || col == idx[2] || col == idx[3] {
                continue;
            }
            let v0 = buf[col];
            let v1 = buf[m + col];
            let v2 = buf[2 * m + col];
            let v3 = buf[3 * m + col];
            for r in 0..4 {
                let val = ortho[r][0] * v0 + ortho[r][1] * v1 + ortho[r][2] * v2 + ortho[r][3] * v3;
                self.gamma[idx[r] * m + col] = val;
                self.gamma[col * m + idx[r]] = -val;
            }
        }

        // Write skew-symmetrized 4x4 diagonal block.
        for r in 0..4 {
            self.gamma[idx[r] * m + idx[r]] = 0.0;
            for c in (r + 1)..4 {
                let val = 0.5 * (g_new[r][c] - g_new[c][r]);
                self.gamma[idx[r] * m + idx[c]] = val;
                self.gamma[idx[c] * m + idx[r]] = -val;
            }
        }
    }

    /// Exact 1-mode projector `|bit><bit|_p` on a unit-normalized branch.
    ///
    /// Returns `None` if the projected state has zero norm (pruned cleanly).
    /// Otherwise updates `(x, log_abs_alpha, phase_alpha, Z, Gamma)` in place,
    /// renormalizes the branch to unit norm (`<phi'|phi'> = 1`), and returns
    /// `Some(prob)` where `prob = || |bit><bit|_p |phi> ||^2` (so the caller
    /// multiplies the branch coefficient `c_r` by `prob.sqrt()`).
    pub fn apply_projector_1q(
        &mut self,
        p: usize,
        bit: bool,
        scratch: &mut BranchScratch,
    ) -> Option<f64> {
        let n = self.n;
        scratch.ensure(n);
        let s = if bit { -1.0 } else { 1.0 };
        let mp = self.magnetization(p);
        let prob_est = 0.5 * (1.0 + s * mp);

        if self.pivot.get(p) == bit {
            // Zero row/col p of Z.
            for a in 0..n {
                self.z[p * n + a] = ZERO;
                self.z[a * n + p] = ZERO;
            }
        } else {
            // Find q = argmax_{k != p} |Z_{pk}|.
            let mut max_n2 = 0.0f64;
            let mut best_q = None;
            let row_p = p * n;
            for k in 0..n {
                if k == p {
                    continue;
                }
                let n2 = self.z[row_p + k].norm_sqr();
                if n2 > max_n2 {
                    max_n2 = n2;
                    best_q = Some(k);
                }
            }
            if max_n2 <= 1e-30 {
                return None;
            }
            let q = best_q.unwrap();
            let (lo, hi) = if p < q { (p, q) } else { (q, p) };
            self.pivot_flip_pair(lo, hi, scratch);
            debug_assert_eq!(self.pivot.get(p), bit);
            for a in 0..n {
                self.z[p * n + a] = ZERO;
                self.z[a * n + p] = ZERO;
            }
            self.maintain_pivot_bound(scratch);
        }

        // Exact norm of projected branch.
        let prob = if prob_est > 1e-9 {
            // Fast O(n^2) Majorana covariance Schur update.
            let inv_denom = s / (1.0 + s * mp);
            let m = 2 * n;
            let i0 = 2 * p;
            let i1 = 2 * p + 1;
            let buf = &mut scratch.gamma_rows[..2 * m];
            buf[..m].copy_from_slice(&self.gamma[i0 * m..i0 * m + m]);
            buf[m..2 * m].copy_from_slice(&self.gamma[i1 * m..i1 * m + m]);

            for a in 0..m {
                if a == i0 || a == i1 {
                    continue;
                }
                // Gamma[a, i0] = -Gamma[i0, a], Gamma[a, i1] = -Gamma[i1, a].
                let g_a_i0 = -buf[a];
                let g_a_i1 = -buf[m + a];
                let row_a = a * m;
                for b in (a + 1)..m {
                    if b == i0 || b == i1 {
                        continue;
                    }
                    let g_b_i0 = -buf[b];
                    let g_b_i1 = -buf[m + b];
                    let val =
                        self.gamma[row_a + b] - inv_denom * (g_a_i0 * g_b_i1 - g_a_i1 * g_b_i0);
                    self.gamma[row_a + b] = val;
                    self.gamma[b * m + a] = -val;
                }
            }
            for col in 0..m {
                self.gamma[i0 * m + col] = 0.0;
                self.gamma[col * m + i0] = 0.0;
                self.gamma[i1 * m + col] = 0.0;
                self.gamma[col * m + i1] = 0.0;
            }
            self.gamma[i0 * m + i1] = s;
            self.gamma[i1 * m + i0] = -s;

            self.log_abs_alpha -= 0.5 * prob_est.ln();
            prob_est
        } else {
            // Near-zero probability branch: compute exact norm via Pfaffian and rebuild Gamma.
            let norm_sq = overlap_log(self, self, &mut scratch.pf);
            if norm_sq.is_zero || norm_sq.log_abs < -650.0 {
                return None;
            }
            let p_exact = norm_sq.log_abs.exp();
            if p_exact <= 1e-30 {
                return None;
            }
            self.log_abs_alpha -= 0.5 * norm_sq.log_abs;
            self.recompute_gamma_exact(&mut scratch.pf);
            p_exact
        };

        Some(prob)
    }

    /// Recompute exact `2n x 2n` Majorana covariance `Gamma` directly from `(pivot, Z)`
    /// via `M = [[Z^dag, I], [-I, Z]]` inverse `W = M^{-1}`.
    pub fn recompute_gamma_exact(&mut self, pf_scratch: &mut PfaffianScratch) {
        let n = self.n;
        let m = 2 * n;
        let mut inv_w = vec![ZERO; m * m];
        let (_ov, _meta, ok) =
            super::overlap::overlap_and_inverse(self, self, pf_scratch, &mut inv_w)
                .expect("self overlap always has even parity");
        debug_assert!(
            ok,
            "self overlap matrix M = [[Z^dag, I], [-I, Z]] is always invertible"
        );

        // For r = s, U = 0..n: a_p = p (c_tilde_p), b_p = n + p (c_tilde_p^dag).
        // <c_tilde_p c_tilde_q> = -W[p, q], <c_tilde_p^dag c_tilde_q^dag> = -W[n+p, n+q],
        // <c_tilde_p c_tilde_q^dag> = -W[p, n+q], <c_tilde_p^dag c_tilde_q> = delta_{pq} - W[n+p, q].
        let eval_c = |p: usize, p_dag: bool, q: usize, q_dag: bool| -> Complex64 {
            let pt = p_dag ^ self.pivot.get(p);
            let qt = q_dag ^ self.pivot.get(q);
            let il = if pt { n + p } else { p };
            let ir = if qt { n + q } else { q };
            let delta = if p == q && pt && !qt { ONE } else { ZERO };
            delta - inv_w[il * m + ir]
        };

        self.gamma.fill(0.0);
        let i_unit = Complex64::new(0.0, 1.0);
        for p in 0..n {
            // Gamma[2p, 2p+1] = <Z_p> = 1 - 2 <c_p^dag c_p>
            let n_p = eval_c(p, true, p, false).re;
            let zp = (1.0 - 2.0 * n_p).clamp(-1.0, 1.0);
            self.gamma[(2 * p) * m + (2 * p + 1)] = zp;
            self.gamma[(2 * p + 1) * m + (2 * p)] = -zp;

            for q in (p + 1)..n {
                // gamma_{2p} = c_p + c_p^dag, gamma_{2p+1} = i(c_p^dag - c_p).
                let cc = eval_c(p, false, q, false);
                let cd = eval_c(p, false, q, true);
                let dc = eval_c(p, true, q, false);
                let dd = eval_c(p, true, q, true);

                // Gamma[a, b] = -i <gamma_a gamma_b>.
                let g_00 = (-i_unit * (cc + cd + dc + dd)).re;
                let g_01 = (cd - cc + dd - dc).re;
                let g_10 = (dc + dd - cc - cd).re;
                let g_11 = (i_unit * (dd - dc - cd + cc)).re;

                self.gamma[(2 * p) * m + (2 * q)] = g_00;
                self.gamma[(2 * q) * m + (2 * p)] = -g_00;
                self.gamma[(2 * p) * m + (2 * q + 1)] = g_01;
                self.gamma[(2 * q + 1) * m + (2 * p)] = -g_01;
                self.gamma[(2 * p + 1) * m + (2 * q)] = g_10;
                self.gamma[(2 * q) * m + (2 * p + 1)] = -g_10;
                self.gamma[(2 * p + 1) * m + (2 * q + 1)] = g_11;
                self.gamma[(2 * q + 1) * m + (2 * p + 1)] = -g_11;
            }
        }
    }

    /// Exact computational-basis amplitude `<y | phi>` in `O(n^3)` using
    /// `alpha * s_JW(x, y) * Pf(Z_{D_y, D_y})`.
    pub fn amplitude_log(&self, y: &BitString, scratch: &mut PfaffianScratch) -> LogComplex {
        debug_assert_eq!(self.n, y.n);
        scratch.d_indices.clear();
        for k in 0..self.n {
            if self.pivot.get(k) != y.get(k) {
                scratch.d_indices.push(k);
            }
        }
        let d = scratch.d_indices.len();
        if d % 2 == 1 {
            return LogComplex::zero();
        }
        let alpha = LogComplex::from_log_polar(self.log_abs_alpha, self.phase_alpha);
        if d == 0 {
            return alpha;
        }
        scratch.ensure_size(d);
        let n = self.n;
        for i in 0..d {
            let pi = scratch.d_indices[i];
            let row_src = pi * n;
            let row_dst = i * d;
            scratch.mat[row_dst + i] = ZERO;
            for j in (i + 1)..d {
                let qj = scratch.d_indices[j];
                scratch.mat[row_dst + j] = self.z[row_src + qj];
            }
        }
        let mut mat_tmp = std::mem::take(&mut scratch.mat);
        let pf = pfaffian_parlett_reid_in_place(&mut mat_tmp, d, scratch);
        scratch.mat = mat_tmp;

        if pf.is_zero {
            return LogComplex::zero();
        }
        let jw = self.pivot.jw_pivot_sign(y);
        alpha.mul(pf).mul_sign(jw)
    }

    /// Exact computational-basis amplitude `<y | phi>` as `Complex64`.
    #[inline]
    pub fn amplitude(&self, y: &BitString, scratch: &mut PfaffianScratch) -> Complex64 {
        self.amplitude_log(y, scratch).to_complex()
    }

    /// Re-normalize branch using exact `<phi | phi>` and return the norm factor
    /// `sqrt(<phi | phi>)` that was absorbed out of `alpha` (so caller scales `c_r`).
    #[cfg(test)]
    pub fn renormalize_exact(&mut self, scratch: &mut PfaffianScratch) -> f64 {
        let ov = overlap_log(self, self, scratch);
        if ov.is_zero || !ov.log_abs.is_finite() {
            return 0.0;
        }
        let half_log = 0.5 * ov.log_abs;
        self.log_abs_alpha -= half_log;
        half_log.exp()
    }

    /// Exact Renyi-2 purity `Tr(rho_A^2) = sqrt(det((I - Gamma_A^2) / 2))` for a
    /// single pure Gaussian state (`R = 1`) in `O(|A|^3)` via Cholesky.
    pub fn renyi2_purity(&self, subsystem: &[usize]) -> f64 {
        let k = subsystem.len();
        if k == 0 {
            return 1.0;
        }
        let d = 2 * k;
        let m = 2 * self.n;
        let mut idx = Vec::with_capacity(d);
        for &q in subsystem {
            idx.push(2 * q);
            idx.push(2 * q + 1);
        }

        // Build Gamma_A (d x d skew-symmetric) and A = (I - Gamma_A^2) / 2 (real SPD).
        let mut g_a = vec![0.0f64; d * d];
        for r in 0..d {
            let gr = idx[r] * m;
            for c in 0..d {
                g_a[r * d + c] = self.gamma[gr + idx[c]];
            }
        }

        let mut spd = vec![0.0f64; d * d];
        for r in 0..d {
            for c in 0..=r {
                // (-Gamma_A^2)_{rc} = sum_t Gamma_A[r, t] * Gamma_A[c, t] (since Gamma_A^T = -Gamma_A).
                let mut dot = 0.0;
                for t in 0..d {
                    dot += g_a[r * d + t] * g_a[c * d + t];
                }
                let val = 0.5 * (if r == c { 1.0 + dot } else { dot });
                spd[r * d + c] = val;
                spd[c * d + r] = val;
            }
        }

        // Cholesky factorization spd = L L^T -> log det(spd) = 2 sum ln L_{ii},
        // so log sqrt(det(spd)) = sum ln L_{ii}.
        let mut l = vec![0.0f64; d * d];
        let mut log_purity = 0.0f64;
        for i in 0..d {
            for j in 0..=i {
                let mut sum = spd[i * d + j];
                for t in 0..j {
                    sum -= l[i * d + t] * l[j * d + t];
                }
                if i == j {
                    if sum <= 0.0 {
                        return 0.0;
                    }
                    let diag = sum.sqrt();
                    l[i * d + i] = diag;
                    log_purity += diag.ln();
                } else {
                    l[i * d + j] = sum / l[j * d + j];
                }
            }
        }
        log_purity.exp().clamp(0.0, 1.0)
    }
}

/// Build the `2n`-mode tensor product `|a> (x) |b>` as a single Gaussian branch.
pub(crate) fn tensor_product_branch(a: &GaussianBranch, b: &GaussianBranch) -> GaussianBranch {
    let n = a.n;
    let n2 = 2 * n;
    let mut pivot = BitString::zeros(n2);
    for i in 0..n {
        if a.pivot.get(i) {
            pivot.set(i, true);
        }
        if b.pivot.get(i) {
            pivot.set(n + i, true);
        }
    }
    let mut z = vec![ZERO; n2 * n2];
    for p in 0..n {
        for q in 0..n {
            z[p * n2 + q] = a.z[p * n + q];
            z[(n + p) * n2 + (n + q)] = b.z[p * n + q];
        }
    }
    let phase = a.phase_alpha * b.phase_alpha;
    let pn = phase.norm();
    GaussianBranch {
        n: n2,
        pivot,
        log_abs_alpha: a.log_abs_alpha + b.log_abs_alpha,
        phase_alpha: if pn > 0.0 { phase / pn } else { ONE },
        z,
        gamma: Vec::new(),
    }
}

/// Exact Gaussian qubit `SWAP_A` on prefix `A = 0..k` of a doubled `2n`-mode
/// fixed-parity tensor-product branch.
pub(crate) fn apply_prefix_swap_branch(
    branch: &GaussianBranch,
    n: usize,
    k: usize,
    odd_parity: bool,
) -> GaussianBranch {
    let n2 = 2 * n;
    let mut out = branch.clone();

    let sign_offset = if odd_parity { n } else { 0 };
    for j in 0..k {
        let mode = sign_offset + j;
        for col in 0..n2 {
            if col != mode {
                out.z[mode * n2 + col] = -out.z[mode * n2 + col];
                out.z[col * n2 + mode] = -out.z[col * n2 + mode];
            }
        }
    }

    let mut perm: Vec<usize> = (0..n2).collect();
    for j in 0..k {
        perm.swap(j, n + j);
    }
    let mut new_pivot = BitString::zeros(n2);
    for (i, &dst) in perm.iter().enumerate().take(n2) {
        if out.pivot.get(i) {
            new_pivot.set(dst, true);
        }
    }
    let mut new_z = vec![ZERO; n2 * n2];
    for p in 0..n2 {
        let np = perm[p];
        for q in 0..n2 {
            new_z[np * n2 + perm[q]] = out.z[p * n2 + q];
        }
    }
    out.pivot = new_pivot;
    out.z = new_z;
    out
}
