//! Exact `3^n` dense qutrit statevector oracle and encoded logical basis builders
//! for small-code validation (`n <= 8`).

use num_complex::Complex64;

use super::code::StabilizerCode;
use super::leakage_basis::{QutritRoundNoise, QutritUnitary};
use super::noise::CrosstalkBond;
use super::pauli::{PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, PauliOp};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Standalone exact `3^n` qutrit statevector oracle (`n <= 8`) independent of the
/// symplectic defect engine.
#[derive(Debug, Clone)]
pub struct QutritStatevectorOracle {
    pub n: usize,
    pub dim: usize,
    pub(crate) strides: Vec<usize>,
    pub state: Vec<Complex64>,
}

impl QutritStatevectorOracle {
    /// Allocate a `3^n` qutrit statevector initialized to `|0...0>`.
    ///
    /// # Panics
    ///
    /// Panics if `n > 8`.
    pub fn new(n: usize) -> Self {
        assert!(
            n <= 8,
            "exact 3^n qutrit oracle intended for n <= 8, got {n}"
        );
        let mut strides = vec![1usize; n];
        for q in 1..n {
            strides[q] = strides[q - 1] * 3;
        }
        let dim = 3usize.pow(n as u32);
        let mut state = vec![ZERO; dim];
        state[0] = ONE;
        Self {
            n,
            dim,
            strides,
            state,
        }
    }

    /// Embed a `2^n` qubit statevector into the `{|0>, |1>}^n` subspace of `(C^3)^n`.
    pub fn from_qubit_state(n: usize, qubit_sv: &[Complex64]) -> Self {
        debug_assert_eq!(qubit_sv.len(), 1usize << n);
        let mut oracle = Self::new(n);
        oracle.state.fill(ZERO);
        for (bitmask, &amp) in qubit_sv.iter().enumerate() {
            if amp == ZERO {
                continue;
            }
            let mut idx3 = 0usize;
            for q in 0..n {
                if ((bitmask >> q) & 1) != 0 {
                    idx3 += oracle.strides[q];
                }
            }
            oracle.state[idx3] = amp;
        }
        oracle
    }

    /// Apply a single-qutrit `3x3` unitary `u` to qutrit `target`.
    pub fn apply_qutrit_1q(&mut self, target: usize, u: &QutritUnitary) {
        let stride = self.strides[target];
        let block = stride * 3;
        let mut base = 0usize;
        while base < self.dim {
            for off in 0..stride {
                let i0 = base + off;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let a0 = self.state[i0];
                let a1 = self.state[i1];
                let a2 = self.state[i2];
                self.state[i0] = u.mat[0][0] * a0 + u.mat[0][1] * a1 + u.mat[0][2] * a2;
                self.state[i1] = u.mat[1][0] * a0 + u.mat[1][1] * a1 + u.mat[1][2] * a2;
                self.state[i2] = u.mat[2][0] * a0 + u.mat[2][1] * a1 + u.mat[2][2] * a2;
            }
            base += block;
        }
    }

    /// Apply two-qubit crosstalk on `{|0>, |1>}^2`, acting as identity if either site is `|2>`.
    pub fn apply_comp_crosstalk(&mut self, bond: &CrosstalkBond) {
        let su = self.strides[bond.u];
        let sv = self.strides[bond.v];
        let c = Complex64::new((0.5 * bond.phi).cos(), 0.0);
        let s = Complex64::new(0.0, -(0.5 * bond.phi).sin());
        let mut next = self.state.clone();
        for idx in 0..self.dim {
            let lu = (idx / su) % 3;
            let lv = (idx / sv) % 3;
            if lu == 2 || lv == 2 {
                continue;
            }
            let (ou, phu) = apply_single_pauli_on_bit(bond.pauli_u, lu);
            let (ov, phv) = apply_single_pauli_on_bit(bond.pauli_v, lv);
            let target_idx = idx + ou * su - lu * su + ov * sv - lv * sv;
            let amp = self.state[idx];
            next[idx] += (c - ONE) * amp;
            next[target_idx] += s * phu * phv * amp;
        }
        self.state = next;
    }

    /// Apply one qutrit check measurement Kraus operator with dispersive `|2>` phase.
    pub fn apply_qutrit_check_measurement(
        &mut self,
        code: &StabilizerCode,
        noise: &QutritRoundNoise,
        check_a: usize,
        outcome: u8,
    ) {
        let sign = if (outcome & 1) == 0 { 1.0 } else { -1.0 } * (code.check_signs[check_a] as f64);
        let support = &code.check_qubits[check_a];
        let phases = &noise.dispersive_phases[check_a];
        let mut next = vec![ZERO; self.dim];

        for idx in 0..self.dim {
            let amp = self.state[idx];
            if amp == ZERO {
                continue;
            }
            next[idx] += amp * 0.5;
            let mut tgt = idx;
            let mut ph = Complex64::new(0.5 * sign, 0.0);
            for (k, &(q, p)) in support.iter().enumerate() {
                let s = self.strides[q];
                let lvl = (idx / s) % 3;
                if lvl == 2 {
                    let ang = phases[k];
                    ph *= Complex64::new(ang.cos(), ang.sin());
                } else {
                    let (nl, pph) = apply_single_pauli_on_bit(p, lvl);
                    tgt = tgt + nl * s - lvl * s;
                    ph *= pph;
                }
            }
            next[tgt] += amp * ph;
        }
        self.state = next;
    }

    /// Apply one complete qutrit round: single-qutrit `SU(3)` layer, computational crosstalk,
    /// and schedule-ordered check measurements with outcomes `s_full`.
    pub fn apply_round(&mut self, code: &StabilizerCode, noise: &QutritRoundNoise, s_full: &[u8]) {
        for (q, u) in noise.qutrit_unitaries.iter().enumerate() {
            self.apply_qutrit_1q(q, u);
        }
        for b in &noise.bonds {
            self.apply_comp_crosstalk(b);
        }
        for &a in &noise.schedule {
            self.apply_qutrit_check_measurement(code, noise, a, s_full[a]);
        }
    }

    /// Extract the `2^{n - |lambda|}` amplitude slice where sites in `lambda` occupy `|2>`.
    pub fn extract_sector(&self, lambda: &[usize]) -> Vec<Complex64> {
        let mut un_lam = Vec::new();
        for q in 0..self.n {
            if !lambda.contains(&q) {
                un_lam.push(q);
            }
        }
        let dim2 = 1usize << un_lam.len();
        let mut out = vec![ZERO; dim2];
        let mut base3 = 0usize;
        for &q in lambda {
            base3 += 2 * self.strides[q];
        }
        for (mask, slot) in out.iter_mut().enumerate() {
            let mut idx3 = base3;
            for (b, &q) in un_lam.iter().enumerate() {
                if ((mask >> b) & 1) != 0 {
                    idx3 += self.strides[q];
                }
            }
            *slot = self.state[idx3];
        }
        out
    }

    /// Total squared norm of the `3^n` statevector (exact Born probability of the syndrome path).
    pub fn norm_sqr(&self) -> f64 {
        self.state.iter().map(|z| z.norm_sqr()).sum()
    }

    /// Squared norm restricted to leaked sector `lambda`.
    pub fn sector_norm_sqr(&self, lambda: &[usize]) -> f64 {
        self.extract_sector(lambda)
            .iter()
            .map(|z| z.norm_sqr())
            .sum()
    }
}

#[inline]
pub(crate) fn apply_single_pauli_on_bit(p: u8, bit: usize) -> (usize, Complex64) {
    match p {
        PAULI_I => (bit, ONE),
        PAULI_X => (bit ^ 1, ONE),
        PAULI_Y => (
            bit ^ 1,
            if bit == 0 {
                Complex64::new(0.0, 1.0)
            } else {
                Complex64::new(0.0, -1.0)
            },
        ),
        PAULI_Z => (bit, if bit == 0 { ONE } else { -ONE }),
        _ => (bit, ONE),
    }
}

/// Build the canonical encoded logical basis state `|x_log; 0>` on `2^n` amplitudes.
pub fn build_code_logical_state(code: &StabilizerCode, x_log: usize) -> Vec<Complex64> {
    let mut v = build_code_zero_state(code);
    for l in 0..code.k {
        if ((x_log >> l) & 1) != 0 {
            v = apply_pauli_op_to_sv(&code.logical_x[l], &v);
        }
    }
    v
}

/// Build the canonical `+1` codespace state `|0_L; 0>` on `2^n` amplitudes.
pub fn build_code_zero_state(code: &StabilizerCode) -> Vec<Complex64> {
    let dim = 1usize << code.n;
    let mut gens: Vec<PauliOp> = code
        .indep_indices
        .iter()
        .map(|&a| code.checks[a].clone())
        .collect();
    gens.extend(code.logical_z.iter().cloned());

    for seed in 0..dim {
        let mut state = vec![ZERO; dim];
        state[seed] = ONE;
        for g in &gens {
            let applied = apply_pauli_op_to_sv(g, &state);
            for (s, a) in state.iter_mut().zip(&applied) {
                *s = (*s + *a) * 0.5;
            }
        }
        let n2: f64 = state.iter().map(|z| z.norm_sqr()).sum();
        if n2 > 1e-12 {
            let inv = 1.0 / n2.sqrt();
            let mut ph = ONE;
            for &z in &state {
                if z.norm() > 1e-12 {
                    ph = z.conj() / z.norm();
                    break;
                }
            }
            for z in &mut state {
                *z *= inv * ph;
            }
            return state;
        }
    }
    unreachable!("stabilizer codespace |0_L; 0> must be non-empty")
}

/// Apply an `n`-qubit `PauliOp` directly to a `2^n` statevector.
pub(crate) fn apply_pauli_op_to_sv(op: &PauliOp, src: &[Complex64]) -> Vec<Complex64> {
    let dim = src.len();
    let mut out = vec![ZERO; dim];
    let sup = op.support();
    let glob = op.phase_complex();
    for (idx, &amp) in src.iter().enumerate() {
        if amp == ZERO {
            continue;
        }
        let mut tgt = idx;
        let mut ph = glob;
        for &(q, p) in &sup {
            let bit = (idx >> q) & 1;
            let (nb, pph) = apply_single_pauli_on_bit(p, bit);
            if nb != bit {
                tgt ^= 1usize << q;
            }
            ph *= pph;
        }
        out[tgt] += amp * ph;
    }
    out
}

#[cfg(test)]
pub(crate) fn apply_two_qubit_pauli_rot(
    sv: &mut [Complex64],
    u: usize,
    v: usize,
    pu: u8,
    pv: u8,
    phi: f64,
) {
    let c = Complex64::new((0.5 * phi).cos(), 0.0);
    let s = Complex64::new(0.0, -(0.5 * phi).sin());
    let src = sv.to_vec();
    sv.fill(ZERO);
    for (idx, &amp) in src.iter().enumerate() {
        if amp == ZERO {
            continue;
        }
        sv[idx] += c * amp;
        let bu = (idx >> u) & 1;
        let bv = (idx >> v) & 1;
        let (nu, phu) = apply_single_pauli_on_bit(pu, bu);
        let (nv, phv) = apply_single_pauli_on_bit(pv, bv);
        let mut tgt = idx;
        if nu != bu {
            tgt ^= 1usize << u;
        }
        if nv != bv {
            tgt ^= 1usize << v;
        }
        sv[tgt] += s * phu * phv * amp;
    }
}
