//! Bit-row algebra, hypergraph `C_3` representation, and Arf-Gauss observable evaluation.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

use num_complex::Complex64;

use super::{MATRIX_MATCH_EPS, MAX_QUANTIZE_STEPS, PHASE_ANGLE_EPS};
use crate::circuit::{Circuit, Instruction};
use crate::error::Result;
use crate::gates::Gate;
use crate::observable::{PauliObservable, validate_observable};
use crate::pauli::{PauliAxis, PauliTerm};

#[inline(always)]
pub(super) fn bit_words_len(n: usize) -> usize {
    n.div_ceil(64)
}

#[inline(always)]
pub(super) fn bit_words_get(words: &[u64], i: usize) -> bool {
    (words[i >> 6] >> (i & 63)) & 1 != 0
}

#[inline(always)]
pub(super) fn bit_words_set(words: &mut [u64], i: usize) {
    words[i >> 6] |= 1u64 << (i & 63);
}

#[inline(always)]
pub(super) fn bit_words_clear(words: &mut [u64], i: usize) {
    words[i >> 6] &= !(1u64 << (i & 63));
}

#[inline(always)]
pub(super) fn bit_words_flip(words: &mut [u64], i: usize) {
    words[i >> 6] ^= 1u64 << (i & 63);
}

#[inline(always)]
pub(super) fn bit_words_xor(dst: &mut [u64], src: &[u64]) {
    for (a, &b) in dst.iter_mut().zip(src) {
        *a ^= b;
    }
}

#[inline(always)]
pub(super) fn bit_words_is_zero(words: &[u64]) -> bool {
    words.iter().all(|&w| w == 0)
}

#[inline(always)]
pub(super) fn bit_words_first_one(words: &[u64]) -> Option<usize> {
    for (wi, &w) in words.iter().enumerate() {
        if w != 0 {
            return Some((wi << 6) + w.trailing_zeros() as usize);
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BitRow {
    pub(super) words: Vec<u64>,
}

impl BitRow {
    pub(super) fn zeros(n: usize) -> Self {
        Self {
            words: vec![0u64; bit_words_len(n)],
        }
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> bool {
        bit_words_get(&self.words, i)
    }

    #[inline]
    pub(super) fn set(&mut self, i: usize) {
        bit_words_set(&mut self.words, i);
    }

    #[inline]
    pub(super) fn clear(&mut self, i: usize) {
        bit_words_clear(&mut self.words, i);
    }

    #[inline]
    pub(super) fn flip(&mut self, i: usize) {
        bit_words_flip(&mut self.words, i);
    }

    #[inline]
    pub(super) fn xor_with(&mut self, other: &Self) {
        bit_words_xor(&mut self.words, &other.words);
    }

    #[inline]
    pub(super) fn is_zero(&self) -> bool {
        bit_words_is_zero(&self.words)
    }

    #[inline]
    pub(super) fn first_one(&self) -> Option<usize> {
        bit_words_first_one(&self.words)
    }

    pub(super) fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut rem = w;
            let base = wi << 6;
            std::iter::from_fn(move || {
                if rem == 0 {
                    None
                } else {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    Some(base + tz)
                }
            })
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum CliffGate {
    H(usize),
    S(usize),
    Sdg(usize),
    X(usize),
    Y(usize),
    Z(usize),
    Cx(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
}

/// Degree-3 hypergraph state `C U_diag H^n |0^n>` with exact `O(n^3 / 64)` Pauli
/// expectation evaluation via discrete polarization and Dickson elimination.
#[derive(Clone, Debug)]
pub struct HypergraphC3 {
    n: usize,
    s: Vec<u8>,
    cz: Vec<(usize, usize)>,
    ccz: Vec<(usize, usize, usize)>,
    clifford: Vec<CliffGate>,
}

pub(super) fn conjugate_pauli_backward(
    n: usize,
    terms: &[PauliTerm],
    clifford: &[CliffGate],
) -> (i8, BitRow, BitRow) {
    let mut x = BitRow::zeros(n);
    let mut z = BitRow::zeros(n);
    let mut sign: i8 = 1;
    for t in terms {
        match t.axis {
            PauliAxis::X => x.set(t.qubit),
            PauliAxis::Z => z.set(t.qubit),
            PauliAxis::Y => {
                x.set(t.qubit);
                z.set(t.qubit);
            }
        }
    }
    for &g in clifford.iter().rev() {
        match g {
            CliffGate::H(q) => {
                let xq = x.get(q);
                let zq = z.get(q);
                if xq && zq {
                    sign = -sign;
                }
                if xq != zq {
                    x.flip(q);
                    z.flip(q);
                }
            }
            CliffGate::S(q) => {
                let xq = x.get(q);
                let zq = z.get(q);
                if xq {
                    if !zq {
                        sign = -sign;
                    }
                    z.flip(q);
                }
            }
            CliffGate::Sdg(q) => {
                let xq = x.get(q);
                let zq = z.get(q);
                if xq {
                    if zq {
                        sign = -sign;
                    }
                    z.flip(q);
                }
            }
            CliffGate::X(q) => {
                if z.get(q) {
                    sign = -sign;
                }
            }
            CliffGate::Z(q) => {
                if x.get(q) {
                    sign = -sign;
                }
            }
            CliffGate::Y(q) => {
                if x.get(q) ^ z.get(q) {
                    sign = -sign;
                }
            }
            CliffGate::Cx(c, t) => {
                let xc = x.get(c);
                let zc = z.get(c);
                let xt = x.get(t);
                let zt = z.get(t);
                if xc && zt && !(xt ^ zc) {
                    sign = -sign;
                }
                if xc {
                    x.flip(t);
                }
                if zt {
                    z.flip(c);
                }
            }
            CliffGate::Cz(a, b) => {
                let xa = x.get(a);
                let za = z.get(a);
                let xb = x.get(b);
                let zb = z.get(b);
                if xa && xb && (za != zb) {
                    sign = -sign;
                }
                if xa {
                    z.flip(b);
                }
                if xb {
                    z.flip(a);
                }
            }
            CliffGate::Swap(a, b) => {
                if x.get(a) != x.get(b) {
                    x.flip(a);
                    x.flip(b);
                }
                if z.get(a) != z.get(b) {
                    z.flip(a);
                    z.flip(b);
                }
            }
        }
    }
    (sign, x, z)
}

/// Evaluate `2^{-n} sum_{x in F_2^n} (-1)^{x^T Q x + L^T x + c}` via `u64`-packed
/// Dickson symplectic elimination on the zero-diagonal symmetric matrix `q`.
pub(super) fn dickson_arf_gauss(mut q: Vec<BitRow>, mut l: BitRow, mut c: bool) -> f64 {
    let n = q.len();
    let nw = l.words.len();
    let mut pairs: i32 = 0;

    for u in 0..n {
        let Some(v) = q[u].first_one() else {
            continue;
        };
        debug_assert!(v > u);
        q[u].clear(v);
        q[v].clear(u);
        let ru = std::mem::replace(&mut q[u], BitRow::zeros(n));
        let rv = std::mem::replace(&mut q[v], BitRow::zeros(n));

        for k in ru.iter_ones() {
            q[k].clear(u);
        }
        for k in rv.iter_ones() {
            q[k].clear(v);
        }

        let lu = l.get(u);
        let lv = l.get(v);
        l.clear(u);
        l.clear(v);

        if lu && lv {
            c = !c;
        }
        for wi in 0..nw {
            let mut delta_l = ru.words[wi] & rv.words[wi];
            if lv {
                delta_l ^= ru.words[wi];
            }
            if lu {
                delta_l ^= rv.words[wi];
            }
            l.words[wi] ^= delta_l;
        }

        for k in ru.iter_ones() {
            q[k].xor_with(&rv);
        }
        for k in rv.iter_ones() {
            q[k].xor_with(&ru);
        }
        pairs += 1;
    }

    if !l.is_zero() {
        return 0.0;
    }
    let mag = 2.0_f64.powi(-pairs);
    if c { -mag } else { mag }
}

pub(super) fn mat_close_2x2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> bool {
    for r in 0..2 {
        for c in 0..2 {
            if (a[r][c] - b[r][c]).norm() > MATRIX_MATCH_EPS {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy)]
pub(super) enum CuTargetKind {
    X,
    Z,
    S,
    Sdg,
    Hxy,
}

pub(super) fn classify_cu_target(mat: &[[Complex64; 2]; 2]) -> Option<CuTargetKind> {
    if mat_close_2x2(mat, &Gate::X.matrix_2x2()) {
        return Some(CuTargetKind::X);
    }
    if mat_close_2x2(mat, &Gate::Z.matrix_2x2()) {
        return Some(CuTargetKind::Z);
    }
    if mat_close_2x2(mat, &Gate::S.matrix_2x2()) {
        return Some(CuTargetKind::S);
    }
    if mat_close_2x2(mat, &Gate::Sdg.matrix_2x2()) {
        return Some(CuTargetKind::Sdg);
    }
    let hxy = [
        [
            Complex64::new(0.0, 0.0),
            Complex64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        ],
        [
            Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            Complex64::new(0.0, 0.0),
        ],
    ];
    if mat_close_2x2(mat, &hxy) {
        return Some(CuTargetKind::Hxy);
    }
    None
}

pub(super) fn quantize_eighth_turn(theta: f64) -> Option<u8> {
    if !theta.is_finite() {
        return None;
    }
    let scaled = theta / FRAC_PI_4;
    if scaled.abs() >= MAX_QUANTIZE_STEPS {
        return None;
    }
    let steps = scaled.round();
    if (theta - steps * FRAC_PI_4).abs() <= PHASE_ANGLE_EPS {
        Some((steps as i64).rem_euclid(8) as u8)
    } else {
        None
    }
}

pub(super) fn valid_distinct_pair(n: usize, a: usize, b: usize) -> bool {
    a < n && b < n && a != b
}

pub(super) fn valid_distinct_triple(n: usize, a: usize, b: usize, c: usize) -> bool {
    a < n && b < n && c < n && a != b && a != c && b != c
}

impl HypergraphC3 {
    /// Construct a hypergraph state over `num_qubits` qubits initialized in `H^n |0^n>`.
    pub fn new(num_qubits: usize) -> Self {
        Self {
            n: num_qubits,
            s: vec![0u8; num_qubits],
            cz: Vec::new(),
            ccz: Vec::new(),
            clifford: Vec::new(),
        }
    }

    /// Append a single-qubit `S^k` phase (`k mod 4`: `1=S, 2=Z, 3=Sdg`) before trailing Cliffords.
    ///
    /// # Panics
    /// Panics if `qubit >= self.num_qubits()` or trailing Cliffords have already been added.
    pub fn add_phase_s(&mut self, qubit: usize, power: u8) {
        assert!(qubit < self.n, "qubit {qubit} out of range {}", self.n);
        assert!(
            self.clifford.is_empty(),
            "diagonal hypergraph gates must precede trailing Cliffords"
        );
        self.s[qubit] = (self.s[qubit] + (power & 3)) & 3;
    }

    /// Append a `CZ` edge before trailing Cliffords.
    ///
    /// # Panics
    /// Panics if qubits are equal, out of range, or trailing Cliffords have already been added.
    pub fn add_cz(&mut self, a: usize, b: usize) {
        assert!(
            valid_distinct_pair(self.n, a, b),
            "invalid CZ targets ({a}, {b})"
        );
        assert!(
            self.clifford.is_empty(),
            "diagonal hypergraph gates must precede trailing Cliffords"
        );
        self.cz.push((a.min(b), a.max(b)));
    }

    /// Append a `CCZ` hyperedge before trailing Cliffords.
    ///
    /// # Panics
    /// Panics if qubits are not distinct, out of range, or trailing Cliffords have been added.
    pub fn add_ccz(&mut self, a: usize, b: usize, c: usize) {
        assert!(
            valid_distinct_triple(self.n, a, b, c),
            "invalid CCZ targets ({a}, {b}, {c})"
        );
        assert!(
            self.clifford.is_empty(),
            "diagonal hypergraph gates must precede trailing Cliffords"
        );
        let mut t = [a, b, c];
        t.sort_unstable();
        self.ccz.push((t[0], t[1], t[2]));
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Recognize a circuit of the form `H^n`, followed by diagonal `C_3` (`S/Z/Sdg/CZ/CCZ`,
    /// including `H-CCX-H`), followed by trailing Cliffords.
    pub fn from_circuit(circuit: &Circuit) -> Option<Self> {
        let n = circuit.num_qubits;
        if n == 0 {
            return None;
        }
        let insts = &circuit.instructions;
        let mut seen_h = vec![false; n];
        let mut idx = 0usize;

        while idx < insts.len() {
            match &insts[idx] {
                Instruction::Gate { gate: Gate::Id, .. } => idx += 1,
                Instruction::Gate {
                    gate: Gate::H,
                    targets,
                } if targets.len() == 1 && targets[0] < n => {
                    let q = targets[0];
                    if seen_h[q] {
                        break;
                    }
                    seen_h[q] = true;
                    idx += 1;
                }
                _ => break,
            }
        }
        if !seen_h.iter().all(|&b| b) {
            return None;
        }

        let mut hg = Self::new(n);
        let mut in_clifford = false;

        while idx < insts.len() {
            if !in_clifford
                && idx + 2 < insts.len()
                && let (
                    Instruction::Gate {
                        gate: Gate::H,
                        targets: t0,
                    },
                    Instruction::Gate {
                        gate: Gate::Mcu(data),
                        targets: tm,
                    },
                    Instruction::Gate {
                        gate: Gate::H,
                        targets: t2,
                    },
                ) = (&insts[idx], &insts[idx + 1], &insts[idx + 2])
                && data.num_controls == 2
                && t0.len() == 1
                && t2.len() == 1
                && tm.len() == 3
                && t0[0] == tm[2]
                && t2[0] == tm[2]
                && valid_distinct_triple(n, tm[0], tm[1], tm[2])
                && mat_close_2x2(&data.mat, &Gate::X.matrix_2x2())
            {
                hg.add_ccz(tm[0], tm[1], tm[2]);
                idx += 3;
                continue;
            }

            let Instruction::Gate { gate, targets } = &insts[idx] else {
                return None;
            };
            idx += 1;

            let single = || match targets.as_slice() {
                &[q] if q < n => Some(q),
                _ => None,
            };
            let pair = || match targets.as_slice() {
                &[a, b] if valid_distinct_pair(n, a, b) => Some((a, b)),
                _ => None,
            };

            if !in_clifford {
                match gate {
                    Gate::Id => continue,
                    Gate::S => {
                        hg.add_phase_s(single()?, 1);
                        continue;
                    }
                    Gate::Z => {
                        hg.add_phase_s(single()?, 2);
                        continue;
                    }
                    Gate::Sdg => {
                        hg.add_phase_s(single()?, 3);
                        continue;
                    }
                    Gate::Cz => {
                        let (a, b) = pair()?;
                        hg.add_cz(a, b);
                        continue;
                    }
                    Gate::Mcu(data)
                        if data.num_controls == 2
                            && targets.len() == 3
                            && valid_distinct_triple(n, targets[0], targets[1], targets[2])
                            && mat_close_2x2(&data.mat, &Gate::Z.matrix_2x2()) =>
                    {
                        hg.add_ccz(targets[0], targets[1], targets[2]);
                        continue;
                    }
                    Gate::X
                    | Gate::Y
                    | Gate::H
                    | Gate::T
                    | Gate::Tdg
                    | Gate::SX
                    | Gate::SXdg
                    | Gate::Rx(_)
                    | Gate::Ry(_)
                    | Gate::Rz(_)
                    | Gate::P(_)
                    | Gate::Rzz(_)
                    | Gate::Cx
                    | Gate::Swap
                    | Gate::Cu(_)
                    | Gate::Mcu(_)
                    | Gate::Fused(_)
                    | Gate::BatchPhase(_)
                    | Gate::BatchRzz(_)
                    | Gate::DiagonalBatch(_)
                    | Gate::MultiFused(_)
                    | Gate::Fused2q(_)
                    | Gate::Multi2q(_)
                    | Gate::QftBlock { .. }
                    | Gate::PauliRot(_)
                    | Gate::MultiPauliRot(_)
                    | Gate::Unitary(_) => in_clifford = true,
                }
            }

            match gate {
                Gate::Id => continue,
                Gate::H => hg.clifford.push(CliffGate::H(single()?)),
                Gate::S => hg.clifford.push(CliffGate::S(single()?)),
                Gate::Sdg => hg.clifford.push(CliffGate::Sdg(single()?)),
                Gate::X => hg.clifford.push(CliffGate::X(single()?)),
                Gate::Y => hg.clifford.push(CliffGate::Y(single()?)),
                Gate::Z => hg.clifford.push(CliffGate::Z(single()?)),
                Gate::SX => {
                    let q = single()?;
                    hg.clifford
                        .extend([CliffGate::H(q), CliffGate::S(q), CliffGate::H(q)]);
                }
                Gate::SXdg => {
                    let q = single()?;
                    hg.clifford
                        .extend([CliffGate::H(q), CliffGate::Sdg(q), CliffGate::H(q)]);
                }
                Gate::Cx => {
                    let (a, b) = pair()?;
                    hg.clifford.push(CliffGate::Cx(a, b));
                }
                Gate::Cz => {
                    let (a, b) = pair()?;
                    hg.clifford.push(CliffGate::Cz(a, b));
                }
                Gate::Swap => {
                    let (a, b) = pair()?;
                    hg.clifford.push(CliffGate::Swap(a, b));
                }
                Gate::T
                | Gate::Tdg
                | Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rz(_)
                | Gate::P(_)
                | Gate::Rzz(_)
                | Gate::Cu(_)
                | Gate::Mcu(_)
                | Gate::Fused(_)
                | Gate::BatchPhase(_)
                | Gate::BatchRzz(_)
                | Gate::DiagonalBatch(_)
                | Gate::MultiFused(_)
                | Gate::Fused2q(_)
                | Gate::Multi2q(_)
                | Gate::QftBlock { .. }
                | Gate::PauliRot(_)
                | Gate::MultiPauliRot(_)
                | Gate::Unitary(_) => return None,
            }
        }

        Some(hg)
    }

    /// Evaluate the exact Pauli expectation `<psi | P | psi>` in `O(n^3 / 64)` bit operations.
    pub fn expect_pauli(&self, terms: &[PauliTerm]) -> Result<f64> {
        validate_observable(terms, self.n)?;
        let (sign, a, b) = conjugate_pauli_backward(self.n, terms, &self.clifford);

        let mut q = vec![BitRow::zeros(self.n); self.n];
        let mut l = b.clone();
        let mut c4: u32 = a
            .words
            .iter()
            .zip(&b.words)
            .map(|(&aw, &bw)| (aw & bw).count_ones())
            .sum();

        for i in a.iter_ones() {
            let si = self.s[i] & 3;
            c4 = (c4 + (4 - si as u32)) & 3;
            if si & 1 != 0 {
                l.flip(i);
            }
        }

        for &(i, j) in &self.cz {
            let ai = a.get(i);
            let aj = a.get(j);
            if ai {
                l.flip(j);
            }
            if aj {
                l.flip(i);
            }
            if ai && aj {
                c4 = (c4 + 2) & 3;
            }
        }

        for &(i, j, k) in &self.ccz {
            let ai = a.get(i);
            let aj = a.get(j);
            let ak = a.get(k);
            if !(ai || aj || ak) {
                continue;
            }
            if ai {
                q[j].flip(k);
                q[k].flip(j);
            }
            if aj {
                q[i].flip(k);
                q[k].flip(i);
            }
            if ak {
                q[i].flip(j);
                q[j].flip(i);
            }
            if ai && aj {
                l.flip(k);
            }
            if ai && ak {
                l.flip(j);
            }
            if aj && ak {
                l.flip(i);
            }
            if ai && aj && ak {
                c4 = (c4 + 2) & 3;
            }
        }

        if (c4 & 1) != 0 {
            return Ok(0.0);
        }

        let val = dickson_arf_gauss(q, l, (c4 & 2) != 0);
        if val == 0.0 {
            return Ok(0.0);
        }
        Ok((sign as f64) * val)
    }

    /// Evaluate a weighted sum of Pauli observables exactly.
    pub fn expect_observable(&self, observable: &PauliObservable) -> Result<f64> {
        let mut total = 0.0;
        for (coeff, terms) in observable.terms() {
            total += coeff * self.expect_pauli(terms)?;
        }
        Ok(total)
    }
}

#[inline]
pub(super) fn omega8(k: u8) -> Complex64 {
    match k & 7 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        2 => Complex64::new(0.0, 1.0),
        3 => Complex64::new(-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        4 => Complex64::new(-1.0, 0.0),
        5 => Complex64::new(-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        6 => Complex64::new(0.0, -1.0),
        _ => Complex64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
    }
}
