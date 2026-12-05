//! Third-order phase-polynomial (`C_3`) state evolution and hypergraph Arf-Gauss
//! observable evaluation.
//!
//! Lifts GF(2) stabilizer arithmetic natively to the third level of the Clifford
//! hierarchy (`CCZ`, `Toffoli`, `CS`, `T`, `CZ`, `S`, `Z`, `CNOT`, `X`, `H`) without
//! expanding `CCZ` or `Toffoli` into `T` gates.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, SQRT_2};

use num_complex::Complex64;

use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::sim::observable::{PauliObservable, validate_observable};
use crate::sim::unified_pauli::{PauliAxis, PauliTerm};

#[cfg(test)]
mod tests;

const MAX_EXPORT_QUBITS: usize = 24;
const PHASE_ANGLE_EPS: f64 = 1e-11;
const MATRIX_MATCH_EPS: f64 = 1e-11;
const MAX_QUANTIZE_STEPS: f64 = 35_184_372_088_832.0;

#[derive(Clone, Debug, PartialEq, Eq)]
struct BitRow {
    words: Vec<u64>,
}

impl BitRow {
    fn zeros(n: usize) -> Self {
        Self {
            words: vec![0u64; n.div_ceil(64)],
        }
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 != 0
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.words[i >> 6] |= 1u64 << (i & 63);
    }

    #[inline]
    fn clear(&mut self, i: usize) {
        self.words[i >> 6] &= !(1u64 << (i & 63));
    }

    #[inline]
    fn flip(&mut self, i: usize) {
        self.words[i >> 6] ^= 1u64 << (i & 63);
    }

    #[inline]
    fn xor_with(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a ^= b;
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    fn first_one(&self) -> Option<usize> {
        for (wi, &w) in self.words.iter().enumerate() {
            if w != 0 {
                return Some((wi << 6) + w.trailing_zeros() as usize);
            }
        }
        None
    }

    fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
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
enum CliffGate {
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

fn conjugate_pauli_backward(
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
fn dickson_arf_gauss(mut q: Vec<BitRow>, mut l: BitRow, mut c: bool) -> f64 {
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

fn mat_close_2x2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> bool {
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
enum CuTargetKind {
    X,
    Z,
    S,
    Sdg,
    Hxy,
}

fn classify_cu_target(mat: &[[Complex64; 2]; 2]) -> Option<CuTargetKind> {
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

fn quantize_eighth_turn(theta: f64) -> Option<u8> {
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

fn valid_distinct_pair(n: usize, a: usize, b: usize) -> bool {
    a < n && b < n && a != b
}

fn valid_distinct_triple(n: usize, a: usize, b: usize, c: usize) -> bool {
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
fn omega8(k: u8) -> Complex64 {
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

/// Resource caps for [`CubicPhaseState`].
#[derive(Clone, Copy, Debug)]
pub struct CubicPhaseOptions {
    /// Maximum number of active `P_3` branches before declining with [`PrismError::BackendUnsupported`].
    pub max_rank: usize,
    /// Maximum number of sparse cubic triples per branch before declining.
    pub max_cubic_terms: usize,
}

impl Default for CubicPhaseOptions {
    fn default() -> Self {
        Self {
            max_rank: 1024,
            max_cubic_terms: 16_384,
        }
    }
}

/// Normalized third-order phase-polynomial term:
/// `c * 2^{-r/2} * sum_{u in F_2^r} omega_8^{a.u + 2 b(u,u) + 4 t3(u,u,u)} |s ^ G u>`,
/// where `G` has full GF(2) row rank `r <= n`.
#[derive(Clone, Debug)]
struct P3State {
    n: usize,
    c: Complex64,
    s: BitRow,
    g: Vec<BitRow>,
    a: Vec<u8>,
    b: BTreeMap<(usize, usize), u8>,
    t3: BTreeSet<(usize, usize, usize)>,
}

impl P3State {
    fn zero_state(n: usize) -> Self {
        Self {
            n,
            c: Complex64::new(1.0, 0.0),
            s: BitRow::zeros(n),
            g: Vec::new(),
            a: Vec::new(),
            b: BTreeMap::new(),
            t3: BTreeSet::new(),
        }
    }

    #[inline]
    fn num_vars(&self) -> usize {
        self.g.len()
    }

    #[inline]
    fn add_a(&mut self, i: usize, delta: u8) {
        self.a[i] = (self.a[i] + delta) & 7;
    }

    #[inline]
    fn add_b(&mut self, i: usize, j: usize, delta_mod4: u8) {
        let d = delta_mod4 & 3;
        if d == 0 {
            return;
        }
        let key = if i < j { (i, j) } else { (j, i) };
        let nv = (self.b.get(&key).copied().unwrap_or(0) + d) & 3;
        if nv == 0 {
            self.b.remove(&key);
        } else {
            self.b.insert(key, nv);
        }
    }

    #[inline]
    fn flip_t3(&mut self, i: usize, j: usize, k: usize) {
        let mut arr = [i, j, k];
        arr.sort_unstable();
        let key = (arr[0], arr[1], arr[2]);
        if !self.t3.remove(&key) {
            self.t3.insert(key);
        }
    }

    fn add_affine_mod8(&mut self, const_bit: bool, vars: &[usize], coeff_mod8: u8) {
        let k0 = coeff_mod8 & 7;
        if k0 == 0 {
            return;
        }
        let k = if const_bit {
            self.c *= omega8(k0);
            (8 - k0) & 7
        } else {
            k0
        };
        let b_delta = (4 - (k & 3)) & 3;
        let odd_k = (k & 1) != 0;
        let m = vars.len();
        for idx in 0..m {
            let vi = vars[idx];
            self.add_a(vi, k);
            if b_delta != 0 {
                for &vj in &vars[(idx + 1)..m] {
                    self.add_b(vi, vj, b_delta);
                }
            }
            if odd_k {
                for jdx in (idx + 1)..m {
                    let vj = vars[jdx];
                    for &vk in &vars[(jdx + 1)..m] {
                        self.flip_t3(vi, vj, vk);
                    }
                }
            }
        }
    }

    fn support(&self, q: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, row) in self.g.iter().enumerate() {
            if row.get(q) {
                out.push(i);
            }
        }
        out
    }

    fn apply_x(&mut self, q: usize) {
        self.s.flip(q);
    }

    fn apply_cx(&mut self, ctrl: usize, tgt: usize) {
        if self.s.get(ctrl) {
            self.s.flip(tgt);
        }
        for row in &mut self.g {
            if row.get(ctrl) {
                row.flip(tgt);
            }
        }
    }

    fn apply_swap(&mut self, a: usize, b: usize) {
        if self.s.get(a) != self.s.get(b) {
            self.s.flip(a);
            self.s.flip(b);
        }
        for row in &mut self.g {
            if row.get(a) != row.get(b) {
                row.flip(a);
                row.flip(b);
            }
        }
    }

    fn apply_t_pow(&mut self, q: usize, k: u8) {
        let vars = self.support(q);
        self.add_affine_mod8(self.s.get(q), &vars, k & 7);
    }

    fn apply_cs_pow(&mut self, p: usize, q: usize, k: u8) {
        let k = k & 3;
        if k == 0 {
            return;
        }
        let sp = self.s.get(p);
        let sq = self.s.get(q);
        let vp = self.support(p);
        let vq = self.support(q);
        let cp: u8 = u8::from(sp);
        let cq: u8 = u8::from(sq);
        let ap: u8 = if sp { 3 } else { 1 };
        let aq: u8 = if sq { 3 } else { 1 };

        if cp != 0 && cq != 0 {
            self.c *= omega8((2 * k) & 7);
        }
        if cp != 0 {
            self.add_affine_mod8(false, &vq, (2 * k * aq) & 7);
        }
        if cq != 0 {
            self.add_affine_mod8(false, &vp, (2 * k * ap) & 7);
        }
        let prod_lin = (ap * aq * k) & 3;
        for &i in &vp {
            for &j in &vq {
                if i == j {
                    self.add_a(i, (2 * prod_lin) & 7);
                } else {
                    self.add_b(i, j, prod_lin);
                }
            }
        }
        if (k & 1) != 0 {
            for idx in 0..vp.len() {
                for jdx in (idx + 1)..vp.len() {
                    let (i, j) = (vp[idx], vp[jdx]);
                    for &m in &vq {
                        if m == i || m == j {
                            self.add_b(i, j, 2);
                        } else {
                            self.flip_t3(i, j, m);
                        }
                    }
                }
            }
            for idx in 0..vq.len() {
                for jdx in (idx + 1)..vq.len() {
                    let (i, j) = (vq[idx], vq[jdx]);
                    for &m in &vp {
                        if m == i || m == j {
                            self.add_b(i, j, 2);
                        } else {
                            self.flip_t3(i, j, m);
                        }
                    }
                }
            }
        }
    }

    fn apply_ccz(&mut self, p: usize, q: usize, w: usize) {
        let sp = self.s.get(p);
        let sq = self.s.get(q);
        let sw = self.s.get(w);
        let vp = self.support(p);
        let vq = self.support(q);
        let vw = self.support(w);

        let add_mono = |st: &mut Self, xs: [Option<usize>; 3]| {
            let mut uniq = [0usize; 3];
            let mut len = 0usize;
            for v in xs.into_iter().flatten() {
                if !uniq[..len].contains(&v) {
                    uniq[len] = v;
                    len += 1;
                }
            }
            match len {
                0 => st.c = -st.c,
                1 => st.add_a(uniq[0], 4),
                2 => st.add_b(uniq[0], uniq[1], 2),
                3 => st.flip_t3(uniq[0], uniq[1], uniq[2]),
                _ => unreachable!(),
            }
        };

        let mut list_p: Vec<Option<usize>> = Vec::with_capacity(vp.len() + 1);
        if sp {
            list_p.push(None);
        }
        list_p.extend(vp.into_iter().map(Some));

        let mut list_q: Vec<Option<usize>> = Vec::with_capacity(vq.len() + 1);
        if sq {
            list_q.push(None);
        }
        list_q.extend(vq.into_iter().map(Some));

        let mut list_w: Vec<Option<usize>> = Vec::with_capacity(vw.len() + 1);
        if sw {
            list_w.push(None);
        }
        list_w.extend(vw.into_iter().map(Some));

        for &xp in &list_p {
            for &xq in &list_q {
                for &xw in &list_w {
                    add_mono(self, [xp, xq, xw]);
                }
            }
        }
    }

    fn apply_var_xor(&mut self, tgt: usize, src: usize) {
        debug_assert_ne!(tgt, src);
        let g_tgt = self.g[tgt].clone();
        self.g[src].xor_with(&g_tgt);

        let a_tgt = self.a[tgt];
        let pair_key = if tgt < src { (tgt, src) } else { (src, tgt) };
        let b_pair = self.b.remove(&pair_key).unwrap_or(0);

        let b_other: Vec<(usize, u8)> = self
            .b
            .iter()
            .filter_map(|(&(i, j), &v)| {
                if i == tgt {
                    Some((j, v))
                } else if j == tgt {
                    Some((i, v))
                } else {
                    None
                }
            })
            .collect();

        let t3_with_tgt: Vec<(usize, usize)> = self
            .t3
            .iter()
            .filter_map(|&(i, j, k)| {
                if i == tgt {
                    Some((j, k))
                } else if j == tgt {
                    Some((i, k))
                } else if k == tgt {
                    Some((i, j))
                } else {
                    None
                }
            })
            .collect();

        if a_tgt != 0 {
            self.add_a(src, a_tgt);
            self.add_b(tgt, src, (4 - (a_tgt & 3)) & 3);
        }

        if b_pair != 0 {
            self.add_a(src, (2 * b_pair) & 7);
            self.add_b(tgt, src, (4 - b_pair) & 3);
        }

        for (j, v) in b_other {
            self.add_b(src, j, v);
            if (v & 1) != 0 {
                self.flip_t3(tgt, src, j);
            }
        }

        for (x, y) in t3_with_tgt {
            if x == src {
                self.add_b(src, y, 2);
            } else if y == src {
                self.add_b(src, x, 2);
            } else {
                self.flip_t3(src, x, y);
            }
        }
    }

    fn find_row_dependence(&self) -> Option<Vec<usize>> {
        let r = self.num_vars();
        if r == 0 {
            return None;
        }
        let mut basis: Vec<(usize, BitRow, BitRow)> = Vec::with_capacity(r);
        for i in 0..r {
            let mut vec = self.g[i].clone();
            let mut comb = BitRow::zeros(r);
            comb.set(i);
            for (piv_col, b_vec, b_comb) in &basis {
                if vec.get(*piv_col) {
                    vec.xor_with(b_vec);
                    comb.xor_with(b_comb);
                }
            }
            if let Some(col) = vec.first_one() {
                basis.push((col, vec, comb));
            } else {
                return Some(comb.iter_ones().collect());
            }
        }
        None
    }

    fn substitute_and_drop(&mut self, pivot: usize, const_bit: bool, rhs: &[usize]) {
        let g_piv = self.g[pivot].clone();
        if const_bit {
            self.s.xor_with(&g_piv);
        }
        for &j in rhs {
            self.g[j].xor_with(&g_piv);
        }

        let a_piv = self.a[pivot];
        let mut b_piv: Vec<(usize, u8)> = Vec::new();
        let b_keys: Vec<(usize, usize)> = self
            .b
            .keys()
            .copied()
            .filter(|&(i, j)| i == pivot || j == pivot)
            .collect();
        for key in b_keys {
            let val = self.b.remove(&key).unwrap();
            let other = if key.0 == pivot { key.1 } else { key.0 };
            b_piv.push((other, val));
        }

        let mut t3_piv: Vec<(usize, usize)> = Vec::new();
        let t3_keys: Vec<(usize, usize, usize)> = self
            .t3
            .iter()
            .copied()
            .filter(|&(i, j, k)| i == pivot || j == pivot || k == pivot)
            .collect();
        for key in t3_keys {
            self.t3.remove(&key);
            let pair = if key.0 == pivot {
                (key.1, key.2)
            } else if key.1 == pivot {
                (key.0, key.2)
            } else {
                (key.0, key.1)
            };
            t3_piv.push(pair);
        }

        self.add_affine_mod8(const_bit, rhs, a_piv);

        for (other, b_val) in b_piv {
            let k = b_val & 3;
            let sign_rhs: u8 = if const_bit { 3 } else { 1 };
            if const_bit {
                self.add_a(other, (2 * k) & 7);
            }
            let lin_c = (k * sign_rhs) & 3;
            for &j in rhs {
                if j == other {
                    self.add_a(other, (2 * lin_c) & 7);
                } else {
                    self.add_b(other, j, lin_c);
                }
            }
            if (k & 1) != 0 {
                for idx in 0..rhs.len() {
                    for jdx in (idx + 1)..rhs.len() {
                        let (i, j) = (rhs[idx], rhs[jdx]);
                        if other == i || other == j {
                            self.add_b(i, j, 2);
                        } else {
                            self.flip_t3(other, i, j);
                        }
                    }
                }
            }
        }

        for (ux, uy) in t3_piv {
            if const_bit {
                self.add_b(ux, uy, 2);
            }
            for &j in rhs {
                if j == ux || j == uy {
                    self.add_b(ux, uy, 2);
                } else {
                    self.flip_t3(ux, uy, j);
                }
            }
        }

        self.g.remove(pivot);
        self.a.remove(pivot);
        let remap = |idx: usize| if idx > pivot { idx - 1 } else { idx };
        let old_b = std::mem::take(&mut self.b);
        for ((i, j), v) in old_b {
            let (ni, nj) = (remap(i), remap(j));
            self.b.insert(if ni < nj { (ni, nj) } else { (nj, ni) }, v);
        }
        let old_t3 = std::mem::take(&mut self.t3);
        for (i, j, k) in old_t3 {
            let mut arr = [remap(i), remap(j), remap(k)];
            arr.sort_unstable();
            self.t3.insert((arr[0], arr[1], arr[2]));
        }
    }

    fn apply_h(
        mut self,
        q: usize,
        max_branches: usize,
        max_cubic_terms: usize,
    ) -> Result<Vec<P3State>> {
        let sq = self.s.get(q);
        let vp = self.support(q);
        let v_new = self.num_vars();

        self.g.push(BitRow::zeros(self.n));
        self.a.push(0);

        if sq {
            self.add_a(v_new, 4);
        }
        for &i in &vp {
            self.add_b(i, v_new, 2);
        }

        self.s.clear(q);
        for row in &mut self.g[..v_new] {
            row.clear(q);
        }
        self.g[v_new].set(q);

        self.eliminate_dependent_vars(max_branches, max_cubic_terms)
    }

    fn eliminate_dependent_vars(
        self,
        max_branches: usize,
        max_cubic_terms: usize,
    ) -> Result<Vec<P3State>> {
        let mut queue = vec![self];
        let mut done = Vec::new();

        while let Some(mut st) = queue.pop() {
            if st.c.norm_sqr() < 1e-30 {
                continue;
            }
            if st.t3.len() > max_cubic_terms {
                return Err(cubic_cap_error(max_cubic_terms));
            }
            let mut zero_vars: Vec<usize> =
                (0..st.num_vars()).filter(|&i| st.g[i].is_zero()).collect();
            if zero_vars.is_empty() {
                if let Some(dep) = st.find_row_dependence() {
                    let pivot = dep[0];
                    for &other in &dep[1..] {
                        st.apply_var_xor(other, pivot);
                    }
                    debug_assert!(st.g[pivot].is_zero());
                    zero_vars.push(pivot);
                } else {
                    done.push(st);
                    if done.len() + queue.len() > max_branches {
                        return Err(rank_cap_error(max_branches));
                    }
                    continue;
                }
            }

            let mut chosen = None;
            for &p in &zero_vars {
                let has_cubic = st.t3.iter().any(|&(i, j, k)| i == p || j == p || k == p);
                if has_cubic {
                    continue;
                }
                let ap = st.a[p];
                let all_b_even =
                    st.b.iter()
                        .filter(|&(&(i, j), _)| i == p || j == p)
                        .all(|(_, &v)| (v & 1) == 0);
                if all_b_even && (ap & 1) == 0 {
                    chosen = Some(p);
                    break;
                }
            }

            if let Some(p) = chosen {
                let ap = st.a[p];
                let mut lin_vars: Vec<usize> =
                    st.b.iter()
                        .filter_map(|(&(i, j), &v)| {
                            if v == 2 {
                                if i == p {
                                    Some(j)
                                } else if j == p {
                                    Some(i)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                        .collect();
                lin_vars.sort_unstable();

                if ap == 0 || ap == 4 {
                    let d0 = ap == 4;
                    st.substitute_and_drop(p, false, &[]);
                    if lin_vars.is_empty() {
                        if d0 {
                            continue;
                        }
                        st.c *= SQRT_2;
                        queue.push(st);
                    } else {
                        let remapped: Vec<usize> = lin_vars
                            .into_iter()
                            .map(|j| if j > p { j - 1 } else { j })
                            .collect();
                        let piv = remapped[0];
                        st.substitute_and_drop(piv, d0, &remapped[1..]);
                        queue.push(st);
                    }
                } else {
                    st.substitute_and_drop(p, false, &[]);
                    let remapped: Vec<usize> = lin_vars
                        .into_iter()
                        .map(|j| if j > p { j - 1 } else { j })
                        .collect();
                    if ap == 2 {
                        st.c *= omega8(1);
                        st.add_affine_mod8(false, &remapped, 6);
                    } else {
                        st.c *= omega8(7);
                        st.add_affine_mod8(false, &remapped, 2);
                    }
                    queue.push(st);
                }
            } else {
                if done.len() + queue.len() + 2 > max_branches {
                    return Err(rank_cap_error(max_branches));
                }
                let p = zero_vars[0];
                let mut b0 = st.clone();
                b0.c *= FRAC_1_SQRT_2;
                b0.substitute_and_drop(p, false, &[]);
                let mut b1 = st;
                b1.c *= FRAC_1_SQRT_2;
                b1.substitute_and_drop(p, true, &[]);
                queue.push(b0);
                queue.push(b1);
            }
        }
        Ok(done)
    }

    fn project_z(mut self, q: usize, outcome: bool) -> Option<P3State> {
        let vp = self.support(q);
        if vp.is_empty() {
            if self.s.get(q) == outcome {
                Some(self)
            } else {
                None
            }
        } else {
            let piv = vp[0];
            let const_bit = outcome ^ self.s.get(q);
            self.c *= FRAC_1_SQRT_2;
            self.substitute_and_drop(piv, const_bit, &vp[1..]);
            Some(self)
        }
    }

    fn add_to_statevector(&self, sv: &mut [Complex64]) {
        let r = self.num_vars();
        let scale = self.c * 2.0_f64.powf(-0.5 * (r as f64));
        let b_list: Vec<(usize, usize, u8)> =
            self.b.iter().map(|(&(i, j), &v)| (i, j, v)).collect();
        let t3_list: Vec<(usize, usize, usize)> = self.t3.iter().copied().collect();
        for mask in 0usize..(1usize << r) {
            let mut phase: u8 = 0;
            for i in 0..r {
                if (mask >> i) & 1 != 0 {
                    phase = (phase + self.a[i]) & 7;
                }
            }
            for &(i, j, v) in &b_list {
                if ((mask >> i) & 1 != 0) && ((mask >> j) & 1 != 0) {
                    phase = (phase + 2 * v) & 7;
                }
            }
            for &(i, j, k) in &t3_list {
                if ((mask >> i) & 1 != 0) && ((mask >> j) & 1 != 0) && ((mask >> k) & 1 != 0) {
                    phase = (phase + 4) & 7;
                }
            }
            let mut idx = 0usize;
            for q in 0..self.n {
                let mut bit = self.s.get(q);
                for i in 0..r {
                    if ((mask >> i) & 1 != 0) && self.g[i].get(q) {
                        bit = !bit;
                    }
                }
                if bit {
                    idx |= 1usize << q;
                }
            }
            sv[idx] += scale * omega8(phase);
        }
    }
}

fn rank_cap_error(max_rank: usize) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "CubicPhase".into(),
        operation: format!("cubic branch rank exceeded cap {max_rank}"),
    }
}

fn cubic_cap_error(max_cubic_terms: usize) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "CubicPhase".into(),
        operation: format!("sparse cubic term count exceeded cap {max_cubic_terms}"),
    }
}

fn duplicate_qubit_error(op: &str, q: usize) -> PrismError {
    PrismError::InvalidParameter {
        message: format!("{op} requires distinct qubits (duplicate qubit {q})"),
    }
}

fn arity_error(gate: &str, expected: usize, got: usize) -> PrismError {
    PrismError::GateArity {
        gate: gate.into(),
        expected,
        got,
    }
}

fn compact_branches(branches: &mut Vec<P3State>) {
    if branches.len() <= 1 {
        branches.retain(|br| br.c.norm_sqr() >= 1e-28);
        return;
    }
    let mut out: Vec<P3State> = Vec::with_capacity(branches.len());
    'outer: for br in branches.drain(..) {
        if br.c.norm_sqr() < 1e-28 {
            continue;
        }
        for dst in &mut out {
            if dst.s == br.s && dst.g == br.g && dst.a == br.a && dst.b == br.b && dst.t3 == br.t3 {
                dst.c += br.c;
                continue 'outer;
            }
        }
        out.push(br);
    }
    out.retain(|br| br.c.norm_sqr() >= 1e-28);
    *branches = out;
}

/// Superposition of third-order phase-polynomial (`P_3`) states with rare cubic branching.
#[derive(Clone, Debug)]
pub struct CubicPhaseState {
    n: usize,
    options: CubicPhaseOptions,
    branches: Vec<P3State>,
    max_rank: usize,
    max_cubic_terms: usize,
}

impl CubicPhaseState {
    /// Initialize `|0...0>` over `num_qubits` qubits with the given resource caps.
    pub fn zero_state(num_qubits: usize, options: CubicPhaseOptions) -> Self {
        Self {
            n: num_qubits,
            options,
            branches: vec![P3State::zero_state(num_qubits)],
            max_rank: 1,
            max_cubic_terms: 0,
        }
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    pub fn rank(&self) -> usize {
        self.branches.len()
    }

    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    pub fn max_cubic_terms(&self) -> usize {
        self.max_cubic_terms
    }

    fn check_and_record(&mut self) -> Result<()> {
        if self.branches.len() > self.options.max_rank {
            return Err(rank_cap_error(self.options.max_rank));
        }
        if self.branches.len() > self.max_rank {
            self.max_rank = self.branches.len();
        }
        for br in &self.branches {
            if br.t3.len() > self.options.max_cubic_terms {
                return Err(cubic_cap_error(self.options.max_cubic_terms));
            }
            if br.t3.len() > self.max_cubic_terms {
                self.max_cubic_terms = br.t3.len();
            }
        }
        Ok(())
    }

    fn check_qubit(&self, q: usize) -> Result<()> {
        if q >= self.n {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: self.n,
            });
        }
        Ok(())
    }

    fn check_pair(&self, op: &str, a: usize, b: usize) -> Result<()> {
        self.check_qubit(a)?;
        self.check_qubit(b)?;
        if a == b {
            return Err(duplicate_qubit_error(op, a));
        }
        Ok(())
    }

    fn check_triple(&self, op: &str, a: usize, b: usize, c: usize) -> Result<()> {
        self.check_qubit(a)?;
        self.check_qubit(b)?;
        self.check_qubit(c)?;
        if a == b {
            return Err(duplicate_qubit_error(op, a));
        }
        if a == c {
            return Err(duplicate_qubit_error(op, a));
        }
        if b == c {
            return Err(duplicate_qubit_error(op, b));
        }
        Ok(())
    }

    pub fn apply_x(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        for br in &mut self.branches {
            br.apply_x(q);
        }
        Ok(())
    }

    pub fn apply_y(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        for br in &mut self.branches {
            br.apply_t_pow(q, 4);
            br.apply_x(q);
            br.c *= Complex64::new(0.0, 1.0);
        }
        Ok(())
    }

    pub fn apply_z(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 4)
    }

    pub fn apply_s(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 2)
    }

    pub fn apply_sdg(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 6)
    }

    pub fn apply_t(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 1)
    }

    pub fn apply_tdg(&mut self, q: usize) -> Result<()> {
        self.apply_t_pow(q, 7)
    }

    /// Apply diagonal `T^power` (`power mod 8`) on `q`.
    pub fn apply_t_pow(&mut self, q: usize, power: u8) -> Result<()> {
        self.check_qubit(q)?;
        for br in &mut self.branches {
            br.apply_t_pow(q, power);
        }
        self.check_and_record()
    }

    pub fn apply_cx(&mut self, ctrl: usize, tgt: usize) -> Result<()> {
        self.check_pair("CX", ctrl, tgt)?;
        for br in &mut self.branches {
            br.apply_cx(ctrl, tgt);
        }
        Ok(())
    }

    pub fn apply_swap(&mut self, a: usize, b: usize) -> Result<()> {
        self.check_pair("SWAP", a, b)?;
        for br in &mut self.branches {
            br.apply_swap(a, b);
        }
        Ok(())
    }

    pub fn apply_cz(&mut self, p: usize, q: usize) -> Result<()> {
        self.apply_cs_pow(p, q, 2)
    }

    pub fn apply_cs(&mut self, p: usize, q: usize) -> Result<()> {
        self.apply_cs_pow(p, q, 1)
    }

    pub fn apply_csdg(&mut self, p: usize, q: usize) -> Result<()> {
        self.apply_cs_pow(p, q, 3)
    }

    /// Apply diagonal `CS^power` (`power mod 4`) on `(p, q)`.
    pub fn apply_cs_pow(&mut self, p: usize, q: usize, power: u8) -> Result<()> {
        self.check_pair("CS", p, q)?;
        for br in &mut self.branches {
            br.apply_cs_pow(p, q, power);
        }
        self.check_and_record()
    }

    pub fn apply_ccz(&mut self, p: usize, q: usize, w: usize) -> Result<()> {
        self.check_triple("CCZ", p, q, w)?;
        for br in &mut self.branches {
            br.apply_ccz(p, q, w);
        }
        self.check_and_record()
    }

    /// Apply controlled `H_XY = (X + Y) / sqrt(2) = e^{-i pi / 4} S X` natively inside `C_3`.
    ///
    /// Decomposes as `Tdg(ctrl)`, `CX(ctrl, tgt)`, `CS(ctrl, tgt)` with zero Hadamard
    /// branching.
    pub fn apply_ch_xy(&mut self, ctrl: usize, tgt: usize) -> Result<()> {
        self.check_pair("C-H_XY", ctrl, tgt)?;
        let mut next = self.clone();
        next.apply_tdg(ctrl)?;
        next.apply_cx(ctrl, tgt)?;
        next.apply_cs(ctrl, tgt)?;
        *self = next;
        Ok(())
    }

    pub fn apply_h(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        let scratch_cap = self.options.max_rank.saturating_mul(2).max(1);
        let max_cubic = self.options.max_cubic_terms;
        let mut next = Vec::with_capacity(self.branches.len());
        for br in &self.branches {
            let remaining = scratch_cap.saturating_sub(next.len());
            if remaining == 0 {
                return Err(rank_cap_error(self.options.max_rank));
            }
            next.extend(br.clone().apply_h(q, remaining, max_cubic)?);
        }
        compact_branches(&mut next);
        if next.len() > self.options.max_rank {
            return Err(rank_cap_error(self.options.max_rank));
        }
        for br in &next {
            if br.t3.len() > max_cubic {
                return Err(cubic_cap_error(max_cubic));
            }
        }
        self.branches = next;
        self.check_and_record()
    }

    pub fn apply_sx(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        let mut next = self.clone();
        next.apply_h(q)?;
        next.apply_s(q)?;
        next.apply_h(q)?;
        *self = next;
        Ok(())
    }

    pub fn apply_sxdg(&mut self, q: usize) -> Result<()> {
        self.check_qubit(q)?;
        let mut next = self.clone();
        next.apply_h(q)?;
        next.apply_sdg(q)?;
        next.apply_h(q)?;
        *self = next;
        Ok(())
    }

    pub fn apply_ccx(&mut self, c0: usize, c1: usize, tgt: usize) -> Result<()> {
        self.check_triple("CCX", c0, c1, tgt)?;
        let mut next = self.clone();
        next.apply_h(tgt)?;
        next.apply_ccz(c0, c1, tgt)?;
        next.apply_h(tgt)?;
        *self = next;
        Ok(())
    }

    /// Project qubit `q` onto computational basis state `outcome` (unnormalized).
    pub fn project_z(&mut self, q: usize, outcome: bool) -> Result<()> {
        self.check_qubit(q)?;
        let old = std::mem::take(&mut self.branches);
        for br in old {
            if let Some(next) = br.project_z(q, outcome) {
                self.branches.push(next);
            }
        }
        self.compact();
        self.check_and_record()
    }

    /// Merge identical `P_3` branches and drop vanishing amplitudes.
    pub fn compact(&mut self) {
        compact_branches(&mut self.branches);
    }

    /// Execute a unitary `C_3` circuit starting from `|0...0>`.
    pub fn from_circuit(circuit: &Circuit, options: CubicPhaseOptions) -> Result<Self> {
        let mut st = Self::zero_state(circuit.num_qubits, options);
        for inst in &circuit.instructions {
            let Instruction::Gate { gate, targets } = inst else {
                return Err(PrismError::BackendUnsupported {
                    backend: "CubicPhase".into(),
                    operation: "only unitary C_3 gate instructions are supported in from_circuit"
                        .into(),
                });
            };
            match gate {
                Gate::Id => {}
                Gate::X => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("X", 1, targets.len()));
                    };
                    st.apply_x(q)?;
                }
                Gate::Y => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Y", 1, targets.len()));
                    };
                    st.apply_y(q)?;
                }
                Gate::Z => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Z", 1, targets.len()));
                    };
                    st.apply_z(q)?;
                }
                Gate::H => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("H", 1, targets.len()));
                    };
                    st.apply_h(q)?;
                }
                Gate::S => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("S", 1, targets.len()));
                    };
                    st.apply_s(q)?;
                }
                Gate::Sdg => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Sdg", 1, targets.len()));
                    };
                    st.apply_sdg(q)?;
                }
                Gate::T => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("T", 1, targets.len()));
                    };
                    st.apply_t(q)?;
                }
                Gate::Tdg => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Tdg", 1, targets.len()));
                    };
                    st.apply_tdg(q)?;
                }
                Gate::SX => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("SX", 1, targets.len()));
                    };
                    st.apply_sx(q)?;
                }
                Gate::SXdg => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("SXdg", 1, targets.len()));
                    };
                    st.apply_sxdg(q)?;
                }
                Gate::Cx => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("CX", 2, targets.len()));
                    };
                    st.apply_cx(a, b)?;
                }
                Gate::Cz => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("CZ", 2, targets.len()));
                    };
                    st.apply_cz(a, b)?;
                }
                Gate::Swap => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("SWAP", 2, targets.len()));
                    };
                    st.apply_swap(a, b)?;
                }
                Gate::P(theta) => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("P", 1, targets.len()));
                    };
                    let Some(k) = quantize_eighth_turn(*theta) else {
                        return Err(PrismError::BackendUnsupported {
                            backend: "CubicPhase".into(),
                            operation: format!("non-C_3 phase angle {theta}"),
                        });
                    };
                    st.apply_t_pow(q, k)?;
                }
                Gate::Rz(theta) => {
                    let &[q] = targets.as_slice() else {
                        return Err(arity_error("Rz", 1, targets.len()));
                    };
                    let Some(k) = quantize_eighth_turn(*theta) else {
                        return Err(PrismError::BackendUnsupported {
                            backend: "CubicPhase".into(),
                            operation: format!("non-C_3 Rz angle {theta}"),
                        });
                    };
                    let half = -0.5 * (*theta);
                    let gphase = Complex64::new(half.cos(), half.sin());
                    for br in &mut st.branches {
                        br.c *= gphase;
                    }
                    st.apply_t_pow(q, k)?;
                }
                Gate::Cu(mat) => {
                    let &[a, b] = targets.as_slice() else {
                        return Err(arity_error("CU", 2, targets.len()));
                    };
                    match classify_cu_target(mat) {
                        Some(CuTargetKind::X) => st.apply_cx(a, b)?,
                        Some(CuTargetKind::Z) => st.apply_cz(a, b)?,
                        Some(CuTargetKind::S) => st.apply_cs(a, b)?,
                        Some(CuTargetKind::Sdg) => st.apply_csdg(a, b)?,
                        Some(CuTargetKind::Hxy) => st.apply_ch_xy(a, b)?,
                        None => {
                            return Err(PrismError::BackendUnsupported {
                                backend: "CubicPhase".into(),
                                operation: "controlled unitary outside C_3".into(),
                            });
                        }
                    }
                }
                Gate::Mcu(data) if data.num_controls == 2 && targets.len() == 3 => {
                    if mat_close_2x2(&data.mat, &Gate::Z.matrix_2x2()) {
                        st.apply_ccz(targets[0], targets[1], targets[2])?;
                    } else if mat_close_2x2(&data.mat, &Gate::X.matrix_2x2()) {
                        st.apply_ccx(targets[0], targets[1], targets[2])?;
                    } else {
                        return Err(PrismError::BackendUnsupported {
                            backend: "CubicPhase".into(),
                            operation: "3-qubit controlled unitary outside {CCZ, CCX}".into(),
                        });
                    }
                }
                Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rzz(_)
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
                | Gate::Unitary(_) => {
                    return Err(PrismError::BackendUnsupported {
                        backend: "CubicPhase".into(),
                        operation: format!("gate {gate:?} is outside C_3"),
                    });
                }
            }
        }
        Ok(st)
    }

    /// Expand the state into a dense `2^n` amplitude vector (up to 24 qubits).
    pub fn to_statevector(&self) -> Result<Vec<Complex64>> {
        if self.n > MAX_EXPORT_QUBITS {
            return Err(PrismError::BackendUnsupported {
                backend: "CubicPhase".into(),
                operation: format!("dense export exceeds {MAX_EXPORT_QUBITS} qubits"),
            });
        }
        for br in &self.branches {
            if br.num_vars() > MAX_EXPORT_QUBITS {
                return Err(PrismError::BackendUnsupported {
                    backend: "CubicPhase".into(),
                    operation: format!("branch dimension exceeds {MAX_EXPORT_QUBITS}"),
                });
            }
        }
        let mut sv = vec![Complex64::new(0.0, 0.0); 1usize << self.n];
        for br in &self.branches {
            br.add_to_statevector(&mut sv);
        }
        Ok(sv)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::BitRow;

    #[kani::proof]
    #[kani::unwind(4)]
    fn cubic_phase_bit_row_ops_in_bounds() {
        let n: usize = kani::any();
        kani::assume((1..=128).contains(&n));
        let i: usize = kani::any();
        let j: usize = kani::any();
        kani::assume(i < n && j < n);

        let mut row = BitRow::zeros(n);
        assert!(row.is_zero());
        assert_eq!(row.first_one(), None);

        row.set(i);
        assert!(row.get(i));
        assert!(!row.is_zero());
        assert_eq!(row.first_one(), Some(i));

        row.set(j);
        assert!(row.get(j));
        assert_eq!(row.first_one(), Some(i.min(j)));

        let saved = row.clone();
        row.xor_with(&saved);
        assert!(row.is_zero());

        row.flip(i);
        assert!(row.get(i));
        row.clear(i);
        assert!(!row.get(i));
    }
}
