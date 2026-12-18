//! Deliberately simple, independent textbook statevector and density-matrix oracle.
//!
//! Computes gate matrices directly from standard quantum-mechanics formulas without
//! calling PRISM-Q's gate matrix helpers, fusion passes, dispatch logic, or SIMD kernels.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;
use prism_q::circuit::{Circuit, Instruction};
use prism_q::gates::Gate;
use prism_q::{PauliAxis, PauliTerm};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const I: Complex64 = Complex64::new(0.0, 1.0);

fn exp_i(theta: f64) -> Complex64 {
    Complex64::new(theta.cos(), theta.sin())
}

fn textbook_1q_matrix(gate: &Gate) -> Option<[[Complex64; 2]; 2]> {
    let half_i = Complex64::new(0.5, 0.5);
    let half_mi = Complex64::new(0.5, -0.5);
    let m = match gate {
        Gate::Id => [[ONE, ZERO], [ZERO, ONE]],
        Gate::X => [[ZERO, ONE], [ONE, ZERO]],
        Gate::Y => [[ZERO, -I], [I, ZERO]],
        Gate::Z => [[ONE, ZERO], [ZERO, -ONE]],
        Gate::H => {
            let h = Complex64::new(FRAC_1_SQRT_2, 0.0);
            [[h, h], [h, -h]]
        }
        Gate::S => [[ONE, ZERO], [ZERO, I]],
        Gate::Sdg => [[ONE, ZERO], [ZERO, -I]],
        Gate::T => [[ONE, ZERO], [ZERO, exp_i(std::f64::consts::FRAC_PI_4)]],
        Gate::Tdg => [[ONE, ZERO], [ZERO, exp_i(-std::f64::consts::FRAC_PI_4)]],
        Gate::SX => [[half_i, half_mi], [half_mi, half_i]],
        Gate::SXdg => [[half_mi, half_i], [half_i, half_mi]],
        Gate::Rx(theta) => {
            let c = Complex64::new((theta / 2.0).cos(), 0.0);
            let s = Complex64::new(0.0, -(theta / 2.0).sin());
            [[c, s], [s, c]]
        }
        Gate::Ry(theta) => {
            let c = Complex64::new((theta / 2.0).cos(), 0.0);
            let s = Complex64::new((theta / 2.0).sin(), 0.0);
            [[c, -s], [s, c]]
        }
        Gate::Rz(theta) => [[exp_i(-theta / 2.0), ZERO], [ZERO, exp_i(theta / 2.0)]],
        Gate::P(theta) => [[ONE, ZERO], [ZERO, exp_i(*theta)]],
        Gate::Fused(mat) => **mat,
        _ => return None,
    };
    Some(m)
}

fn apply_dense_k_to_state(state: &mut [Complex64], targets: &[usize], mat: &[Complex64]) {
    let k = targets.len();
    let sub_dim = 1usize << k;
    assert_eq!(mat.len(), sub_dim * sub_dim);
    let dim = state.len();
    let mut next = vec![ZERO; dim];

    for (col_idx, &amp) in state.iter().enumerate() {
        if amp == ZERO {
            continue;
        }
        let mut col_bits = 0usize;
        for (pos, &q) in targets.iter().enumerate() {
            if ((col_idx >> q) & 1) != 0 {
                col_bits |= 1usize << (k - 1 - pos);
            }
        }
        let mut base = col_idx;
        for &q in targets {
            base &= !(1usize << q);
        }
        for row_bits in 0..sub_dim {
            let coeff = mat[row_bits * sub_dim + col_bits];
            if coeff == ZERO {
                continue;
            }
            let mut row_idx = base;
            for (pos, &q) in targets.iter().enumerate() {
                if ((row_bits >> (k - 1 - pos)) & 1) != 0 {
                    row_idx |= 1usize << q;
                }
            }
            next[row_idx] += coeff * amp;
        }
    }
    state.copy_from_slice(&next);
}

fn gate_dense_matrix(gate: &Gate, num_targets: usize) -> Vec<Complex64> {
    if let Some(m) = textbook_1q_matrix(gate) {
        assert_eq!(num_targets, 1);
        return vec![m[0][0], m[0][1], m[1][0], m[1][1]];
    }
    match gate {
        Gate::Cx => {
            let mut m = vec![ZERO; 16];
            m[0] = ONE;
            m[5] = ONE;
            m[11] = ONE;
            m[14] = ONE;
            m
        }
        Gate::Cz => {
            let mut m = vec![ZERO; 16];
            m[0] = ONE;
            m[5] = ONE;
            m[10] = ONE;
            m[15] = -ONE;
            m
        }
        Gate::Swap => {
            let mut m = vec![ZERO; 16];
            m[0] = ONE;
            m[6] = ONE;
            m[9] = ONE;
            m[15] = ONE;
            m
        }
        Gate::Rzz(theta) => {
            let em = exp_i(-theta / 2.0);
            let ep = exp_i(theta / 2.0);
            let mut m = vec![ZERO; 16];
            m[0] = em;
            m[5] = ep;
            m[10] = ep;
            m[15] = em;
            m
        }
        Gate::Cu(u) => {
            let mut m = vec![ZERO; 16];
            m[0] = ONE;
            m[5] = ONE;
            m[10] = u[0][0];
            m[11] = u[0][1];
            m[14] = u[1][0];
            m[15] = u[1][1];
            m
        }
        Gate::Mcu(data) => {
            let sub_dim = 1usize << num_targets;
            let mut m = vec![ZERO; sub_dim * sub_dim];
            for i in 0..sub_dim {
                m[i * sub_dim + i] = ONE;
            }
            let r0 = sub_dim - 2;
            let r1 = sub_dim - 1;
            let mat = data.mat();
            m[r0 * sub_dim + r0] = mat[0][0];
            m[r0 * sub_dim + r1] = mat[0][1];
            m[r1 * sub_dim + r0] = mat[1][0];
            m[r1 * sub_dim + r1] = mat[1][1];
            m
        }
        Gate::Fused2q(u) => u.iter().flat_map(|row| row.iter().copied()).collect(),
        Gate::Unitary(data) => data.matrix().to_vec(),
        Gate::PauliRot(data) => {
            let sub_dim = 1usize << num_targets;
            let cos_h = Complex64::new((data.theta() / 2.0).cos(), 0.0);
            let m_i_sin_h = Complex64::new(0.0, -(data.theta() / 2.0).sin());
            let mut m = vec![ZERO; sub_dim * sub_dim];
            for col in 0..sub_dim {
                m[col * sub_dim + col] += cos_h;
                let mut row = col;
                let mut coeff = ONE;
                for (pos, &axis) in data.axes().iter().enumerate() {
                    let shift = num_targets - 1 - pos;
                    let b = (col >> shift) & 1;
                    match axis {
                        PauliAxis::X => row ^= 1usize << shift,
                        PauliAxis::Y => {
                            row ^= 1usize << shift;
                            coeff *= if b == 0 { I } else { -I };
                        }
                        PauliAxis::Z => {
                            if b == 1 {
                                coeff = -coeff;
                            }
                        }
                    }
                }
                m[row * sub_dim + col] += m_i_sin_h * coeff;
            }
            m
        }
        Gate::QftBlock {
            num,
            inverse,
            swaps,
            big_endian,
            ..
        } => {
            let n = *num as usize;
            let dim = 1usize << n;
            let scale = 1.0 / (dim as f64).sqrt();
            let sign = if *inverse { -1.0 } else { 1.0 };
            let bit_rev = |x: usize| -> usize {
                let mut r = 0usize;
                for i in 0..n {
                    if ((x >> i) & 1) != 0 {
                        r |= 1usize << (n - 1 - i);
                    }
                }
                r
            };
            // Textbook DFT on little-endian `targets` (where gate_dense_matrix uses targets[0] as MSB).
            let mut m = vec![ZERO; dim * dim];
            for col_msb in 0..dim {
                let col_le = bit_rev(col_msb);
                let k_raw = if *big_endian { col_msb } else { col_le };
                let k = if !*swaps && *inverse {
                    bit_rev(k_raw)
                } else {
                    k_raw
                };
                for row_msb in 0..dim {
                    let row_le = bit_rev(row_msb);
                    let j_raw = if *big_endian { row_msb } else { row_le };
                    let j = if !*swaps && !*inverse {
                        bit_rev(j_raw)
                    } else {
                        j_raw
                    };
                    let angle = sign * 2.0 * std::f64::consts::PI * ((j * k) as f64) / (dim as f64);
                    m[row_msb * dim + col_msb] = exp_i(angle) * scale;
                }
            }
            m
        }
        other => panic!("textbook oracle does not support gate {other:?}"),
    }
}

/// Independent textbook pure-state simulator for unitary circuits (no fusion, no PRISM-Q kernels).
pub fn textbook_statevector(circuit: &Circuit) -> Vec<Complex64> {
    let dim = 1usize << circuit.num_qubits;
    let mut state = vec![ZERO; dim];
    state[0] = ONE;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                let mat = gate_dense_matrix(gate, targets.len());
                apply_dense_k_to_state(&mut state, targets, &mat);
            }
            Instruction::Barrier { .. } | Instruction::Save { .. } => {}
            other => panic!("textbook_statevector supports unitary circuits only, got {other:?}"),
        }
    }
    state
}

/// Probabilities derived directly from the independent textbook statevector.
pub fn textbook_probabilities(circuit: &Circuit) -> Vec<f64> {
    textbook_statevector(circuit)
        .into_iter()
        .map(|z| z.norm_sqr())
        .collect()
}

/// Exact Pauli expectation `<psi|P|psi>` computed directly from a statevector.
pub fn textbook_pauli_expectation(state: &[Complex64], pauli: &[PauliTerm]) -> f64 {
    let dim = state.len();
    let mut acc = ZERO;
    for col in 0..dim {
        let mut row = col;
        let mut coeff = ONE;
        for term in pauli {
            let b = (col >> term.qubit) & 1;
            match term.axis {
                PauliAxis::X => row ^= 1usize << term.qubit,
                PauliAxis::Y => {
                    row ^= 1usize << term.qubit;
                    coeff *= if b == 0 { I } else { -I };
                }
                PauliAxis::Z => {
                    if b == 1 {
                        coeff = -coeff;
                    }
                }
            }
        }
        acc += state[row].conj() * coeff * state[col];
    }
    acc.re
}

/// Independent textbook density matrix (`dim x dim` row-major) with exact unitary,
/// projective reset, and Kraus channel evolution.
pub struct TextbookDensityMatrix {
    pub num_qubits: usize,
    pub rho: Vec<Complex64>,
}

impl TextbookDensityMatrix {
    pub fn new(num_qubits: usize) -> Self {
        let dim = 1usize << num_qubits;
        let mut rho = vec![ZERO; dim * dim];
        rho[0] = ONE;
        Self { num_qubits, rho }
    }

    fn dim(&self) -> usize {
        1usize << self.num_qubits
    }

    /// Apply `rho -> sum_j K_j rho K_j^dag` for operators `kraus` on `targets`.
    pub fn apply_kraus(&mut self, targets: &[usize], kraus: &[Vec<Complex64>]) {
        let dim = self.dim();
        let mut out = vec![ZERO; dim * dim];
        for op in kraus {
            // Compute K * rho column by column, then multiply by K^dag on the right
            let mut left = vec![ZERO; dim * dim];
            for col in 0..dim {
                let mut col_vec: Vec<Complex64> =
                    (0..dim).map(|r| self.rho[r * dim + col]).collect();
                apply_dense_k_to_state(&mut col_vec, targets, op);
                for r in 0..dim {
                    left[r * dim + col] = col_vec[r];
                }
            }
            // Right-multiply by K^dag: row r of (L * K^dag) is conj(K * conj(row r of L))
            for r in 0..dim {
                let mut row_conj: Vec<Complex64> =
                    (0..dim).map(|c| left[r * dim + c].conj()).collect();
                apply_dense_k_to_state(&mut row_conj, targets, op);
                for c in 0..dim {
                    out[r * dim + c] += row_conj[c].conj();
                }
            }
        }
        self.rho = out;
    }

    pub fn apply_gate(&mut self, gate: &Gate, targets: &[usize]) {
        let mat = gate_dense_matrix(gate, targets.len());
        self.apply_kraus(targets, &[mat]);
    }

    pub fn apply_reset(&mut self, qubit: usize) {
        let k0 = vec![ONE, ZERO, ZERO, ZERO];
        let k1 = vec![ZERO, ONE, ZERO, ZERO];
        self.apply_kraus(&[qubit], &[k0, k1]);
    }

    pub fn probabilities(&self) -> Vec<f64> {
        let dim = self.dim();
        (0..dim).map(|i| self.rho[i * dim + i].re).collect()
    }
}

/// Global-phase-invariant fidelity `|<a|b>|^2` and phase-aligned max amplitude error.
pub fn statevector_metrics(actual: &[Complex64], reference: &[Complex64]) -> (f64, f64, f64) {
    assert_eq!(actual.len(), reference.len());
    let mut inner = ZERO;
    let mut norm_a = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut pivot_idx = 0usize;
    let mut pivot_mag = 0.0f64;
    for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
        assert!(
            a.re.is_finite() && a.im.is_finite(),
            "non-finite amplitude at {i}"
        );
        inner += r.conj() * a;
        norm_a += a.norm_sqr();
        norm_r += r.norm_sqr();
        let m = r.norm_sqr();
        if m > pivot_mag {
            pivot_mag = m;
            pivot_idx = i;
        }
    }
    let fidelity = inner.norm_sqr() / (norm_a * norm_r).max(1e-30);
    let phase = if pivot_mag > 1e-24 && actual[pivot_idx].norm_sqr() > 1e-24 {
        let ratio = actual[pivot_idx] / reference[pivot_idx];
        ratio / ratio.norm()
    } else {
        ONE
    };
    let mut max_err = 0.0f64;
    let mut l2_sq = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference) {
        let d = (a - phase * r).norm();
        if d > max_err {
            max_err = d;
        }
        l2_sq += d * d;
    }
    (fidelity, max_err, l2_sq.sqrt())
}

/// Total variation distance `0.5 * sum_i |p_i - q_i|` and max absolute probability error.
pub fn probability_metrics(actual: &[f64], reference: &[f64]) -> (f64, f64) {
    assert_eq!(actual.len(), reference.len());
    let mut l1 = 0.0f64;
    let mut max_err = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference) {
        assert!(a.is_finite(), "non-finite probability");
        let d = (a - r).abs();
        l1 += d;
        if d > max_err {
            max_err = d;
        }
    }
    (0.5 * l1, max_err)
}

/// Exact log-space two-sided binomial p-value (zero external dependencies).
pub fn exact_binomial_pvalue(k: usize, n: usize, p: f64) -> f64 {
    assert!(k <= n, "k ({k}) must not exceed n ({n})");
    assert!(p.is_finite(), "p ({p}) must be finite");
    if n == 0 {
        return 1.0;
    }
    if p <= 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if p >= 1.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    // Kahan compensated log-factorial table to preserve precision at large n.
    let mut lfact = vec![0.0f64; n + 1];
    let mut comp = 0.0f64;
    for i in 1..=n {
        let y = (i as f64).ln() - comp;
        let t = lfact[i - 1] + y;
        comp = (t - lfact[i - 1]) - y;
        lfact[i] = t;
    }
    let lp = p.ln();
    let lq = (1.0 - p).ln();
    let log_pmf = |i: usize| -> f64 {
        lfact[n] - lfact[i] - lfact[n - i] + (i as f64) * lp + ((n - i) as f64) * lq
    };
    let log_pk = log_pmf(k);
    let log_tol = log_pk + 1e-9;
    let mut pval = 0.0f64;
    for i in 0..=n {
        let li = log_pmf(i);
        if li <= log_tol {
            pval += li.exp();
        }
    }
    pval.min(1.0)
}

/// Holm-Bonferroni step-down family-wise error control: returns `true` if no hypothesis rejects.
pub fn holm_bonferroni_all_pass(pvalues: &[f64], alpha: f64) -> bool {
    let m = pvalues.len();
    if m == 0 {
        return true;
    }
    for &pv in pvalues {
        assert!(pv.is_finite(), "non-finite p-value {pv}");
    }
    let mut sorted = pvalues.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let threshold = alpha / (m as f64);
    sorted[0] > threshold
}
