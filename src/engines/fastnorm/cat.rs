//! Chained-Cat stabilizer decompositions of magic states `|T>^{\otimes t}`.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;

use super::MAX_QFORM_QUBITS;
use super::qstate::QState;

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
pub(crate) fn chained_cat_magic_states(t: usize) -> Vec<QState> {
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
