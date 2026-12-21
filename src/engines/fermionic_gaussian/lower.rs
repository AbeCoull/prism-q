//! Exact 1-to-1 lowering of standard `prism_q::Circuit` instructions into
//! rank-preserving fermionic Gaussian gates and quartic `Rzz` interactions, plus
//! helpers for building standard fermionic circuits in `prism_q::Circuit`.

use num_complex::Complex64;

use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, IDENTITY_EPS, is_antidiagonal_2x2, is_diagonal_2x2, is_diagonal_4x4};
use crate::pauli::{PauliAxis, PauliTerm};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const I: Complex64 = Complex64::new(0.0, 1.0);
const MATCHGATE_EPS: f64 = 1e-11;

/// Elementary lowered operation executed by AS-SFGS.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum LoweredOp {
    GlobalPhase(Complex64),
    Diag1q {
        q: usize,
        e0: Complex64,
        e1: Complex64,
    },
    BitFlipX {
        q: usize,
    },
    TwoModeGaussian {
        p: usize,
        q: usize,
        g00: [[Complex64; 2]; 2],
        h00: [[Complex64; 2]; 2],
        ortho: [[f64; 4]; 4],
    },
    QuarticRzz {
        p: usize,
        q: usize,
        theta: f64,
    },
}

/// Compute the exact 4x4 real orthogonal Majorana transformation `O` satisfying
/// `U^dag gamma_a U = sum_b O_{ab} gamma_b` for a 2-mode matchgate `(g00, h00)`.
pub fn majorana_ortho_from_blocks(
    g00: &[[Complex64; 2]; 2],
    h00: &[[Complex64; 2]; 2],
) -> [[f64; 4]; 4] {
    // Basis order |00>, |01>, |10>, |11>.
    let u = [
        [g00[0][0], ZERO, ZERO, g00[0][1]],
        [ZERO, h00[1][1], h00[1][0], ZERO],
        [ZERO, h00[0][1], h00[0][0], ZERO],
        [g00[1][0], ZERO, ZERO, g00[1][1]],
    ];
    let mut u_dag = [[ZERO; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            u_dag[r][c] = u[c][r].conj();
        }
    }

    // Local 2-mode Majorana matrices in |00>, |01>, |10>, |11>:
    // g0 = X (x) I, g1 = Y (x) I, g2 = Z (x) X, g3 = Z (x) Y.
    let gammas: [[[Complex64; 4]; 4]; 4] = [
        [
            [ZERO, ZERO, ONE, ZERO],
            [ZERO, ZERO, ZERO, ONE],
            [ONE, ZERO, ZERO, ZERO],
            [ZERO, ONE, ZERO, ZERO],
        ],
        [
            [ZERO, ZERO, -I, ZERO],
            [ZERO, ZERO, ZERO, -I],
            [I, ZERO, ZERO, ZERO],
            [ZERO, I, ZERO, ZERO],
        ],
        [
            [ZERO, ONE, ZERO, ZERO],
            [ONE, ZERO, ZERO, ZERO],
            [ZERO, ZERO, ZERO, -ONE],
            [ZERO, ZERO, -ONE, ZERO],
        ],
        [
            [ZERO, -I, ZERO, ZERO],
            [I, ZERO, ZERO, ZERO],
            [ZERO, ZERO, ZERO, I],
            [ZERO, ZERO, -I, ZERO],
        ],
    ];

    let mul4 = |a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]| -> [[Complex64; 4]; 4] {
        let mut out = [[ZERO; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = ZERO;
                for k in 0..4 {
                    sum += a[r][k] * b[k][c];
                }
                out[r][c] = sum;
            }
        }
        out
    };

    let mut ortho = [[0.0f64; 4]; 4];
    for (a, ga) in gammas.iter().enumerate() {
        let conj_a = mul4(&u_dag, &mul4(ga, &u));
        for (b, gb) in gammas.iter().enumerate() {
            let mut tr = ZERO;
            for r in 0..4 {
                for k in 0..4 {
                    tr += conj_a[r][k] * gb[k][r];
                }
            }
            ortho[a][b] = 0.25 * tr.re;
        }
    }
    ortho
}

fn unsupported(op: impl Into<String>) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "fermionic_gaussian".to_string(),
        operation: op.into(),
    }
}

/// Decompose a general diagonal 2-qubit unitary `diag(d00, d01, d10, d11)` on
/// `(p, q)` into global phase, two `Rz` gates, and one `QuarticRzz` (omitted
/// if `|theta_pq| < 1e-15`).
fn emit_diagonal_2q(p: usize, q: usize, diag: [Complex64; 4], out: &mut Vec<LoweredOp>) {
    let (lo, hi, d) = if p < q {
        (p, q, diag)
    } else {
        (q, p, [diag[0], diag[2], diag[1], diag[3]])
    };
    let p00 = d[0].arg();
    let p01 = d[1].arg();
    let p10 = d[2].arg();
    let p11 = d[3].arg();

    let phi_glob = 0.25 * (p00 + p01 + p10 + p11);
    let theta_lo = -0.5 * (p00 + p01 - p10 - p11);
    let theta_hi = -0.5 * (p00 - p01 + p10 - p11);
    let theta_zz = -0.5 * (p00 - p01 - p10 + p11);

    if phi_glob.abs() > 1e-15 {
        out.push(LoweredOp::GlobalPhase(Complex64::from_polar(1.0, phi_glob)));
    }
    if theta_lo.abs() > 1e-15 {
        out.push(LoweredOp::Diag1q {
            q: lo,
            e0: Complex64::from_polar(1.0, -0.5 * theta_lo),
            e1: Complex64::from_polar(1.0, 0.5 * theta_lo),
        });
    }
    if theta_hi.abs() > 1e-15 {
        out.push(LoweredOp::Diag1q {
            q: hi,
            e0: Complex64::from_polar(1.0, -0.5 * theta_hi),
            e1: Complex64::from_polar(1.0, 0.5 * theta_hi),
        });
    }
    let wrapped_zz = wrap_angle_pi(theta_zz);
    if wrapped_zz.abs() > 1e-15 {
        // Check if wrapping shifted by 2*pi*k -> sign (-1)^k.
        let k = ((theta_zz - wrapped_zz) / std::f64::consts::TAU).round() as i64;
        if k.rem_euclid(2) != 0 {
            out.push(LoweredOp::GlobalPhase(-ONE));
        }
        out.push(LoweredOp::QuarticRzz {
            p: lo,
            q: hi,
            theta: wrapped_zz,
        });
    } else {
        let k = (theta_zz / std::f64::consts::TAU).round() as i64;
        if k.rem_euclid(2) != 0 {
            out.push(LoweredOp::GlobalPhase(-ONE));
        }
    }
}

#[inline]
fn wrap_angle_pi(theta: f64) -> f64 {
    let t = theta.rem_euclid(std::f64::consts::TAU);
    if t > std::f64::consts::PI {
        t - std::f64::consts::TAU
    } else {
        t
    }
}

fn emit_1q_matrix(q: usize, mat: &[[Complex64; 2]; 2], out: &mut Vec<LoweredOp>) -> Result<()> {
    if is_diagonal_2x2(mat) {
        if (mat[0][0] - ONE).norm() > 1e-15 || (mat[1][1] - ONE).norm() > 1e-15 {
            out.push(LoweredOp::Diag1q {
                q,
                e0: mat[0][0],
                e1: mat[1][1],
            });
        }
        Ok(())
    } else if is_antidiagonal_2x2(mat) {
        // [[0, a], [b, 0]] = X * diag(b, a).
        if (mat[1][0] - ONE).norm() > 1e-15 || (mat[0][1] - ONE).norm() > 1e-15 {
            out.push(LoweredOp::Diag1q {
                q,
                e0: mat[1][0],
                e1: mat[0][1],
            });
        }
        out.push(LoweredOp::BitFlipX { q });
        Ok(())
    } else {
        Err(unsupported(
            "1-qubit gate breaks fermion parity (requires diagonal or antidiagonal unitary)",
        ))
    }
}

/// Emit a 2-qubit unitary `mat` (indexed as `2*x_t0 + x_t1` on `[t0, t1]`).
fn emit_2q_matrix(
    t0: usize,
    t1: usize,
    mat: &[[Complex64; 4]; 4],
    out: &mut Vec<LoweredOp>,
) -> Result<()> {
    // Reorder into ascending (lo < hi).
    let (lo, hi, m) = if t0 < t1 {
        (t0, t1, *mat)
    } else {
        let perm = [0usize, 2, 1, 3];
        let mut swapped = [[ZERO; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                swapped[r][c] = mat[perm[r]][perm[c]];
            }
        }
        (t1, t0, swapped)
    };

    // Diagonal 2q gates work on ARBITRARY pairs (lo, hi) with zero JW string!
    if is_diagonal_4x4(&m) {
        emit_diagonal_2q(lo, hi, [m[0][0], m[1][1], m[2][2], m[3][3]], out);
        return Ok(());
    }

    // Non-diagonal 2q matchgate/fSim/Heisenberg/SWAP must be nearest-neighbor (hi == lo + 1).
    if hi != lo + 1 {
        return Err(unsupported(format!(
            "non-diagonal 2-qubit gate on non-adjacent qubits ({lo}, {hi}); use JW PauliRot or fSWAP routing"
        )));
    }

    // Check parity preservation: even {0, 3} and odd {1, 2} must not mix.
    let off_parity = m[0][1].norm_sqr()
        + m[0][2].norm_sqr()
        + m[1][0].norm_sqr()
        + m[2][0].norm_sqr()
        + m[1][3].norm_sqr()
        + m[2][3].norm_sqr()
        + m[3][1].norm_sqr()
        + m[3][2].norm_sqr();
    if off_parity > MATCHGATE_EPS * MATCHGATE_EPS {
        return Err(unsupported("2-qubit gate breaks fermion parity"));
    }

    let g00 = [[m[0][0], m[0][3]], [m[3][0], m[3][3]]];
    let h00 = [[m[2][2], m[2][1]], [m[1][2], m[1][1]]];

    let det_g = g00[0][0] * g00[1][1] - g00[0][1] * g00[1][0];
    let det_h = h00[0][0] * h00[1][1] - h00[0][1] * h00[1][0];

    if (det_g - det_h).norm() < MATCHGATE_EPS {
        let ortho = majorana_ortho_from_blocks(&g00, &h00);
        out.push(LoweredOp::TwoModeGaussian {
            p: lo,
            q: hi,
            g00,
            h00,
            ortho,
        });
        return Ok(());
    }

    // Factor M = Rzz(alpha) * M_gauss with minimal |alpha| <= pi/2 where
    // det(g_gauss) = det(h_gauss) <=> exp(-2 i alpha) = det_g / det_h.
    let ratio = det_g / det_h;
    let alpha = -0.5 * ratio.arg();
    let e_pos = Complex64::from_polar(1.0, 0.5 * alpha);
    let e_neg = Complex64::from_polar(1.0, -0.5 * alpha);

    // M_gauss = Rzz(-alpha) * M scales even block by e^{+i alpha/2} and odd block by e^{-i alpha/2}.
    let g_gauss = [
        [g00[0][0] * e_pos, g00[0][1] * e_pos],
        [g00[1][0] * e_pos, g00[1][1] * e_pos],
    ];
    let h_gauss = [
        [h00[0][0] * e_neg, h00[0][1] * e_neg],
        [h00[1][0] * e_neg, h00[1][1] * e_neg],
    ];

    // Skip trivial identity matchgate if M_gauss == I.
    let is_id = (g_gauss[0][0] - ONE).norm() < IDENTITY_EPS
        && g_gauss[0][1].norm() < IDENTITY_EPS
        && g_gauss[1][0].norm() < IDENTITY_EPS
        && (g_gauss[1][1] - ONE).norm() < IDENTITY_EPS
        && (h_gauss[0][0] - ONE).norm() < IDENTITY_EPS
        && h_gauss[0][1].norm() < IDENTITY_EPS
        && h_gauss[1][0].norm() < IDENTITY_EPS
        && (h_gauss[1][1] - ONE).norm() < IDENTITY_EPS;
    if !is_id {
        let ortho = majorana_ortho_from_blocks(&g_gauss, &h_gauss);
        out.push(LoweredOp::TwoModeGaussian {
            p: lo,
            q: hi,
            g00: g_gauss,
            h00: h_gauss,
            ortho,
        });
    }
    out.push(LoweredOp::QuarticRzz {
        p: lo,
        q: hi,
        theta: alpha,
    });
    Ok(())
}

/// Emit a Pauli rotation `exp(-i theta/2 * P)` on sorted `(target, axis)` pairs.
fn emit_pauli_rot(
    theta: f64,
    targets: &[usize],
    axes: &[PauliAxis],
    out: &mut Vec<LoweredOp>,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let mut pairs: Vec<(usize, PauliAxis)> =
        targets.iter().copied().zip(axes.iter().copied()).collect();
    pairs.sort_unstable_by_key(|&(q, _)| q);

    match pairs.as_slice() {
        [(q, PauliAxis::Z)] => {
            out.push(LoweredOp::Diag1q {
                q: *q,
                e0: Complex64::from_polar(1.0, -0.5 * theta),
                e1: Complex64::from_polar(1.0, 0.5 * theta),
            });
            Ok(())
        }
        [(q, PauliAxis::X)] => emit_1q_matrix(*q, &Gate::Rx(theta).matrix_2x2(), out),
        [(q, PauliAxis::Y)] => emit_1q_matrix(*q, &Gate::Ry(theta).matrix_2x2(), out),
        [(p, PauliAxis::Z), (q, PauliAxis::Z)] => {
            emit_diagonal_2q(
                *p,
                *q,
                [
                    Complex64::from_polar(1.0, -0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, -0.5 * theta),
                ],
                out,
            );
            Ok(())
        }
        _ => {
            // Check contiguous Jordan-Wigner fermionic quadratic string:
            // A_p Z_{p+1} .. Z_{q-1} B_q with A, B in {X, Y}.
            let p = pairs[0].0;
            let q = pairs[pairs.len() - 1].0;
            let a_p = pairs[0].1;
            let b_q = pairs[pairs.len() - 1].1;
            let is_jw_quad = pairs.len() == (q - p + 1)
                && matches!(a_p, PauliAxis::X | PauliAxis::Y)
                && matches!(b_q, PauliAxis::X | PauliAxis::Y)
                && pairs[1..pairs.len() - 1]
                    .iter()
                    .enumerate()
                    .all(|(idx, &(qubit, ax))| qubit == p + 1 + idx && ax == PauliAxis::Z);

            if !is_jw_quad {
                return Err(unsupported(format!(
                    "PauliRot on {:?} ({:?}) is not a 1q-Z, 2q-ZZ, or contiguous JW quadratic string",
                    targets, axes
                )));
            }

            // Build exact 2-mode fermionic blocks (g00, h00) identically to exp(-i theta/2 A_p B_{p+1}).
            let half = 0.5 * theta;
            let c = Complex64::new(half.cos(), 0.0);
            let s = half.sin();
            let (g00, h00) = match (a_p, b_q) {
                (PauliAxis::X, PauliAxis::X) => {
                    // XX: |00> <-> |11> (+1), |10> <-> |01> (+1)
                    let m = [[c, Complex64::new(0.0, -s)], [Complex64::new(0.0, -s), c]];
                    (m, m)
                }
                (PauliAxis::Y, PauliAxis::Y) => {
                    // YY: |00> <-> |11> (-1), |10> <-> |01> (+1)
                    let g = [[c, Complex64::new(0.0, s)], [Complex64::new(0.0, s), c]];
                    let h = [[c, Complex64::new(0.0, -s)], [Complex64::new(0.0, -s), c]];
                    (g, h)
                }
                (PauliAxis::X, PauliAxis::Y) => {
                    // XY: |00> -> i|11>, |11> -> -i|00> => exp(-i h XY): g = [[c, -s], [s, c]]
                    //     |10> -> i|01>, |01> -> -i|10> => h = [[c, -s], [s, c]]
                    let g = [[c, Complex64::new(-s, 0.0)], [Complex64::new(s, 0.0), c]];
                    let h = [[c, Complex64::new(-s, 0.0)], [Complex64::new(s, 0.0), c]];
                    (g, h)
                }
                (PauliAxis::Y, PauliAxis::X) => {
                    // YX: |00> -> i|11>, |11> -> -i|00> => g = [[c, -s], [s, c]]
                    //     |10> -> -i|01>, |01> -> i|10> => h = [[c, s], [-s, c]]
                    let g = [[c, Complex64::new(-s, 0.0)], [Complex64::new(s, 0.0), c]];
                    let h = [[c, Complex64::new(s, 0.0)], [Complex64::new(-s, 0.0), c]];
                    (g, h)
                }
                _ => unreachable!(),
            };
            let ortho = majorana_ortho_from_blocks(&g00, &h00);
            out.push(LoweredOp::TwoModeGaussian {
                p,
                q,
                g00,
                h00,
                ortho,
            });
            Ok(())
        }
    }
}

fn lower_gate(gate: &Gate, targets: &[usize], out: &mut Vec<LoweredOp>) -> Result<()> {
    match gate {
        Gate::Id => Ok(()),
        Gate::X => {
            out.push(LoweredOp::BitFlipX { q: targets[0] });
            Ok(())
        }
        Gate::Y => emit_1q_matrix(targets[0], &Gate::Y.matrix_2x2(), out),
        Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => {
            emit_1q_matrix(targets[0], &gate.matrix_2x2(), out)
        }
        Gate::Fused(mat) => emit_1q_matrix(targets[0], mat, out),
        Gate::Rx(_) | Gate::Ry(_) | Gate::H | Gate::SX | Gate::SXdg => {
            emit_1q_matrix(targets[0], &gate.matrix_2x2(), out)
        }
        Gate::Rzz(theta) => {
            let (p, q) = if targets[0] < targets[1] {
                (targets[0], targets[1])
            } else {
                (targets[1], targets[0])
            };
            emit_diagonal_2q(
                p,
                q,
                [
                    Complex64::from_polar(1.0, -0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, -0.5 * theta),
                ],
                out,
            );
            Ok(())
        }
        Gate::Cz => {
            emit_diagonal_2q(targets[0], targets[1], [ONE, ONE, ONE, -ONE], out);
            Ok(())
        }
        Gate::Swap => emit_2q_matrix(targets[0], targets[1], &Gate::Swap.matrix_4x4(), out),
        Gate::Cu(mat) => emit_2q_matrix(
            targets[0],
            targets[1],
            &Gate::Cu(mat.clone()).matrix_4x4(),
            out,
        ),
        Gate::Fused2q(mat) => emit_2q_matrix(targets[0], targets[1], mat, out),
        Gate::PauliRot(data) => emit_pauli_rot(data.theta, targets, data.axes(), out),
        Gate::MultiPauliRot(data) => {
            let mut err = None;
            data.for_each_rotation(|theta, t, ax| {
                if err.is_none()
                    && let Err(e) = emit_pauli_rot(theta, t, ax, out)
                {
                    err = Some(e);
                }
            });
            match err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        }
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in data.edges() {
                lower_gate(&Gate::Rzz(theta), &[q0, q1], out)?;
            }
            Ok(())
        }
        Gate::BatchPhase(data) => {
            let ctrl = targets[0];
            for &(tgt, phase) in data.phases() {
                emit_diagonal_2q(ctrl, tgt, [ONE, ONE, ONE, phase], out);
            }
            Ok(())
        }
        Gate::DiagonalBatch(data) => {
            for entry in data.entries() {
                match *entry {
                    crate::gates::DiagEntry::Phase1q { qubit, d0, d1 } => {
                        out.push(LoweredOp::Diag1q {
                            q: qubit,
                            e0: d0,
                            e1: d1,
                        });
                    }
                    crate::gates::DiagEntry::Phase2q { q0, q1, phase } => {
                        emit_diagonal_2q(q0, q1, [ONE, ONE, ONE, phase], out);
                    }
                    crate::gates::DiagEntry::Parity2q { q0, q1, same, diff } => {
                        emit_diagonal_2q(q0, q1, [same, diff, diff, same], out);
                    }
                }
            }
            Ok(())
        }
        Gate::MultiFused(data) => {
            for &(q, ref mat) in data.gates() {
                emit_1q_matrix(q, mat, out)?;
            }
            Ok(())
        }
        Gate::Multi2q(data) => {
            for &(q0, q1, ref mat) in data.gates() {
                emit_2q_matrix(q0, q1, mat, out)?;
            }
            Ok(())
        }
        Gate::Cx | Gate::Mcu(_) | Gate::QftBlock { .. } | Gate::Unitary(_) => {
            Err(unsupported(format!("gate `{}`", gate.name())))
        }
    }
}

/// Structural summary of a circuit accepted by the fermionic Gaussian engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FermionicCircuitProbe {
    /// Count of rank-preserving Gaussian operations lowered from the circuit.
    pub num_gaussian_ops: usize,
    /// Count of non-Gaussian quartic `Rzz` operations lowered from the circuit.
    pub num_quartic_ops: usize,
    /// Whether the circuit contains at least one non-diagonal two-qubit or
    /// Jordan-Wigner Gaussian entangling operation.
    pub has_non_diagonal_2q: bool,
    /// Whether the circuit ends with terminal measurements.
    pub has_terminal_measurements: bool,
}

fn probe_diagonal_2q(p: usize, q: usize, diag: [Complex64; 4], probe: &mut FermionicCircuitProbe) {
    let d = if p < q {
        diag
    } else {
        [diag[0], diag[2], diag[1], diag[3]]
    };
    let p00 = d[0].arg();
    let p01 = d[1].arg();
    let p10 = d[2].arg();
    let p11 = d[3].arg();
    let theta_zz = -0.5 * (p00 - p01 - p10 + p11);
    if wrap_angle_pi(theta_zz).abs() > 1e-15 {
        probe.num_quartic_ops += 1;
    } else {
        probe.num_gaussian_ops += 1;
    }
}

fn probe_1q_matrix(mat: &[[Complex64; 2]; 2], probe: &mut FermionicCircuitProbe) -> Result<()> {
    if is_diagonal_2x2(mat) || is_antidiagonal_2x2(mat) {
        probe.num_gaussian_ops += 1;
        Ok(())
    } else {
        Err(unsupported(
            "1-qubit gate breaks fermion parity (requires diagonal or antidiagonal unitary)",
        ))
    }
}

fn probe_2q_matrix(
    t0: usize,
    t1: usize,
    mat: &[[Complex64; 4]; 4],
    probe: &mut FermionicCircuitProbe,
) -> Result<()> {
    let (lo, hi, m) = if t0 < t1 {
        (t0, t1, *mat)
    } else {
        let perm = [0usize, 2, 1, 3];
        let mut swapped = [[ZERO; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                swapped[r][c] = mat[perm[r]][perm[c]];
            }
        }
        (t1, t0, swapped)
    };

    if is_diagonal_4x4(&m) {
        probe_diagonal_2q(lo, hi, [m[0][0], m[1][1], m[2][2], m[3][3]], probe);
        return Ok(());
    }

    if hi != lo + 1 {
        return Err(unsupported(format!(
            "non-diagonal 2-qubit gate on non-adjacent qubits ({lo}, {hi}); use JW PauliRot or fSWAP routing"
        )));
    }

    let off_parity = m[0][1].norm_sqr()
        + m[0][2].norm_sqr()
        + m[1][0].norm_sqr()
        + m[2][0].norm_sqr()
        + m[1][3].norm_sqr()
        + m[2][3].norm_sqr()
        + m[3][1].norm_sqr()
        + m[3][2].norm_sqr();
    if off_parity > MATCHGATE_EPS * MATCHGATE_EPS {
        return Err(unsupported("2-qubit gate breaks fermion parity"));
    }

    probe.has_non_diagonal_2q = true;
    let g00 = [[m[0][0], m[0][3]], [m[3][0], m[3][3]]];
    let h00 = [[m[2][2], m[2][1]], [m[1][2], m[1][1]]];
    let det_g = g00[0][0] * g00[1][1] - g00[0][1] * g00[1][0];
    let det_h = h00[0][0] * h00[1][1] - h00[0][1] * h00[1][0];

    if (det_g - det_h).norm() < MATCHGATE_EPS {
        probe.num_gaussian_ops += 1;
    } else {
        probe.num_gaussian_ops += 1;
        probe.num_quartic_ops += 1;
    }
    Ok(())
}

fn probe_pauli_rot(
    theta: f64,
    targets: &[usize],
    axes: &[PauliAxis],
    probe: &mut FermionicCircuitProbe,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let mut pairs: smallvec::SmallVec<[(usize, PauliAxis); 8]> =
        targets.iter().copied().zip(axes.iter().copied()).collect();
    pairs.sort_unstable_by_key(|&(q, _)| q);

    match pairs.as_slice() {
        [(_, PauliAxis::Z)] => {
            probe.num_gaussian_ops += 1;
            Ok(())
        }
        [(_, PauliAxis::X)] => probe_1q_matrix(&Gate::Rx(theta).matrix_2x2(), probe),
        [(_, PauliAxis::Y)] => probe_1q_matrix(&Gate::Ry(theta).matrix_2x2(), probe),
        [(p, PauliAxis::Z), (q, PauliAxis::Z)] => {
            probe_diagonal_2q(
                *p,
                *q,
                [
                    Complex64::from_polar(1.0, -0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, -0.5 * theta),
                ],
                probe,
            );
            Ok(())
        }
        _ => {
            let p = pairs[0].0;
            let q = pairs[pairs.len() - 1].0;
            let a_p = pairs[0].1;
            let b_q = pairs[pairs.len() - 1].1;
            let is_jw_quad = pairs.len() == (q - p + 1)
                && matches!(a_p, PauliAxis::X | PauliAxis::Y)
                && matches!(b_q, PauliAxis::X | PauliAxis::Y)
                && pairs[1..pairs.len() - 1]
                    .iter()
                    .enumerate()
                    .all(|(idx, &(qubit, ax))| qubit == p + 1 + idx && ax == PauliAxis::Z);
            if !is_jw_quad {
                return Err(unsupported(format!(
                    "PauliRot on {:?} ({:?}) is not a 1q-Z, 2q-ZZ, or contiguous JW quadratic string",
                    targets, axes
                )));
            }
            probe.has_non_diagonal_2q = true;
            probe.num_gaussian_ops += 1;
            Ok(())
        }
    }
}

fn probe_gate(gate: &Gate, targets: &[usize], probe: &mut FermionicCircuitProbe) -> Result<()> {
    match gate {
        Gate::Id => Ok(()),
        Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::Rz(_)
        | Gate::P(_) => {
            probe.num_gaussian_ops += 1;
            Ok(())
        }
        Gate::Fused(mat) => probe_1q_matrix(mat, probe),
        Gate::Rx(_) | Gate::Ry(_) | Gate::H | Gate::SX | Gate::SXdg => {
            probe_1q_matrix(&gate.matrix_2x2(), probe)
        }
        Gate::Rzz(theta) => {
            probe_diagonal_2q(
                targets[0],
                targets[1],
                [
                    Complex64::from_polar(1.0, -0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, 0.5 * theta),
                    Complex64::from_polar(1.0, -0.5 * theta),
                ],
                probe,
            );
            Ok(())
        }
        Gate::Cz => {
            probe_diagonal_2q(targets[0], targets[1], [ONE, ONE, ONE, -ONE], probe);
            Ok(())
        }
        Gate::Swap => probe_2q_matrix(targets[0], targets[1], &Gate::Swap.matrix_4x4(), probe),
        Gate::Cu(mat) => probe_2q_matrix(
            targets[0],
            targets[1],
            &Gate::Cu(mat.clone()).matrix_4x4(),
            probe,
        ),
        Gate::Fused2q(mat) => probe_2q_matrix(targets[0], targets[1], mat, probe),
        Gate::PauliRot(data) => probe_pauli_rot(data.theta, targets, data.axes(), probe),
        Gate::MultiPauliRot(data) => {
            let mut err = None;
            data.for_each_rotation(|theta, t, ax| {
                if err.is_none()
                    && let Err(e) = probe_pauli_rot(theta, t, ax, probe)
                {
                    err = Some(e);
                }
            });
            match err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        }
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in data.edges() {
                probe_gate(&Gate::Rzz(theta), &[q0, q1], probe)?;
            }
            Ok(())
        }
        Gate::BatchPhase(data) => {
            let ctrl = targets[0];
            for &(tgt, phase) in data.phases() {
                probe_diagonal_2q(ctrl, tgt, [ONE, ONE, ONE, phase], probe);
            }
            Ok(())
        }
        Gate::DiagonalBatch(data) => {
            for entry in data.entries() {
                match *entry {
                    crate::gates::DiagEntry::Phase1q { .. } => {
                        probe.num_gaussian_ops += 1;
                    }
                    crate::gates::DiagEntry::Phase2q { q0, q1, phase } => {
                        probe_diagonal_2q(q0, q1, [ONE, ONE, ONE, phase], probe);
                    }
                    crate::gates::DiagEntry::Parity2q { q0, q1, same, diff } => {
                        probe_diagonal_2q(q0, q1, [same, diff, diff, same], probe);
                    }
                }
            }
            Ok(())
        }
        Gate::MultiFused(data) => {
            for (_, mat) in data.gates() {
                probe_1q_matrix(mat, probe)?;
            }
            Ok(())
        }
        Gate::Multi2q(data) => {
            for &(q0, q1, ref mat) in data.gates() {
                probe_2q_matrix(q0, q1, mat, probe)?;
            }
            Ok(())
        }
        Gate::Cx | Gate::Mcu(_) | Gate::QftBlock { .. } | Gate::Unitary(_) => {
            Err(unsupported(format!("gate `{}`", gate.name())))
        }
    }
}

/// Validate `circuit` for fermionic Gaussian execution, returning its structural summary
/// or the exact compatibility error. Accepts trailing terminal measurements.
pub(crate) fn validate_circuit_for_sim(circuit: &Circuit) -> Result<FermionicCircuitProbe> {
    if circuit.num_qubits == 0 {
        return Ok(FermionicCircuitProbe {
            num_gaussian_ops: 0,
            num_quartic_ops: 0,
            has_non_diagonal_2q: false,
            has_terminal_measurements: false,
        });
    }
    let mut probe = FermionicCircuitProbe {
        num_gaussian_ops: 0,
        num_quartic_ops: 0,
        has_non_diagonal_2q: false,
        has_terminal_measurements: false,
    };
    let mut saw_measure = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                if saw_measure {
                    return Err(unsupported(
                        "mid-circuit Measure (only terminal measurements are supported)",
                    ));
                }
                probe_gate(gate, targets, &mut probe)?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Measure { .. } => {
                saw_measure = true;
                probe.has_terminal_measurements = true;
            }
            Instruction::Reset { .. } => return Err(unsupported("Reset")),
            Instruction::Save { .. } => return Err(unsupported("Save")),
            Instruction::Conditional { .. } | Instruction::Region(_) => {
                return Err(unsupported("classical control / guarded region"));
            }
        }
    }
    Ok(probe)
}

/// Probe whether `circuit` can be lowered to the fermionic Gaussian engine without
/// allocating lowered gate operations.
pub fn probe_circuit(circuit: &Circuit) -> Option<FermionicCircuitProbe> {
    validate_circuit_for_sim(circuit).ok()
}

/// True if `rzz` on `(p, q)` algebraically commutes with `op`.
#[inline]
fn rzz_commutes_with(p: usize, q: usize, op: &LoweredOp) -> bool {
    match *op {
        LoweredOp::GlobalPhase(_) | LoweredOp::Diag1q { .. } | LoweredOp::QuarticRzz { .. } => true,
        LoweredOp::BitFlipX { q: k } => k != p && k != q,
        LoweredOp::TwoModeGaussian { p: a, q: b, .. } => {
            (a != p && a != q && b != p && b != q) || (a == p && b == q)
        }
    }
}

/// Exact commutation-preserving batching pass: pushes Gaussian ops ahead of
/// commuting `QuarticRzz` ops so disjoint brickwall/fSim interaction layers
/// execute as contiguous `QuarticRzz` batches for incremental rank-4 Woodbury reuse.
fn coalesce_commuting_quartics(ops: &mut [LoweredOp]) {
    let len = ops.len();
    for i in 0..len {
        if matches!(ops[i], LoweredOp::QuarticRzz { .. }) {
            continue;
        }
        // Try bubbling this non-quartic op left past any immediately preceding
        // QuarticRzz ops that commute with it.
        let mut pos = i;
        while pos > 0 {
            if let LoweredOp::QuarticRzz { p, q, .. } = ops[pos - 1]
                && rzz_commutes_with(p, q, &ops[pos])
            {
                ops.swap(pos - 1, pos);
                pos -= 1;
                continue;
            }
            break;
        }
    }
}

/// Lower a standard `prism_q::Circuit` 1-to-1 into AS-SFGS operations.
pub fn lower_circuit(circuit: &Circuit) -> Result<Vec<LoweredOp>> {
    lower_circuit_inner(circuit, false)
}

/// Lower a `prism_q::Circuit` allowing trailing terminal measurements.
pub(crate) fn lower_circuit_allowing_terminal_measures(
    circuit: &Circuit,
) -> Result<Vec<LoweredOp>> {
    lower_circuit_inner(circuit, true)
}

fn lower_circuit_inner(circuit: &Circuit, allow_terminal_measures: bool) -> Result<Vec<LoweredOp>> {
    let mut ops = Vec::with_capacity(circuit.instructions.len());
    let mut saw_measure = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                if saw_measure {
                    return Err(unsupported(
                        "mid-circuit Measure (use sample_bitstrings on final state)",
                    ));
                }
                lower_gate(gate, targets, &mut ops)?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Measure { .. } => {
                if !allow_terminal_measures {
                    return Err(unsupported(
                        "mid-circuit Measure (use sample_bitstrings on final state)",
                    ));
                }
                saw_measure = true;
            }
            Instruction::Reset { .. } => return Err(unsupported("Reset")),
            Instruction::Save { .. } => return Err(unsupported("Save")),
            Instruction::Conditional { .. } | Instruction::Region(_) => {
                return Err(unsupported("classical control / guarded region"));
            }
        }
    }
    coalesce_commuting_quartics(&mut ops);
    Ok(ops)
}

// ============================================================================
// Standard `prism_q::Circuit` builders for fermionic & matchgate benchmarks
// ============================================================================

/// Append exact nearest-neighbor Givens rotation `exp(-i theta/2 (XX + YY))`
/// on `(q, q + 1)` as a standard `Gate::Fused2q`.
pub fn add_givens(circuit: &mut Circuit, q: usize, theta: f64) {
    let c = Complex64::new(theta.cos(), 0.0);
    let s = Complex64::new(0.0, -theta.sin());
    let mat = [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, c, s, ZERO],
        [ZERO, s, c, ZERO],
        [ZERO, ZERO, ZERO, ONE],
    ];
    circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
}

/// Append exact nearest-neighbor BdG pairing `exp(-i theta/2 (XX - YY))`
/// on `(q, q + 1)` as a standard `Gate::Fused2q`.
pub fn add_bdg(circuit: &mut Circuit, q: usize, theta: f64) {
    let c = Complex64::new(theta.cos(), 0.0);
    let s = Complex64::new(0.0, -theta.sin());
    let mat = [
        [c, ZERO, ZERO, s],
        [ZERO, ONE, ZERO, ZERO],
        [ZERO, ZERO, ONE, ZERO],
        [s, ZERO, ZERO, c],
    ];
    circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
}

/// Append exact nearest-neighbor fermionic SWAP `fSWAP = CZ * SWAP` on `(q, q + 1)`.
pub fn add_fswap(circuit: &mut Circuit, q: usize) {
    let mat = [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, ZERO, ONE, ZERO],
        [ZERO, ONE, ZERO, ZERO],
        [ZERO, ZERO, ZERO, -ONE],
    ];
    circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
}

/// Append exact nearest-neighbor `fSim(theta, phi)` on `(q, q + 1)`:
/// `[[1, 0, 0, 0], [0, cos(theta), -i sin(theta), 0], [0, -i sin(theta), cos(theta), 0], [0, 0, 0, e^{-i phi}]]`.
pub fn add_fsim(circuit: &mut Circuit, q: usize, theta: f64, phi: f64) {
    let c = Complex64::new(theta.cos(), 0.0);
    let s = Complex64::new(0.0, -theta.sin());
    let phase = Complex64::from_polar(1.0, -phi);
    let mat = [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, c, s, ZERO],
        [ZERO, s, c, ZERO],
        [ZERO, ZERO, ZERO, phase],
    ];
    circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
}

/// Append exact nearest-neighbor XXZ / Heisenberg gate
/// `exp(-i (j_xy / 2) (XX + YY) - i (j_z / 2) ZZ)` on `(q, q + 1)`.
pub fn add_heisenberg(circuit: &mut Circuit, q: usize, j_xy: f64, j_z: f64) {
    let ez_even = Complex64::from_polar(1.0, -0.5 * j_z);
    let ez_odd = Complex64::from_polar(1.0, 0.5 * j_z);
    let c = Complex64::new(j_xy.cos(), 0.0) * ez_odd;
    let s = Complex64::new(0.0, -j_xy.sin()) * ez_odd;
    let mat = [
        [ez_even, ZERO, ZERO, ZERO],
        [ZERO, c, s, ZERO],
        [ZERO, s, c, ZERO],
        [ZERO, ZERO, ZERO, ez_even],
    ];
    circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
}

/// Append exact arbitrary-pair `(p < q)` Jordan-Wigner fermionic hopping
/// `exp(-i theta/2 (X_p Z_{p+1}..Z_{q-1} X_q + Y_p Z_{p+1}..Z_{q-1} Y_q))`
/// as two standard `Gate::PauliRot` instructions (commuting `X..X` and `Y..Y`).
pub fn add_jw_hopping(circuit: &mut Circuit, p: usize, q: usize, theta: f64) {
    let (lo, hi) = if p < q { (p, q) } else { (q, p) };
    debug_assert!(lo < hi);
    let mut xx = Vec::with_capacity(hi - lo + 1);
    let mut yy = Vec::with_capacity(hi - lo + 1);
    xx.push(PauliTerm::x(lo));
    yy.push(PauliTerm::y(lo));
    for k in (lo + 1)..hi {
        xx.push(PauliTerm::z(k));
        yy.push(PauliTerm::z(k));
    }
    xx.push(PauliTerm::x(hi));
    yy.push(PauliTerm::y(hi));
    circuit.add_pauli_rotation(theta, &xx);
    circuit.add_pauli_rotation(theta, &yy);
}

/// Append exact arbitrary-pair `(p < q)` Jordan-Wigner BdG pairing
/// `exp(-i theta/2 (X_p Z_{p+1}..Z_{q-1} X_q - Y_p Z_{p+1}..Z_{q-1} Y_q))`
/// as two standard `Gate::PauliRot` instructions.
pub fn add_jw_pairing(circuit: &mut Circuit, p: usize, q: usize, theta: f64) {
    let (lo, hi) = if p < q { (p, q) } else { (q, p) };
    debug_assert!(lo < hi);
    let mut xx = Vec::with_capacity(hi - lo + 1);
    let mut yy = Vec::with_capacity(hi - lo + 1);
    xx.push(PauliTerm::x(lo));
    yy.push(PauliTerm::y(lo));
    for k in (lo + 1)..hi {
        xx.push(PauliTerm::z(k));
        yy.push(PauliTerm::z(k));
    }
    xx.push(PauliTerm::x(hi));
    yy.push(PauliTerm::y(hi));
    circuit.add_pauli_rotation(theta, &xx);
    circuit.add_pauli_rotation(-theta, &yy);
}
