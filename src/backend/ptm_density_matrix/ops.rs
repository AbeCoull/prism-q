//! Pauli-transfer matrix (PTM) operator compilers and lowered op representation.
//!
//! Coordinates are real coefficients in the orthonormal Pauli basis
//! `B_P = P / sqrt(2^n)`, with qubit `q` occupying bits `(2*q, 2*q + 1)` as
//! `0 = I`, `1 = X`, `2 = Y`, `3 = Z`.

use num_complex::Complex64;

use crate::circuit::noise::{
    AnalyticalPauliChannel, NoiseChannel, NoiseEvent, NoiseModel, analytical_pauli_channel,
    settle_measured_qubits,
};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
#[cfg(test)]
use crate::pauli::PauliAxis;
use crate::pauli::PauliTerm;

/// Reset channel `rho -> |0><0| Tr_q(rho)` in the `{I, X, Y, Z}` basis.
pub(crate) const RESET_PTM_1Q: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
];

const ZERO_TOL: f64 = 1e-15;

#[inline]
pub(crate) fn pauli_1q_matrix(code: usize) -> [[Complex64; 2]; 2] {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    let i = Complex64::new(0.0, 1.0);
    match code {
        0 => [[o, z], [z, o]],
        1 => [[z, o], [o, z]],
        2 => [[z, -i], [i, z]],
        3 => [[o, z], [z, -o]],
        _ => unreachable!("Pauli code out of range"),
    }
}

/// Real 4x4 PTM `R[a][b] = (1/2) Re Tr(sigma_a sum_k K_k sigma_b K_k^dagger)`.
pub(crate) fn ptm_1q_from_kraus(kraus: &[[[Complex64; 2]; 2]]) -> [[f64; 4]; 4] {
    let paulis = [
        pauli_1q_matrix(0),
        pauli_1q_matrix(1),
        pauli_1q_matrix(2),
        pauli_1q_matrix(3),
    ];
    let mut r = [[0.0_f64; 4]; 4];
    for (b, pb) in paulis.iter().enumerate() {
        let mut mapped = [[Complex64::new(0.0, 0.0); 2]; 2];
        for k in kraus {
            let mut kp = [[Complex64::new(0.0, 0.0); 2]; 2];
            for row in 0..2 {
                for col in 0..2 {
                    kp[row][col] = k[row][0] * pb[0][col] + k[row][1] * pb[1][col];
                }
            }
            for row in 0..2 {
                for col in 0..2 {
                    mapped[row][col] +=
                        kp[row][0] * k[col][0].conj() + kp[row][1] * k[col][1].conj();
                }
            }
        }
        for (a, pa) in paulis.iter().enumerate() {
            let mut tr = Complex64::new(0.0, 0.0);
            for row in 0..2 {
                for col in 0..2 {
                    tr += pa[row][col] * mapped[col][row];
                }
            }
            let val = 0.5 * tr.re;
            r[a][b] = if val.abs() <= ZERO_TOL { 0.0 } else { val };
        }
    }
    r
}

/// Real 16x16 PTM `R[a][b] = (1/4) Re Tr(P_a sum_k K_k P_b K_k^dagger)` with
/// `a = 4 * p0 + p1` matching `Gate::matrix_4x4`'s `(q0, q1)` ordering.
pub(crate) fn ptm_2q_from_kraus(kraus: &[[[Complex64; 4]; 4]]) -> [[f64; 16]; 16] {
    let p1 = [
        pauli_1q_matrix(0),
        pauli_1q_matrix(1),
        pauli_1q_matrix(2),
        pauli_1q_matrix(3),
    ];
    let mut p2 = [[[Complex64::new(0.0, 0.0); 4]; 4]; 16];
    for i0 in 0..4 {
        for i1 in 0..4 {
            let idx = 4 * i0 + i1;
            for r0 in 0..2 {
                for r1 in 0..2 {
                    for c0 in 0..2 {
                        for c1 in 0..2 {
                            p2[idx][2 * r0 + r1][2 * c0 + c1] = p1[i0][r0][c0] * p1[i1][r1][c1];
                        }
                    }
                }
            }
        }
    }
    let mut r = [[0.0_f64; 16]; 16];
    for (b, pb) in p2.iter().enumerate() {
        let mut mapped = [[Complex64::new(0.0, 0.0); 4]; 4];
        for k in kraus {
            let mut kp = [[Complex64::new(0.0, 0.0); 4]; 4];
            for row in 0..4 {
                for mid in 0..4 {
                    let km = k[row][mid];
                    if km == Complex64::new(0.0, 0.0) {
                        continue;
                    }
                    for col in 0..4 {
                        kp[row][col] += km * pb[mid][col];
                    }
                }
            }
            for row in 0..4 {
                for col in 0..4 {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for mid in 0..4 {
                        sum += kp[row][mid] * k[col][mid].conj();
                    }
                    mapped[row][col] += sum;
                }
            }
        }
        for (a, pa) in p2.iter().enumerate() {
            let mut tr = Complex64::new(0.0, 0.0);
            for row in 0..4 {
                for col in 0..4 {
                    tr += pa[row][col] * mapped[col][row];
                }
            }
            let val = 0.25 * tr.re;
            r[a][b] = if val.abs() <= ZERO_TOL { 0.0 } else { val };
        }
    }
    r
}

#[inline]
pub(crate) fn ptm_mat_mul_4x4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

#[inline]
pub(crate) fn ptm_2q_depolarizing_alpha(p: f64) -> f64 {
    1.0 - 16.0 * p / 15.0
}

/// Convert a joint Pauli observable into its base-4 PTM buffer index.
pub(crate) fn observable_to_ptm_index(terms: &[PauliTerm], num_qubits: usize) -> Result<usize> {
    let (xmask, zmask, _) = crate::observable::pauli_masks(terms, num_qubits)?;
    let mut idx = 0usize;
    for q in 0..num_qubits {
        let x = (xmask >> q) & 1;
        let z = (zmask >> q) & 1;
        let code = match (x, z) {
            (0, 0) => 0,
            (1, 0) => 1,
            (1, 1) => 2,
            (0, 1) => 3,
            _ => unreachable!(),
        };
        idx |= code << (2 * q);
    }
    Ok(idx)
}

/// Convert a `PauliAxis` to its base-4 PTM code (`I=0, X=1, Y=2, Z=3`).
#[cfg(test)]
pub(crate) fn pauli_axis_code(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 1,
        PauliAxis::Y => 2,
        PauliAxis::Z => 3,
    }
}

/// One lowered operation in the real PTM basis.
#[derive(Clone, Debug)]
pub(crate) enum PtmOp {
    /// Diagonal 1q Pauli map: `c[p] *= d[p]` for `p in 0..4`.
    Diag1 { q: usize, d: [f64; 4] },
    /// General real 4x4 1q Pauli transfer matrix.
    Mat1 { q: usize, m: [[f64; 4]; 4] },
    /// Controlled-X signed permutation on `(control, target)`.
    Cx { control: usize, target: usize },
    /// Controlled-Z signed permutation on `(a, b)`.
    Cz { a: usize, b: usize },
    /// Qubit swap permutation on `(a, b)`.
    Swap { a: usize, b: usize },
    /// Symmetric 2q depolarizing: scales all 15 non-identity slots by `alpha`.
    Depol2 { a: usize, b: usize, alpha: f64 },
    /// `Rzz(theta)`: four 2x2 real rotations on the anticommuting Pauli pairs.
    Rzz { a: usize, b: usize, c: f64, s: f64 },
    /// General real 16x16 2q Pauli transfer matrix on `(a, b)`.
    Mat2 {
        a: usize,
        b: usize,
        m: Box<[[f64; 16]; 16]>,
    },
}

impl PtmOp {
    #[inline]
    pub(crate) fn touched(&self) -> u64 {
        match *self {
            Self::Diag1 { q, .. } | Self::Mat1 { q, .. } => 1u64 << q,
            Self::Cx {
                control: a,
                target: b,
            }
            | Self::Cz { a, b }
            | Self::Swap { a, b }
            | Self::Depol2 { a, b, .. }
            | Self::Rzz { a, b, .. }
            | Self::Mat2 { a, b, .. } => (1u64 << a) | (1u64 << b),
        }
    }

    #[inline]
    pub(crate) fn moved(&self) -> u64 {
        match *self {
            Self::Diag1 { .. } | Self::Depol2 { .. } => 0,
            Self::Mat1 { q, .. } => 1u64 << q,
            Self::Cx {
                control: a,
                target: b,
            }
            | Self::Cz { a, b }
            | Self::Swap { a, b }
            | Self::Rzz { a, b, .. }
            | Self::Mat2 { a, b, .. } => (1u64 << a) | (1u64 << b),
        }
    }

    /// Number of `f64` coefficients this op consumes in a GPU tile bytecode buffer.
    #[inline]
    pub(crate) fn coef_count(&self) -> usize {
        match self {
            Self::Diag1 { .. } => 4,
            Self::Mat1 { .. } => 16,
            Self::Cx { .. } | Self::Cz { .. } | Self::Swap { .. } => 0,
            Self::Depol2 { .. } => 1,
            Self::Rzz { .. } => 2,
            Self::Mat2 { .. } => 256,
        }
    }
}

fn push_1q_ptm(out: &mut Vec<PtmOp>, q: usize, m: [[f64; 4]; 4]) {
    let mut is_diag = true;
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if r != c && v.abs() > ZERO_TOL {
                is_diag = false;
                break;
            }
        }
        if !is_diag {
            break;
        }
    }
    if is_diag {
        let d = [m[0][0], m[1][1], m[2][2], m[3][3]];
        if d.iter().all(|&v| (v - 1.0).abs() <= ZERO_TOL) {
            return;
        }
        out.push(PtmOp::Diag1 { q, d });
    } else {
        out.push(PtmOp::Mat1 { q, m });
    }
}

fn flush_qubit(pending: &mut [Option<[[f64; 4]; 4]>], q: usize, out: &mut Vec<PtmOp>) {
    if let Some(m) = pending[q].take() {
        push_1q_ptm(out, q, m);
    }
}

fn compose_1q(pending: &mut [Option<[[f64; 4]; 4]>], q: usize, m: [[f64; 4]; 4]) {
    pending[q] = Some(match pending[q] {
        Some(prior) => ptm_mat_mul_4x4(&m, &prior),
        None => m,
    });
}

fn push_noise_event(
    pending: &mut [Option<[[f64; 4]; 4]>],
    event: &NoiseEvent,
    out: &mut Vec<PtmOp>,
) -> Result<()> {
    match &event.channel {
        NoiseChannel::TwoQubitDepolarizing { p } => {
            let (a, b) = (event.qubits[0], event.qubits[1]);
            flush_qubit(pending, a, out);
            flush_qubit(pending, b, out);
            out.push(PtmOp::Depol2 {
                a,
                b,
                alpha: ptm_2q_depolarizing_alpha(*p),
            });
        }
        NoiseChannel::Kraus2q { kraus } => {
            let (a, b) = (event.qubits[0], event.qubits[1]);
            flush_qubit(pending, a, out);
            flush_qubit(pending, b, out);
            let m = ptm_2q_from_kraus(kraus);
            out.push(PtmOp::Mat2 {
                a,
                b,
                m: Box::new(m),
            });
        }
        NoiseChannel::Kraus { .. }
        | NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::LeakageTransport { .. }
        | NoiseChannel::QuasiStatic { .. } => {
            return Err(PrismError::BackendUnsupported {
                backend: "ptm_density_matrix".into(),
                operation: format!("noise channel {:?}", event.channel),
            });
        }
        NoiseChannel::Custom { kraus } => {
            let q = event.qubits[0];
            compose_1q(pending, q, ptm_1q_from_kraus(kraus));
        }
        other => {
            let Some(AnalyticalPauliChannel::Local1q { lambda, z_shift }) =
                analytical_pauli_channel(other)
            else {
                return Err(PrismError::BackendUnsupported {
                    backend: "ptm_density_matrix".into(),
                    operation: format!("noise channel {other:?}"),
                });
            };
            let q = event.qubits[0];
            let m = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, lambda[0], 0.0, 0.0],
                [0.0, 0.0, lambda[1], 0.0],
                [z_shift, 0.0, 0.0, lambda[2]],
            ];
            compose_1q(pending, q, m);
        }
    }
    Ok(())
}

/// Lower a circuit and optional noise model into a flat stream of real PTM ops,
/// composing consecutive 1q gates, 1q noise channels, and resets per qubit.
pub(crate) fn lower_circuit_to_ptm(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
) -> Result<Vec<PtmOp>> {
    let n = circuit.num_qubits;
    if n > 30 {
        return Err(PrismError::BackendUnsupported {
            backend: "ptm_density_matrix".into(),
            operation: format!("{n}-qubit register exceeds 30-qubit PTM index ceiling"),
        });
    }
    if !circuit.has_terminal_measurements_under_reset_channel() {
        return Err(PrismError::IncompatibleBackend {
            backend: "ptm_density_matrix".into(),
            reason: "the mixture holds every measurement branch at once, so mid-circuit \
                     measurement and classical conditioning cannot be replayed from it; move the \
                     measurements to the end of the circuit, or run trajectories on a backend \
                     with a per-shot pure state"
                .into(),
        });
    }
    let settled_noise = match noise {
        Some(m) => {
            m.validate_for(circuit)?;
            m.ensure_memoryless("ptm_density_matrix")?;
            Some(settle_measured_qubits(circuit, m)?)
        }
        None => None,
    };

    let mut pending: Vec<Option<[[f64; 4]; 4]>> = vec![None; n];
    let mut out = Vec::with_capacity(circuit.instructions.len());
    let empty_events: Vec<NoiseEvent> = Vec::new();

    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let events = settled_noise
            .as_deref()
            .map_or(&empty_events, |m| &m.after_gate[idx]);
        match inst {
            Instruction::Barrier { .. } | Instruction::Measure { .. } => {}
            Instruction::Reset { qubit } => {
                compose_1q(&mut pending, *qubit, RESET_PTM_1Q);
            }
            Instruction::Gate { gate, targets } => match *targets.as_slice() {
                [q] if gate.try_matrix_2x2().is_some() => {
                    if !matches!(gate, Gate::Id) {
                        let mat = gate.try_matrix_2x2().unwrap();
                        compose_1q(&mut pending, q, ptm_1q_from_kraus(&[mat]));
                    }
                }
                [a, b] => {
                    if let Gate::Cu(_) = gate
                        && let Some(phase) = gate.controlled_phase()
                    {
                        // CPhase(theta) = e^{i theta / 4} Rzz(-theta / 2) (Rz(theta / 2) x Rz(theta / 2)).
                        let theta = phase.arg();
                        if theta.abs() > ZERO_TOL {
                            let rz = ptm_1q_from_kraus(&[Gate::Rz(0.5 * theta).matrix_2x2()]);
                            compose_1q(&mut pending, a, rz);
                            compose_1q(&mut pending, b, rz);
                            flush_qubit(&mut pending, a, &mut out);
                            flush_qubit(&mut pending, b, &mut out);
                            let (s, c) = (-0.5 * theta).sin_cos();
                            out.push(PtmOp::Rzz { a, b, c, s });
                        }
                    } else {
                        flush_qubit(&mut pending, a, &mut out);
                        flush_qubit(&mut pending, b, &mut out);
                        match gate {
                            Gate::Cx => out.push(PtmOp::Cx {
                                control: a,
                                target: b,
                            }),
                            Gate::Cz => out.push(PtmOp::Cz { a, b }),
                            Gate::Swap => out.push(PtmOp::Swap { a, b }),
                            Gate::Rzz(theta) => {
                                let (s, c) = theta.sin_cos();
                                out.push(PtmOp::Rzz { a, b, c, s });
                            }
                            Gate::Cu(_) | Gate::Fused2q(_) => {
                                let mat = gate.matrix_4x4();
                                out.push(PtmOp::Mat2 {
                                    a,
                                    b,
                                    m: Box::new(ptm_2q_from_kraus(&[mat])),
                                });
                            }
                            Gate::PauliRot(data) if data.axes.len() == 2 => {
                                let mat = gate.matrix_4x4();
                                out.push(PtmOp::Mat2 {
                                    a,
                                    b,
                                    m: Box::new(ptm_2q_from_kraus(&[mat])),
                                });
                            }
                            Gate::Id
                            | Gate::X
                            | Gate::Y
                            | Gate::Z
                            | Gate::H
                            | Gate::S
                            | Gate::Sdg
                            | Gate::T
                            | Gate::Tdg
                            | Gate::SX
                            | Gate::SXdg
                            | Gate::Rx(_)
                            | Gate::Ry(_)
                            | Gate::Rz(_)
                            | Gate::P(_)
                            | Gate::Fused(_)
                            | Gate::Mcu(_)
                            | Gate::BatchPhase(_)
                            | Gate::BatchRzz(_)
                            | Gate::DiagonalBatch(_)
                            | Gate::MultiFused(_)
                            | Gate::Multi2q(_)
                            | Gate::QftBlock { .. }
                            | Gate::PauliRot(_)
                            | Gate::MultiPauliRot(_)
                            | Gate::Unitary(_) => {
                                return Err(PrismError::BackendUnsupported {
                                    backend: "ptm_density_matrix".into(),
                                    operation: format!("two-qubit gate {gate:?}"),
                                });
                            }
                        }
                    }
                }
                _ => {
                    return Err(PrismError::BackendUnsupported {
                        backend: "ptm_density_matrix".into(),
                        operation: format!(
                            "gate {gate:?} on {} qubits (decompose to 1q/2q first)",
                            targets.len()
                        ),
                    });
                }
            },
            Instruction::Conditional { .. } | Instruction::Region(_) | Instruction::Save { .. } => {
                return Err(PrismError::BackendUnsupported {
                    backend: "ptm_density_matrix".into(),
                    operation: format!("instruction {inst:?}"),
                });
            }
        }
        for ev in events {
            push_noise_event(&mut pending, ev, &mut out)?;
        }
    }

    for q in 0..n {
        flush_qubit(&mut pending, q, &mut out);
    }
    Ok(out)
}
