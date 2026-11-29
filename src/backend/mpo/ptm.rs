//! Real Pauli transfer matrices (4x4 for one qubit, 16x16 for two qubits) in the
//! orthonormal basis `{I, X, Y, Z} / sqrt(2)`.
//!
//! Because every Hermitian density operator has real coordinates in this basis, every
//! CPTP channel and unitary conjugation maps to a real matrix `R` with
//! `R[p'][p] = Tr(E_{p'} E(E_p))`.

use num_complex::Complex64;

use crate::error::{PrismError, Result};
use crate::sim::noise::NoiseChannel;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const I: Complex64 = Complex64::new(0.0, 1.0);
const NEG_I: Complex64 = Complex64::new(0.0, -1.0);
const NEG_ONE: Complex64 = Complex64::new(-1.0, 0.0);

/// Single-qubit Pauli matrices `[I, X, Y, Z]`.
pub(super) const PAULI_1Q: [[[Complex64; 2]; 2]; 4] = [
    [[ONE, ZERO], [ZERO, ONE]],
    [[ZERO, ONE], [ONE, ZERO]],
    [[ZERO, NEG_I], [I, ZERO]],
    [[ONE, ZERO], [ZERO, NEG_ONE]],
];

/// Exact 4x4 PTM of the reset-to-|0> channel: `rho -> |0><0| Tr(rho)`.
pub(super) const RESET_PTM_1Q: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
];

/// Exact 16x16 PTM of the two-qubit SWAP gate.
pub(super) fn swap_ptm_2q_gate() -> [[f64; 16]; 16] {
    let mut r = [[0.0; 16]; 16];
    for p0 in 0..4 {
        for p1 in 0..4 {
            r[p1 * 4 + p0][p0 * 4 + p1] = 1.0;
        }
    }
    r
}

/// Swap the qubit ordering of a 16x16 PTM (`(p0, p1) <-> (p1, p0)`).
pub(super) fn permute_ptm_2q_qubits(src: &[[f64; 16]; 16]) -> [[f64; 16]; 16] {
    let mut dst = [[0.0; 16]; 16];
    for r0 in 0..4 {
        for r1 in 0..4 {
            let dst_r = r1 * 4 + r0;
            let src_r = r0 * 4 + r1;
            for c0 in 0..4 {
                for c1 in 0..4 {
                    dst[dst_r][c1 * 4 + c0] = src[src_r][c0 * 4 + c1];
                }
            }
        }
    }
    dst
}

#[inline]
fn mat2_mul(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

#[inline]
fn mat2_adj(a: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [a[0][0].conj(), a[1][0].conj()],
        [a[0][1].conj(), a[1][1].conj()],
    ]
}

#[inline]
fn trace_prod_2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> f64 {
    (a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[1][0] * b[0][1] + a[1][1] * b[1][1]).re
}

/// 4x4 real PTM for a 1-qubit unitary `u`: `R[p'][p] = 0.5 * Tr(P_{p'} u P_p u^H)`.
pub(super) fn ptm_1q_from_unitary(u: &[[Complex64; 2]; 2]) -> [[f64; 4]; 4] {
    ptm_1q_from_kraus(std::slice::from_ref(u))
}

/// 4x4 real PTM for a 1-qubit Kraus list `{K_k}`.
pub(super) fn ptm_1q_from_kraus(kraus: &[[[Complex64; 2]; 2]]) -> [[f64; 4]; 4] {
    let mut r = [[0.0; 4]; 4];
    for k in kraus {
        let kd = mat2_adj(k);
        for (p, pauli_p) in PAULI_1Q.iter().enumerate() {
            let img = mat2_mul(&mat2_mul(k, pauli_p), &kd);
            for (pp, pauli_pp) in PAULI_1Q.iter().enumerate() {
                r[pp][p] += 0.5 * trace_prod_2(pauli_pp, &img);
            }
        }
    }
    r
}

#[inline]
fn mat4_mul(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = [[ZERO; 4]; 4];
    for r in 0..4 {
        for k in 0..4 {
            let ark = a[r][k];
            if ark == ZERO {
                continue;
            }
            for c in 0..4 {
                out[r][c] += ark * b[k][c];
            }
        }
    }
    out
}

#[inline]
fn mat4_adj(a: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = [[ZERO; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = a[c][r].conj();
        }
    }
    out
}

#[inline]
fn pauli_2q(p0: usize, p1: usize) -> [[Complex64; 4]; 4] {
    let a = PAULI_1Q[p0];
    let b = PAULI_1Q[p1];
    let mut out = [[ZERO; 4]; 4];
    for r0 in 0..2 {
        for r1 in 0..2 {
            for c0 in 0..2 {
                for c1 in 0..2 {
                    out[r0 * 2 + r1][c0 * 2 + c1] = a[r0][c0] * b[r1][c1];
                }
            }
        }
    }
    out
}

#[inline]
fn trace_prod_4(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> f64 {
    let mut sum = 0.0;
    for r in 0..4 {
        for c in 0..4 {
            sum += (a[r][c] * b[c][r]).re;
        }
    }
    sum
}

/// 16x16 real PTM for a 2-qubit unitary `u` (MSB = first qubit, LSB = second qubit).
pub(super) fn ptm_2q_from_unitary(u: &[[Complex64; 4]; 4]) -> [[f64; 16]; 16] {
    ptm_2q_from_kraus(std::slice::from_ref(u))
}

/// 16x16 real PTM for a 2-qubit Kraus list `{K_k}`.
pub(super) fn ptm_2q_from_kraus(kraus: &[[[Complex64; 4]; 4]]) -> [[f64; 16]; 16] {
    let paulis: [[[Complex64; 4]; 4]; 16] = std::array::from_fn(|idx| pauli_2q(idx / 4, idx % 4));
    let mut r = [[0.0; 16]; 16];
    for k in kraus {
        let kd = mat4_adj(k);
        for (p, pauli_p) in paulis.iter().enumerate() {
            let img = mat4_mul(&mat4_mul(k, pauli_p), &kd);
            for (pp, pauli_pp) in paulis.iter().enumerate() {
                r[pp][p] += 0.25 * trace_prod_4(pauli_pp, &img);
            }
        }
    }
    r
}

/// Exact PTM for any memoryless 1-qubit or 2-qubit [`NoiseChannel`].
pub(super) enum ChannelPtm {
    OneQ([[f64; 4]; 4]),
    TwoQ(Box<[[f64; 16]; 16]>),
}

pub(super) fn channel_ptm(channel: &NoiseChannel) -> Result<ChannelPtm> {
    match channel {
        NoiseChannel::Pauli { px, py, pz } => {
            let mut r = [[0.0; 4]; 4];
            r[0][0] = 1.0;
            r[1][1] = 1.0 - 2.0 * (py + pz);
            r[2][2] = 1.0 - 2.0 * (px + pz);
            r[3][3] = 1.0 - 2.0 * (px + py);
            Ok(ChannelPtm::OneQ(r))
        }
        NoiseChannel::Depolarizing { p } => {
            let s = 1.0 - 4.0 * p / 3.0;
            let mut r = [[0.0; 4]; 4];
            r[0][0] = 1.0;
            r[1][1] = s;
            r[2][2] = s;
            r[3][3] = s;
            Ok(ChannelPtm::OneQ(r))
        }
        NoiseChannel::PhaseDamping { gamma } => {
            let s = (1.0 - gamma).max(0.0).sqrt();
            let mut r = [[0.0; 4]; 4];
            r[0][0] = 1.0;
            r[1][1] = s;
            r[2][2] = s;
            r[3][3] = 1.0;
            Ok(ChannelPtm::OneQ(r))
        }
        NoiseChannel::AmplitudeDamping { gamma } => {
            let s = (1.0 - gamma).max(0.0).sqrt();
            let mut r = [[0.0; 4]; 4];
            r[0][0] = 1.0;
            r[1][1] = s;
            r[2][2] = s;
            r[3][3] = 1.0 - gamma;
            r[3][0] = *gamma;
            Ok(ChannelPtm::OneQ(r))
        }
        NoiseChannel::ThermalRelaxation {
            t1,
            t2,
            gate_time,
            excited_population,
        } => {
            let p_reset = 1.0 - (-gate_time / t1).exp();
            let p1 = *excited_population;
            let z_decay = (-gate_time / t1).exp();
            let xy_decay = (-gate_time / t2).exp();
            let mut r = [[0.0; 4]; 4];
            r[0][0] = 1.0;
            r[1][1] = xy_decay;
            r[2][2] = xy_decay;
            r[3][3] = z_decay;
            // Fixed point is (1 - p1)|0><0| + p1|1><1| = (I + (1 - 2*p1)Z)/2.
            r[3][0] = p_reset * (1.0 - 2.0 * p1);
            Ok(ChannelPtm::OneQ(r))
        }
        NoiseChannel::Custom { kraus } => Ok(ChannelPtm::OneQ(ptm_1q_from_kraus(kraus))),
        NoiseChannel::TwoQubitDepolarizing { p } => {
            let s = 1.0 - 16.0 * p / 15.0;
            let mut r = Box::new([[0.0; 16]; 16]);
            r[0][0] = 1.0;
            for i in 1..16 {
                r[i][i] = s;
            }
            Ok(ChannelPtm::TwoQ(r))
        }
        NoiseChannel::Kraus2q { kraus } => Ok(ChannelPtm::TwoQ(Box::new(ptm_2q_from_kraus(kraus)))),
        NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::LeakageTransport { .. }
        | NoiseChannel::QuasiStatic { .. } => Err(PrismError::IncompatibleBackend {
            backend: "Mpo".into(),
            reason: "MPO mixed-state evolution requires memoryless channels without leakage or quasi-static drift".into(),
        }),
    }
}
