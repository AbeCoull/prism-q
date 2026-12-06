//! Real Pauli transfer matrices (4x4 for one qubit, 16x16 for two qubits) in the
//! orthonormal basis `{I, X, Y, Z} / sqrt(2)`.
//!
//! Because every Hermitian density operator has real coordinates in this basis, every
//! CPTP channel and unitary conjugation maps to a real matrix `R` with
//! `R[p'][p] = Tr(E_{p'} E(E_p))`.

use num_complex::Complex64;

use crate::circuit::noise::{AnalyticalPauliChannel, NoiseChannel, analytical_pauli_channel};
use crate::error::{PrismError, Result};
use crate::gates::{adjoint_2x2, adjoint_4x4, kron_2x2, mat_mul_2x2, mat_mul_4x4};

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
fn trace_prod<const N: usize>(a: &[[Complex64; N]; N], b: &[[Complex64; N]; N]) -> f64 {
    let mut sum = 0.0;
    for r in 0..N {
        for c in 0..N {
            sum += (a[r][c] * b[c][r]).re;
        }
    }
    sum
}

/// 4x4 real PTM for a 1-qubit unitary `u`: `R[p'][p] = 0.5 * Tr(P_{p'} u P_p u^H)`.
pub(super) fn ptm_1q_from_unitary(u: &[[Complex64; 2]; 2]) -> [[f64; 4]; 4] {
    ptm_1q_from_kraus(std::slice::from_ref(u))
}

/// 4x4 real PTM for a 1-qubit Kraus list `{K_k}`.
pub(super) fn ptm_1q_from_kraus(kraus: &[[[Complex64; 2]; 2]]) -> [[f64; 4]; 4] {
    let mut r = [[0.0; 4]; 4];
    for k in kraus {
        let kd = adjoint_2x2(k);
        for (p, pauli_p) in PAULI_1Q.iter().enumerate() {
            let img = mat_mul_2x2(&mat_mul_2x2(k, pauli_p), &kd);
            for (pp, pauli_pp) in PAULI_1Q.iter().enumerate() {
                r[pp][p] += 0.5 * trace_prod(pauli_pp, &img);
            }
        }
    }
    r
}

/// 16x16 real PTM for a 2-qubit unitary `u` (MSB = first qubit, LSB = second qubit).
pub(super) fn ptm_2q_from_unitary(u: &[[Complex64; 4]; 4]) -> [[f64; 16]; 16] {
    ptm_2q_from_kraus(std::slice::from_ref(u))
}

/// 16x16 real PTM for a 2-qubit Kraus list `{K_k}`.
pub(super) fn ptm_2q_from_kraus(kraus: &[[[Complex64; 4]; 4]]) -> [[f64; 16]; 16] {
    let paulis: [[[Complex64; 4]; 4]; 16] =
        std::array::from_fn(|idx| kron_2x2(&PAULI_1Q[idx / 4], &PAULI_1Q[idx % 4]));
    let mut r = [[0.0; 16]; 16];
    for k in kraus {
        let kd = adjoint_4x4(k);
        for (p, pauli_p) in paulis.iter().enumerate() {
            let img = mat_mul_4x4(&mat_mul_4x4(k, pauli_p), &kd);
            for (pp, pauli_pp) in paulis.iter().enumerate() {
                r[pp][p] += 0.25 * trace_prod(pauli_pp, &img);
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
    if let Some(form) = analytical_pauli_channel(channel) {
        return Ok(match form {
            AnalyticalPauliChannel::Local1q { lambda, z_shift } => {
                let mut r = [[0.0; 4]; 4];
                r[0][0] = 1.0;
                r[1][1] = lambda[0];
                r[2][2] = lambda[1];
                r[3][3] = lambda[2];
                r[3][0] = z_shift;
                ChannelPtm::OneQ(r)
            }
            AnalyticalPauliChannel::Depolarizing2q { lambda } => {
                let mut r = Box::new([[0.0; 16]; 16]);
                r[0][0] = 1.0;
                for i in 1..16 {
                    r[i][i] = lambda;
                }
                ChannelPtm::TwoQ(r)
            }
        });
    }
    match channel {
        NoiseChannel::Custom { kraus } => Ok(ChannelPtm::OneQ(ptm_1q_from_kraus(kraus))),
        NoiseChannel::Kraus2q { kraus } => {
            Ok(ChannelPtm::TwoQ(Box::new(ptm_2q_from_kraus(kraus))))
        }
        NoiseChannel::QuasiStatic { weights, .. } if weights.is_empty() => Ok(ChannelPtm::OneQ([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])),
        _ => Err(PrismError::IncompatibleBackend {
            backend: "Mpo".into(),
            reason: "MPO mixed-state evolution requires memoryless channels without leakage or quasi-static drift".into(),
        }),
    }
}
