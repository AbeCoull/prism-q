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
const PAULI_1Q: [[[Complex64; 2]; 2]; 4] = [
    [[ONE, ZERO], [ZERO, ONE]],
    [[ZERO, ONE], [ONE, ZERO]],
    [[ZERO, NEG_I], [I, ZERO]],
    [[ONE, ZERO], [ZERO, NEG_ONE]],
];

/// Exact 4x4 identity PTM.
pub(super) const IDENTITY_PTM_1Q: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Exact 16x16 identity PTM.
pub(super) fn identity_ptm_2q() -> [[f64; 16]; 16] {
    let mut r = [[0.0; 16]; 16];
    for (i, row) in r.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    r
}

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

fn compose_1q_ptm(after: &[[f64; 4]; 4], before: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += after[i][k] * before[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

fn compose_2q_ptm(after: &[[f64; 16]; 16], before: &[[f64; 16]; 16]) -> [[f64; 16]; 16] {
    let mut out = [[0.0; 16]; 16];
    for i in 0..16 {
        for k in 0..16 {
            let a = after[i][k];
            if a == 0.0 {
                continue;
            }
            for j in 0..16 {
                out[i][j] += a * before[k][j];
            }
        }
    }
    out
}

fn unsupported_channel_error() -> PrismError {
    PrismError::IncompatibleBackend {
        backend: "Mpo".into(),
        reason: "MPO mixed-state evolution requires memoryless channels without leakage or quasi-static drift".into(),
    }
}

/// Left-multiply a 4x4 PTM `dst` by a 1-qubit [`NoiseChannel`] (`dst <- R_ch * dst`).
#[allow(clippy::needless_range_loop)]
pub(super) fn fold_1q_channel_into_1q_ptm(
    dst: &mut [[f64; 4]; 4],
    channel: &NoiseChannel,
) -> Result<()> {
    if let Some(AnalyticalPauliChannel::Local1q { lambda, z_shift }) =
        analytical_pauli_channel(channel)
    {
        for c in 0..4 {
            dst[1][c] *= lambda[0];
            dst[2][c] *= lambda[1];
            dst[3][c] = z_shift * dst[0][c] + lambda[2] * dst[3][c];
        }
        return Ok(());
    }
    match channel {
        NoiseChannel::Custom { kraus } => {
            let r = ptm_1q_from_kraus(kraus);
            *dst = compose_1q_ptm(&r, dst);
            Ok(())
        }
        NoiseChannel::QuasiStatic { weights, .. } if weights.is_empty() => Ok(()),
        _ => Err(unsupported_channel_error()),
    }
}

/// Left-multiply a 16x16 PTM `dst` by a 1-qubit [`NoiseChannel`] acting on the first
/// (`!on_second`, MSB) or second (`on_second`, LSB) qubit.
#[allow(clippy::needless_range_loop)]
pub(super) fn fold_1q_channel_into_2q_ptm(
    dst: &mut [[f64; 16]; 16],
    channel: &NoiseChannel,
    on_second: bool,
) -> Result<()> {
    if let Some(AnalyticalPauliChannel::Local1q { lambda, z_shift }) =
        analytical_pauli_channel(channel)
    {
        if !on_second {
            for p1 in 0..4 {
                for c in 0..16 {
                    dst[4 + p1][c] *= lambda[0];
                    dst[8 + p1][c] *= lambda[1];
                    dst[12 + p1][c] = z_shift * dst[p1][c] + lambda[2] * dst[12 + p1][c];
                }
            }
        } else {
            for p0 in 0..4 {
                let base = p0 * 4;
                for c in 0..16 {
                    dst[base + 1][c] *= lambda[0];
                    dst[base + 2][c] *= lambda[1];
                    dst[base + 3][c] = z_shift * dst[base][c] + lambda[2] * dst[base + 3][c];
                }
            }
        }
        return Ok(());
    }
    match channel {
        NoiseChannel::Custom { kraus } => {
            let r = ptm_1q_from_kraus(kraus);
            if !on_second {
                for p1 in 0..4 {
                    for c in 0..16 {
                        let v = [dst[p1][c], dst[4 + p1][c], dst[8 + p1][c], dst[12 + p1][c]];
                        for p0p in 0..4 {
                            dst[p0p * 4 + p1][c] = r[p0p][0] * v[0]
                                + r[p0p][1] * v[1]
                                + r[p0p][2] * v[2]
                                + r[p0p][3] * v[3];
                        }
                    }
                }
            } else {
                for p0 in 0..4 {
                    let base = p0 * 4;
                    for c in 0..16 {
                        let v = [
                            dst[base][c],
                            dst[base + 1][c],
                            dst[base + 2][c],
                            dst[base + 3][c],
                        ];
                        for p1p in 0..4 {
                            dst[base + p1p][c] = r[p1p][0] * v[0]
                                + r[p1p][1] * v[1]
                                + r[p1p][2] * v[2]
                                + r[p1p][3] * v[3];
                        }
                    }
                }
            }
            Ok(())
        }
        NoiseChannel::QuasiStatic { weights, .. } if weights.is_empty() => Ok(()),
        _ => Err(unsupported_channel_error()),
    }
}

/// Left-multiply a 16x16 PTM `dst` by a 2-qubit [`NoiseChannel`], permuting the channel's
/// qubits when `swapped` is true.
pub(super) fn fold_2q_channel_into_2q_ptm(
    dst: &mut [[f64; 16]; 16],
    channel: &NoiseChannel,
    swapped: bool,
) -> Result<()> {
    if let Some(AnalyticalPauliChannel::Depolarizing2q { lambda }) =
        analytical_pauli_channel(channel)
    {
        for row in &mut dst[1..16] {
            for val in row.iter_mut() {
                *val *= lambda;
            }
        }
        return Ok(());
    }
    match channel {
        NoiseChannel::Kraus2q { kraus } => {
            let mut r = ptm_2q_from_kraus(kraus);
            if swapped {
                r = permute_ptm_2q_qubits(&r);
            }
            *dst = compose_2q_ptm(&r, dst);
            Ok(())
        }
        _ => Err(unsupported_channel_error()),
    }
}

/// Build the 4x4 PTM for a 1-qubit [`NoiseChannel`] without heap allocation.
pub(super) fn channel_ptm_1q(channel: &NoiseChannel) -> Result<[[f64; 4]; 4]> {
    let mut r = IDENTITY_PTM_1Q;
    fold_1q_channel_into_1q_ptm(&mut r, channel)?;
    Ok(r)
}

/// Build the 16x16 PTM for a 2-qubit [`NoiseChannel`] without heap allocation.
pub(super) fn channel_ptm_2q(channel: &NoiseChannel) -> Result<[[f64; 16]; 16]> {
    let mut r = identity_ptm_2q();
    fold_2q_channel_into_2q_ptm(&mut r, channel, false)?;
    Ok(r)
}
