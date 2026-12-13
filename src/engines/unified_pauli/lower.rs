//! Extended gate lowering for the Pauli propagation engines: arbitrary single-control
//! `Cu` gates via ZYZ ABC decomposition and multi-control `Mcu` gates via diagonal phase
//! polynomials and recursive Barenco reduction.

use num_complex::Complex64;
use std::f64::consts::PI;

use crate::circuit::clifford_t::{eighth_turns, lower_to_pauli_forms};
use crate::circuit::{SmallVec, pauli_rotation_lowering};
use crate::gates::{Gate, IDENTITY_EPS, PauliRotData, is_diagonal_2x2};
use crate::pauli::PauliAxis;

const ZERO_EPS: f64 = 1e-12;
const MAX_MCU_CONTROLS: u8 = 6;

/// Rewrite `gate` into forms accepted by `native`, emitting each lowered instruction via
/// `emit`. Extends `lower_to_pauli_forms` with arbitrary `Cu` and small `Mcu` gates.
pub(super) fn lower_gate_for_pauli(
    gate: &Gate,
    targets: &[usize],
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) -> Result<(), String> {
    if native(gate) {
        emit(gate.clone(), targets);
        return Ok(());
    }
    match gate {
        Gate::Cu(mat) => lower_general_cu(mat, targets[0], targets[1], native, emit),
        Gate::Mcu(data) => lower_mcu(&data.mat, data.num_controls, targets, native, emit),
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
        | Gate::Rzz(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::Fused(_)
        | Gate::Fused2q(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => lower_to_pauli_forms(gate, targets, emit),
    }
}

/// Exact ZYZ Euler angles `(alpha, beta, gamma, delta)` such that
/// `mat = e^{i alpha} Rz(beta) Ry(gamma) Rz(delta)`.
fn zyz_with_global_phase(mat: &[[Complex64; 2]; 2]) -> (f64, f64, f64, f64) {
    let det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    let unphase = Complex64::from_polar(1.0, -det.arg() / 2.0);
    let a = mat[0][0] * unphase;
    let b = mat[1][0] * unphase;
    let gamma = 2.0 * b.norm().atan2(a.norm());
    let (beta, delta) = if a.norm() < ZERO_EPS {
        (2.0 * b.arg(), 0.0)
    } else if b.norm() < ZERO_EPS {
        (0.0, -2.0 * a.arg())
    } else {
        (b.arg() - a.arg(), -b.arg() - a.arg())
    };

    // Recover alpha directly from Tr(W^dag U) / 2 so branch choices in beta/delta
    // never leave a residual sign error on the control phase.
    let (s, c) = (gamma * 0.5).sin_cos();
    let e_m_bp = Complex64::from_polar(1.0, -0.5 * (beta + delta));
    let e_p_bp = e_m_bp.conj();
    let e_m_bm = Complex64::from_polar(1.0, 0.5 * (delta - beta));
    let e_p_bm = e_m_bm.conj();
    let w = [[c * e_m_bp, -s * e_m_bm], [s * e_p_bm, c * e_p_bp]];
    let overlap = w[0][0].conj() * mat[0][0]
        + w[0][1].conj() * mat[0][1]
        + w[1][0].conj() * mat[1][0]
        + w[1][1].conj() * mat[1][1];
    (overlap.arg(), beta, gamma, delta)
}

/// Principal unitary square root `V` of a 2x2 unitary `U` (`V^2 = U`), via Cayley-Hamilton
/// on the SU(2) factor `W = e^{-i alpha} U`.
fn sqrt_unitary_2x2(mat: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    let det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    let alpha = det.arg() * 0.5;
    let unphase = Complex64::from_polar(1.0, -alpha);
    let w = [
        [mat[0][0] * unphase, mat[0][1] * unphase],
        [mat[1][0] * unphase, mat[1][1] * unphase],
    ];
    let trace_half = 0.5 * (w[0][0].re + w[1][1].re);
    let phase = Complex64::from_polar(1.0, alpha * 0.5);
    if trace_half <= -1.0 + ZERO_EPS {
        let i_phase = phase * Complex64::new(0.0, 1.0);
        let z = Complex64::new(0.0, 0.0);
        return [[i_phase, z], [z, i_phase]];
    }
    let inv_norm = 1.0 / (2.0 * (1.0 + trace_half)).sqrt();
    let one = Complex64::new(1.0, 0.0);
    [
        [
            (w[0][0] + one) * inv_norm * phase,
            w[0][1] * inv_norm * phase,
        ],
        [
            w[1][0] * inv_norm * phase,
            (w[1][1] + one) * inv_norm * phase,
        ],
    ]
}

fn adjoint_2x2(mat: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [mat[0][0].conj(), mat[1][0].conj()],
        [mat[0][1].conj(), mat[1][1].conj()],
    ]
}

fn emit_rz(theta: f64, qubit: usize, emit: &mut impl FnMut(Gate, &[usize])) {
    let angle = theta.rem_euclid(2.0 * PI);
    if angle <= IDENTITY_EPS || (2.0 * PI - angle) <= IDENTITY_EPS {
        return;
    }
    match eighth_turns(theta) {
        Some(0) => {}
        Some(1) => emit(Gate::T, &[qubit]),
        Some(2) => emit(Gate::S, &[qubit]),
        Some(3) => {
            emit(Gate::S, &[qubit]);
            emit(Gate::T, &[qubit]);
        }
        Some(4) => emit(Gate::Z, &[qubit]),
        Some(5) => {
            emit(Gate::Z, &[qubit]);
            emit(Gate::T, &[qubit]);
        }
        Some(6) => emit(Gate::Sdg, &[qubit]),
        Some(_) => emit(Gate::Tdg, &[qubit]),
        None => emit(Gate::Rz(theta), &[qubit]),
    }
}

fn emit_ry(
    theta: f64,
    qubit: usize,
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) {
    let angle = theta.rem_euclid(2.0 * PI);
    if angle <= IDENTITY_EPS || (2.0 * PI - angle) <= IDENTITY_EPS {
        return;
    }
    if native(&Gate::Ry(theta)) {
        emit(Gate::Ry(theta), &[qubit]);
    } else {
        pauli_rotation_lowering(theta, &[qubit], &[PauliAxis::Y], emit);
    }
}

fn emit_z_string_rotation(
    theta: f64,
    qubits: &[usize],
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) {
    let angle = theta.rem_euclid(2.0 * PI);
    if angle <= IDENTITY_EPS || (2.0 * PI - angle) <= IDENTITY_EPS {
        return;
    }
    match qubits.len() {
        0 => {}
        1 => emit_rz(theta, qubits[0], emit),
        2 => emit(Gate::Rzz(theta), qubits),
        _ => {
            let axes: Vec<PauliAxis> = vec![PauliAxis::Z; qubits.len()];
            let gate = Gate::PauliRot(Box::new(PauliRotData {
                theta,
                axes: axes.clone(),
            }));
            if native(&gate) {
                emit(gate, qubits);
            } else {
                pauli_rotation_lowering(theta, qubits, &axes, emit);
            }
        }
    }
}

/// Emit multi-controlled phase `diag(1, ..., 1, e^{i lambda})` on `qubits` (length `m >= 1`)
/// via its exact Pauli-Z Walsh-Hadamard expansion.
fn emit_multi_controlled_phase(
    lambda: f64,
    qubits: &[usize],
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) {
    let angle = lambda.rem_euclid(2.0 * PI);
    if angle <= IDENTITY_EPS || (2.0 * PI - angle) <= IDENTITY_EPS {
        return;
    }
    let m = qubits.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        emit_rz(lambda, qubits[0], emit);
        return;
    }
    let scale = lambda / (1u64 << (m - 1)) as f64;
    let total_masks = 1usize << m;
    let mut subset: SmallVec<[usize; 8]> = SmallVec::new();
    for mask in 1..total_masks {
        subset.clear();
        for (bit, &q) in qubits.iter().enumerate() {
            if (mask >> bit) & 1 != 0 {
                subset.push(q);
            }
        }
        let sign = if (subset.len() & 1) == 1 { 1.0 } else { -1.0 };
        emit_z_string_rotation(sign * scale, &subset, native, emit);
    }
}

/// Lower any single-control 2x2 unitary `Cu(mat)` on `[control, target]`.
///
/// Diagonal and Pauli targets take the 1-CX fast path in `lower_to_pauli_forms`; all other
/// unitaries take the exact ZYZ ABC decomposition (2 CX, at most 4 rotations plus control phase).
fn lower_general_cu(
    mat: &[[Complex64; 2]; 2],
    control: usize,
    target: usize,
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) -> Result<(), String> {
    if lower_to_pauli_forms(&Gate::cu(*mat), &[control, target], emit).is_ok() {
        return Ok(());
    }
    let (alpha, beta, gamma, delta) = zyz_with_global_phase(mat);
    // Circuit order: C, Cx, B, Cx, A, P(alpha) on control.
    emit_rz(0.5 * (delta - beta), target, emit);
    emit(Gate::Cx, &[control, target]);
    emit_rz(-0.5 * (delta + beta), target, emit);
    emit_ry(-0.5 * gamma, target, native, emit);
    emit(Gate::Cx, &[control, target]);
    emit_ry(0.5 * gamma, target, native, emit);
    emit_rz(beta, target, emit);
    emit_rz(alpha, control, emit);
    Ok(())
}

/// Lower a multi-control `Mcu` gate on `targets = [c_0, ..., c_{k-1}, target]`.
fn lower_mcu(
    mat: &[[Complex64; 2]; 2],
    num_controls: u8,
    targets: &[usize],
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) -> Result<(), String> {
    let k = usize::from(num_controls);
    if targets.len() != k + 1 {
        return Err(format!(
            "gate `mcu` expects {} targets for {k} controls, got {}",
            k + 1,
            targets.len()
        ));
    }
    if num_controls > MAX_MCU_CONTROLS {
        return Err(format!(
            "gate `mcu` with {num_controls} controls exceeds Pauli lowering limit ({MAX_MCU_CONTROLS})"
        ));
    }
    if k == 0 {
        return lower_to_pauli_forms(&Gate::Fused(Box::new(*mat)), targets, emit);
    }
    if k == 1 {
        return lower_general_cu(mat, targets[0], targets[1], native, emit);
    }

    let controls = &targets[..k];
    let target = targets[k];

    if is_diagonal_2x2(mat) {
        let phi0 = mat[0][0].arg();
        let phi1 = mat[1][1].arg();
        emit_multi_controlled_phase(phi0, controls, native, emit);
        emit_multi_controlled_phase(phi1 - phi0, targets, native, emit);
        return Ok(());
    }

    if let Some((named, phase)) = Gate::recognize_matrix_up_to_phase(mat) {
        let handled = if matches!(named, Gate::X) {
            emit(Gate::H, &[target]);
            emit_multi_controlled_phase(PI, targets, native, emit);
            emit(Gate::H, &[target]);
            true
        } else if matches!(named, Gate::Y) {
            emit(Gate::Sdg, &[target]);
            emit(Gate::H, &[target]);
            emit_multi_controlled_phase(PI, targets, native, emit);
            emit(Gate::H, &[target]);
            emit(Gate::S, &[target]);
            true
        } else if matches!(named, Gate::Z) {
            emit_multi_controlled_phase(PI, targets, native, emit);
            true
        } else {
            false
        };
        if handled {
            emit_multi_controlled_phase(phase.arg(), controls, native, emit);
            return Ok(());
        }
    }

    // General non-diagonal, non-Pauli C^k U via Barenco Lemma 7.5 with V = sqrt(U).
    let v = sqrt_unitary_2x2(mat);
    let v_dag = adjoint_2x2(&v);
    let last_ctrl = controls[k - 1];
    let prefix_ctrls = &controls[..k - 1];

    lower_general_cu(&v, last_ctrl, target, native, emit)?;
    emit_mcx(controls, native, emit);
    lower_general_cu(&v_dag, last_ctrl, target, native, emit)?;
    emit_mcx(controls, native, emit);

    let mut reduced_targets: SmallVec<[usize; 8]> = SmallVec::from_slice(prefix_ctrls);
    reduced_targets.push(target);
    lower_mcu(&v, num_controls - 1, &reduced_targets, native, emit)
}

fn emit_mcx(
    ctrls_and_tgt: &[usize],
    native: fn(&Gate) -> bool,
    emit: &mut impl FnMut(Gate, &[usize]),
) {
    if ctrls_and_tgt.len() == 2 {
        emit(Gate::Cx, ctrls_and_tgt);
    } else {
        let t = *ctrls_and_tgt.last().unwrap();
        emit(Gate::H, &[t]);
        emit_multi_controlled_phase(PI, ctrls_and_tgt, native, emit);
        emit(Gate::H, &[t]);
    }
}
