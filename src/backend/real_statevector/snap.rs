//! Realness predicates and real-gate snapping for [`RealStatevectorBackend`].

use std::borrow::Cow;

use num_complex::Complex64;

use crate::circuit::{Circuit, Instruction};
use crate::gates::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Gate, McuData, Multi2qData,
    MultiFusedData, MultiPauliRotData, PauliRotData,
};
use crate::pauli::PauliAxis;

pub(crate) use crate::gates::REAL_EPS;

#[inline(always)]
pub(super) fn entry_is_real<const STRUCTURAL: bool>(z: Complex64) -> bool {
    if STRUCTURAL {
        z.im == 0.0 && z.re.is_finite()
    } else {
        z.im.abs() <= REAL_EPS
    }
}

pub(super) fn gate_is_real_impl<const STRUCTURAL: bool>(gate: &Gate) -> bool {
    match gate {
        Gate::Id | Gate::H | Gate::X | Gate::Z | Gate::Cx | Gate::Cz | Gate::Swap => true,
        Gate::Ry(theta) => !STRUCTURAL || theta.is_finite(),
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::QftBlock { .. } => false,
        Gate::Rx(theta) | Gate::Rz(theta) | Gate::Rzz(theta) => {
            !STRUCTURAL && (theta / 2.0).sin().abs() <= REAL_EPS
        }
        Gate::P(theta) => !STRUCTURAL && theta.sin().abs() <= REAL_EPS,
        Gate::Cu(m) | Gate::Fused(m) => m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::Mcu(data) => data
            .mat
            .iter()
            .flatten()
            .all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::Fused2q(m) => m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::MultiFused(data) => data
            .gates
            .iter()
            .all(|(_, m)| m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z))),
        Gate::Multi2q(data) => data
            .gates()
            .iter()
            .all(|(_, _, m)| m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z))),
        Gate::Unitary(data) => data
            .matrix()
            .iter()
            .all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::BatchPhase(data) => data
            .phases
            .iter()
            .all(|&(_, phase)| entry_is_real::<STRUCTURAL>(phase)),
        Gate::BatchRzz(data) => {
            !STRUCTURAL
                && data
                    .edges
                    .iter()
                    .all(|&(_, _, theta)| (theta / 2.0).sin().abs() <= REAL_EPS)
        }
        Gate::DiagonalBatch(data) => data.entries.iter().all(|e| match e {
            DiagEntry::Phase1q { d0, d1, .. } => {
                entry_is_real::<STRUCTURAL>(*d0) && entry_is_real::<STRUCTURAL>(*d1)
            }
            DiagEntry::Phase2q { phase, .. } => entry_is_real::<STRUCTURAL>(*phase),
            DiagEntry::Parity2q { same, diff, .. } => {
                entry_is_real::<STRUCTURAL>(*same) && entry_is_real::<STRUCTURAL>(*diff)
            }
        }),
        Gate::PauliRot(data) => {
            data.theta.is_finite()
                && (count_y_axes(&data.axes) % 2 == 1
                    || (!STRUCTURAL && (data.theta / 2.0).sin().abs() <= REAL_EPS))
        }
        Gate::MultiPauliRot(data) => data.rotations.iter().all(|&(xm, zm, theta)| {
            theta.is_finite()
                && ((xm & zm).count_ones() % 2 == 1
                    || (!STRUCTURAL && (theta / 2.0).sin().abs() <= REAL_EPS))
        }),
    }
}

/// Return true if `gate` has a real matrix in the computational basis (up to `1e-13`).
pub(crate) fn gate_is_real(gate: &Gate) -> bool {
    gate_is_real_impl::<false>(gate)
}

/// Structural real check for automatic dispatch independent of rotation angles.
/// Disqualifies `Rx`/`Rz`/`P`/`Rzz` families so parameter binding or fusion cannot turn
/// a circuit routed to the real statevector complex.
pub(crate) fn gate_is_structurally_real(gate: &Gate) -> bool {
    gate_is_real_impl::<true>(gate)
}

/// Return true if every gate in `circuit` (including inside conditionals and regions) is
/// strictly real in the computational basis.
pub(crate) fn circuit_is_real(circuit: &Circuit) -> bool {
    instructions_are_real(&circuit.instructions)
}

pub(super) fn instructions_are_real(instructions: &[Instruction]) -> bool {
    instructions.iter().all(|inst| match inst {
        Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
            gate_is_real(gate)
        }
        Instruction::Region(region) => instructions_are_real(region.body()),
        Instruction::Measure { .. }
        | Instruction::Reset { .. }
        | Instruction::Barrier { .. }
        | Instruction::Save { .. } => true,
    })
}

#[inline]
pub(super) fn real_only(z: Complex64) -> Complex64 {
    Complex64::new(z.re, 0.0)
}

#[inline]
pub(super) fn count_y_axes(axes: &[PauliAxis]) -> usize {
    axes.iter().filter(|&&a| matches!(a, PauliAxis::Y)).count()
}

#[inline]
pub(super) fn snap_half_angle(theta: f64) -> f64 {
    if (theta / 2.0).cos() < 0.0 {
        std::f64::consts::TAU
    } else {
        0.0
    }
}

#[inline]
pub(super) fn parity_sign(bits: usize) -> f64 {
    if bits.count_ones() & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

pub(super) fn zero_mat<const N: usize>(m: &[[Complex64; N]; N]) -> [[Complex64; N]; N] {
    let mut out = [[Complex64::new(0.0, 0.0); N]; N];
    for r in 0..N {
        for c in 0..N {
            out[r][c] = real_only(m[r][c]);
        }
    }
    out
}

pub(super) fn gate_needs_real_snap(gate: &Gate) -> bool {
    match gate {
        Gate::Id | Gate::H | Gate::X | Gate::Z | Gate::Ry(_) | Gate::Cx | Gate::Cz | Gate::Swap => {
            false
        }
        Gate::Rx(_) | Gate::Rz(_) | Gate::Rzz(_) | Gate::P(_) => true,
        Gate::Cu(m) | Gate::Fused(m) => m.iter().flatten().any(|z| z.im != 0.0),
        Gate::Mcu(data) => data.mat.iter().flatten().any(|z| z.im != 0.0),
        Gate::Fused2q(m) => m.iter().flatten().any(|z| z.im != 0.0),
        Gate::MultiFused(data) => data
            .gates
            .iter()
            .any(|(_, m)| m.iter().flatten().any(|z| z.im != 0.0)),
        Gate::Multi2q(data) => data
            .gates()
            .iter()
            .any(|(_, _, m)| m.iter().flatten().any(|z| z.im != 0.0)),
        Gate::Unitary(data) => data.matrix().iter().any(|z| z.im != 0.0),
        Gate::BatchPhase(data) => data.phases.iter().any(|(_, p)| p.im != 0.0),
        Gate::BatchRzz(data) => !data.edges.is_empty(),
        Gate::DiagonalBatch(data) => data.entries.iter().any(|e| match e {
            DiagEntry::Phase1q { d0, d1, .. } => d0.im != 0.0 || d1.im != 0.0,
            DiagEntry::Phase2q { phase, .. } => phase.im != 0.0,
            DiagEntry::Parity2q { same, diff, .. } => same.im != 0.0 || diff.im != 0.0,
        }),
        Gate::PauliRot(data) => {
            count_y_axes(&data.axes).is_multiple_of(2) && (data.theta / 2.0).sin() != 0.0
        }
        Gate::MultiPauliRot(data) => data.rotations.iter().any(|&(xm, zm, theta)| {
            (xm & zm).count_ones().is_multiple_of(2) && (theta / 2.0).sin() != 0.0
        }),
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::QftBlock { .. } => false,
    }
}

pub(super) fn snap_real_gate(gate: &Gate) -> Gate {
    match gate {
        Gate::P(theta) => {
            if theta.cos() < 0.0 {
                Gate::Z
            } else {
                Gate::Id
            }
        }
        Gate::Rx(theta) | Gate::Rz(theta) => {
            if (theta / 2.0).cos() < 0.0 {
                Gate::Fused(Box::new([
                    [Complex64::new(-1.0, 0.0), Complex64::new(0.0, 0.0)],
                    [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
                ]))
            } else {
                Gate::Id
            }
        }
        Gate::Rzz(theta) => {
            if (theta / 2.0).cos() < 0.0 {
                let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
                for (i, row) in m.iter_mut().enumerate() {
                    row[i] = Complex64::new(-1.0, 0.0);
                }
                Gate::Fused2q(Box::new(m))
            } else {
                Gate::Id
            }
        }
        Gate::Cu(m) => Gate::Cu(Box::new(zero_mat(m))),
        Gate::Mcu(data) => Gate::Mcu(Box::new(McuData {
            num_controls: data.num_controls,
            mat: zero_mat(&data.mat),
        })),
        Gate::Fused(m) => Gate::Fused(Box::new(zero_mat(m))),
        Gate::Fused2q(m) => Gate::Fused2q(Box::new(zero_mat(m))),
        Gate::MultiFused(data) => Gate::MultiFused(Box::new(MultiFusedData {
            gates: data
                .gates
                .iter()
                .map(|&(q, ref m)| (q, zero_mat(m)))
                .collect(),
            all_diagonal: data.all_diagonal,
        })),
        Gate::Multi2q(data) => Gate::Multi2q(Box::new(Multi2qData::new(
            data.gates()
                .iter()
                .map(|&(q0, q1, ref m)| (q0, q1, zero_mat(m)))
                .collect(),
        ))),
        Gate::Unitary(data) => {
            let real_mat: Vec<Complex64> = data.matrix().iter().map(|&z| real_only(z)).collect();
            Gate::unitary(real_mat, data.num_qubits()).unwrap_or_else(|_| gate.clone())
        }
        Gate::BatchPhase(data) => Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: data
                .phases
                .iter()
                .map(|&(q, p)| (q, real_only(p)))
                .collect(),
        })),
        Gate::BatchRzz(data) => Gate::BatchRzz(Box::new(BatchRzzData {
            edges: data
                .edges
                .iter()
                .map(|&(q0, q1, theta)| (q0, q1, snap_half_angle(theta)))
                .collect(),
        })),
        Gate::DiagonalBatch(data) => Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: data
                .entries
                .iter()
                .map(|e| match *e {
                    DiagEntry::Phase1q { qubit, d0, d1 } => DiagEntry::Phase1q {
                        qubit,
                        d0: real_only(d0),
                        d1: real_only(d1),
                    },
                    DiagEntry::Phase2q { q0, q1, phase } => DiagEntry::Phase2q {
                        q0,
                        q1,
                        phase: real_only(phase),
                    },
                    DiagEntry::Parity2q { q0, q1, same, diff } => DiagEntry::Parity2q {
                        q0,
                        q1,
                        same: real_only(same),
                        diff: real_only(diff),
                    },
                })
                .collect(),
        })),
        Gate::PauliRot(data) => {
            if count_y_axes(&data.axes).is_multiple_of(2) {
                Gate::PauliRot(Box::new(PauliRotData {
                    axes: data.axes.clone(),
                    theta: snap_half_angle(data.theta),
                }))
            } else {
                gate.clone()
            }
        }
        Gate::MultiPauliRot(data) => Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: data
                .rotations
                .iter()
                .map(|&(xm, zm, theta)| {
                    if (xm & zm).count_ones().is_multiple_of(2) {
                        (xm, zm, snap_half_angle(theta))
                    } else {
                        (xm, zm, theta)
                    }
                })
                .collect(),
        })),
        Gate::Id
        | Gate::H
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Ry(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::QftBlock { .. } => gate.clone(),
    }
}

pub(super) fn instructions_need_real_snap(instructions: &[Instruction]) -> bool {
    instructions.iter().any(|inst| match inst {
        Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
            gate_needs_real_snap(gate)
        }
        Instruction::Region(region) => instructions_need_real_snap(region.body()),
        _ => false,
    })
}

pub(super) fn snap_instructions_in_place(instructions: &mut [Instruction]) {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. }
                if gate_needs_real_snap(gate) =>
            {
                *gate = snap_real_gate(gate);
            }
            Instruction::Region(region) if instructions_need_real_snap(region.body()) => {
                let mut body = region.body().to_vec();
                snap_instructions_in_place(&mut body);
                **region = crate::circuit::GuardedRegion::new(region.condition().clone(), body);
            }
            _ => {}
        }
    }
}

/// Zero out sub-`REAL_EPS` imaginary parts before fusion so chained real gates
/// cannot drift above `REAL_EPS` during matrix multiplication.
pub(super) fn snap_real_circuit(circuit: &Circuit) -> Cow<'_, Circuit> {
    if !instructions_need_real_snap(&circuit.instructions) {
        return Cow::Borrowed(circuit);
    }
    let mut out = circuit.clone();
    snap_instructions_in_place(&mut out.instructions);
    Cow::Owned(out)
}

/// Detect a non-empty qubit bitmask `M` whose local diagonal gauge `D = prod_{q in M} S_q`
/// conjugates every gate in `circuit` into a strictly real gate while leaving `|0...0>`
/// and Z-basis measurements invariant.
pub(crate) fn detect_s_gauge_real(circuit: &Circuit) -> Option<u64> {
    let n = circuit.num_qubits;
    if n == 0 || n > 64 {
        return None;
    }
    let mut must_in = 0u64;
    let mut must_out = 0u64;
    let mut swaps: Vec<(usize, usize)> = Vec::new();
    let mut has_entangling = false;
    let mut has_non_clifford = false;

    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                if targets.len() >= 2 {
                    has_entangling = true;
                }
                match gate {
                    Gate::Id | Gate::Z | Gate::Cz => {}
                    Gate::Rx(theta) => {
                        if !theta.is_finite() {
                            return None;
                        }
                        must_in |= 1u64 << targets[0];
                        has_non_clifford = true;
                    }
                    Gate::Y => {
                        must_in |= 1u64 << targets[0];
                    }
                    Gate::H | Gate::X => {
                        must_out |= 1u64 << targets[0];
                    }
                    Gate::Ry(theta) => {
                        if !theta.is_finite() {
                            return None;
                        }
                        must_out |= 1u64 << targets[0];
                        has_non_clifford = true;
                    }
                    Gate::Cx => {
                        must_out |= 1u64 << targets[1];
                    }
                    Gate::Swap => {
                        swaps.push((targets[0], targets[1]));
                    }
                    Gate::S
                    | Gate::Sdg
                    | Gate::T
                    | Gate::Tdg
                    | Gate::SX
                    | Gate::SXdg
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
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. } => {}
            Instruction::Conditional { .. } | Instruction::Region(_) | Instruction::Save { .. } => {
                return None;
            }
        }
    }

    if !has_entangling || !has_non_clifford || must_in == 0 {
        return None;
    }
    loop {
        let prev = (must_in, must_out);
        for &(a, b) in &swaps {
            let ba = 1u64 << a;
            let bb = 1u64 << b;
            if (must_in & (ba | bb)) != 0 {
                must_in |= ba | bb;
            }
            if (must_out & (ba | bb)) != 0 {
                must_out |= ba | bb;
            }
        }
        if (must_in, must_out) == prev {
            break;
        }
    }
    if (must_in & must_out) != 0 {
        return None;
    }
    Some(must_in)
}

/// Conjugate `circuit` by `D = prod_{q in mask} S_q` (`G -> D G D^\dagger`), yielding a
/// strictly real circuit with identical computational-basis probabilities.
pub(crate) fn conjugate_circuit_by_s_gauge(circuit: &Circuit, mask: u64) -> Circuit {
    let mut out = circuit.clone();
    let neg_x = [
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
        [Complex64::new(-1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    for inst in &mut out.instructions {
        if let Instruction::Gate { gate, targets } = inst
            && let Some(&q) = targets.first()
            && q < 64
            && ((mask >> q) & 1) != 0
        {
            match *gate {
                Gate::Rx(theta) => *gate = Gate::Ry(theta),
                Gate::Y => *gate = Gate::Fused(Box::new(neg_x)),
                Gate::Id
                | Gate::X
                | Gate::Z
                | Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::T
                | Gate::Tdg
                | Gate::SX
                | Gate::SXdg
                | Gate::Ry(_)
                | Gate::Rz(_)
                | Gate::P(_)
                | Gate::Rzz(_)
                | Gate::Cx
                | Gate::Cz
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
                | Gate::Unitary(_) => {}
            }
        }
    }
    out
}

/// Conjugate a Pauli string `P` by `D = prod_{q in mask} S_q`, returning `(P', sign)` with
/// `D P D^\dagger = sign * P'` (`S X S^\dagger = Y`, `S Y S^\dagger = -X`, `S Z S^\dagger = Z`).
pub(crate) fn conjugate_pauli_by_s_gauge(
    terms: &[crate::pauli::PauliTerm],
    mask: u64,
) -> (Vec<crate::pauli::PauliTerm>, f64) {
    let mut sign = 1.0f64;
    let mapped = terms
        .iter()
        .map(|term| {
            if term.qubit < 64 && ((mask >> term.qubit) & 1) != 0 {
                match term.axis {
                    PauliAxis::X => crate::pauli::PauliTerm {
                        qubit: term.qubit,
                        axis: PauliAxis::Y,
                    },
                    PauliAxis::Y => {
                        sign = -sign;
                        crate::pauli::PauliTerm {
                            qubit: term.qubit,
                            axis: PauliAxis::X,
                        }
                    }
                    PauliAxis::Z => *term,
                }
            } else {
                *term
            }
        })
        .collect();
    (mapped, sign)
}
