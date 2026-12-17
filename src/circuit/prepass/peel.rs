//! Trailing Clifford, commuting diagonal, and Pauli noise Heisenberg peeling without cloning.

use crate::circuit::noise::{NoiseChannel, NoiseModel};
use crate::circuit::{Circuit, Instruction};
use crate::gates::{DiagEntry, Gate, is_diagonal_2x2, is_diagonal_4x4};
use crate::pauli::PauliTerm;

use super::{axis_code, circuit_supports_compaction, code_to_axis, noise_supports_compaction};

/// Result of trailing Heisenberg peeling without cloning the input circuit.
///
/// Each observable stays 1-to-1 as `(scale, terms)` because only commuting gates,
/// exact Clifford gates, and Pauli diagonal noise channels are peeled.
pub(crate) struct PeelPlan {
    pub(crate) peeled_inst: Vec<bool>,
    pub(crate) peeled_noise: Vec<Vec<bool>>,
    pub(crate) observables: Vec<(f64, Vec<PauliTerm>)>,
    pub(crate) peeled_gates: usize,
    pub(crate) peeled_noise_events: usize,
}

#[inline]
fn get_pauli_code(terms: &[PauliTerm], qubit: usize) -> u8 {
    match terms.binary_search_by_key(&qubit, |t| t.qubit) {
        Ok(i) => axis_code(terms[i].axis),
        Err(_) => 0,
    }
}

#[inline]
fn set_pauli_code(terms: &mut Vec<PauliTerm>, qubit: usize, code: u8) {
    match terms.binary_search_by_key(&qubit, |t| t.qubit) {
        Ok(i) => match code_to_axis(code) {
            Some(axis) => terms[i].axis = axis,
            None => {
                terms.remove(i);
            }
        },
        Err(i) => {
            if let Some(axis) = code_to_axis(code) {
                terms.insert(i, PauliTerm::new(qubit, axis));
            }
        }
    }
}

/// Exact Clifford Heisenberg conjugation `U^dag P U` on a sorted Pauli string.
fn conjugate_clifford(gate: &Gate, targets: &[usize], terms: &mut Vec<PauliTerm>) -> f64 {
    match gate {
        Gate::Id => 1.0,
        Gate::X => {
            let c = get_pauli_code(terms, targets[0]);
            if c == 1 || c == 3 { -1.0 } else { 1.0 }
        }
        Gate::Y => {
            let c = get_pauli_code(terms, targets[0]);
            if c == 1 || c == 2 { -1.0 } else { 1.0 }
        }
        Gate::Z => {
            let c = get_pauli_code(terms, targets[0]);
            if c == 2 || c == 3 { -1.0 } else { 1.0 }
        }
        Gate::H => {
            let q = targets[0];
            let (nc, s) = match get_pauli_code(terms, q) {
                0 => (0, 1.0),
                1 => (2, 1.0),
                2 => (1, 1.0),
                3 => (3, -1.0),
                _ => unreachable!(),
            };
            set_pauli_code(terms, q, nc);
            s
        }
        Gate::S => {
            let q = targets[0];
            let (nc, s) = match get_pauli_code(terms, q) {
                0 => (0, 1.0),
                1 => (1, 1.0),
                2 => (3, -1.0),
                3 => (2, 1.0),
                _ => unreachable!(),
            };
            set_pauli_code(terms, q, nc);
            s
        }
        Gate::Sdg => {
            let q = targets[0];
            let (nc, s) = match get_pauli_code(terms, q) {
                0 => (0, 1.0),
                1 => (1, 1.0),
                2 => (3, 1.0),
                3 => (2, -1.0),
                _ => unreachable!(),
            };
            set_pauli_code(terms, q, nc);
            s
        }
        Gate::SX => {
            let q = targets[0];
            let (nc, s) = match get_pauli_code(terms, q) {
                0 => (0, 1.0),
                1 => (3, 1.0),
                2 => (2, 1.0),
                3 => (1, -1.0),
                _ => unreachable!(),
            };
            set_pauli_code(terms, q, nc);
            s
        }
        Gate::SXdg => {
            let q = targets[0];
            let (nc, s) = match get_pauli_code(terms, q) {
                0 => (0, 1.0),
                1 => (3, -1.0),
                2 => (2, 1.0),
                3 => (1, 1.0),
                _ => unreachable!(),
            };
            set_pauli_code(terms, q, nc);
            s
        }
        Gate::Swap => {
            let (a, b) = (targets[0], targets[1]);
            let ca = get_pauli_code(terms, a);
            let cb = get_pauli_code(terms, b);
            set_pauli_code(terms, a, cb);
            set_pauli_code(terms, b, ca);
            1.0
        }
        Gate::Cx => {
            const CX_TABLE: [(u8, u8, f64); 16] = [
                (0, 0, 1.0),
                (1, 1, 1.0),
                (0, 2, 1.0),
                (1, 3, 1.0),
                (1, 0, 1.0),
                (0, 1, 1.0),
                (1, 2, 1.0),
                (0, 3, 1.0),
                (2, 2, 1.0),
                (3, 3, -1.0),
                (2, 0, 1.0),
                (3, 1, 1.0),
                (3, 2, 1.0),
                (2, 3, 1.0),
                (3, 0, 1.0),
                (2, 1, -1.0),
            ];
            let (c, t) = (targets[0], targets[1]);
            let cc = get_pauli_code(terms, c);
            let ct = get_pauli_code(terms, t);
            let (nc, nt, s) = CX_TABLE[(cc as usize) * 4 + (ct as usize)];
            set_pauli_code(terms, c, nc);
            set_pauli_code(terms, t, nt);
            s
        }
        Gate::Cz => {
            const CZ_TABLE: [(u8, u8, f64); 16] = [
                (0, 0, 1.0),
                (0, 1, 1.0),
                (1, 2, 1.0),
                (1, 3, 1.0),
                (1, 0, 1.0),
                (1, 1, 1.0),
                (0, 2, 1.0),
                (0, 3, 1.0),
                (2, 1, 1.0),
                (2, 0, 1.0),
                (3, 3, 1.0),
                (3, 2, -1.0),
                (3, 1, 1.0),
                (3, 0, 1.0),
                (2, 3, -1.0),
                (2, 2, 1.0),
            ];
            let (a, b) = (targets[0], targets[1]);
            let ca = get_pauli_code(terms, a);
            let cb = get_pauli_code(terms, b);
            let (na, nb, s) = CZ_TABLE[(ca as usize) * 4 + (cb as usize)];
            set_pauli_code(terms, a, na);
            set_pauli_code(terms, b, nb);
            s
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
        | Gate::Unitary(_) => unreachable!("conjugate_clifford called on non-Clifford gate"),
    }
}

fn gate_commutes_with_all(
    gate: &Gate,
    targets: &[usize],
    touched: &[usize],
    obs: &[(f64, Vec<PauliTerm>)],
) -> bool {
    let all_iz = |qs: &[usize]| -> bool {
        obs.iter().all(|(_, ts)| {
            qs.iter().all(|&q| {
                let c = get_pauli_code(ts, q);
                c == 0 || c == 1
            })
        })
    };
    match gate {
        Gate::Id => true,
        Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Cz
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_) => all_iz(touched),
        Gate::X | Gate::SX | Gate::SXdg | Gate::Rx(_) => {
            let q = targets[0];
            obs.iter().all(|(_, ts)| {
                let c = get_pauli_code(ts, q);
                c == 0 || c == 2
            })
        }
        Gate::Y | Gate::Ry(_) => {
            let q = targets[0];
            obs.iter().all(|(_, ts)| {
                let c = get_pauli_code(ts, q);
                c == 0 || c == 3
            })
        }
        Gate::PauliRot(data) => obs.iter().all(|(_, ts)| {
            let mut anti = 0usize;
            for (&q, &ax) in targets.iter().zip(data.axes()) {
                let pc = get_pauli_code(ts, q);
                if pc != 0 && pc != axis_code(ax) {
                    anti += 1;
                }
            }
            anti.is_multiple_of(2)
        }),
        Gate::Cu(u) => is_diagonal_2x2(u) && all_iz(touched),
        Gate::Mcu(data) => is_diagonal_2x2(data.mat()) && all_iz(touched),
        Gate::Fused(u) => is_diagonal_2x2(u) && all_iz(touched),
        Gate::Fused2q(u) => is_diagonal_4x4(u) && all_iz(touched),
        Gate::MultiFused(data) => data.all_diagonal() && all_iz(touched),
        Gate::H
        | Gate::Swap
        | Gate::Cx
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => false,
    }
}

fn is_peelable_clifford(gate: &Gate) -> bool {
    match gate {
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Swap
        | Gate::Cx
        | Gate::Cz => true,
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
        | Gate::Unitary(_) => false,
    }
}

fn collect_gate_targets(gate: &Gate, targets: &[usize], out: &mut Vec<usize>) {
    out.clear();
    out.extend_from_slice(targets);
    match gate {
        Gate::BatchPhase(data) => {
            for &(q, _) in data.phases() {
                out.push(q);
            }
        }
        Gate::BatchRzz(data) => {
            for &(a, b, _) in data.edges() {
                out.push(a);
                out.push(b);
            }
        }
        Gate::DiagonalBatch(data) => {
            for entry in data.entries() {
                match *entry {
                    DiagEntry::Phase1q { qubit, .. } => out.push(qubit),
                    DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                        out.push(q0);
                        out.push(q1);
                    }
                }
            }
        }
        Gate::MultiFused(data) => {
            for &(q, _) in data.gates() {
                out.push(q);
            }
        }
        Gate::Multi2q(data) => {
            for &(a, b, _) in data.gates() {
                out.push(a);
                out.push(b);
            }
        }
        Gate::MultiPauliRot(data) => {
            let mut support = data.support();
            while support != 0 {
                let q = support.trailing_zeros() as usize;
                support &= support - 1;
                out.push(q);
            }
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
        | Gate::Rzz(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::Fused(_)
        | Gate::Fused2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::Unitary(_) => {}
    }
}

/// Walk backward along the unblocked trailing frontier, dropping commuting gates,
/// conjugating trailing Clifford gates into `observables` (1-to-1 term count), and folding
/// trailing diagonal Pauli noise channels.
///
/// Returns `None` when nothing can be peeled or the circuit/noise carries unsupported ops.
pub(crate) fn peel_trailing(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observables: &[Vec<PauliTerm>],
) -> Option<PeelPlan> {
    if observables.is_empty()
        || !circuit_supports_compaction(circuit)
        || noise.is_some_and(|nm| !noise_supports_compaction(nm))
    {
        return None;
    }

    let n = circuit.num_qubits;
    let m = circuit.instructions.len();
    let mut blocked = vec![false; n];
    let mut obs: Vec<(f64, Vec<PauliTerm>)> = observables
        .iter()
        .map(|o| {
            let mut sorted = o.clone();
            sorted.sort_unstable_by_key(|t| t.qubit);
            (1.0, sorted)
        })
        .collect();

    let mut peeled_inst = vec![false; m];
    let mut peeled_noise: Vec<Vec<bool>> = match noise {
        Some(nm) => nm
            .after_gate
            .iter()
            .take(m)
            .map(|evs| vec![false; evs.len()])
            .collect(),
        None => Vec::new(),
    };
    let mut peeled_gates = 0usize;
    let mut peeled_noise_events = 0usize;
    let mut touched = Vec::with_capacity(8);

    let all_obs_blocked = |obs: &[(f64, Vec<PauliTerm>)], blocked: &[bool]| -> bool {
        let mut any = false;
        for (_, ts) in obs {
            for t in ts {
                any = true;
                if !blocked[t.qubit] {
                    return false;
                }
            }
        }
        any
    };

    let any_obs_touches = |obs: &[(f64, Vec<PauliTerm>)], qs: &[usize]| -> bool {
        obs.iter()
            .any(|(_, ts)| qs.iter().any(|&q| get_pauli_code(ts, q) != 0))
    };

    for idx in (0..m).rev() {
        if all_obs_blocked(&obs, &blocked) {
            break;
        }

        // Noise fires after instruction `idx`, so walking backward hits it before the gate.
        if let Some(nm) = noise
            && let Some(events) = nm.after_gate.get(idx)
        {
            for (ei, ev) in events.iter().enumerate().rev() {
                if ev.qubits.iter().any(|&q| blocked[q]) {
                    for &q in &ev.qubits {
                        blocked[q] = true;
                    }
                    continue;
                }
                if !any_obs_touches(&obs, &ev.qubits) {
                    peeled_noise[idx][ei] = true;
                    peeled_noise_events += 1;
                    continue;
                }
                let folded = match &ev.channel {
                    NoiseChannel::Pauli { px, py, pz } => {
                        let q = ev.qubits[0];
                        let sx = 1.0 - 2.0 * (py + pz);
                        let sy = 1.0 - 2.0 * (px + pz);
                        let sz = 1.0 - 2.0 * (px + py);
                        for (coeff, ts) in &mut obs {
                            match get_pauli_code(ts, q) {
                                1 => *coeff *= sz,
                                2 => *coeff *= sx,
                                3 => *coeff *= sy,
                                _ => {}
                            }
                        }
                        true
                    }
                    NoiseChannel::Depolarizing { p } => {
                        let q = ev.qubits[0];
                        let scale = 1.0 - (4.0 / 3.0) * p;
                        for (coeff, ts) in &mut obs {
                            if get_pauli_code(ts, q) != 0 {
                                *coeff *= scale;
                            }
                        }
                        true
                    }
                    NoiseChannel::PhaseDamping { gamma } => {
                        let q = ev.qubits[0];
                        let scale = (1.0 - gamma).max(0.0).sqrt();
                        for (coeff, ts) in &mut obs {
                            let c = get_pauli_code(ts, q);
                            if c == 2 || c == 3 {
                                *coeff *= scale;
                            }
                        }
                        true
                    }
                    NoiseChannel::TwoQubitDepolarizing { p } => {
                        let (a, b) = (ev.qubits[0], ev.qubits[1]);
                        let scale = 1.0 - (16.0 / 15.0) * p;
                        for (coeff, ts) in &mut obs {
                            if get_pauli_code(ts, a) != 0 || get_pauli_code(ts, b) != 0 {
                                *coeff *= scale;
                            }
                        }
                        true
                    }
                    NoiseChannel::AmplitudeDamping { .. }
                    | NoiseChannel::ThermalRelaxation { .. }
                    | NoiseChannel::Custom { .. }
                    | NoiseChannel::Kraus2q { .. }
                    | NoiseChannel::Kraus { .. }
                    | NoiseChannel::Leakage { .. }
                    | NoiseChannel::Seepage { .. }
                    | NoiseChannel::LeakageTransport { .. }
                    | NoiseChannel::QuasiStatic { .. } => false,
                };
                if folded {
                    peeled_noise[idx][ei] = true;
                    peeled_noise_events += 1;
                } else {
                    for &q in &ev.qubits {
                        blocked[q] = true;
                    }
                }
            }
        }

        match &circuit.instructions[idx] {
            Instruction::Barrier { .. } => {}
            Instruction::Reset { qubit } => {
                blocked[*qubit] = true;
            }
            Instruction::Gate { gate, targets } => {
                collect_gate_targets(gate, targets, &mut touched);
                if touched.iter().any(|&q| blocked[q]) {
                    for &q in &touched {
                        blocked[q] = true;
                    }
                    continue;
                }
                if !any_obs_touches(&obs, &touched)
                    || gate_commutes_with_all(gate, targets, &touched, &obs)
                {
                    peeled_inst[idx] = true;
                    peeled_gates += 1;
                    continue;
                }
                if is_peelable_clifford(gate) {
                    for (coeff, ts) in &mut obs {
                        *coeff *= conjugate_clifford(gate, targets, ts);
                    }
                    peeled_inst[idx] = true;
                    peeled_gates += 1;
                    continue;
                }
                for &q in &touched {
                    blocked[q] = true;
                }
            }
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => return None,
        }
    }

    if peeled_gates == 0 && peeled_noise_events == 0 {
        return None;
    }

    Some(PeelPlan {
        peeled_inst,
        peeled_noise,
        observables: obs,
        peeled_gates,
        peeled_noise_events,
    })
}
