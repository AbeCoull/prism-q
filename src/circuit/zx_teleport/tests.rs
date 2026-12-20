use std::f64::consts::PI;

use super::*;
use crate::circuits::clifford_t_circuit;
use crate::sim::{BackendKind, simulate};

fn add_ccx_ct(circuit: &mut Circuit, a: usize, b: usize, c: usize) {
    circuit.add_gate(Gate::H, &[c]);
    circuit.add_gate(Gate::Cx, &[b, c]);
    circuit.add_gate(Gate::Tdg, &[c]);
    circuit.add_gate(Gate::Cx, &[a, c]);
    circuit.add_gate(Gate::T, &[c]);
    circuit.add_gate(Gate::Cx, &[b, c]);
    circuit.add_gate(Gate::Tdg, &[c]);
    circuit.add_gate(Gate::Cx, &[a, c]);
    circuit.add_gate(Gate::T, &[b]);
    circuit.add_gate(Gate::T, &[c]);
    circuit.add_gate(Gate::H, &[c]);
    circuit.add_gate(Gate::Cx, &[a, b]);
    circuit.add_gate(Gate::T, &[a]);
    circuit.add_gate(Gate::Tdg, &[b]);
    circuit.add_gate(Gate::Cx, &[a, b]);
}

fn cuccaro_adder(bits: usize) -> Circuit {
    let n = 2 * bits + 2;
    let mut c = Circuit::new(n, 0);
    for i in 0..bits {
        c.add_gate(Gate::H, &[1 + 2 * i]);
        c.add_gate(Gate::H, &[2 + 2 * i]);
    }
    let maj = |c: &mut Circuit, x: usize, y: usize, z: usize| {
        c.add_gate(Gate::Cx, &[z, y]);
        c.add_gate(Gate::Cx, &[z, x]);
        add_ccx_ct(c, x, y, z);
    };
    let uma = |c: &mut Circuit, x: usize, y: usize, z: usize| {
        add_ccx_ct(c, x, y, z);
        c.add_gate(Gate::Cx, &[z, x]);
        c.add_gate(Gate::Cx, &[x, y]);
    };
    maj(&mut c, 0, 1, 2);
    for i in 1..bits {
        maj(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.add_gate(Gate::Cx, &[2 * bits, 2 * bits + 1]);
    for i in (1..bits).rev() {
        uma(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    uma(&mut c, 0, 1, 2);
    c
}

fn toffoli_v_ladder(n: usize) -> Circuit {
    let stages = (n - 2) / 2;
    let mut c = Circuit::new(n, 0);
    for q in 0..n - 1 {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..stages {
        add_ccx_ct(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.add_gate(Gate::Cx, &[2 * stages, 2 * stages + 1]);
    for i in (0..stages).rev() {
        add_ccx_ct(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c
}

fn qft_like_ct(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..n {
        c.add_gate(Gate::H, &[i]);
        for j in (i + 1)..(i + 7).min(n) {
            if (j - i) % 2 == 1 {
                c.add_gate(Gate::T, &[i]);
                c.add_gate(Gate::T, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
                c.add_gate(Gate::Tdg, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
            } else {
                c.add_gate(Gate::Tdg, &[i]);
                c.add_gate(Gate::Tdg, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
                c.add_gate(Gate::T, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
            }
        }
    }
    c
}

fn max_statevector_error_up_to_phase(orig: &Circuit, opt: &Circuit) -> f64 {
    let mut max_err = 0.0f64;
    for prep in 0..3 {
        let mut c1 = Circuit::new(orig.num_qubits, 0);
        let mut c2 = Circuit::new(opt.num_qubits, 0);
        if prep == 1 {
            for q in (0..orig.num_qubits).step_by(2) {
                c1.add_gate(Gate::X, &[q]);
                c2.add_gate(Gate::X, &[q]);
            }
        } else if prep == 2 {
            for q in 0..orig.num_qubits {
                c1.add_gate(Gate::H, &[q]);
                c2.add_gate(Gate::H, &[q]);
                if q % 3 == 0 {
                    c1.add_gate(Gate::S, &[q]);
                    c2.add_gate(Gate::S, &[q]);
                }
            }
        }
        c1.instructions.extend(orig.instructions.iter().cloned());
        c2.instructions.extend(opt.instructions.iter().cloned());

        let sv1 = simulate(&c1)
            .backend(BackendKind::Statevector)
            .seed(42)
            .state_vector()
            .unwrap();
        let sv2 = simulate(&c2)
            .backend(BackendKind::Statevector)
            .seed(42)
            .state_vector()
            .unwrap();
        let (best_i, _) = sv1
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.norm_sqr().total_cmp(&b.norm_sqr()))
            .unwrap();
        let phase = sv1[best_i] * sv2[best_i].conj() / (sv1[best_i].norm() * sv2[best_i].norm());
        for (a, b) in sv1.iter().zip(sv2.iter()) {
            max_err = max_err.max((*a - phase * (*b)).norm());
        }
    }
    max_err
}

fn deterministic_options() -> ZxTeleportOptions {
    ZxTeleportOptions::default().with_max_millis(0)
}

#[test]
fn cuccaro_adder_reduces_t_count_and_preserves_unitary() {
    let circ = cuccaro_adder(3);
    let (opt, report) = circ.zx_phase_teleport(&deterministic_options()).unwrap();
    assert_eq!(report.t_count_before, 42);
    assert_eq!(report.t_count_after, 24);
    assert_eq!(report.non_clifford_after, 24);
    assert!(report.teleports >= 9);
    assert!(!report.budget_reached);
    assert!(max_statevector_error_up_to_phase(&circ, &opt) < 1e-13);
}

#[test]
fn toffoli_v_ladder_reduces_t_count_and_preserves_unitary() {
    let circ = toffoli_v_ladder(10);
    let (opt, report) = circ.zx_phase_teleport(&deterministic_options()).unwrap();
    assert_eq!(report.t_count_before, 56);
    assert_eq!(report.t_count_after, 32);
    assert!(max_statevector_error_up_to_phase(&circ, &opt) < 1e-13);
}

#[test]
fn qft_like_ct_reduces_over_half_t_count() {
    let circ = qft_like_ct(10);
    let (opt, report) = circ.zx_phase_teleport(&deterministic_options()).unwrap();
    assert_eq!(report.t_count_before, 117);
    assert_eq!(report.t_count_after, 45);
    assert!(max_statevector_error_up_to_phase(&circ, &opt) < 1e-13);
}

#[test]
fn arbitrary_rz_rx_ry_p_rzz_preserve_unitary() {
    let mut circ = Circuit::new(5, 0);
    circ.add_gate(Gate::H, &[0]);
    circ.add_gate(Gate::P(0.31), &[0]);
    circ.add_gate(Gate::Rx(0.47), &[1]);
    circ.add_gate(Gate::Ry(FRAC_PI_2 - 0.25), &[2]);
    circ.add_gate(Gate::Rzz(0.62), &[0, 1]);
    circ.add_gate(Gate::Cx, &[1, 2]);
    circ.add_gate(Gate::Ry(0.25), &[2]);
    circ.add_gate(Gate::Cx, &[1, 2]);
    circ.add_gate(Gate::Rzz(PI - 0.62), &[0, 1]);
    circ.add_gate(Gate::Rx(FRAC_PI_2 - 0.47), &[1]);
    circ.add_gate(Gate::Swap, &[3, 4]);
    circ.add_gate(Gate::SX, &[3]);
    circ.add_gate(Gate::SXdg, &[4]);
    circ.add_gate(Gate::Y, &[0]);

    let (opt, report) = circ.zx_phase_teleport(&deterministic_options()).unwrap();
    assert!(report.non_clifford_after < report.non_clifford_before);
    assert!(max_statevector_error_up_to_phase(&circ, &opt) < 1e-13);
}

#[test]
fn preserves_terminal_measurements_and_rejects_midcircuit() {
    let mut circ = cuccaro_adder(2);
    circ.measure_all();
    let (opt, report) = circ.zx_phase_teleport(&deterministic_options()).unwrap();
    assert!(report.t_count_after < report.t_count_before);
    let m_count = opt
        .instructions
        .iter()
        .filter(|i| matches!(i, Instruction::Measure { .. }))
        .count();
    assert_eq!(m_count, circ.num_qubits);

    let mut bad = Circuit::new(2, 2);
    bad.add_gate(Gate::H, &[0]);
    bad.add_measure(0, 0);
    bad.add_gate(Gate::Cx, &[0, 1]);
    assert!(
        bad.zx_phase_teleport(&ZxTeleportOptions::default())
            .is_err()
    );
}

#[test]
fn budget_cap_halts_early_with_exact_partial_result() {
    let circ = clifford_t_circuit(10, 10, 0.3, 42);
    let opts = ZxTeleportOptions::default()
        .with_max_millis(0)
        .with_max_ops(8);
    let (opt, report) = circ.zx_phase_teleport(&opts).unwrap();
    assert!(report.budget_reached);
    assert!(report.graph_ops <= 8);
    assert!(max_statevector_error_up_to_phase(&circ, &opt) < 1e-13);
}

#[test]
fn rejects_invalid_tolerance_and_unsupported_gates() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::cphase(0.3), &[0, 1]);
    assert!(c.zx_phase_teleport(&ZxTeleportOptions::default()).is_err());

    let ok = Circuit::new(2, 0);
    assert!(
        ok.zx_phase_teleport(&ZxTeleportOptions::default().with_angle_tolerance(0.0))
            .is_err()
    );
    assert!(
        ok.zx_phase_teleport(&ZxTeleportOptions::default().with_angle_tolerance(f64::NAN))
            .is_err()
    );

    let mut nan_angle = Circuit::new(2, 0);
    nan_angle
        .instructions
        .push(crate::circuit::Instruction::Gate {
            gate: Gate::Rz(f64::NAN),
            targets: crate::circuit::SmallVec::from_slice(&[0]),
        });
    assert!(
        nan_angle
            .zx_phase_teleport(&ZxTeleportOptions::default())
            .is_err()
    );
}

#[test]
fn rzz_quarter_turn_lowers_to_clifford_only_and_edge_cap_halts() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_4), &[0, 1]);
    c.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_4), &[0, 1]);
    let (opt, report) = c.zx_phase_teleport(&ZxTeleportOptions::default()).unwrap();
    assert_eq!(report.t_count_after, 0);
    assert!(opt.is_clifford_only());
    assert!(max_statevector_error_up_to_phase(&c, &opt) < 1e-13);

    let big = clifford_t_circuit(10, 12, 0.35, 42);
    let opts = ZxTeleportOptions::default()
        .with_max_millis(0)
        .with_max_ops(2_000);
    let (bounded, brep) = zx_phase_teleport_bounded(&big, &opts, 25, 4_000).unwrap();
    assert!(brep.budget_reached);
    assert!(max_statevector_error_up_to_phase(&big, &bounded) < 1e-13);
}
