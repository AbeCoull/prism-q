mod channels;
mod early;
mod grouped;
mod prefix;

use smallvec::smallvec;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Instruction};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::sim::ShotsResult;
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};

use super::*;

fn grouped_circuit(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.3 + 0.1 * q as f64), &[q]);
        circuit.add_gate(Gate::Rx(0.2 + 0.15 * q as f64), &[q]);
    }
    circuit.measure_all();
    circuit
}

fn statevector_route(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
) -> ShotsResult {
    crate::sim::run_shots_with_noise(
        crate::sim::BackendKind::Statevector,
        circuit,
        noise,
        num_shots,
        seed,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
}

fn per_shot(circuit: &Circuit, noise: &NoiseModel, num_shots: usize, seed: u64) -> ShotsResult {
    let factory = |s: u64| -> Box<dyn Backend> { Box::new(StatevectorBackend::new(s)) };
    run_trajectories(
        factory,
        circuit,
        noise,
        num_shots,
        seed,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap()
}

fn cycled_model(circuit: &Circuit, slots: usize, channels: &[NoiseChannel]) -> NoiseModel {
    let n = circuit.num_qubits;
    let mut after_gate = vec![Vec::new(); slots];
    let mut next = 0usize;
    for (slot, events) in after_gate.iter_mut().enumerate() {
        for _ in 0..2 {
            let channel = channels[next % channels.len()].clone();
            let q = (slot + next) % n;
            let qubits = if channel.num_qubits() == 2 {
                smallvec![q, (q + 1) % n]
            } else {
                smallvec![q]
            };
            events.push(NoiseEvent { channel, qubits });
            next += 1;
        }
    }
    let mut readout = vec![None; circuit.num_classical_bits];
    readout[1] = Some(ReadoutError {
        p01: 0.05,
        p10: 0.08,
    });
    NoiseModel {
        after_gate,
        readout,
    }
}

fn push_region(circuit: &mut Circuit, body: Vec<Instruction>) {
    let condition = crate::circuit::ClassicalCondition::BitIsOne(0);
    circuit
        .instructions
        .push(crate::circuit::guarded(condition, body).unwrap());
}

fn one_gate(gate: Gate, qubit: usize) -> Instruction {
    Instruction::Gate {
        gate,
        targets: smallvec![qubit],
    }
}

fn mixed_circuit(regions: bool) -> Circuit {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Ry(0.73), &[1]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Rx(0.41), &[2]);
    circuit.add_gate(Gate::Cz, &[1, 2]);
    circuit.add_measure(0, 0);
    if regions {
        push_region(
            &mut circuit,
            vec![one_gate(Gate::X, 1), one_gate(Gate::Ry(0.2), 2)],
        );
    }
    circuit.add_gate(Gate::Cx, &[2, 0]);
    circuit.add_gate(Gate::Ry(1.1), &[0]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);
    circuit
}

fn shared_prefix(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
) -> Option<ShotsResult> {
    run_shared_prefix(
        circuit,
        noise,
        num_shots,
        seed,
        crate::sim::ResolvedBackend::Statevector,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
}

#[track_caller]
fn assert_same_records(got: &ShotsResult, want: &ShotsResult, label: &str) {
    assert_eq!(got.shots, want.shots, "{label}");
    assert_eq!(got.counts(), want.counts(), "{label}");
    assert_eq!(
        format!("{:?}", got.metadata),
        format!("{:?}", want.metadata),
        "{label}"
    );
}
