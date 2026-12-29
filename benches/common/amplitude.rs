//! Circuits and bitstrings shared by the amplitude benchmarks and the
//! `scrutinize_amplitude` example.

use std::f64::consts::PI;

use prism_q::{Circuit, Gate, Instruction};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub const SEED: u64 = 0xDEAD_BEEF;
pub const STATES: usize = 100;

/// `body` behind Hadamards on its first `inputs` qubits.
pub fn superposed(inputs: usize, body: &Circuit) -> Circuit {
    let mut circuit = Circuit::new(body.num_qubits, 0);
    for q in 0..inputs {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit
        .instructions
        .extend(body.instructions.iter().cloned());
    circuit
}

/// Ends of random paths through `circuit`. Uniform bitstrings would contradict the
/// ancillas of the adder, whose walk then stops early at an amplitude of zero.
pub fn reachable_states(circuit: &Circuit) -> Vec<Vec<bool>> {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut path = || {
        let mut bits = vec![false; circuit.num_qubits];
        for instruction in &circuit.instructions {
            let Instruction::Gate { gate, targets } = instruction else {
                continue;
            };
            match (gate, &targets[..]) {
                (Gate::H | Gate::Rx(_), &[q]) => bits[q] = rng.random(),
                (Gate::X, &[q]) => bits[q] = !bits[q],
                (Gate::Cx, &[c, t]) => bits[t] ^= bits[c],
                (Gate::Mcu(data), &[c0, c1, t]) if *data.mat() == Gate::X.matrix_2x2() => {
                    bits[t] ^= bits[c0] && bits[c1];
                }
                _ => {}
            }
        }
        bits
    };
    (0..STATES).map(|_| path()).collect()
}

/// Random Toffoli, CNOT, X, T and CCZ gates with a Hadamard every `length / branches`.
pub fn reversible(n: usize, length: usize, branches: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, 0);
    let every = length / branches;
    for i in 0..length {
        if i % every == every / 2 {
            circuit.add_gate(Gate::H, &[rng.random_range(0..n)]);
        }
        let first = rng.random_range(0..n);
        let stride = rng.random_range(1..n / 3);
        let q = [0, 1, 2].map(|i| (first + i * stride) % n);
        match rng.random_range(0..10) {
            0..4 => circuit.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &q),
            4..7 => circuit.add_gate(Gate::Cx, &q[..2]),
            7 => circuit.add_gate(Gate::X, &q[..1]),
            8 => circuit.add_gate(Gate::T, &q[..1]),
            _ => circuit.add_gate(Gate::mcu(Gate::Z.matrix_2x2(), 2), &q),
        }
    }
    circuit
}

/// `Rzz` on every pair, an `Rx` mixer on `mixed` qubits, then `Rzz` on every pair again.
pub fn sparse_mixer_qaoa(n: usize, mixed: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..2 {
        for a in 0..n {
            for b in a + 1..n {
                circuit.add_gate(Gate::Rzz(rng.random::<f64>() * PI), &[a, b]);
            }
        }
        if layer == 0 {
            for q in 0..mixed {
                circuit.add_gate(Gate::Rx(0.3 + 0.1 * q as f64), &[q * (n / mixed)]);
            }
        }
    }
    circuit
}

/// Ripple-carry addition of two `width`-bit registers, a T on every sum bit, a Hadamard
/// on the first `branches` of them, and the addition undone.
pub fn adder(width: usize, branches: usize) -> Circuit {
    let (a, b, carry) = (0, width, 2 * width);
    let ccx = Gate::mcu(Gate::X.matrix_2x2(), 2);
    let mut add = Circuit::new(3 * width + 1, 0);
    for i in 0..width {
        add.add_gate(ccx.clone(), &[a + i, b + i, carry + i + 1]);
        add.add_gate(Gate::Cx, &[a + i, b + i]);
        add.add_gate(ccx.clone(), &[carry + i, b + i, carry + i + 1]);
        add.add_gate(Gate::Cx, &[carry + i, b + i]);
    }
    let mut circuit = add.clone();
    for i in 0..width {
        circuit.add_gate(Gate::T, &[b + i]);
        if i < branches {
            circuit.add_gate(Gate::H, &[b + i]);
        }
    }
    circuit
        .instructions
        .extend(add.inverse().unwrap().instructions);
    circuit
}
