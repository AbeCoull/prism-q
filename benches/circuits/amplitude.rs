use super::common::{SEED, configure_group};
use criterion::{BenchmarkId, Criterion};
use prism_q::engines::amplitude::AmplitudeEvaluator;
use prism_q::{Circuit, Gate, Instruction, circuits};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::PI;
use std::hint::black_box;

const STATES: usize = 100;

fn hadamard_layer(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit
}

/// Ends of random paths through `circuit`. Uniform bitstrings would contradict the
/// ancillas of the adder, whose walk then stops early at an amplitude of zero.
fn reachable_states(circuit: &Circuit) -> Vec<Vec<bool>> {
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

/// Random Toffoli, CNOT, X, T and CCZ gates behind a Hadamard layer, with a further
/// Hadamard every `length / branches` gates.
fn reversible(n: usize, length: usize, branches: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = hadamard_layer(n);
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
fn sparse_mixer_qaoa(n: usize, mixed: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = hadamard_layer(n);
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

/// Ripple-carry addition of two superposed registers, a Hadamard on every sum bit, and
/// the addition undone.
fn branched_adder(width: usize) -> Circuit {
    let (a, b, carry) = (0, width, 2 * width);
    let ccx = Gate::mcu(Gate::X.matrix_2x2(), 2);
    let mut add = Circuit::new(3 * width + 1, 0);
    for i in 0..width {
        add.add_gate(ccx.clone(), &[a + i, b + i, carry + i + 1]);
        add.add_gate(Gate::Cx, &[a + i, b + i]);
        add.add_gate(ccx.clone(), &[carry + i, b + i, carry + i + 1]);
        add.add_gate(Gate::Cx, &[carry + i, b + i]);
    }
    let mut circuit = Circuit::new(3 * width + 1, 0);
    for q in 0..2 * width {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit
        .instructions
        .extend(add.instructions.iter().cloned());
    for i in 0..width {
        circuit.add_gate(Gate::T, &[b + i]);
        circuit.add_gate(Gate::H, &[b + i]);
    }
    circuit
        .instructions
        .extend(add.inverse().unwrap().instructions);
    circuit
}

pub fn register(c: &mut Criterion) {
    let mut group = c.benchmark_group("amplitude");
    configure_group(&mut group);

    let rows = [
        ("reversible_b16", 64, reversible(64, 1000, 16)),
        ("reversible_b16", 100, reversible(100, 1000, 16)),
        ("adder_b33", 100, branched_adder(33)),
        ("sparse_mixer_qaoa_b12", 64, sparse_mixer_qaoa(64, 12)),
    ];
    for (name, n, circuit) in rows {
        let states = reachable_states(&circuit);
        group.bench_function(BenchmarkId::new(name, n), |b| {
            b.iter(|| {
                let evaluator = AmplitudeEvaluator::new(black_box(&circuit)).unwrap();
                black_box(evaluator.amplitudes(&states).unwrap())
            });
        });
    }

    let mut idle_qubit = Circuit::new(100, 0);
    idle_qubit.instructions = circuits::random_circuit(99, 100, SEED).instructions;
    for (name, circuit) in [
        ("refusal", circuits::random_circuit(100, 20, SEED)),
        ("refusal_idle_qubit", idle_qubit),
    ] {
        group.bench_function(BenchmarkId::new(name, 100), |b| {
            b.iter(|| black_box(AmplitudeEvaluator::new(black_box(&circuit)).unwrap_err()));
        });
    }
    group.finish();
}
