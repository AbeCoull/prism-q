use std::f64::consts::PI;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::AmplitudeEvaluator;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::fusion::fuse_circuit;
use crate::circuit::{Circuit, Instruction, SaveSpec};
use crate::error::{PrismError, ResourceKind};
use crate::gates::Gate;
use crate::limits::{LimitKnob, LimitSource, Limits};
use crate::pauli::{PauliAxis, PauliTerm};
use crate::test_support::assert_amps_close;

const EPS: f64 = 1e-12;

fn bits_of(index: usize, n: usize) -> Vec<bool> {
    (0..n).map(|q| index >> q & 1 == 1).collect()
}

fn statevector(circuit: &Circuit) -> Vec<Complex64> {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for instruction in &circuit.instructions {
        sv.apply(instruction).unwrap();
    }
    sv.export_statevector().unwrap()
}

#[track_caller]
fn assert_matches_statevector(circuit: &Circuit) {
    let n = circuit.num_qubits;
    let evaluator = AmplitudeEvaluator::new(circuit).unwrap();
    let states: Vec<Vec<bool>> = (0..1usize << n).map(|i| bits_of(i, n)).collect();
    let amplitudes = evaluator.amplitudes(&states).unwrap();
    assert_amps_close(&amplitudes, &statevector(circuit), EPS);
}

fn distinct(rng: &mut ChaCha8Rng, n: usize, k: usize) -> Vec<usize> {
    let mut picked = Vec::with_capacity(k);
    while picked.len() < k {
        let q = rng.random_range(0..n);
        if !picked.contains(&q) {
            picked.push(q);
        }
    }
    picked
}

fn push_random_monomial(circuit: &mut Circuit, rng: &mut ChaCha8Rng, octant_only: bool) {
    let n = circuit.num_qubits;
    let q = distinct(rng, n, 4);
    let x = Gate::X.matrix_2x2();
    let angle = rng.random::<f64>() * 4.0 * PI;
    let kinds = if octant_only { 13 } else { 18 };
    match rng.random_range(0..kinds) {
        0 => circuit.add_gate(Gate::X, &q[..1]),
        1 => circuit.add_gate(Gate::Y, &q[..1]),
        2 => circuit.add_gate(Gate::Z, &q[..1]),
        3 => circuit.add_gate(Gate::S, &q[..1]),
        4 => circuit.add_gate(Gate::Tdg, &q[..1]),
        5 => circuit.add_gate(Gate::T, &q[..1]),
        6 => circuit.add_gate(Gate::Cz, &q[..2]),
        7 => circuit.add_gate(Gate::Swap, &q[..2]),
        8 => circuit.add_gate(Gate::mcu(x, 2), &q[..3]),
        9 => circuit.add_gate(Gate::mcu(x, 3), &q[..4]),
        10 => circuit.add_gate(Gate::mcu(Gate::Z.matrix_2x2(), 2), &q[..3]),
        11 | 12 => circuit.add_gate(Gate::Cx, &q[..2]),
        13 => circuit.add_gate(Gate::Rz(angle), &q[..1]),
        14 => circuit.add_gate(Gate::P(angle), &q[..1]),
        15 => circuit.add_gate(Gate::Rzz(angle), &q[..2]),
        16 => circuit.add_gate(Gate::cphase(angle), &q[..2]),
        _ => circuit.add_gate(Gate::cu(Gate::Rz(angle).matrix_2x2()), &q[..2]),
    }
}

fn push_random_branch(circuit: &mut Circuit, rng: &mut ChaCha8Rng, octant_only: bool) {
    let q = distinct(rng, circuit.num_qubits, 3);
    let angle = rng.random::<f64>() * 4.0 * PI;
    match rng.random_range(0..if octant_only { 3 } else { 8 }) {
        0 => circuit.add_gate(Gate::H, &q[..1]),
        1 => circuit.add_gate(Gate::SX, &q[..1]),
        2 => circuit.add_gate(Gate::SXdg, &q[..1]),
        3 => circuit.add_gate(Gate::Rx(angle), &q[..1]),
        4 => circuit.add_gate(Gate::Ry(angle), &q[..1]),
        5 => circuit.add_gate(Gate::cu(Gate::H.matrix_2x2()), &q[..2]),
        6 => circuit.add_gate(Gate::mcu(Gate::Ry(angle).matrix_2x2(), 2), &q),
        _ => {
            let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
            let factors: Vec<PauliTerm> = q
                .iter()
                .map(|&qubit| PauliTerm {
                    qubit,
                    axis: axes[rng.random_range(0..3)],
                })
                .collect();
            circuit.add_pauli_rotation(angle, &factors);
        }
    }
}

fn random_circuit(n: usize, seed: u64, branches: usize, octant_only: bool) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        if rng.random::<f64>() < 0.7 {
            circuit.add_gate(Gate::H, &[q]);
        }
    }
    for _ in 0..branches {
        for _ in 0..rng.random_range(1..12) {
            push_random_monomial(&mut circuit, &mut rng, octant_only);
        }
        push_random_branch(&mut circuit, &mut rng, octant_only);
    }
    circuit
}

#[test]
fn random_circuits_match_the_statevector() {
    for seed in 0..40 {
        for (n, branches) in [(4, 14), (7, 12), (10, 8)] {
            assert_matches_statevector(&random_circuit(n, seed, branches, false));
            assert_matches_statevector(&random_circuit(n, seed, branches, true));
        }
    }
    assert_matches_statevector(&random_circuit(14, 42, 5, false));
    assert_matches_statevector(&random_circuit(14, 43, 6, true));
}

#[test]
fn fused_circuits_match_the_statevector() {
    let mut names = Vec::new();
    for seed in 0..3 {
        let circuit = random_circuit(14, seed, 5, false);
        let fused = fuse_circuit(&circuit, true);
        names.extend(fused.instructions.iter().filter_map(|inst| match inst {
            Instruction::Gate { gate, .. } => Some(gate.name()),
            _ => None,
        }));
        assert_matches_statevector(&fused);
    }
    names.sort_unstable();
    names.dedup();
    assert!(
        names.contains(&Gate::Fused2q(Default::default()).name()),
        "{names:?}"
    );
}

#[test]
fn dense_block_and_batched_gates_match_the_statevector() {
    let mut mixing = Circuit::new(3, 0);
    push_random_branch(&mut mixing, &mut ChaCha8Rng::seed_from_u64(7), false);
    for q in 0..3 {
        mixing.add_gate(Gate::Ry(0.4 + q as f64), &[q]);
        mixing.add_gate(Gate::Cx, &[q, (q + 1) % 3]);
        mixing.add_gate(Gate::Rx(0.9 - q as f64), &[q]);
    }
    let dim = 8;
    let mut dense = vec![Complex64::default(); dim * dim];
    for column in 0..dim {
        let mut prepared = Circuit::new(3, 0);
        for q in (0..3).filter(|q| column >> (2 - q) & 1 == 1) {
            prepared.add_gate(Gate::X, &[q]);
        }
        let state = statevector(&prepared.compose(&mixing).unwrap());
        for (index, amplitude) in state.into_iter().enumerate() {
            let row = (0..3).fold(0, |acc, q| acc << 1 | (index >> q & 1));
            dense[row * dim + column] = amplitude;
        }
    }

    let mut circuit = random_circuit(8, 11, 2, false);
    circuit.add_unitary(dense, &[5, 0, 3]).unwrap();
    circuit.add_gate(
        Gate::QftBlock {
            start: 1,
            num: 4,
            inverse: true,
            swaps: true,
            big_endian: false,
        },
        &[1, 2, 3, 4],
    );
    circuit.add_gate(Gate::X, &[6]);
    circuit
        .add_unitary(mixing_permutation(), &[7, 2, 6])
        .unwrap();
    assert_matches_statevector(&circuit);
}

/// Cyclic shift of three qubits with a phase on every row.
fn mixing_permutation() -> Vec<Complex64> {
    let mut matrix = vec![Complex64::default(); 64];
    for row in 0..8 {
        matrix[row * 8 + (row + 3) % 8] = Complex64::from_polar(1.0, 0.3 * row as f64);
    }
    matrix
}

/// `circuit` with qubit `q` moved to `wires[q]` of an `n`-qubit register.
fn spread(circuit: &Circuit, wires: &[usize], n: usize) -> Circuit {
    let mut wide = Circuit::new(n, 0);
    for instruction in &circuit.instructions {
        if let Instruction::Gate { gate, targets } = instruction {
            let targets: Vec<usize> = targets.iter().map(|&q| wires[q]).collect();
            wide.add_gate(gate.clone(), &targets);
        }
    }
    wide
}

#[test]
fn registers_past_one_word_match_the_packed_circuit() {
    for (n, wires) in [
        (100, [0, 31, 62, 63, 64, 65, 98, 99]),
        (200, [1, 63, 64, 127, 128, 129, 191, 199]),
    ] {
        for seed in 0..12 {
            let packed = random_circuit(wires.len(), seed, 12, seed % 2 == 0);
            let mut wide = spread(&packed, &wires, n);
            let idle: Vec<usize> = (0..n).filter(|q| !wires.contains(q)).collect();
            for (i, &q) in idle.iter().enumerate() {
                wide.add_gate(Gate::Cx, &[wires[i % wires.len()], q]);
            }
            let states: Vec<Vec<bool>> = (0..1 << wires.len())
                .map(|index: usize| {
                    let mut bits = vec![false; n];
                    for (i, &q) in wires.iter().enumerate() {
                        bits[q] = index >> i & 1 == 1;
                    }
                    for (i, &q) in idle.iter().enumerate() {
                        bits[q] = bits[wires[i % wires.len()]];
                    }
                    bits
                })
                .collect();
            let evaluator = AmplitudeEvaluator::new(&wide).unwrap();
            let amplitudes = evaluator.amplitudes(&states).unwrap();
            assert_amps_close(&amplitudes, &statevector(&packed), EPS);

            let mut unreachable = states[1].clone();
            unreachable[idle[0]] = !unreachable[idle[0]];
            assert_eq!(
                evaluator.amplitude(&unreachable).unwrap(),
                Complex64::default()
            );
        }
    }
}

#[test]
fn a_leading_layer_on_product_qubits_adds_no_rays() {
    let mut circuit = Circuit::new(100, 0);
    for q in 0..100 {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_gate(Gate::Ry(0.1 * q as f64), &[q]);
    }
    for q in 0..99 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    assert_eq!(
        AmplitudeEvaluator::new(&circuit).unwrap().log2_ray_bound(),
        0
    );
}

#[test]
fn layers_over_the_same_qubits_do_not_multiply_rays() {
    let k = 7;
    let mut circuit = Circuit::new(2 * k, 0);
    let ccx = Gate::mcu(Gate::X.matrix_2x2(), 2);
    for q in 0..k {
        circuit.add_gate(Gate::H, &[q]);
    }
    for _ in 0..6 {
        for q in 0..k - 1 {
            circuit.add_gate(ccx.clone(), &[q, q + 1, k + q]);
        }
        circuit.add_gate(Gate::Cz, &[k, 2 * k - 2]);
        for q in (0..k - 1).rev() {
            circuit.add_gate(ccx.clone(), &[q, q + 1, k + q]);
        }
        for q in 0..k {
            circuit.add_gate(Gate::H, &[q]);
        }
    }
    let evaluator = AmplitudeEvaluator::new(&circuit).unwrap();
    assert_eq!(evaluator.log2_ray_bound(), k);
    assert_matches_statevector(&circuit);
}

/// Add two superposed `width`-bit registers, put a Hadamard on every sum bit, and undo
/// the addition.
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
    let undo = add.inverse().unwrap();
    circuit.instructions.extend(undo.instructions);
    circuit
}

#[test]
fn splits_wait_for_the_gates_they_block() {
    assert_matches_statevector(&branched_adder(4));
    let evaluator = AmplitudeEvaluator::new(&branched_adder(60)).unwrap();
    assert!(
        evaluator.log2_ray_bound() <= 4,
        "{}",
        evaluator.log2_ray_bound()
    );
}

#[test]
fn a_backlog_past_the_scheduling_window_matches_the_statevector() {
    let n = 11;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for _ in 0..2 {
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.2 + q as f64), &[q]);
        }
        for _ in 0..25 {
            for a in 0..n {
                for b in a + 1..n {
                    circuit.add_gate(Gate::Rzz(rng.random::<f64>() * PI), &[a, b]);
                }
            }
        }
    }
    assert_matches_statevector(&circuit);
}

#[test]
fn a_fourier_block_on_a_product_state_matches_the_statevector() {
    let n = 10;
    for flags in 0..8 {
        let mut circuit = Circuit::new(n, 0);
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.3 + 0.2 * q as f64), &[q]);
        }
        circuit.add_gate(
            Gate::QftBlock {
                start: 0,
                num: n as u8,
                inverse: flags & 1 == 1,
                swaps: flags & 2 == 2,
                big_endian: flags & 4 == 4,
            },
            &(0..n).collect::<Vec<_>>(),
        );
        assert_matches_statevector(&circuit);
        circuit.add_gate(Gate::Cx, &[0, 7]);
        circuit.add_gate(Gate::H, &[3]);
        assert_matches_statevector(&circuit);
    }
}

fn mixing_circuit(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..10 {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.3 + (q * layer) as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

#[test]
fn a_mixing_circuit_is_refused_with_the_limit_that_admits_it() {
    let error = AmplitudeEvaluator::new(&mixing_circuit(70)).unwrap_err();
    let PrismError::ResourceLimit(limit) = &error else {
        panic!("{error}");
    };
    assert_eq!(limit.knob, Some(LimitKnob::AmplitudeBranches));
    assert_eq!(limit.resource, ResourceKind::Entries);
    assert_eq!((limit.required, limit.limit), (1 << 21, 1 << 20));
    assert!(error.to_string().contains("max_amplitude_branches"));

    let small = mixing_circuit(8);
    let tight = Limits::new().max_amplitude_branches(7);
    let error = AmplitudeEvaluator::with_limits(&small, &tight).unwrap_err();
    assert!(
        matches!(&error, PrismError::ResourceLimit(l) if l.limit_source == LimitSource::Request),
        "{error}"
    );
    let enough = Limits::new().max_amplitude_branches(8);
    assert!(AmplitudeEvaluator::with_limits(&small, &enough).is_ok());
    assert_matches_statevector(&small);
}

#[test]
fn a_circuit_that_is_not_unitary_is_rejected_by_name() {
    let base = || {
        let mut circuit = Circuit::new(2, 1);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::Cx, &[0, 1]);
        circuit
    };
    let mut measured = base();
    measured.add_measure(0, 0);
    let mut reset = base();
    reset.add_reset(1);
    let mut conditional = base();
    conditional.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec::smallvec![0],
    });
    let mut saved = base();
    saved.add_save(SaveSpec::StateVector, "mid");
    for (circuit, what) in [
        (measured, "a measurement"),
        (reset, "a reset"),
        (conditional, "classical control"),
        (saved, "a save point"),
    ] {
        let error = AmplitudeEvaluator::new(&circuit).unwrap_err();
        assert!(
            matches!(&error, PrismError::IncompatibleBackend { reason, .. } if reason.contains(what)),
            "{error}"
        );
    }
}

#[test]
fn a_trailing_phase_gate_off_the_register_is_rejected() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::Rz(0.3),
        targets: smallvec::smallvec![2],
    });
    assert!(AmplitudeEvaluator::new(&circuit).is_err());
}

#[test]
fn a_bitstring_of_the_wrong_width_is_rejected() {
    let evaluator = AmplitudeEvaluator::new(&Circuit::new(3, 0)).unwrap();
    assert!(evaluator.amplitude(&[false; 2]).is_err());
    assert!(
        evaluator
            .amplitudes(&[vec![false; 3], vec![false; 4]])
            .is_err()
    );
    assert_eq!(evaluator.amplitude(&[false; 3]).unwrap().re, 1.0);
}
