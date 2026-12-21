use super::*;

pub(super) fn unfused_state(circuit: &Circuit) -> Vec<Complex64> {
    let stripped = circuit.without_measurements();
    let mut backend = StatevectorBackend::new(SEED);
    backend
        .init(stripped.num_qubits, stripped.num_classical_bits)
        .unwrap();
    for instruction in &stripped.instructions {
        backend.apply(instruction).unwrap();
    }
    backend.export_statevector().unwrap()
}

pub(super) fn unfused_probs(circuit: &Circuit) -> Vec<f64> {
    unfused_state(circuit)
        .iter()
        .map(|a| a.norm_sqr())
        .collect()
}

pub(super) fn pauli_value(state: &[Complex64], observable: &[PauliTerm]) -> f64 {
    let (mut flip, mut sign, mut num_y) = (0usize, 0usize, 0u32);
    for term in observable {
        let bit = 1usize << term.qubit;
        match term.axis {
            crate::sim::unified_pauli::PauliAxis::X => flip |= bit,
            crate::sim::unified_pauli::PauliAxis::Y => {
                flip |= bit;
                sign |= bit;
                num_y += 1;
            }
            crate::sim::unified_pauli::PauliAxis::Z => sign |= bit,
        }
    }
    let phase = Complex64::i().powu(num_y);
    let mut acc = Complex64::new(0.0, 0.0);
    for (j, amp) in state.iter().enumerate() {
        let parity = if (j & sign).count_ones() % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        acc += state[j ^ flip].conj() * phase * parity * amp;
    }
    acc.re
}

pub(super) fn marginals_of(probs: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; 2 * n];
    for (j, p) in probs.iter().enumerate() {
        for q in 0..n {
            out[2 * q + ((j >> q) & 1)] += p;
        }
    }
    out
}

pub(super) fn flatten(pairs: &[(f64, f64)]) -> Vec<f64> {
    pairs.iter().flat_map(|&(a, b)| [a, b]).collect()
}

pub(super) fn count_index(key: &[u64]) -> usize {
    key.first().copied().unwrap_or(0) as usize
}

/// Counts against an exact distribution over the classical register: no outcome
/// of probability zero, and every bin within six standard deviations.
pub(super) fn assert_counts_follow(
    label: &str,
    counts: &HashMap<Vec<u64>, u64>,
    probs: &[f64],
    shots: usize,
) {
    let mut binned = vec![0u64; probs.len()];
    for (key, &count) in counts {
        let index = count_index(key);
        assert!(
            index < probs.len(),
            "{label}: outcome {index} outside the register"
        );
        assert!(
            probs[index] > 1e-12,
            "{label}: drew outcome {index} of probability zero"
        );
        binned[index] += count;
    }
    assert_eq!(
        binned.iter().sum::<u64>(),
        shots as u64,
        "{label}: shot total"
    );
    for (index, (&count, &p)) in binned.iter().zip(probs).enumerate() {
        let mean = shots as f64 * p;
        let bound = 6.0 * (mean * (1.0 - p)).sqrt() + 2.0;
        assert!(
            (count as f64 - mean).abs() <= bound,
            "{label}: outcome {index} drawn {count} times, expected {mean:.1}"
        );
    }
}

pub(super) fn shot_counts(shots: &ShotsResult) -> HashMap<Vec<u64>, u64> {
    shots.counts()
}

pub(super) fn measure_all(circuit: &Circuit) -> Circuit {
    let mut measured = circuit.clone();
    measured.num_classical_bits = circuit.num_qubits;
    for q in 0..circuit.num_qubits {
        measured.add_measure(q, q);
    }
    measured
}

/// Two brick layers of rotations and CX on a connected register.
pub(super) fn dense(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..2 {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.31 + 0.17 * (q + layer) as f64), &[q]);
            circuit.add_gate(Gate::Rz(0.23 + 0.11 * q as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

pub(super) fn clifford(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::S, &[1]);
    circuit.add_gate(Gate::H, &[n - 1]);
    circuit.add_gate(Gate::Cz, &[0, n - 1]);
    circuit
}

/// `H T H` on the first `t` qubits, then a CX chain over all `n`.
pub(super) fn clifford_t(n: usize, t: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..t {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit
}

pub(super) fn single_qubit_rotations(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.4 + 0.2 * q as f64), &[q]);
    }
    circuit
}

pub(super) fn observables(n: usize) -> Vec<Vec<PauliTerm>> {
    vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(n - 1)],
        vec![PauliTerm::y(0), PauliTerm::y(2)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
    ]
}

pub(super) fn run_probs(circuit: &Circuit, kind: BackendKind) -> (Vec<f64>, RunMetadata) {
    let outcome = simulate(circuit).backend(kind).seed(SEED).run().unwrap();
    (outcome.probabilities.unwrap().to_vec(), outcome.metadata)
}

pub(super) fn noise_on_every_gate(circuit: &Circuit, channel: NoiseChannel) -> NoiseModel {
    let after_gate = circuit
        .instructions
        .iter()
        .map(|inst| match inst {
            Instruction::Gate { targets, .. } => targets
                .iter()
                .map(|&q| NoiseEvent {
                    channel: channel.clone(),
                    qubits: crate::circuit::smallvec![q],
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    NoiseModel {
        after_gate,
        readout: vec![None; circuit.num_classical_bits],
    }
}

pub(super) fn dm_probs(circuit: &Circuit, noise: &NoiseModel) -> Vec<f64> {
    simulate(circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(noise)
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec()
}
