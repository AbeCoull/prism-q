//! Wide-register behavior of the sparse basis index.
//!
//! Sparse gate kernels use a 64-bit key up to 64 qubits, a 128-bit key from 65
//! to 128 qubits, and a multi-word bitset key beyond 128 qubits.

use prism_q::backend::sparse::SparseBackend;
use prism_q::gates::Gate;
use prism_q::sim::ResolvedBackend;
use prism_q::{BackendKind, Circuit, NoiseModel, PauliObservable, PauliTerm, run_on, sim};

const WIDTH: usize = u128::BITS as usize;

// Sparse-friendly (every gate is diagonal or a permutation), entangling, and
// not Clifford, so `Auto` reaches the sparse branch rather than the stabilizer
// or Clifford+T routes. The CX chain spans the register: a fixture that gates
// only a few qubits leaves the rest as isolated singletons and runs on the
// decomposed route instead of the family under test.
fn phase_chain(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 2);
    c.add_gate(Gate::X, &[0]);
    for q in 1..n {
        c.add_gate(Gate::Cx, &[q - 1, q]);
    }
    c.add_gate(Gate::P(0.3), &[n - 1]);
    c
}

#[test]
fn sparse_runs_wider_than_128_qubits() {
    for n in [WIDTH + 1, 200, 260] {
        let mut circuit = phase_chain(n);
        circuit.add_measure(n - 1, 0);
        circuit.add_measure(n - 2, 1);
        let mut backend = SparseBackend::new(42);
        let outcome = run_on(&mut backend, &circuit)
            .unwrap_or_else(|err| panic!("wide {n}q circuit failed on sparse: {err}"));
        assert!(
            outcome.classical_bits[0],
            "the chain must carry the flip to qubit {}",
            n - 1
        );
        assert!(outcome.classical_bits[1], "and to the qubit below it");
    }
}

#[test]
fn sparse_runs_at_the_u128_boundary() {
    let mut circuit = phase_chain(WIDTH);
    circuit.add_measure(WIDTH - 1, 0);
    circuit.add_measure(WIDTH - 2, 1);
    let mut backend = SparseBackend::new(42);
    let outcome = run_on(&mut backend, &circuit).expect("a circuit at 128q must run");
    assert!(
        outcome.classical_bits[0],
        "the chain must carry the flip to qubit {}, the last u128 bit",
        WIDTH - 1
    );
    assert!(outcome.classical_bits[1], "and to the qubit below it");
}

#[test]
fn auto_routes_wide_sparse_friendly_above_128_to_sparse() {
    let circuit = phase_chain(WIDTH + 6);
    let outcome = sim::simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .run()
        .expect("auto must serve a wide sparse-friendly circuit");
    assert_eq!(outcome.metadata.backend, ResolvedBackend::Sparse);
}

#[test]
fn noisy_auto_routes_wide_sparse_friendly_above_128_to_sparse() {
    let circuit = phase_chain(WIDTH + 6);
    // The route is reached only by noise that is not Pauli-only.
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.05);
    let shots = sim::simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .noise(&noise)
        .shots(2)
        .expect("auto must serve a noisy wide sparse-friendly circuit");
    assert_eq!(shots.metadata.backend, ResolvedBackend::Sparse);
}

// Every observable terminal reduces its Pauli factors to `1 << qubit` masks.
// Each one has to reach the width rejection before that shift runs, or a debug
// build panics where the documented error belongs.
#[test]
fn wide_observable_terminals_reject_rather_than_shift() {
    let circuit = phase_chain(WIDTH + 6);
    let top = WIDTH + 5;

    let values = sim::simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(top)]]);
    assert!(values.is_err(), "expectation_values must reject");

    let observable = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(top)])]).unwrap();
    let grouped = sim::simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&observable);
    assert!(grouped.is_err(), "observable_expectation must reject");
}
