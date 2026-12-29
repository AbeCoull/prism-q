//! The `Auto` expectation and marginals terminals take the scalar tensor path
//! on a wide, shallow, unitary circuit whose bounded plan fits, and stay on
//! the statevector otherwise. Above the statevector cap the path competes with
//! MPS instead, and wins only where the MPS bond grows.

use prism_q::circuits::{
    brickwork_circuit, hardware_efficient_ansatz, qft_circuit, random_circuit,
    single_qubit_rotation_circuit,
};
use prism_q::{BackendKind, Circuit, Gate, PauliTerm, ResolvedBackend, simulate};

use crate::common::SEED;

/// [`random_circuit`] at depth 10 behind an `Ry` on qubit 0, which takes it out of
/// Clifford+T, where the Clifford register answers ahead of the tensor path.
fn generic_random(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::Ry(0.3), &[0]);
    circuit
        .instructions
        .extend(random_circuit(n, 10, SEED).instructions);
    circuit
}

fn two_local(n: usize) -> Vec<Vec<PauliTerm>> {
    (0..8)
        .map(|k| {
            let a = (k * n / 8) % n;
            let b = (a + n / 3 + 1) % n;
            vec![PauliTerm::z(a), PauliTerm::z(b)]
        })
        .collect()
}

fn z_and_adjacent_zz(n: usize) -> Vec<Vec<PauliTerm>> {
    let singles = (0..4).map(|k| vec![PauliTerm::z(k * n / 4 + n / 8)]);
    let pairs = (0..4).map(|k| {
        let a = k * n / 4 + n / 16 + k;
        vec![PauliTerm::z(a), PauliTerm::z(a + 1)]
    });
    singles.chain(pairs).collect()
}

/// Brick layers of generic two-qubit blocks (three CX with rotations between),
/// so the MPS bond grows fourfold per layer at every cut the layer crosses.
fn su4_brickwork(n: usize, depth: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    let mut angle = 0.37;
    for layer in 0..depth {
        for i in (layer % 2..n - 1).step_by(2) {
            for _ in 0..3 {
                for q in [i, i + 1] {
                    angle = (angle * 7.3 + 0.61) % std::f64::consts::TAU;
                    circuit.add_gate(Gate::Ry(angle), &[q]);
                    circuit.add_gate(Gate::Rz(angle * 0.5), &[q]);
                }
                circuit.add_gate(Gate::Cx, &[i, i + 1]);
            }
        }
    }
    circuit
}

fn auto_backend(circuit: &Circuit, observables: &[Vec<PauliTerm>]) -> ResolvedBackend {
    simulate(circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values_reported(observables)
        .unwrap()
        .metadata
        .backend
}

#[test]
fn auto_expectations_route_a_wide_shallow_circuit_to_the_tensor_path() {
    let circuit = generic_random(20);
    let observables = two_local(20);
    let auto = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);

    let dense = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    for (got, want) in auto.values.iter().zip(&dense) {
        assert!((got - want).abs() < 1e-10, "{got} vs {want}");
    }
}

#[test]
fn an_identity_term_on_the_tensor_path_reads_one() {
    let circuit = generic_random(20);
    let mut observables = two_local(20);
    observables.push(Vec::new());
    let auto = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);
    assert!((auto.values[observables.len() - 1] - 1.0).abs() < 1e-12);
}

#[test]
fn auto_marginals_route_a_wide_shallow_circuit_to_the_tensor_path() {
    let circuit = brickwork_circuit(20, 4, SEED);
    let auto = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);

    let dense = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(auto.marginals.len(), dense.marginals.len());
    for ((p0, p1), (q0, q1)) in auto.marginals.iter().zip(&dense.marginals) {
        assert!((p0 - q0).abs() < 1e-10 && (p1 - q1).abs() < 1e-10);
    }
}

#[test]
fn a_deep_circuit_stays_on_the_statevector() {
    let circuit = hardware_efficient_ansatz(20, 8, SEED);
    assert_eq!(
        auto_backend(&circuit, &two_local(20)),
        ResolvedBackend::Statevector
    );
}

#[test]
fn a_narrow_circuit_stays_on_the_statevector() {
    let circuit = generic_random(16);
    assert_eq!(
        auto_backend(&circuit, &two_local(16)),
        ResolvedBackend::Statevector
    );
}

#[test]
fn a_measured_circuit_keeps_its_marginals_off_the_tensor_path() {
    let mut circuit = random_circuit(20, 10, SEED);
    circuit.num_classical_bits = 1;
    circuit.add_measure(0, 0);
    let auto = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .marginals()
        .unwrap();
    assert_ne!(auto.metadata.backend, ResolvedBackend::TensorNetwork);
}

// Sixty-four qubits is above any host's statevector cap. Six generic brick
// layers drive the MPS bond to 64 while one Z's cone stays twelve qubits wide.
#[test]
fn above_the_cap_a_bond_heavy_chain_takes_the_tensor_path() {
    let circuit = su4_brickwork(64, 6);
    let observables = [vec![PauliTerm::z(32)], vec![PauliTerm::z(5)]];
    let plan = simulate(&circuit)
        .require_exact()
        .plan(prism_q::Query::Expectation(&observables))
        .unwrap();
    assert!(plan.would_fail.is_none());
    let auto = simulate(&circuit)
        .require_exact()
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);
    assert_eq!(plan.rule, auto.metadata.reason);

    let mps = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 256 })
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    for (got, want) in auto.values.iter().zip(&mps) {
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }
}

#[test]
fn above_the_cap_marginals_of_a_bond_heavy_chain_take_the_tensor_path() {
    let circuit = su4_brickwork(64, 6);
    let plan = simulate(&circuit)
        .require_exact()
        .plan(prism_q::Query::Marginals)
        .unwrap();
    assert!(plan.would_fail.is_none());
    let auto = simulate(&circuit)
        .require_exact()
        .backend(BackendKind::Auto)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);
    assert_eq!(plan.rule, auto.metadata.reason);
    assert_eq!(auto.marginals.len(), 64);
}

// Eight brick layers hold the MPS bond at 16 along all 256 qubits, so the MPS
// run walks the whole chain while each observable's cone stays local. An
// adjacent ZZ plans a 16384-element intermediate, which the fixed bound used
// below the cap would refuse.
#[test]
fn above_the_cap_local_observables_on_a_long_chain_take_the_tensor_path() {
    let circuit = brickwork_circuit(256, 8, SEED);
    let observables = z_and_adjacent_zz(256);
    let auto = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);

    let mps = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 256 })
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    for (got, want) in auto.values.iter().zip(&mps) {
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }
}

// Each layer past eleven on 48 qubits widens every two-local cone, and the planned
// contraction outgrows the MPS run, whose units get cheaper as the bond grows.
#[test]
fn above_the_cap_a_plan_dearer_than_mps_stays_on_mps() {
    for (depth, backend) in [
        (11, ResolvedBackend::TensorNetwork),
        (12, ResolvedBackend::Mps),
        (15, ResolvedBackend::Mps),
    ] {
        let circuit = brickwork_circuit(48, depth, SEED);
        let plan = simulate(&circuit)
            .plan(prism_q::Query::Expectation(&two_local(48)))
            .unwrap();
        assert_eq!(plan.backend, backend, "depth {depth}");
    }
}

#[test]
fn above_the_cap_a_low_bond_chain_stays_on_mps() {
    let circuit = hardware_efficient_ansatz(64, 2, SEED);
    assert_eq!(auto_backend(&circuit, &two_local(64)), ResolvedBackend::Mps);
}

// The all-to-all controlled-phase ladder pushes every observable's bounded plan past
// the peak bound, so Auto never offers a QFT to a tensor contraction, which takes
// minutes at 18 qubits.
#[test]
fn a_wide_qft_stays_on_the_statevector() {
    let mut circuit = single_qubit_rotation_circuit(20, 1, SEED);
    circuit.instructions.extend(qft_circuit(20).instructions);
    let textbook = prism_q::circuit::expand_qft_blocks(&circuit).into_owned();
    for circuit in [circuit, textbook] {
        assert_eq!(
            auto_backend(&circuit, &two_local(20)),
            ResolvedBackend::Statevector
        );
        let marginals = simulate(&circuit)
            .backend(BackendKind::Auto)
            .seed(42)
            .marginals()
            .unwrap();
        assert_eq!(marginals.metadata.backend, ResolvedBackend::Statevector);
    }
}

#[test]
fn above_the_cap_eight_layer_brickwork_switches_from_mps_at_64_to_tensor_at_128() {
    let shallow_64 = brickwork_circuit(64, 4, SEED);
    assert_eq!(
        auto_backend(&shallow_64, &z_and_adjacent_zz(64)),
        ResolvedBackend::Statevector
    );

    for n in [64, 128] {
        let circuit = brickwork_circuit(n, 8, SEED);
        let observables = z_and_adjacent_zz(n);
        let auto = simulate(&circuit)
            .backend(BackendKind::Auto)
            .seed(42)
            .expectation_values_reported(&observables)
            .unwrap();
        assert_eq!(auto.metadata.backend, ResolvedBackend::TensorNetwork);

        let mps = simulate(&circuit)
            .backend(BackendKind::Mps { max_bond_dim: 256 })
            .seed(42)
            .expectation_values(&observables)
            .unwrap();
        for (got, want) in auto.values.iter().zip(&mps) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }
}
