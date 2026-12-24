//! The scalar network's light cone against the statevector and the touch-only cone.

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::expectation::{
    ScalarExpectationNetwork, expectation_zero_state, plan_bounded_expectations, plan_expectations,
};
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::error::PrismError;
use crate::gates::{BatchRzzData, Gate, McuData};
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};

const EPS: f64 = 1e-10;

fn statevector_values(circuit: &Circuit, observables: &[Vec<PauliTerm>]) -> Vec<f64> {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv.pauli_expectations(observables).unwrap()
}

fn assert_every_entry_point_matches(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    label: &str,
) {
    let limits = ResolvedLimits::process_default();
    let expected = statevector_values(circuit, observables);
    let explicit = plan_expectations(circuit, observables, &limits)
        .unwrap()
        .contract(&limits)
        .unwrap();
    let bounded = plan_bounded_expectations(circuit, observables, usize::MAX, usize::MAX)
        .unwrap()
        .unwrap()
        .contract(&limits)
        .unwrap();
    for (i, observable) in observables.iter().enumerate() {
        let single = expectation_zero_state(circuit, observable, &limits).unwrap();
        for (entry, got) in [
            ("single", single),
            ("explicit", explicit[i]),
            ("bounded", bounded[i]),
        ] {
            assert!(
                (got - expected[i]).abs() < EPS,
                "{label} {entry} {observable:?}: {got} vs {}",
                expected[i]
            );
        }
    }
}

fn unitary_2x2(rng: &mut ChaCha8Rng) -> [[Complex64; 2]; 2] {
    let (a, b): (f64, f64) = (rng.random(), rng.random());
    let ry = Gate::Ry(a * 6.0).matrix_2x2();
    let phase = Complex64::from_polar(1.0, b * 6.0);
    [ry[0], [phase * ry[1][0], phase * ry[1][1]]]
}

fn random_gate(circuit: &mut Circuit, rng: &mut ChaCha8Rng) {
    let n = circuit.num_qubits;
    let a = rng.random_range(0..n);
    let b = (a + rng.random_range(1..n)) % n;
    let c = (0..n).find(|q| ![a, b].contains(q)).unwrap();
    let theta = rng.random::<f64>() * 6.0;
    let diagonal = Gate::P(theta).matrix_2x2();
    match rng.random_range(0..22) {
        0 => circuit.add_gate(Gate::H, &[a]),
        1 => circuit.add_gate(Gate::S, &[a]),
        2 => circuit.add_gate(Gate::SX, &[a]),
        3 => circuit.add_gate(Gate::T, &[a]),
        4 => circuit.add_gate(Gate::Rx(theta), &[a]),
        5 => circuit.add_gate(Gate::Ry(theta), &[a]),
        6 => circuit.add_gate(Gate::Rz(theta), &[a]),
        7 => circuit.add_gate(Gate::X, &[a]),
        8 => circuit.add_gate(Gate::Y, &[a]),
        9 => circuit.add_gate(Gate::Fused(Box::new(unitary_2x2(rng))), &[a]),
        10 | 11 => circuit.add_gate(Gate::Cx, &[a, b]),
        12 => circuit.add_gate(Gate::Cz, &[a, b]),
        13 => circuit.add_gate(Gate::Swap, &[a, b]),
        14 | 15 => circuit.add_gate(Gate::Rzz(theta), &[a, b]),
        16 => circuit.add_gate(Gate::Cu(Box::new(diagonal)), &[a, b]),
        17 => circuit.add_gate(Gate::Cu(Box::new(unitary_2x2(rng))), &[a, b]),
        18 => circuit.add_gate(Gate::Mcu(Box::new(McuData::new(diagonal, 2))), &[a, b, c]),
        19 => circuit.add_gate(
            Gate::Mcu(Box::new(McuData::new(unitary_2x2(rng), 2))),
            &[a, b, c],
        ),
        20 => circuit.add_gate(
            Gate::BatchRzz(Box::new(BatchRzzData::new(vec![
                (a, b, theta),
                (b, c, 0.4),
                (a, b, 0.9),
            ]))),
            &[a, b, c],
        ),
        _ => {
            circuit.add_pauli_rotation(theta, &[PauliTerm::x(a), PauliTerm::y(b), PauliTerm::z(c)])
        }
    }
}

#[test]
fn random_circuits_match_the_statevector_for_mixed_axes_on_shared_supports() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    for case in 0..150 {
        let mut circuit = Circuit::new(5, 0);
        for _ in 0..rng.random_range(4..22) {
            random_gate(&mut circuit, &mut rng);
        }
        let a = rng.random_range(0..5);
        let b = (a + rng.random_range(1..5)) % 5;
        let mut observables: Vec<Vec<PauliTerm>> =
            axes.map(|axis| vec![PauliTerm::new(a, axis)]).to_vec();
        for _ in 0..3 {
            let (p, q) = (axes[rng.random_range(0..3)], axes[rng.random_range(0..3)]);
            observables.push(vec![PauliTerm::new(a, p), PauliTerm::new(b, q)]);
        }
        assert_every_entry_point_matches(&circuit, &observables, &format!("case {case}"));
        let fused = crate::circuit::fusion::fuse_circuit(&circuit, true);
        assert_every_entry_point_matches(&fused, &observables, &format!("fused case {case}"));
    }
}

// A cone that kept every gate it touches would run along each Rzz layer to the ends of
// the line. Dropping the edges that commute leaves one more neighbour a side per layer.
#[test]
fn diagonal_layers_that_commute_with_zz_never_enter_the_network() {
    let zz = [PauliTerm::z(50), PauliTerm::z(51)];
    for layers in 1..=3 {
        let mut circuit = Circuit::new(100, 0);
        for q in 0..100 {
            circuit.add_gate(Gate::H, &[q]);
        }
        let qaoa = crate::circuits::qaoa_circuit(100, layers, 42);
        circuit.instructions.extend(qaoa.instructions);
        for q in 0..99 {
            circuit.add_gate(Gate::Rzz(0.3), &[q, q + 1]);
        }
        let network = ScalarExpectationNetwork::for_observable(&circuit, &zz).unwrap();
        let live = network
            .ket_legs
            .iter()
            .filter(|&&leg| leg != usize::MAX)
            .count();
        assert_eq!(live, 2 + 2 * layers, "{layers} layers");
    }
}

#[test]
fn an_observable_the_whole_circuit_commutes_with_needs_no_gate() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::Cz, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::Rzz(0.7), &[1, 3]);
    let observables = [vec![PauliTerm::z(1)], vec![PauliTerm::x(1)]];
    let network = ScalarExpectationNetwork::for_observable(&circuit, &observables[0]).unwrap();
    assert_eq!(network.tensors.len(), 3, "ket, bra and Z on qubit 1");
    assert_every_entry_point_matches(&circuit, &observables, "commuting");
}

#[test]
fn malformed_gates_return_typed_errors() {
    let limits = ResolvedLimits::process_default();
    let observable = [PauliTerm::x(0)];
    let malformed = |gate: Gate, targets: &[usize]| {
        let mut circuit = Circuit::new(2, 0);
        circuit
            .instructions
            .push(crate::circuit::Instruction::Gate {
                gate,
                targets: targets.iter().copied().collect(),
            });
        expectation_zero_state(&circuit, &observable, &limits).unwrap_err()
    };
    assert!(matches!(
        malformed(Gate::Cx, &[0]),
        PrismError::GateArity { .. }
    ));
    assert!(matches!(
        malformed(Gate::Cx, &[0, 7]),
        PrismError::InvalidQubit { index: 7, .. }
    ));
}
