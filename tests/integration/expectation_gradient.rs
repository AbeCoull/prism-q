//! Gradient correctness: the adjoint entry points validated against central
//! finite differences and a hand-rolled parameter-shift rule, and the shipped
//! parameter-shift path validated against the adjoint, at the fixed test seed.

use crate::common;

use common::{SEED, shift_slot};
use num_complex::Complex64;
use prism_q::circuits;
use prism_q::sim::gradient::{run_expectation_gradient, run_expectation_gradient_shift};
use prism_q::sim::run_expectation_values;
use prism_q::{
    BackendKind, Circuit, ExpectationGradient, Gate, Instruction, Parameters, PauliObservable,
    PauliTerm, PreparedCircuit, simulate,
};

/// Weighted expectation value `Σ c_k ⟨P_k⟩` from the forward API.
fn expval(circuit: &Circuit, hamiltonian: &PauliObservable) -> f64 {
    let observables: Vec<Vec<PauliTerm>> =
        hamiltonian.terms().iter().map(|(_, p)| p.clone()).collect();
    let per_term = run_expectation_values(circuit, &observables, SEED).unwrap();
    hamiltonian
        .terms()
        .iter()
        .zip(per_term)
        .map(|((c, _), v)| c * v)
        .sum()
}

/// Central finite-difference gradient of `⟨H⟩` for one slot.
fn finite_diff(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    slot: usize,
) -> f64 {
    let eps = 1e-5;
    let plus = expval(&shift_slot(circuit, params, slot, eps), hamiltonian);
    let minus = expval(&shift_slot(circuit, params, slot, -eps), hamiltonian);
    (plus - minus) / (2.0 * eps)
}

/// Parameter-shift gradient of `⟨H⟩` for one slot. Valid for Rx/Ry/Rz/Rzz/P
/// (generator eigenvalue gap 1, shift π/2, coefficient 1/2).
fn param_shift(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    slot: usize,
) -> f64 {
    let s = std::f64::consts::FRAC_PI_2;
    let plus = expval(&shift_slot(circuit, params, slot, s), hamiltonian);
    let minus = expval(&shift_slot(circuit, params, slot, -s), hamiltonian);
    (plus - minus) / 2.0
}

#[test]
fn single_rx_matches_analytic() {
    let theta = 0.6;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(0, 0);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert!((g.value - theta.cos()).abs() < 1e-12);
    assert!((g.gradient[0] - (-theta.sin())).abs() < 1e-9);
    assert!((g.gradient[0] - finite_diff(&c, &obs, &params, 0)).abs() < 1e-6);
    assert!((g.gradient[0] - param_shift(&c, &obs, &params, 0)).abs() < 1e-9);
}

#[test]
fn hea_multiterm_hamiltonian_all_params() {
    let c = circuits::hardware_efficient_ansatz(4, 2, SEED);
    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.7, vec![PauliTerm::x(0)]),
        (0.5, vec![PauliTerm::y(2)]),
        (-0.3, vec![PauliTerm::z(3)]),
    ])
    .unwrap();

    let g = simulate(&c)
        .seed(SEED)
        .expectation_gradient(&obs, &params)
        .unwrap();

    assert!((g.value - expval(&c, &obs)).abs() < 1e-10);
    assert_eq!(g.gradient.len(), params.num_slots());
    for slot in 0..params.num_slots() {
        let fd = finite_diff(&c, &obs, &params, slot);
        let ps = param_shift(&c, &obs, &params, slot);
        assert!(
            (g.gradient[slot] - fd).abs() < 1e-6,
            "slot {slot}: adjoint {} vs finite-diff {fd}",
            g.gradient[slot]
        );
        assert!(
            (g.gradient[slot] - ps).abs() < 1e-9,
            "slot {slot}: adjoint {} vs param-shift {ps}",
            g.gradient[slot]
        );
    }
}

#[test]
fn qaoa_layer_rzz_and_rx() {
    let c = circuits::qaoa_circuit(6, 1, SEED);
    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (1.0, vec![PauliTerm::z(2), PauliTerm::z(3)]),
        (0.4, vec![PauliTerm::x(5)]),
    ])
    .unwrap();

    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert!((g.value - expval(&c, &obs)).abs() < 1e-10);
    for slot in 0..params.num_slots() {
        let fd = finite_diff(&c, &obs, &params, slot);
        assert!(
            (g.gradient[slot] - fd).abs() < 1e-6,
            "slot {slot}: adjoint {} vs finite-diff {fd}",
            g.gradient[slot]
        );
    }
}

#[test]
fn value_matches_forward_expectation() {
    let c = circuits::hardware_efficient_ansatz(5, 3, SEED);
    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.2, vec![PauliTerm::z(0)]),
        (-0.5, vec![PauliTerm::x(1), PauliTerm::x(2)]),
    ])
    .unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert!((g.value - expval(&c, &obs)).abs() < 1e-10);
}

#[test]
fn builder_records_and_differentiates() {
    use prism_q::CircuitBuilder;
    let theta = 0.9;
    let mut b = CircuitBuilder::new(2);
    b.h(0).rz(theta, 0).param(0).cx(0, 1).ry(0.4, 1).param(1);
    let (circuit, params) = b.build_parametric();

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0), PauliTerm::z(1)])]).unwrap();
    let g = run_expectation_gradient(&circuit, &obs, &params, SEED).unwrap();
    assert_eq!(g.gradient.len(), 2);
    for slot in 0..2 {
        let fd = finite_diff(&circuit, &obs, &params, slot);
        assert!((g.gradient[slot] - fd).abs() < 1e-6);
    }
}

#[test]
fn builder_shared_slot_accumulates() {
    use prism_q::CircuitBuilder;
    // Two Rx gates on separate qubits sharing slot 0 via the builder marker.
    let theta = 0.4;
    let mut b = CircuitBuilder::new(2);
    b.rx(theta, 0).param(0).rx(theta, 1).param(0);
    let (circuit, params) = b.build_parametric();
    assert_eq!(params.num_slots(), 1);

    let obs =
        PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)]), (1.0, vec![PauliTerm::z(1)])])
            .unwrap();
    let g = run_expectation_gradient(&circuit, &obs, &params, SEED).unwrap();
    assert!((g.gradient[0] - (-2.0 * theta.sin())).abs() < 1e-9);
    assert!((g.gradient[0] - finite_diff(&circuit, &obs, &params, 0)).abs() < 1e-6);
}

#[test]
#[should_panic(expected = "gate carrying an angle")]
fn param_on_gate_without_an_angle_panics() {
    use prism_q::CircuitBuilder;
    CircuitBuilder::new(1).h(0).param(0);
}

#[test]
fn out_of_cone_gate_has_zero_gradient() {
    // Observable Z0; an Rx on qubit 2 has no path to qubit 0, so its gradient
    // is exactly zero (light-cone skip), while the in-cone Rx on qubit 0 is
    // -sin(theta).
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::Rx(0.5), &[0]);
    c.add_gate(Gate::Rx(0.7), &[2]);
    let mut params = Parameters::new(2);
    params.link(0, 0);
    params.link(1, 1);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert!((g.gradient[0] - (-0.5f64.sin())).abs() < 1e-9);
    assert_eq!(g.gradient[1], 0.0);
    assert!((g.gradient[1] - finite_diff(&c, &obs, &params, 1)).abs() < 1e-6);
}

#[test]
fn nontrainable_prefix_is_skipped_correctly() {
    // A fixed entangling prefix (H, CX, CX) precedes the trainable ansatz. The
    // backward sweep must stop at the earliest trainable gate; the gradient
    // still matches finite differences.
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Ry(0.6), &[0]);
    c.add_gate(Gate::Rz(0.4), &[1]);
    c.add_gate(Gate::Rx(0.9), &[2]);
    let mut params = Parameters::new(3);
    params.link(3, 0);
    params.link(4, 1);
    params.link(5, 2);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(2)]),
        (0.5, vec![PauliTerm::x(1)]),
    ])
    .unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    for slot in 0..3 {
        let fd = finite_diff(&c, &obs, &params, slot);
        assert!(
            (g.gradient[slot] - fd).abs() < 1e-6,
            "slot {slot}: adjoint {} vs finite-diff {fd}",
            g.gradient[slot]
        );
    }
}

#[test]
fn out_of_cone_gates_inside_the_sweep_are_dropped_exactly() {
    // Observable Z0 + 0.5 Z1. The Ry on qubit 2 and the Rx on qubit 3 sit
    // between in-cone trainable gates in program order and the H/CX prefix is
    // only partly in the cone, so the adjoint drops gates mid-circuit as well
    // as at the front. Parameter shift is exact and walks the whole circuit.
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rx(0.3), &[0]);
    c.add_gate(Gate::Ry(0.8), &[2]);
    c.add_gate(Gate::Rzz(0.5), &[0, 1]);
    c.add_gate(Gate::Rx(1.1), &[3]);
    c.add_gate(Gate::Cx, &[1, 0]);
    c.add_gate(Gate::Rz(0.7), &[0]);
    let params = Parameters::all_rotations(&c);
    let obs =
        PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)]), (0.5, vec![PauliTerm::z(1)])])
            .unwrap();

    let cone = prism_q::engines::unified_pauli::inverse_light_cone(
        &c,
        &[PauliTerm::z(0), PauliTerm::z(1)],
    );
    assert_eq!(
        cone,
        [
            true, false, false, true, true, false, true, false, true, true
        ]
    );

    let adjoint = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    let shift = run_expectation_gradient_shift(&c, &obs, &params, SEED).unwrap();
    assert!((adjoint.value - shift.value).abs() < 1e-10);
    for (slot, (got, want)) in adjoint.gradient.iter().zip(&shift.gradient).enumerate() {
        assert!(
            (got - want).abs() < 1e-10,
            "slot {slot}: adjoint {got} vs shift {want}"
        );
    }
}

#[test]
fn shift_matches_adjoint_on_statevector() {
    let c = circuits::hardware_efficient_ansatz(4, 2, SEED);
    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.7, vec![PauliTerm::x(0)]),
        (0.5, vec![PauliTerm::y(2)]),
        (-0.3, vec![PauliTerm::z(3)]),
    ])
    .unwrap();

    let adjoint = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    let shift = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_gradient_shift(&obs, &params)
        .unwrap();

    assert!((shift.value - adjoint.value).abs() < 1e-12);
    assert_eq!(shift.gradient.len(), params.num_slots());
    for slot in 0..params.num_slots() {
        assert!(
            (shift.gradient[slot] - adjoint.gradient[slot]).abs() < 1e-9,
            "slot {slot}: shift {} vs adjoint {}",
            shift.gradient[slot],
            adjoint.gradient[slot]
        );
    }
}

#[test]
fn shift_matches_adjoint_on_phase_and_rzz() {
    // P(theta) = e^{i theta/2} Rz(theta) and the scalar cancels in <H>, so P
    // takes the same pi/2 shift as the rotations despite its {0, 1} generator
    // eigenvalues.
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::P(0.9), &[0]);
    c.add_gate(Gate::Rzz(0.4), &[0, 1]);
    let mut params = Parameters::new(2);
    params.link(2, 0);
    params.link(3, 1);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::x(0)]),
        (0.6, vec![PauliTerm::y(0), PauliTerm::x(1)]),
    ])
    .unwrap();
    let adjoint = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    let shift = run_expectation_gradient_shift(&c, &obs, &params, SEED).unwrap();
    for slot in 0..2 {
        assert!(
            (shift.gradient[slot] - adjoint.gradient[slot]).abs() < 1e-9,
            "slot {slot}: shift {} vs adjoint {}",
            shift.gradient[slot],
            adjoint.gradient[slot]
        );
    }
}

#[test]
fn shift_accumulates_a_shared_slot() {
    // Two Rx on one qubit bound to a single slot: <Z> = cos(2 theta), so the
    // shared gradient is -2 sin(2 theta). Each bound gate must be shifted on
    // its own; shifting both at once gives zero here.
    let theta = 0.35;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(theta), &[0]);
    c.add_gate(Gate::Rx(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(0, 0);
    params.link(1, 0);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let shift = run_expectation_gradient_shift(&c, &obs, &params, SEED).unwrap();
    assert_eq!(shift.gradient.len(), 1);
    assert!((shift.gradient[0] - (-2.0 * (2.0 * theta).sin())).abs() < 1e-9);

    let adjoint = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert!((shift.gradient[0] - adjoint.gradient[0]).abs() < 1e-12);
}

#[test]
fn shift_differentiates_a_circuit_holding_a_qft_block() {
    // The adjoint rejects QftBlock outright; parameter shift differentiates
    // through it because it only ever calls the forward observable path.
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::Rx(0.4), &[0]);
    c.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 3,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &[0, 1, 2],
    );
    let mut params = Parameters::new(1);
    params.link(0, 0);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(2)])]).unwrap();
    assert!(run_expectation_gradient(&c, &obs, &params, SEED).is_err());

    let shift = run_expectation_gradient_shift(&c, &obs, &params, SEED).unwrap();
    assert!((shift.gradient[0] - finite_diff(&c, &obs, &params, 0)).abs() < 1e-6);
}

#[test]
fn shift_differentiates_from_a_start_state() {
    // Parameter shift runs forward from the supplied start state. Starting from
    // |1> on q0, Rx(theta) gives <Z0> = -cos(theta), so the gradient is
    // sin(theta).
    let theta = 0.8;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(0, 0);

    let start = [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)];
    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let g = simulate(&c)
        .initial_state(&start)
        .seed(SEED)
        .expectation_gradient_shift(&obs, &params)
        .unwrap();

    assert!((g.value - (-theta.cos())).abs() < 1e-12);
    assert!((g.gradient[0] - theta.sin()).abs() < 1e-9);
}

#[test]
fn shift_runs_on_the_tensor_network() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rx(0.3), &[0]);
    let mut params = Parameters::new(1);
    params.link(2, 0);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let tn = simulate(&c)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .expectation_gradient_shift(&obs, &params)
        .unwrap();
    let routed = run_expectation_gradient_shift(&c, &obs, &params, SEED).unwrap();

    assert!((tn.value - routed.value).abs() < 1e-12);
    assert!((tn.gradient[0] - routed.gradient[0]).abs() < 1e-9);
}

// One Trotter step over every letter and weight the constructor can produce:
// weight-1 X/Y/Z and ZZ lower to named rotations at insert, the rest stay
// native. Slot order follows circuit order.
fn trotter_fixture() -> Circuit {
    let mut c = Circuit::new(4, 0);
    for q in 0..4 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_pauli_rotation(0.31, &[PauliTerm::x(0)]);
    c.add_pauli_rotation(0.24, &[PauliTerm::y(1)]);
    c.add_pauli_rotation(0.47, &[PauliTerm::z(2)]);
    c.add_pauli_rotation(0.19, &[PauliTerm::z(0), PauliTerm::z(1)]);
    c.add_pauli_rotation(0.53, &[PauliTerm::x(1), PauliTerm::y(2)]);
    c.add_pauli_rotation(0.37, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(3)]);
    c.add_pauli_rotation(0.29, &[PauliTerm::y(0), PauliTerm::y(1), PauliTerm::y(3)]);
    c.add_pauli_rotation(0.41, &[PauliTerm::z(1), PauliTerm::z(2), PauliTerm::z(3)]);
    c
}

fn trotter_observable() -> PauliObservable {
    PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.7, vec![PauliTerm::x(2)]),
        (-0.4, vec![PauliTerm::y(1), PauliTerm::z(3)]),
    ])
    .unwrap()
}

#[test]
fn pauli_rotation_gradients_match_finite_differences() {
    let c = trotter_fixture();
    let params = Parameters::all_rotations(&c);
    assert_eq!(
        params.num_slots(),
        8,
        "one slot per rotation, native or not"
    );

    let obs = trotter_observable();
    let adjoint = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    let shift = run_expectation_gradient_shift(&c, &obs, &params, SEED).unwrap();

    assert!((adjoint.value - expval(&c, &obs)).abs() < 1e-10);
    for slot in 0..params.num_slots() {
        let fd = finite_diff(&c, &obs, &params, slot);
        assert!(
            (adjoint.gradient[slot] - fd).abs() < 1e-6,
            "slot {slot}: adjoint {} vs finite-diff {fd}",
            adjoint.gradient[slot]
        );
        assert!(
            (shift.gradient[slot] - adjoint.gradient[slot]).abs() < 1e-9,
            "slot {slot}: shift {} vs adjoint {}",
            shift.gradient[slot],
            adjoint.gradient[slot]
        );
    }
}

// The lowered forms keep the gradients they had before the native variant
// became differentiable: the constructor recognizes these strings at insert,
// so nothing routes them through the new path.
#[test]
fn recognized_lowerings_still_differentiate_as_named_rotations() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_pauli_rotation(0.31, &[PauliTerm::x(0)]);
    c.add_pauli_rotation(0.24, &[PauliTerm::y(1)]);
    c.add_pauli_rotation(0.47, &[PauliTerm::z(0)]);
    c.add_pauli_rotation(0.19, &[PauliTerm::z(0), PauliTerm::z(1)]);

    let kinds: Vec<&str> = c.instructions[1..]
        .iter()
        .map(|inst| match inst {
            Instruction::Gate { gate, .. } => gate.name(),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(kinds, ["rx", "ry", "rz", "rzz"]);

    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.6, vec![PauliTerm::x(1)]),
    ])
    .unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    for slot in 0..params.num_slots() {
        let fd = finite_diff(&c, &obs, &params, slot);
        assert!((g.gradient[slot] - fd).abs() < 1e-6, "slot {slot}");
    }
}

// The native gate is what carries the gradient, not a lowering that happens to
// agree: the linked instruction is a `PauliRot` at differentiation time, and the
// ladder expansion (a separate circuit, whose slot links its `Rz`) reproduces it.
#[test]
fn the_native_gate_carries_the_gradient() {
    let mut native = Circuit::new(3, 0);
    native.add_gate(Gate::H, &[0]);
    native.add_gate(Gate::Cx, &[0, 1]);
    native.add_pauli_rotation(0.63, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)]);
    let params = Parameters::all_rotations(&native);
    assert_eq!(params.num_slots(), 1);
    assert!(matches!(
        native.instructions[params.links()[0].instruction],
        Instruction::Gate {
            gate: Gate::PauliRot(_),
            ..
        }
    ));

    let ladder = prism_q::circuit::expand_pauli_rotations(&native).into_owned();
    let ladder_params = Parameters::all_rotations(&ladder);
    assert_eq!(ladder_params.num_slots(), 1);
    assert!(matches!(
        ladder.instructions[ladder_params.links()[0].instruction],
        Instruction::Gate {
            gate: Gate::Rz(_),
            ..
        }
    ));

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(2)]),
        (0.5, vec![PauliTerm::x(1)]),
    ])
    .unwrap();
    let g = run_expectation_gradient(&native, &obs, &params, SEED).unwrap();
    let lowered = run_expectation_gradient(&ladder, &obs, &ladder_params, SEED).unwrap();
    assert!((g.value - lowered.value).abs() < 1e-12);
    assert!((g.gradient[0] - lowered.gradient[0]).abs() < 1e-12);
    assert!((g.gradient[0] - finite_diff(&native, &obs, &params, 0)).abs() < 1e-6);
}

// `CZ` maps `X Y` to `-Y X`. Twelve qubits is where symmetry tapering starts.
#[test]
fn observable_pulled_through_cz_keeps_its_sign() {
    let theta = 0.7;
    let mut circuit = Circuit::new(12, 0);
    circuit.add_pauli_rotation(
        theta,
        &[
            PauliTerm::x(2),
            PauliTerm::z(4),
            PauliTerm::y(5),
            PauliTerm::y(9),
        ],
    );
    circuit.add_gate(Gate::Cx, &[9, 6]);
    circuit.add_gate(Gate::H, &[4]);
    circuit.add_gate(Gate::Cz, &[5, 4]);
    circuit.add_gate(Gate::Cx, &[4, 5]);
    let mut params = Parameters::new(1);
    params.link(0, 0);
    let mut obs = PauliObservable::new();
    obs.add_term(
        1.0,
        vec![
            PauliTerm::x(2),
            PauliTerm::y(4),
            PauliTerm::y(6),
            PauliTerm::y(9),
        ],
    )
    .unwrap();

    for kind in [BackendKind::Auto, BackendKind::Statevector] {
        let mean = simulate(&circuit)
            .backend(kind.clone())
            .seed(SEED)
            .observable_expectation(&obs)
            .unwrap()
            .mean;
        assert!((mean - theta.sin()).abs() < 1e-12, "{kind:?} value {mean}");
    }
    let grad = run_expectation_gradient(&circuit, &obs, &params, SEED).unwrap();
    assert!((grad.value - theta.sin()).abs() < 1e-12, "{}", grad.value);
    assert!(
        (grad.gradient[0] - theta.cos()).abs() < 1e-12,
        "{}",
        grad.gradient[0]
    );
}

#[test]
fn out_of_range_link_is_rejected() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(0.3), &[0]);
    let mut params = Parameters::new(1);
    params.link(5, 0);
    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    assert!(run_expectation_gradient(&c, &obs, &params, SEED).is_err());
}

// The observable reduction masks with `1 << qubit`, which wraps past the index
// width, so the cap has to reject before the reduction runs.
#[test]
fn wide_adjoint_gradient_rejects_before_reducing_the_observable() {
    let n = 70;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.2), &[q]);
    }
    let params = Parameters::all_rotations(&circuit);
    let hamiltonian = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(n - 1)])]).unwrap();
    assert!(run_expectation_gradient(&circuit, &hamiltonian, &params, SEED).is_err());
}

/// Assert the adjoint gradient against the exact parameter-shift rule, slot by
/// slot.
fn assert_matches_shift(circuit: &Circuit, obs: &PauliObservable, params: &Parameters) {
    let adjoint = run_expectation_gradient(circuit, obs, params, SEED).unwrap();
    let shift = run_expectation_gradient_shift(circuit, obs, params, SEED).unwrap();
    assert!((adjoint.value - shift.value).abs() < 1e-10);
    for (slot, (got, want)) in adjoint.gradient.iter().zip(&shift.gradient).enumerate() {
        assert!(
            (got - want).abs() < 1e-10,
            "slot {slot}: adjoint {got} vs shift {want}"
        );
    }
}

#[test]
fn commuting_runs_split_by_anticommuting_generators_match_shift() {
    // Rx layer, CX ladder, Rzz layer, Rz layer holding one Ry. The Rzz and Rz
    // generators are all Z type and merge into one run; the Ry anticommutes
    // with the Rz on its own qubit and cuts that run in two; the CX ladder is
    // not trainable and cuts again.
    let n = 6;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Rx(0.2 + 0.05 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Rzz(0.31 + 0.07 * q as f64), &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rz(0.4 + 0.11 * q as f64), &[q]);
        if q == 2 {
            c.add_gate(Gate::Ry(0.83), &[q]);
        }
    }
    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.6, vec![PauliTerm::x(2)]),
        (-0.4, vec![PauliTerm::y(3), PauliTerm::z(4)]),
        (0.25, vec![PauliTerm::x(5)]),
    ])
    .unwrap();

    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn two_layer_qaoa_matches_shift() {
    let c = circuits::qaoa_circuit(8, 2, SEED);
    let params = Parameters::all_rotations(&c);
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.8, vec![PauliTerm::z(3), PauliTerm::z(4)]),
        (-0.5, vec![PauliTerm::x(6)]),
        (0.3, vec![PauliTerm::y(2), PauliTerm::y(7)]),
    ])
    .unwrap();

    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn mixed_weight_pauli_rotations_match_shift() {
    // X0Y1 commutes with Y0X1 and the two weight-4 strings commute with each
    // other, so those pair into runs; X1Y2 anticommutes with Y0X1X2X3 and
    // splits the sweep there.
    let mut c = Circuit::new(4, 0);
    for q in 0..4 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_pauli_rotation(0.31, &[PauliTerm::x(0), PauliTerm::y(1)]);
    c.add_pauli_rotation(0.23, &[PauliTerm::y(0), PauliTerm::x(1)]);
    c.add_pauli_rotation(
        0.17,
        &[
            PauliTerm::x(0),
            PauliTerm::x(1),
            PauliTerm::y(2),
            PauliTerm::x(3),
        ],
    );
    c.add_pauli_rotation(
        0.41,
        &[
            PauliTerm::y(0),
            PauliTerm::x(1),
            PauliTerm::x(2),
            PauliTerm::x(3),
        ],
    );
    c.add_pauli_rotation(0.29, &[PauliTerm::x(1), PauliTerm::y(2)]);
    let params = Parameters::all_rotations(&c);
    assert_eq!(params.num_slots(), 5);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.7, vec![PauliTerm::x(2)]),
        (-0.4, vec![PauliTerm::y(1), PauliTerm::z(3)]),
    ])
    .unwrap();

    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn an_untrainable_gate_inside_a_run_splits_it() {
    // The Rz layer would batch as one run, but the untrainable Ry on qubit 1
    // sits inside it and anticommutes with the Rz on that qubit, so the sweep
    // has to break there and still apply the Ry inverse to both states.
    let mut c = Circuit::new(4, 0);
    for q in 0..4 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Rz(0.3), &[0]);
    c.add_gate(Gate::Rz(0.7), &[1]);
    c.add_gate(Gate::Ry(0.55), &[1]);
    c.add_gate(Gate::Rz(0.9), &[2]);
    c.add_gate(Gate::Rz(1.2), &[3]);

    let mut params = Parameters::new(4);
    for (slot, instruction) in [4usize, 5, 7, 8].into_iter().enumerate() {
        params.link(instruction, slot);
    }
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::x(0), PauliTerm::x(1)]),
        (0.5, vec![PauliTerm::y(1)]),
        (-0.6, vec![PauliTerm::x(2), PauliTerm::x(3)]),
    ])
    .unwrap();

    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn a_phase_gate_shares_a_run_with_a_rotation_of_the_other_mask_family() {
    // Z0 is diagonal and Y1 is not, so the run's sandwiches split across both
    // accumulator families and the interleave has to put them back in order.
    let (a, b) = (0.73, 1.24);
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Ry(a), &[1]);
    c.add_gate(Gate::P(b), &[0]);
    let params = Parameters::all_rotations(&c);
    let obs =
        PauliObservable::from_terms([(1.0, vec![PauliTerm::x(0)]), (0.5, vec![PauliTerm::y(1)])])
            .unwrap();

    assert_matches_shift(&c, &obs, &params);
}

/// A layered fixture reaching every fusion floor: a single-qubit run that
/// fuses, a CX ladder that absorbs it, three trainable rotations buried inside
/// fusable neighbours, then an Rzz layer and a phase layer.
fn fusion_ladder(n: usize) -> (Circuit, Parameters, PauliObservable) {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::T, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut params = Parameters::new(3);
    for (slot, q) in [0usize, n / 2, n - 1].into_iter().enumerate() {
        c.add_gate(Gate::Sdg, &[q]);
        c.add_gate(Gate::Ry(0.37 + 0.19 * slot as f64), &[q]);
        params.link(c.instructions.len() - 1, slot);
        c.add_gate(Gate::S, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Rzz(0.17 + 0.01 * q as f64), &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::P(0.11 + 0.02 * q as f64), &[q]);
    }

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.6, vec![PauliTerm::x(n / 2)]),
        (-0.4, vec![PauliTerm::y(n - 1)]),
    ])
    .unwrap();
    (c, params, obs)
}

#[test]
fn every_fusion_floor_width_matches_shift() {
    // 9 qubits sits below the first floor, then the single-qubit, two-qubit,
    // tiled, diagonal-batch and post-phase-batch floors in turn. Each trainable
    // Ry sits between an Sdg and an S, so the forward pass folds it into a
    // neighbour while the sweep keeps reading it on its own.
    for n in [9usize, 10, 12, 14, 16, 18] {
        let (c, params, obs) = fusion_ladder(n);
        assert_matches_shift(&c, &obs, &params);
    }
}

#[test]
fn a_fusable_untrainable_prefix_matches_shift() {
    // Every trainable gate sits in the last layer, so the sweep stops at the
    // head of that layer and the whole prefix reaches the forward pass fused
    // without the sweep ever inverting it.
    let n = 14;
    let mut c = Circuit::new(n, 0);
    for _ in 0..3 {
        for q in 0..n {
            c.add_gate(Gate::H, &[q]);
            c.add_gate(Gate::T, &[q]);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut params = Parameters::new(2);
    for (slot, q) in [0usize, n - 1].into_iter().enumerate() {
        c.add_gate(Gate::Rx(0.41 + 0.13 * slot as f64), &[q]);
        params.link(c.instructions.len() - 1, slot);
    }

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0)]),
        (0.5, vec![PauliTerm::x(n - 1)]),
    ])
    .unwrap();
    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn trainable_pauli_rotations_absorbed_into_a_fused_2q_match_shift() {
    // A weight-2 PauliRot anchors a two-qubit fusion, so the pending 1q gates
    // on its targets fold into a Fused2q together with the rotation itself and
    // it leaves the forward stream entirely. The sweep goes on reading it from
    // the circuit as written.
    let n = 12;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::T, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..3 {
        c.add_gate(Gate::Rz(0.21 + 0.07 * q as f64), &[q]);
    }
    c.add_pauli_rotation(0.31, &[PauliTerm::x(0), PauliTerm::y(1)]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_pauli_rotation(0.47, &[PauliTerm::x(1), PauliTerm::y(2)]);

    let pauli_rots = |instructions: &[Instruction]| {
        instructions
            .iter()
            .filter(|inst| {
                matches!(
                    inst,
                    Instruction::Gate {
                        gate: Gate::PauliRot(_),
                        ..
                    }
                )
            })
            .count()
    };
    let fused = prism_q::circuit::fusion::fuse_circuit(&c, true);
    assert!(
        pauli_rots(&fused.instructions) < pauli_rots(&c.instructions),
        "a trainable rotation has to be absorbed for the test to cover anything"
    );

    let params = Parameters::all_rotations(&c);
    assert_eq!(params.num_slots(), 5);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.6, vec![PauliTerm::x(2)]),
    ])
    .unwrap();
    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn a_rotation_the_recognizer_could_swallow_still_carries_its_gradient() {
    // Rx(1e-5) is a run of one and its matrix is 1e-5 per entry from the
    // identity. Were the pass to delete it, the forward pass would land a state
    // the sweep then inverts a gate out of that was never applied, and the
    // gradient would come back zero instead of -sin(1e-5). The H and T on qubit
    // 1 are what make the pass rebuild the stream at all.
    let theta = 1e-5;
    let mut c = Circuit::new(12, 0);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rx(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(3, 0);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    assert_matches_shift(&c, &obs, &params);

    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert!((g.gradient[0] + theta.sin()).abs() < 1e-12);
}

#[test]
fn commuting_runs_at_a_fusing_width_match_shift() {
    // The run splits the narrow fixture covers, at a width where the forward
    // pass reorders and batches: the Rzz and Rz generators merge into one run,
    // the Ry on qubit 2 cuts it, and the CX ladder cuts again.
    let n = 14;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Rx(0.2 + 0.05 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Rzz(0.31 + 0.07 * q as f64), &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rz(0.4 + 0.11 * q as f64), &[q]);
        if q == 2 {
            c.add_gate(Gate::Ry(0.83), &[q]);
        }
    }
    let params = Parameters::all_rotations(&c);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.6, vec![PauliTerm::x(2)]),
        (-0.4, vec![PauliTerm::y(3), PauliTerm::z(4)]),
        (0.25, vec![PauliTerm::x(n - 1)]),
    ])
    .unwrap();
    assert_matches_shift(&c, &obs, &params);
}

#[test]
fn a_pruned_cone_still_fuses_what_is_left() {
    // No gate crosses the two halves and the observable touches the lower one,
    // so the cone drops the upper half and the forward pass fuses the
    // subcircuit that survives rather than the circuit as written. The two
    // trainable rotations in the upper half carry an exactly zero gradient.
    let n = 14;
    let half = n / 2;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::T, &[q]);
    }
    for q in 0..half - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in half..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut params = Parameters::new(4);
    for (slot, q) in [0usize, half - 1, half, n - 1].into_iter().enumerate() {
        c.add_gate(Gate::Ry(0.29 + 0.13 * slot as f64), &[q]);
        params.link(c.instructions.len() - 1, slot);
    }

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.5, vec![PauliTerm::x(half - 1)]),
    ])
    .unwrap();
    assert_matches_shift(&c, &obs, &params);

    let g = run_expectation_gradient(&c, &obs, &params, SEED).unwrap();
    assert_eq!(g.gradient[2], 0.0);
    assert_eq!(g.gradient[3], 0.0);
}

fn prepared_fixture(n: usize) -> (Circuit, Parameters, PauliObservable, Vec<Vec<f64>>) {
    let template = circuits::hardware_efficient_ansatz(n, 2, SEED);
    let mut params = Parameters::new(5);
    for (k, link) in Parameters::all_rotations(&template)
        .links()
        .iter()
        .enumerate()
    {
        params.link(link.instruction, k % 5);
    }
    let hamiltonian = PauliObservable::from_terms(
        (0..n - 1)
            .map(|q| {
                (
                    0.5 + 0.1 * q as f64,
                    vec![PauliTerm::z(q), PauliTerm::z(q + 1)],
                )
            })
            .chain([
                (0.7, vec![PauliTerm::x(1)]),
                (-0.4, vec![PauliTerm::y(0), PauliTerm::x(n - 1)]),
            ]),
    )
    .unwrap();
    let points = (0..4)
        .map(|p| (0..5).map(|k| 0.3 + 0.41 * (p * 5 + k) as f64).collect())
        .collect();
    (template, params, hamiltonian, points)
}

fn assert_gradients_close(label: &str, got: &ExpectationGradient, want: &ExpectationGradient) {
    assert!((got.value - want.value).abs() < 1e-10, "{label} value");
    assert_eq!(got.gradient.len(), want.gradient.len(), "{label} length");
    for (slot, (g, w)) in got.gradient.iter().zip(&want.gradient).enumerate() {
        assert!((g - w).abs() < 1e-10, "{label} slot {slot}: {g} vs {w}");
    }
}

// Twelve qubits replays a fused stream; six sits below the fusion floor.
#[test]
fn prepared_gradients_match_the_bound_circuit() {
    for n in [6, 12] {
        let (template, params, hamiltonian, points) = prepared_fixture(n);
        let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        assert!(prepared.reuses_fusion_plan());
        for (p, values) in points.iter().enumerate() {
            let bound = params.bind(&template, values).unwrap();
            let adjoint = prepared
                .expectation_gradient(values, &hamiltonian, SEED)
                .unwrap();
            let want = run_expectation_gradient(&bound, &hamiltonian, &params, SEED).unwrap();
            assert_gradients_close(&format!("{n}q point {p} adjoint"), &adjoint, &want);
            let shift = prepared
                .expectation_gradient_shift(values, &hamiltonian, SEED)
                .unwrap();
            let want = run_expectation_gradient_shift(&bound, &hamiltonian, &params, SEED).unwrap();
            assert_gradients_close(&format!("{n}q point {p} shift"), &shift, &want);
        }
    }
}

#[test]
fn prepared_gradient_batches_match_single_calls() {
    for n in [6, 12, 16] {
        let (template, params, hamiltonian, points) = prepared_fixture(n);
        let mut prepared = PreparedCircuit::new(template, params).unwrap();
        let adjoint: Vec<_> = points
            .iter()
            .map(|v| {
                prepared
                    .expectation_gradient(v, &hamiltonian, SEED)
                    .unwrap()
            })
            .collect();
        let shift: Vec<_> = points
            .iter()
            .map(|v| {
                prepared
                    .expectation_gradient_shift(v, &hamiltonian, SEED)
                    .unwrap()
            })
            .collect();
        let adjoint_many = prepared
            .expectation_gradient_many(&points, &hamiltonian, SEED)
            .unwrap();
        let shift_many = prepared
            .expectation_gradient_shift_many(&points, &hamiltonian, SEED)
            .unwrap();
        // From 15 qubits the kernels reduce in parallel, so the sum order follows work
        // stealing and only the 1e-12 stability bound holds.
        if n < 15 {
            assert_eq!(adjoint_many, adjoint, "{n}q adjoint");
            assert_eq!(shift_many, shift, "{n}q shift");
        } else {
            for (p, (got, want)) in adjoint_many.iter().zip(&adjoint).enumerate() {
                assert_gradients_close(&format!("{n}q point {p} adjoint"), got, want);
            }
            for (p, (got, want)) in shift_many.iter().zip(&shift).enumerate() {
                assert_gradients_close(&format!("{n}q point {p} shift"), got, want);
            }
        }
    }
}

#[test]
fn prepared_gradient_rejects_a_short_binding_and_a_non_statevector_backend() {
    let (template, params, hamiltonian, _) = prepared_fixture(4);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(
        prepared
            .expectation_gradient(&[0.1], &hamiltonian, SEED)
            .is_err()
    );
    assert!(
        prepared
            .expectation_gradient_shift_many(&[[0.1]], &hamiltonian, SEED)
            .is_err()
    );
    let mut mps =
        PreparedCircuit::with_backend(template, params, BackendKind::Mps { max_bond_dim: 16 })
            .unwrap();
    let values = [0.2, 0.4, 0.6, 0.8, 1.0];
    assert!(
        mps.expectation_gradient(&values, &hamiltonian, SEED)
            .is_err()
    );
    assert!(
        mps.expectation_gradient_shift(&values, &hamiltonian, SEED)
            .is_ok()
    );
}

#[test]
fn prepared_shift_at_tensor_route_min_qubits_matches_statevector() {
    let n = 18;
    let mut template = Circuit::new(n, 0);
    template.add_gate(Gate::Ry(0.41), &[0]);
    template.add_gate(Gate::Cx, &[0, 1]);
    template.add_gate(Gate::Rz(0.73), &[1]);
    for layer in 0..8 {
        for q in 2..n {
            template.add_gate(Gate::Ry(0.31 + 0.05 * q as f64), &[q]);
            template.add_gate(Gate::Rz(0.57), &[q]);
        }
        for q in (2 + (layer % 2)..n - 1).step_by(2) {
            template.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut params = Parameters::new(3);
    params.link(0, 0);
    params.link(2, 1);
    let mut extra_links = 0usize;
    for (idx, inst) in template.instructions.iter().enumerate().skip(3) {
        if matches!(
            inst,
            Instruction::Gate {
                gate: Gate::Ry(_),
                ..
            }
        ) && extra_links < 4
        {
            params.link(idx, 2);
            extra_links += 1;
        }
    }
    let values = vec![0.41, 0.73, 0.31];
    let bound = params.bind(&template, &values).unwrap();

    let dense_obs =
        PauliObservable::from_terms([(1.0, (2..n).map(PauliTerm::z).collect::<Vec<_>>())]).unwrap();
    let shallow_obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();

    let mut auto_prep = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    let mut sv_prep =
        PreparedCircuit::with_backend(template, params.clone(), BackendKind::Statevector).unwrap();

    for (label, obs) in [
        ("dense_sv_fallback", &dense_obs),
        ("shallow_tn", &shallow_obs),
    ] {
        let auto_g = auto_prep
            .expectation_gradient_shift(&values, obs, SEED)
            .unwrap();
        let sv_g = sv_prep
            .expectation_gradient_shift(&values, obs, SEED)
            .unwrap();
        let direct_g = run_expectation_gradient_shift(&bound, obs, &params, SEED).unwrap();
        assert_gradients_close(label, &auto_g, &sv_g);
        assert_gradients_close(&format!("{label}_direct"), &direct_g, &sv_g);
    }
}

#[test]
fn prepared_adjoint_reuses_buffers_prefix_and_plans_complex_and_real() {
    // 1) Complex circuit with a non-trainable prefix, shared slots, and >= 16-term Hamiltonian
    //    (exercises tiled WHT plan reuse + cached frozen prefix + backward stretch replay).
    let n = 10;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::T, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut params = Parameters::new(4);
    for layer in 0..2 {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.0), &[q]);
            params.link_affine(c.instructions.len() - 1, (layer * 2 + q) % 4, 1.5, 0.1);
            c.add_gate(Gate::Rz(0.0), &[q]);
            params.link_affine(c.instructions.len() - 1, (layer * 2 + q + 1) % 4, -0.5, 0.2);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Rzz(0.0), &[q, q + 1]);
            params.link(c.instructions.len() - 1, q % 4);
        }
    }
    let terms: Vec<(f64, Vec<PauliTerm>)> = (0..n - 1)
        .map(|q| (0.7, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
        .chain((0..n).map(|q| (-0.4, vec![PauliTerm::x(q)])))
        .chain([(0.3, vec![PauliTerm::y(0), PauliTerm::x(n - 1)])])
        .collect();
    assert!(terms.len() >= 16);
    let obs = PauliObservable::from_terms(terms).unwrap();

    let mut prepared = PreparedCircuit::new(c.clone(), params.clone()).unwrap();
    let mut adj = prepared.prepare_adjoint(&obs).unwrap();
    assert!(adj.has_cached_prefix());
    assert!(!adj.is_real());
    assert_eq!(adj.num_params(), 4);

    let bindings = vec![
        vec![0.3, -0.4, 0.7, 1.1],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![-1.2, 0.8, -0.2, 0.5],
    ];
    let mut grad_buf = vec![0.0; 4];
    for (idx, pt) in bindings.iter().enumerate() {
        let bound = params.bind(&c, pt).unwrap();
        let expected = run_expectation_gradient(&bound, &obs, &params, SEED).unwrap();
        let got = adj.evaluate(pt).unwrap();
        assert_gradients_close(&format!("complex_{idx}"), &got, &expected);

        let val_into = adj.evaluate_into(pt, &mut grad_buf).unwrap();
        assert!((val_into - expected.value).abs() < 1e-11);
        for (a, b) in grad_buf.iter().zip(&expected.gradient) {
            assert!((a - b).abs() < 1e-10);
        }

        // PreparedCircuit::expectation_gradient caches PreparedAdjoint transparently.
        let cached = prepared.expectation_gradient(pt, &obs, SEED).unwrap();
        assert_gradients_close(&format!("complex_cached_{idx}"), &cached, &expected);
    }
    let batch = adj.evaluate_many(&bindings).unwrap();
    for (idx, (pt, got)) in bindings.iter().zip(&batch).enumerate() {
        let bound = params.bind(&c, pt).unwrap();
        let expected = run_expectation_gradient(&bound, &obs, &params, SEED).unwrap();
        assert_gradients_close(&format!("complex_batch_{idx}"), got, &expected);
    }

    // Switching observable on PreparedCircuit invalidates the cached handle cleanly.
    let obs2 = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let pt = &bindings[0];
    let bound = params.bind(&c, pt).unwrap();
    let exp2 = run_expectation_gradient(&bound, &obs2, &params, SEED).unwrap();
    let got2 = prepared.expectation_gradient(pt, &obs2, SEED).unwrap();
    assert_gradients_close("switched_obs", &got2, &exp2);

    // 2) Real-amplitude ansatz with frozen prefix + real tiled WHT Hamiltonian.
    let mut rc = Circuit::new(n, 0);
    for q in 0..n {
        rc.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        rc.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut rparams = Parameters::new(3);
    for q in 0..n {
        rc.add_gate(Gate::Ry(0.0), &[q]);
        rparams.link(rc.instructions.len() - 1, q % 3);
    }
    for q in 0..n - 1 {
        rc.add_gate(Gate::Cz, &[q, q + 1]);
    }
    for q in 0..n {
        rc.add_gate(Gate::Ry(0.0), &[q]);
        rparams.link(rc.instructions.len() - 1, (q + 1) % 3);
    }
    let real_terms: Vec<(f64, Vec<PauliTerm>)> = (0..n - 1)
        .map(|q| (0.8, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
        .chain((0..n).map(|q| (-0.5, vec![PauliTerm::x(q)])))
        .collect();
    let real_obs = PauliObservable::from_terms(real_terms).unwrap();
    let rprep = PreparedCircuit::new(rc.clone(), rparams.clone()).unwrap();
    let mut radj = rprep.prepare_adjoint(&real_obs).unwrap();
    assert!(radj.is_real());
    assert!(radj.has_cached_prefix());

    for pt in [[0.2, 0.5, -0.7], [0.0, 0.0, 0.0], [1.3, -0.9, 0.4]] {
        let bound = rparams.bind(&rc, &pt).unwrap();
        let expected = run_expectation_gradient(&bound, &real_obs, &rparams, SEED).unwrap();
        let got = radj.evaluate(&pt).unwrap();
        assert_gradients_close("real_prepared_adjoint", &got, &expected);
    }
}

#[test]
fn prepared_adjoint_handles_no_in_cone_params_and_rejections() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.5), &[2]);
    let mut params = Parameters::new(1);
    params.link(2, 0);
    // Observable touches only qubits 0,1 so slot 0 is outside the light cone.
    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0), PauliTerm::z(1)])]).unwrap();

    let prep = PreparedCircuit::new(c, params).unwrap();
    let mut adj = prep.prepare_adjoint(&obs).unwrap();
    let g1 = adj.evaluate(&[0.2]).unwrap();
    let g2 = adj.evaluate(&[1.7]).unwrap();
    assert!((g1.value - 1.0).abs() < 1e-12);
    assert_eq!(g1.gradient, vec![0.0]);
    assert_eq!(g1, g2);

    // Reject wrong grad_out length and non-finite angles.
    let mut wrong_buf = vec![0.0; 2];
    assert!(adj.evaluate_into(&[0.2], &mut wrong_buf).is_err());
    assert!(adj.evaluate(&[f64::NAN]).is_err());
    assert!(adj.evaluate(&[0.1, 0.2]).is_err());

    // Reject noisy PreparedCircuit.
    let mut c2 = Circuit::new(4, 0);
    c2.add_gate(Gate::H, &[0]);
    c2.add_gate(Gate::Cx, &[0, 1]);
    c2.add_gate(Gate::Ry(0.5), &[2]);
    let mut p2 = Parameters::new(1);
    p2.link(2, 0);
    let nm = prism_q::NoiseModel::uniform_depolarizing(&c2, 0.01);
    let noisy = PreparedCircuit::new(c2, p2).unwrap().noise(nm).unwrap();
    assert!(noisy.prepare_adjoint(&obs).is_err());
}

#[test]
fn prepared_adjoint_tapers_z2_symmetry_with_affine_links() {
    // 12-qubit parity-symmetric circuit (every gate commutes with Z_0..Z_11):
    // H-free parity-preserving prefix + two layers of ZZ and XX/YY rotations
    // via Rzz and PauliRot, with affine parameter links.
    let n = 12;
    let mut c = Circuit::new(n, 0);
    // Flip an even pair of qubits as a frozen prefix (still eigenstate of Z^{\otimes n}).
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    let mut params = Parameters::new(4);
    for layer in 0..2 {
        for q in 0..n - 1 {
            c.add_gate(Gate::Rzz(0.0), &[q, q + 1]);
            params.link_affine(c.instructions.len() - 1, (layer + q) % 4, 0.7, 0.05);
        }
        for q in (0..n - 1).step_by(2) {
            c.add_pauli_rotation(0.0, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
            params.link_affine(c.instructions.len() - 1, (layer + q + 1) % 4, -1.2, 0.15);
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.0), &[q]);
            params.link(c.instructions.len() - 1, q % 4);
        }
    }
    let terms: Vec<(f64, Vec<PauliTerm>)> = (0..n - 1)
        .map(|q| (0.6, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
        .chain(
            (0..n - 1)
                .step_by(2)
                .map(|q| (-0.4, vec![PauliTerm::x(q), PauliTerm::x(q + 1)])),
        )
        .chain((0..n).map(|q| (0.25, vec![PauliTerm::z(q)])))
        .collect();
    let obs = PauliObservable::from_terms(terms).unwrap();

    let prep = PreparedCircuit::new(c.clone(), params.clone()).unwrap();
    let mut adj = prep.prepare_adjoint(&obs).unwrap();

    for pt in [
        [0.2, -0.5, 0.9, 0.3],
        [0.0, 0.0, 0.0, 0.0],
        [-0.8, 1.1, -0.4, 0.6],
    ] {
        let bound = params.bind(&c, &pt).unwrap();
        let expected = run_expectation_gradient(&bound, &obs, &params, SEED).unwrap();
        let got = adj.evaluate(&pt).unwrap();
        assert_gradients_close("z2_tapered_prepared", &got, &expected);
    }
}

#[test]
fn prepared_adjoint_replays_weight3_pauli_rot_and_phase_gates() {
    let n = 10;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    let mut params = Parameters::new(4);
    // Mix P(theta) and weight-3 PauliRot in backward stretch replay at a fusing width.
    for q in 0..n {
        c.add_gate(Gate::P(0.0), &[q]);
        params.link_affine(c.instructions.len() - 1, q % 4, 1.3, -0.2);
    }
    for q in 0..n - 2 {
        c.add_pauli_rotation(
            0.0,
            &[PauliTerm::x(q), PauliTerm::y(q + 1), PauliTerm::z(q + 2)],
        );
        params.link_affine(c.instructions.len() - 1, (q + 1) % 4, -0.8, 0.1);
    }
    for q in 0..n {
        c.add_gate(Gate::Ry(0.0), &[q]);
        params.link(c.instructions.len() - 1, (q + 2) % 4);
    }
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::x(3), PauliTerm::y(6)]),
        (-0.5, vec![PauliTerm::x(n - 1)]),
        (0.7, vec![PauliTerm::z(2), PauliTerm::z(5)]),
    ])
    .unwrap();

    let prep = PreparedCircuit::new(c.clone(), params.clone()).unwrap();
    let mut adj = prep.prepare_adjoint(&obs).unwrap();
    assert!(adj.has_cached_prefix());

    for pt in [
        [0.4, -0.7, 0.2, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [-0.9, 0.3, -1.1, 0.5],
    ] {
        let bound = params.bind(&c, &pt).unwrap();
        let expected = run_expectation_gradient(&bound, &obs, &params, SEED).unwrap();
        let got = adj.evaluate(&pt).unwrap();
        assert_gradients_close("pauli_rot_and_p_replay", &got, &expected);
    }
}

#[test]
fn cpu_cotiled_adjoint_matches_shift_at_wide_complex_and_real_widths() {
    // 16 qubits exceeds both complex (12-13q) and real (13-14q) L2 co-tile widths,
    // exercising parallel contiguous and subcube co-tiled backward sweeps in both
    // one-shot adjoint and PreparedAdjoint across bindings.
    let n = 16;

    // Complex HEA with Ry, Rz, Rx, Cx, Rzz, P, and weight-3 PauliRot.
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    let mut params = Parameters::new(4);
    for layer in 0..2 {
        for q in 0..n {
            c.add_gate(Gate::Ry(0.0), &[q]);
            params.link_affine(c.instructions.len() - 1, (layer + q) % 4, 1.2, 0.1);
            c.add_gate(Gate::Rz(0.0), &[q]);
            params.link(c.instructions.len() - 1, (layer + q + 1) % 4);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        c.add_gate(Gate::Rzz(0.0), &[0, n - 1]);
        params.link(c.instructions.len() - 1, 2);
        c.add_gate(Gate::P(0.0), &[n - 2]);
        params.link(c.instructions.len() - 1, 3);
        c.add_pauli_rotation(
            0.0,
            &[PauliTerm::x(1), PauliTerm::y(8), PauliTerm::z(n - 1)],
        );
        params.link(c.instructions.len() - 1, 0);
    }
    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(n - 1)]),
        (-0.5, vec![PauliTerm::x(7), PauliTerm::y(n - 2)]),
        (0.4, vec![PauliTerm::z(3)]),
    ])
    .unwrap();

    let prep = PreparedCircuit::new(c.clone(), params.clone()).unwrap();
    let mut adj = prep.prepare_adjoint(&obs).unwrap();
    let c_pts = [[0.3, -0.4, 0.7, -0.9], [-0.5, 1.1, -0.2, 0.6]];
    let c_batch = adj.evaluate_many(&c_pts).unwrap();
    for (idx, pt) in c_pts.iter().enumerate() {
        let bound = params.bind(&c, pt).unwrap();
        let shift = run_expectation_gradient_shift(&bound, &obs, &params, SEED).unwrap();
        let oneshot = run_expectation_gradient(&bound, &obs, &params, SEED).unwrap();
        let prepared = adj.evaluate(pt).unwrap();
        assert_gradients_close("cotile_16q_complex_oneshot", &oneshot, &shift);
        assert_gradients_close("cotile_16q_complex_prepared", &prepared, &shift);
        assert_gradients_close("cotile_16q_complex_batch", &c_batch[idx], &shift);
    }

    // Real ansatz at 16 qubits with Ry, Cx, Cz, Swap, and odd-Y PauliRot.
    let mut rc = Circuit::new(n, 0);
    for q in 0..n {
        rc.add_gate(Gate::H, &[q]);
    }
    let mut rparams = Parameters::new(4);
    for layer in 0..2 {
        for q in 0..n {
            rc.add_gate(Gate::Ry(0.0), &[q]);
            rparams.link_affine(rc.instructions.len() - 1, (layer + q) % 4, 0.9, -0.05);
        }
        for q in 0..n - 1 {
            rc.add_gate(Gate::Cx, &[q, q + 1]);
        }
        rc.add_gate(Gate::Cz, &[0, n - 1]);
        rc.add_gate(Gate::Swap, &[2, n - 3]);
        rc.add_pauli_rotation(
            0.0,
            &[PauliTerm::x(0), PauliTerm::y(9), PauliTerm::z(n - 1)],
        );
        rparams.link(rc.instructions.len() - 1, 3);
    }
    let robs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(n - 1)]),
        (-0.6, vec![PauliTerm::x(5), PauliTerm::x(n - 2)]),
        (0.35, vec![PauliTerm::z(8)]),
    ])
    .unwrap();

    let rprep = PreparedCircuit::new(rc.clone(), rparams.clone()).unwrap();
    let mut radj = rprep.prepare_adjoint(&robs).unwrap();
    assert!(radj.is_real());
    let r_pts = [[0.25, -0.6, 0.8, 0.15], [-0.9, 0.4, -0.35, 1.05]];
    let r_batch = radj.evaluate_many(&r_pts).unwrap();
    for (idx, pt) in r_pts.iter().enumerate() {
        let bound = rparams.bind(&rc, pt).unwrap();
        let shift = run_expectation_gradient_shift(&bound, &robs, &rparams, SEED).unwrap();
        let oneshot = run_expectation_gradient(&bound, &robs, &rparams, SEED).unwrap();
        let prepared = radj.evaluate(pt).unwrap();
        assert_gradients_close("cotile_16q_real_oneshot", &oneshot, &shift);
        assert_gradients_close("cotile_16q_real_prepared", &prepared, &shift);
        assert_gradients_close("cotile_16q_real_batch", &r_batch[idx], &shift);
    }
}

#[test]
fn adjoint_differentiates_from_complex_and_real_initial_states() {
    use prism_q::{Query, ResolvedBackend};

    // Real-eligible ansatz with a frozen prefix before trainable gates.
    let mut rc = Circuit::new(3, 0);
    rc.add_gate(Gate::H, &[0]);
    rc.add_gate(Gate::Cx, &[0, 1]);
    rc.add_gate(Gate::Ry(0.0), &[0]);
    rc.add_gate(Gate::Ry(0.0), &[1]);
    rc.add_gate(Gate::Cx, &[1, 2]);
    rc.add_gate(Gate::Ry(0.0), &[2]);
    let mut rparams = Parameters::new(2);
    rparams.link(2, 0);
    rparams.link_affine(3, 1, 1.5, -0.2);
    rparams.link_affine(5, 0, -0.7, 0.3);

    let robs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(2)]),
        (-0.4, vec![PauliTerm::x(1)]),
        (0.25, vec![]),
    ])
    .unwrap();

    // Normalized strictly real initial state.
    let real_init: Vec<Complex64> = [0.5, -0.25, 0.5, 0.1, -0.3, 0.4, -0.2, 0.39]
        .iter()
        .map(|&r| Complex64::new(r, 0.0))
        .collect();
    let real_norm: f64 = real_init.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let real_init: Vec<Complex64> = real_init.into_iter().map(|z| z / real_norm).collect();

    // Normalized complex initial state with imaginary parts.
    let complex_init: Vec<Complex64> = [
        Complex64::new(0.4, 0.2),
        Complex64::new(-0.3, 0.5),
        Complex64::new(0.1, -0.4),
        Complex64::new(0.2, 0.1),
        Complex64::new(-0.2, -0.3),
        Complex64::new(0.3, -0.1),
        Complex64::new(0.0, 0.25),
        Complex64::new(-0.15, 0.1),
    ]
    .to_vec();
    let complex_norm: f64 = complex_init
        .iter()
        .map(|z| z.norm_sqr())
        .sum::<f64>()
        .sqrt();
    let complex_init: Vec<Complex64> = complex_init.into_iter().map(|z| z / complex_norm).collect();

    // Plan reports RealStatevector for real initial state and Statevector for complex.
    let plan_real = simulate(&rc)
        .initial_state(&real_init)
        .plan(Query::Gradient {
            hamiltonian: &robs,
            parameters: &rparams,
        })
        .unwrap();
    assert!(plan_real.would_fail.is_none());
    assert_eq!(plan_real.backend, ResolvedBackend::RealStatevector);

    let plan_complex = simulate(&rc)
        .initial_state(&complex_init)
        .plan(Query::Gradient {
            hamiltonian: &robs,
            parameters: &rparams,
        })
        .unwrap();
    assert!(plan_complex.would_fail.is_none());
    assert_eq!(plan_complex.backend, ResolvedBackend::Statevector);

    // Real initial state: Simulate, PreparedCircuit, and PreparedAdjoint match shift.
    let mut rprep = PreparedCircuit::new(rc.clone(), rparams.clone())
        .unwrap()
        .initial_state(&real_init)
        .unwrap();
    let mut radj = rprep.prepare_adjoint(&robs).unwrap();
    assert!(radj.is_real());
    assert!(radj.has_cached_prefix());

    // Complex initial state on the same real-eligible circuit forces complex adjoint.
    let mut cprep = PreparedCircuit::new(rc.clone(), rparams.clone())
        .unwrap()
        .initial_state(&complex_init)
        .unwrap();
    let mut cadj = cprep.prepare_adjoint(&robs).unwrap();
    assert!(!cadj.is_real());
    assert!(cadj.has_cached_prefix());

    for pt in [[0.45, -0.8], [-1.1, 0.65]] {
        let bound = rparams.bind(&rc, &pt).unwrap();

        let r_shift = simulate(&bound)
            .initial_state(&real_init)
            .seed(SEED)
            .expectation_gradient_shift(&robs, &rparams)
            .unwrap();
        let r_sim = simulate(&bound)
            .initial_state(&real_init)
            .seed(SEED)
            .expectation_gradient(&robs, &rparams)
            .unwrap();
        let r_prep = rprep.expectation_gradient(&pt, &robs, SEED).unwrap();
        let r_adj = radj.evaluate(&pt).unwrap();
        assert_gradients_close("initial_real_sim", &r_sim, &r_shift);
        assert_gradients_close("initial_real_prep", &r_prep, &r_shift);
        assert_gradients_close("initial_real_adj", &r_adj, &r_shift);

        let c_shift = simulate(&bound)
            .initial_state(&complex_init)
            .seed(SEED)
            .expectation_gradient_shift(&robs, &rparams)
            .unwrap();
        let c_sim = simulate(&bound)
            .initial_state(&complex_init)
            .seed(SEED)
            .expectation_gradient(&robs, &rparams)
            .unwrap();
        let c_prep = cprep.expectation_gradient(&pt, &robs, SEED).unwrap();
        let c_adj = cadj.evaluate(&pt).unwrap();
        assert_gradients_close("initial_complex_sim", &c_sim, &c_shift);
        assert_gradients_close("initial_complex_prep", &c_prep, &c_shift);
        assert_gradients_close("initial_complex_adj", &c_adj, &c_shift);
    }

    // Wrong amplitude length and density-matrix start states remain rejected.
    assert!(
        PreparedCircuit::new(rc.clone(), rparams.clone())
            .unwrap()
            .initial_state(&[Complex64::new(1.0, 0.0)])
            .is_err()
    );
    let dm = vec![Complex64::new(0.0, 0.0); 64];
    assert!(
        simulate(&rc)
            .initial_density_matrix(&dm)
            .seed(SEED)
            .expectation_gradient(&robs, &rparams)
            .is_err()
    );
}

#[test]
fn expectation_vjp_and_jacobian_match_individual_gradients() {
    // Union-cone entangler edge case: Cx(0, 1) is outside O_1 = Z_0's backward cone
    // but inside O_2 = Z_1's cone. Shared forward evolution keeps Cx(0, 1), so both
    // backward sweeps must invert Cx(0, 1) before reaching Ry(0).
    let mut cone_c = Circuit::new(2, 0);
    cone_c.add_gate(Gate::Ry(0.73), &[0]);
    cone_c.add_gate(Gate::Cx, &[0, 1]);
    let mut cone_p = Parameters::new(1);
    cone_p.link(0, 0);
    let o_z0 = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let o_z1 = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(1)])]).unwrap();
    let obs_cone = [o_z0.clone(), o_z1.clone()];
    let cots_cone = [1.5, -0.7];

    let vjp_cone = simulate(&cone_c)
        .seed(SEED)
        .expectation_vjp(&obs_cone, &cots_cone, &cone_p)
        .unwrap();
    let jac_cone = simulate(&cone_c)
        .seed(SEED)
        .expectation_jacobian(&obs_cone, &cone_p)
        .unwrap();
    let g0 = run_expectation_gradient(&cone_c, &o_z0, &cone_p, SEED).unwrap();
    let g1 = run_expectation_gradient(&cone_c, &o_z1, &cone_p, SEED).unwrap();

    assert!((vjp_cone.values[0] - g0.value).abs() < 1e-12);
    assert!((vjp_cone.values[1] - g1.value).abs() < 1e-12);
    assert!(
        (vjp_cone.gradient[0] - (cots_cone[0] * g0.gradient[0] + cots_cone[1] * g1.gradient[0]))
            .abs()
            < 1e-12
    );
    assert!((jac_cone.values[0] - g0.value).abs() < 1e-12);
    assert!((jac_cone.values[1] - g1.value).abs() < 1e-12);
    assert!((jac_cone.jacobian[0][0] - g0.gradient[0]).abs() < 1e-12);
    assert!((jac_cone.jacobian[1][0] - g1.gradient[0]).abs() < 1e-12);

    // Multi-observable complex circuit with affine links and complex initial state.
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Rx(0.0), &[0]);
    c.add_gate(Gate::Ry(0.0), &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rzz(0.0), &[1, 2]);
    c.add_gate(Gate::Rz(0.0), &[2]);
    let mut params = Parameters::new(3);
    params.link_affine(1, 0, 1.3, 0.1);
    params.link(2, 1);
    params.link_affine(4, 2, -0.8, 0.2);
    params.link(5, 0);

    let observables = vec![
        PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0), PauliTerm::z(2)]), (0.2, vec![])])
            .unwrap(),
        PauliObservable::from_terms([
            (0.6, vec![PauliTerm::x(0), PauliTerm::y(1)]),
            (-0.5, vec![PauliTerm::z(1)]),
        ])
        .unwrap(),
        PauliObservable::from_terms([(0.9, vec![PauliTerm::y(2)])]).unwrap(),
    ];
    let cotangents = [0.7, -1.25, 0.4];
    let pt = [0.5, -0.35, 0.9];

    let init: Vec<Complex64> = (0..8)
        .map(|i| Complex64::new((i as f64 + 1.0) * 0.15, (7.0 - i as f64) * 0.1))
        .collect();
    let norm: f64 = init.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let init: Vec<Complex64> = init.into_iter().map(|z| z / norm).collect();

    let bound = params.bind(&c, &pt).unwrap();
    let mut prep = PreparedCircuit::new(c.clone(), params.clone())
        .unwrap()
        .initial_state(&init)
        .unwrap();

    let vjp_sim = simulate(&bound)
        .initial_state(&init)
        .seed(SEED)
        .expectation_vjp(&observables, &cotangents, &params)
        .unwrap();
    let vjp_prep = prep
        .expectation_vjp(&pt, &observables, &cotangents, SEED)
        .unwrap();
    let jac_sim = simulate(&bound)
        .initial_state(&init)
        .seed(SEED)
        .expectation_jacobian(&observables, &params)
        .unwrap();
    let jac_prep = prep.expectation_jacobian(&pt, &observables, SEED).unwrap();

    let mut expected_vjp = vec![0.0; params.num_slots()];
    for (k, obs) in observables.iter().enumerate() {
        let g = simulate(&bound)
            .initial_state(&init)
            .seed(SEED)
            .expectation_gradient(obs, &params)
            .unwrap();
        assert!((vjp_sim.values[k] - g.value).abs() < 1e-12);
        assert!((vjp_prep.values[k] - g.value).abs() < 1e-12);
        assert!((jac_sim.values[k] - g.value).abs() < 1e-12);
        assert!((jac_prep.values[k] - g.value).abs() < 1e-12);
        for (s, exp) in expected_vjp.iter_mut().enumerate() {
            assert!((jac_sim.jacobian[k][s] - g.gradient[s]).abs() < 1e-11);
            assert!((jac_prep.jacobian[k][s] - g.gradient[s]).abs() < 1e-11);
            *exp += cotangents[k] * g.gradient[s];
        }
    }
    for (s, &exp) in expected_vjp.iter().enumerate() {
        assert!((vjp_sim.gradient[s] - exp).abs() < 1e-11);
        assert!((vjp_prep.gradient[s] - exp).abs() < 1e-11);
    }

    // Zero cotangents return exact values and zero gradient.
    let zero_vjp = simulate(&bound)
        .initial_state(&init)
        .seed(SEED)
        .expectation_vjp(&observables, &[0.0, 0.0, 0.0], &params)
        .unwrap();
    assert_eq!(zero_vjp.gradient, vec![0.0; params.num_slots()]);
    for (a, b) in zero_vjp.values.iter().zip(&vjp_sim.values) {
        assert!((a - b).abs() < 1e-12);
    }

    // Empty observables return empty results.
    let empty_vjp = simulate(&bound)
        .seed(SEED)
        .expectation_vjp(&[], &[], &params)
        .unwrap();
    assert!(empty_vjp.values.is_empty());
    assert_eq!(empty_vjp.gradient, vec![0.0; params.num_slots()]);
    let empty_jac = simulate(&bound)
        .seed(SEED)
        .expectation_jacobian(&[], &params)
        .unwrap();
    assert!(empty_jac.values.is_empty());
    assert!(empty_jac.jacobian.is_empty());

    // Zero-coefficient observable after a non-zero observable produces exact zero row.
    let zero_obs = PauliObservable::from_terms([(0.0, vec![PauliTerm::z(0)])]).unwrap();
    let jac_with_zero = simulate(&cone_c)
        .seed(SEED)
        .expectation_jacobian(&[o_z0.clone(), zero_obs], &cone_p)
        .unwrap();
    assert!((jac_with_zero.values[0] - g0.value).abs() < 1e-12);
    assert_eq!(jac_with_zero.values[1], 0.0);
    assert!((jac_with_zero.jacobian[0][0] - g0.gradient[0]).abs() < 1e-12);
    assert_eq!(jac_with_zero.jacobian[1], vec![0.0]);

    // 0-qubit circuit: default |0> works across adjoint terminals, while length-1
    // initial_state is uniformly rejected (start states require >= 1 qubit).
    let c0 = Circuit::new(0, 0);
    let p0 = Parameters::new(0);
    let obs0 = PauliObservable::from_terms([(2.5, vec![])]).unwrap();
    let g0_sim = simulate(&c0)
        .seed(SEED)
        .expectation_gradient(&obs0, &p0)
        .unwrap();
    assert!((g0_sim.value - 2.5).abs() < 1e-12);
    assert!(g0_sim.gradient.is_empty());
    let vjp0 = simulate(&c0)
        .seed(SEED)
        .expectation_vjp(std::slice::from_ref(&obs0), &[1.0], &p0)
        .unwrap();
    assert!((vjp0.values[0] - 2.5).abs() < 1e-12);
    let jac0 = simulate(&c0)
        .seed(SEED)
        .expectation_jacobian(std::slice::from_ref(&obs0), &p0)
        .unwrap();
    assert!((jac0.values[0] - 2.5).abs() < 1e-12);
    let init0 = [Complex64::new(0.0, 1.0)];
    assert!(
        simulate(&c0)
            .initial_state(&init0)
            .seed(SEED)
            .expectation_gradient(&obs0, &p0)
            .is_err()
    );
    assert!(
        PreparedCircuit::new(c0, p0)
            .unwrap()
            .initial_state(&init0)
            .is_err()
    );

    // Error cases: length mismatch and non-finite cotangents.
    assert!(
        simulate(&bound)
            .seed(SEED)
            .expectation_vjp(&observables, &[1.0], &params)
            .is_err()
    );
    assert!(
        simulate(&bound)
            .seed(SEED)
            .expectation_vjp(&observables, &[1.0, f64::NAN, 0.0], &params)
            .is_err()
    );
}

#[test]
fn expectation_vjp_and_jacobian_match_at_cotiled_width() {
    let n = 16;
    let mut rc = Circuit::new(n, 0);
    for q in 0..n {
        rc.add_gate(Gate::H, &[q]);
    }
    let mut rparams = Parameters::new(3);
    for q in 0..n {
        rc.add_gate(Gate::Ry(0.35 - 0.03 * q as f64), &[q]);
        rparams.link(rc.instructions.len() - 1, q % 3);
    }
    for q in 0..n - 1 {
        rc.add_gate(Gate::Cx, &[q, q + 1]);
    }
    rc.add_gate(Gate::Cz, &[0, n - 1]);

    let obs = vec![
        PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0), PauliTerm::z(n - 1)])]).unwrap(),
        PauliObservable::from_terms([(-0.8, vec![PauliTerm::x(4), PauliTerm::x(n - 2)])]).unwrap(),
    ];
    let cots = [0.6, -1.1];

    let vjp = simulate(&rc)
        .seed(SEED)
        .expectation_vjp(&obs, &cots, &rparams)
        .unwrap();
    let jac = simulate(&rc)
        .seed(SEED)
        .expectation_jacobian(&obs, &rparams)
        .unwrap();
    let g0 = run_expectation_gradient(&rc, &obs[0], &rparams, SEED).unwrap();
    let g1 = run_expectation_gradient(&rc, &obs[1], &rparams, SEED).unwrap();

    assert!((vjp.values[0] - g0.value).abs() < 1e-11);
    assert!((vjp.values[1] - g1.value).abs() < 1e-11);
    assert!((jac.values[0] - g0.value).abs() < 1e-11);
    assert!((jac.values[1] - g1.value).abs() < 1e-11);
    for s in 0..rparams.num_slots() {
        let exp_vjp = cots[0] * g0.gradient[s] + cots[1] * g1.gradient[s];
        assert!((vjp.gradient[s] - exp_vjp).abs() < 1e-10);
        assert!((jac.jacobian[0][s] - g0.gradient[s]).abs() < 1e-10);
        assert!((jac.jacobian[1][s] - g1.gradient[s]).abs() < 1e-10);
    }
}
