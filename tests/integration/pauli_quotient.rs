//! The compiled Pauli quotient against the crate's other exact gradients.

use prism_q::engines::unified_pauli::quotient::{CompiledPauliQuotient, PauliQuotientOptions};
use prism_q::gates::Gate;
use prism_q::{
    BackendKind, Circuit, Parameters, PauliDagAd, PauliDagOptions, PauliObservable, PauliTerm,
    PreparedCircuit, circuits, simulate,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn energy(rng: &mut ChaCha8Rng, n: usize) -> PauliObservable {
    PauliObservable::from_terms((0..n - 1).map(|q| {
        let weight = rng.random::<f64>() * 2.0 - 1.0;
        (weight, vec![PauliTerm::z(q), PauliTerm::x(q + 1)])
    }))
    .unwrap()
}

fn assert_close(name: &str, got: (f64, &[f64]), want: (f64, &[f64])) {
    assert!((got.0 - want.0).abs() < 1e-10, "{name}: {got:?} {want:?}");
    assert_eq!(got.1.len(), want.1.len(), "{name}");
    for (g, w) in got.1.iter().zip(want.1) {
        assert!((g - w).abs() < 1e-10, "{name}: {g} against {w}");
    }
}

#[test]
fn gradients_agree_with_adjoint_shift_and_pauli_dag_from_7_to_12_qubits() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for n in 7..=12 {
        let mut circuit = circuits::hardware_efficient_ansatz(n, 2, 42 + n as u64);
        circuit.add_pauli_rotation(0.4, &(0..n).map(PauliTerm::y).collect::<Vec<_>>());
        circuit.add_gate(Gate::T, &[n / 2]);
        let h = energy(&mut rng, n);
        let params = Parameters::all_rotations(&circuit);
        let values = params.values(&circuit).unwrap();

        let options = PauliQuotientOptions::default();
        let quotient = CompiledPauliQuotient::compile(&circuit, &h, &params, &options).unwrap();
        let (value, gradient) = quotient.eval_and_grad(&values).unwrap();
        let got = (value, gradient.as_slice());

        let adjoint = simulate(&circuit)
            .seed(42)
            .expectation_gradient(&h, &params)
            .unwrap();
        assert_close("adjoint", got, (adjoint.value, &adjoint.gradient));
        let shift = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(42)
            .expectation_gradient_shift(&h, &params)
            .unwrap();
        assert_close("shift", got, (shift.value, &shift.gradient));
        // The DAG holds every string: over a million from 11 qubits on this circuit.
        if n > 9 {
            continue;
        }
        let unpruned = PauliDagOptions::new()
            .with_max_terms(0)
            .with_prune_threshold(0.0);
        let dag = PauliDagAd::compile(&circuit, &h, &params, None, &unpruned)
            .unwrap()
            .evaluate(&values)
            .unwrap();
        assert!(dag.exact);
        assert_close("Pauli DAG", got, (dag.value, &dag.gradient));
    }
}

#[test]
fn a_prepared_circuit_keeps_its_quotient_across_bindings_past_the_statevector() {
    let n = 48;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Rzz(0.3), &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.5), &[q]);
    }
    let params = Parameters::all_rotations(&circuit);
    let h = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(3), PauliTerm::z(4)])]).unwrap();
    let mut prepared = PreparedCircuit::new(circuit, params).unwrap();
    let compiled = prepared
        .compile_pauli_quotient(&h, &PauliQuotientOptions::default())
        .unwrap();
    for theta in [0.0, 0.2, std::f64::consts::FRAC_PI_4] {
        let values = vec![theta; compiled.num_params()];
        let shift = prepared
            .expectation_gradient_shift(&values, &h, 42)
            .unwrap();
        let (value, gradient) = compiled.eval_and_grad(&values).unwrap();
        assert_close(
            "prepared shift",
            (value, &gradient),
            (shift.value, &shift.gradient),
        );
    }
}
