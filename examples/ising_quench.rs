//! Trotterized transverse-field Ising quench with local observables.
//!
//! The six-qubit chain uses
//!
//! `H = -J sum_i Z_i Z_{i+1} - h sum_i X_i`
//!
//! and starts in `|000000>`. Each row evolves the state to a new time from
//! that same initial state, then prints the energy `<H>`, the edge
//! magnetization `<Z_0>`, and the von Neumann entropy of the left half in
//! nats. The two Trotter orders use the same number of steps so their
//! product-formula approximations can be compared directly.

use prism_q::{CircuitBuilder, PauliObservable, PauliTerm, TrotterOrder, simulate};

const NUM_QUBITS: usize = 6;
const HALF_CHAIN: [usize; 3] = [0, 1, 2];
const COUPLING_STRENGTH: f64 = 1.0;
const TRANSVERSE_FIELD_STRENGTH: f64 = 0.7;
const TROTTER_STEPS: usize = 4;
const SEED: u64 = 42;
const TIMES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

#[derive(Debug, Clone, Copy)]
struct Observables {
    energy: f64,
    magnetization: f64,
    entropy: f64,
}

fn ising_hamiltonian() -> PauliObservable {
    PauliObservable::from_terms(
        (0..NUM_QUBITS - 1)
            .map(|qubit| {
                (
                    -COUPLING_STRENGTH,
                    vec![PauliTerm::z(qubit), PauliTerm::z(qubit + 1)],
                )
            })
            .chain(
                (0..NUM_QUBITS)
                    .map(|qubit| (-TRANSVERSE_FIELD_STRENGTH, vec![PauliTerm::x(qubit)])),
            ),
    )
    .expect("the Ising observable is valid")
}

fn evolve(hamiltonian: &PauliObservable, time: f64, order: TrotterOrder) -> Observables {
    // No initial_state call is needed. PRISM-Q starts a circuit in |0...0>.
    let circuit = CircuitBuilder::new(NUM_QUBITS)
        .trotter(hamiltonian, time, TROTTER_STEPS, order)
        .build();

    let energy = simulate(&circuit)
        .seed(SEED)
        .observable_expectation(hamiltonian)
        .expect("energy expectation failed")
        .mean;
    let magnetization = simulate(&circuit)
        .seed(SEED)
        .observable_expectation(
            &PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])])
                .expect("magnetization observable is valid"),
        )
        .expect("magnetization expectation failed")
        .mean;
    let entropy = simulate(&circuit)
        .seed(SEED)
        .entanglement_entropy(&HALF_CHAIN)
        .expect("entanglement entropy failed")
        .entropy;

    Observables {
        energy,
        magnetization,
        entropy,
    }
}

fn check_observables(time: f64, observables: Observables) {
    assert!(observables.energy.is_finite());
    assert!(observables.magnetization.is_finite());
    assert!(observables.entropy.is_finite());
    assert!((-1.0 - 1e-12..=1.0 + 1e-12).contains(&observables.magnetization));
    assert!(
        (-1e-12..=(HALF_CHAIN.len() as f64 * std::f64::consts::LN_2) + 1e-12)
            .contains(&observables.entropy)
    );

    if time == 0.0 {
        let expected_energy = -COUPLING_STRENGTH * (NUM_QUBITS - 1) as f64;
        assert!((observables.energy - expected_energy).abs() < 1e-12);
        assert!((observables.magnetization - 1.0).abs() < 1e-12);
        assert!(observables.entropy.abs() < 1e-12);
    }
}

fn main() {
    let hamiltonian = ising_hamiltonian();

    println!(
        "6-qubit transverse-field Ising quench, J={COUPLING_STRENGTH}, \
         h={TRANSVERSE_FIELD_STRENGTH}, steps={TROTTER_STEPS}"
    );
    println!("time  order   <H>          <Z_0>        S_half (nats)");
    println!("----  ------  -----------  -----------  --------------");

    for &time in &TIMES {
        for (order, order_name) in [
            (TrotterOrder::First, "first"),
            (TrotterOrder::Second, "second"),
        ] {
            let observables = evolve(&hamiltonian, time, order);
            check_observables(time, observables);
            println!(
                "{time:>4.2}  {order_name:<6}  {energy:>11.7}  {magnetization:>11.7}  {entropy:>14.7}",
                energy = observables.energy,
                magnetization = observables.magnetization,
                entropy = observables.entropy,
            );
        }
    }
}
