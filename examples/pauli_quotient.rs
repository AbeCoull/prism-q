//! Exact gradients of a 64-qubit chain from one compiled Pauli quotient graph.

use prism_q::engines::unified_pauli::quotient::{PauliQuotientOptions, QuotientOrdering};
use prism_q::{CircuitBuilder, PauliObservable, PauliTerm, PreparedCircuit, PrismError};

fn main() -> Result<(), PrismError> {
    let n = 64;
    let rounds = 3;
    let mut builder = CircuitBuilder::new(n);
    for round in 0..rounds {
        for q in 0..n {
            builder.ry(0.0, q).param(3 * round);
        }
        for q in 0..n - 1 {
            builder.rzz(0.0, q, q + 1).param(3 * round + 1);
        }
        for q in 0..n {
            builder.rx(0.0, q).param(3 * round + 2);
        }
    }
    let (circuit, params) = builder.build_parametric();
    let energy = PauliObservable::from_terms(
        (0..n - 1).map(|q| (-1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)])),
    )?;
    let mut prepared = PreparedCircuit::new(circuit, params)?;

    let options = PauliQuotientOptions::default().with_expected_evaluations(100);
    let compiled = prepared.compile_pauli_quotient(&energy, &options)?;
    println!("{}\n", compiled.report());

    let mut theta = vec![0.2; compiled.num_params()];
    for step in 0..=100 {
        let (value, gradient) = compiled.eval_and_grad(&theta)?;
        if step % 25 == 0 {
            println!("step {step:>3}: energy {value:.6}");
        }
        for (t, g) in theta.iter_mut().zip(&gradient) {
            *t -= 0.001 * g;
        }
    }

    // A limit is a hard stop, never a truncation.
    let tight = options
        .with_ordering(QuotientOrdering::Original)
        .with_max_terms(4);
    match prepared.compile_pauli_quotient(&energy, &tight) {
        Err(PrismError::ResourceLimit(limit)) => println!("\nfour strings are too few: {limit}"),
        Err(other) => return Err(other),
        Ok(_) => println!("\nfour strings are enough"),
    }
    Ok(())
}
