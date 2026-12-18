use prism_q::circuits::{ghz_circuit, hardware_efficient_ansatz};
use prism_q::{CircuitBuilder, Limits, Query, analyze, analyze_detailed, simulate};

fn main() {
    let ghz = ghz_circuit(1000);
    let report = analyze(&ghz).expect("analysis failed");
    println!("{report}");

    let mut ghz_t = ghz_circuit(40);
    ghz_t.add_gate(prism_q::Gate::T, &[0]);
    let t_report = analyze(&ghz_t).expect("analysis failed");
    println!("{t_report}");

    let ansatz = hardware_efficient_ansatz(24, 3, 42);
    let constrained = simulate(&ansatz)
        .limits(Limits::new().max_statevector_qubits(16))
        .require_exact()
        .analyze(Query::Marginals)
        .expect("analysis failed");
    println!("{}", constrained.display_detailed());

    let bell = CircuitBuilder::new(2).h(0).cx(0, 1).build();
    let detailed = analyze_detailed(&bell).expect("analysis failed");
    println!("Detailed candidate count: {}", detailed.candidates.len());
    println!("JSON bytes: {}", detailed.to_json().len());
}
