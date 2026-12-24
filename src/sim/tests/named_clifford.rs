//! `Auto` on Clifford circuits whose gates arrive as matrices or angles.

use super::*;
use crate::circuit::openqasm;
use crate::engines::shadow::ShadowEnsemble;

/// Narrowest circuit the rewrite takes when a dense run would fit.
const N: usize = MIN_AUTO_CLIFFORD_REGISTER_QUBITS;

/// Spellings of a Hadamard: the name, the same matrix, and the matrix times a phase.
const HADAMARDS: [&str; 3] = ["h", "u(pi/2,0,pi)", "U(pi/2,0,pi)"];

/// Layers of Hadamard, S and CX on `n` qubits, entangled past any small bond. `h` and
/// `s` spell the two single-qubit gates.
fn layered(n: usize, h: &str, s: &str, measured: bool) -> Circuit {
    let mut state = 12345u64;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % bound
    };
    let mut qasm = format!("OPENQASM 3.0;\nqubit[{n}] q;\nbit[{n}] c;\n");
    for _ in 0..8 {
        for q in 0..n {
            let gate = if next(2) == 0 { h } else { s };
            qasm += &format!("{gate} q[{q}];\n");
        }
        for _ in 0..n / 2 {
            let control = next(n);
            let target = (control + 1 + next(n - 1)) % n;
            qasm += &format!("cx q[{control}], q[{target}];\n");
        }
    }
    if measured {
        qasm += "c = measure q;\n";
    }
    openqasm::parse(&qasm).unwrap()
}

/// `body` on [`N`] qubits.
fn wide(body: &str) -> Circuit {
    openqasm::parse(&format!("OPENQASM 3.0;\nqubit[{N}] q;\n{body}")).unwrap()
}

fn z_string(n: usize) -> Vec<Vec<PauliTerm>> {
    vec![vec![PauliTerm::z(0)], (0..n).map(PauliTerm::z).collect()]
}

#[test]
fn every_spelling_of_a_clifford_gets_the_plan_of_the_named_one() {
    for n in [N, 40] {
        let named = layered(n, "h", "s", true);
        let named_unitary = layered(n, "h", "s", false);
        let observables = z_string(n);
        for h in HADAMARDS {
            for s in ["s", "rz(pi/2)", "p(pi/2)", "U(0,0,pi/2)"] {
                let label = format!("{n} qubits, {h}, {s}");
                let circuit = layered(n, h, s, true);
                for query in [Query::Shots(50), Query::Counts(50)] {
                    let want = simulate(&named).plan(query).unwrap();
                    let plan = simulate(&circuit).plan(query).unwrap();
                    assert_eq!(plan.backend, want.backend, "{label}, {query:?}");
                    assert_eq!(plan.rule, want.rule, "{label}, {query:?}");
                    assert_eq!(plan.exactness, PlannedExactness::Exact, "{label}");
                }
                let circuit = layered(n, h, s, false);
                for query in [Query::Marginals, Query::Expectation(&observables)] {
                    let want = simulate(&named_unitary).plan(query).unwrap();
                    let plan = simulate(&circuit).plan(query).unwrap();
                    assert_eq!(plan.backend, want.backend, "{label}, {query:?}");
                    assert_eq!(plan.rule, want.rule, "{label}, {query:?}");
                    assert_eq!(plan.exactness, PlannedExactness::Exact, "{label}");
                }
            }
        }
    }
}

#[test]
fn a_wide_clifford_written_as_matrices_samples_exactly() {
    let named = layered(40, "h", "s", true);
    let want = simulate(&named).seed(7).shots(64).unwrap();
    let want_counts = simulate(&named).seed(7).sample_counts(64).unwrap();
    for h in &HADAMARDS[1..] {
        let circuit = layered(40, h, "rz(pi/2)", true);
        let request = || simulate(&circuit).require_exact().seed(7);
        assert_eq!(request().shots(64).unwrap().shots, want.shots, "{h}");
        assert_eq!(
            request().sample_counts(64).unwrap().counts,
            want_counts.counts,
            "{h}"
        );
    }
}

/// Every query that cannot show a phase, against the dense run of the circuit as written.
#[test]
fn the_named_form_answers_as_the_circuit_as_written() {
    // Named, unnamed, rotation, controlled and two-qubit spellings, some with a phase.
    let source = "\
        U(pi/2,0,pi) q[0];\nu(pi/2,pi/2,pi) q[1];\nrx(pi/2) q[2];\nry(-pi/2) q[3];\n\
        cx q[0], q[1];\nctrl @ U(0,0,pi) q[1], q[2];\ncx q[2], q[3];\n\
        U(pi/2,pi,pi/2) q[1];\nrz(3*pi/2) q[2];\nrzz(pi/2) q[0], q[3];\nu(pi/2,0,pi) q[3];\n";
    let circuit = wide(source);
    assert!(!circuit.is_clifford_only());
    let auto = || simulate(&circuit).seed(3);
    let dense = || simulate(&circuit).backend(BackendKind::Statevector).seed(3);
    let close = |a: &[f64], b: &[f64], what: &str| {
        assert_eq!(a.len(), b.len(), "{what}");
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-10, "{what}: {a} against {b}");
        }
    };

    let probabilities = |outcome: RunOutcome| outcome.probabilities.unwrap().to_vec();
    close(
        &probabilities(auto().run().unwrap()),
        &probabilities(dense().run().unwrap()),
        "run",
    );
    close(
        &auto().probabilities_of(&[3, 1]).unwrap(),
        &dense().probabilities_of(&[3, 1]).unwrap(),
        "probabilities_of",
    );
    let flat = |result: MarginalsResult| -> Vec<f64> {
        result.marginals.iter().flat_map(|&(a, b)| [a, b]).collect()
    };
    close(
        &flat(auto().marginals().unwrap()),
        &flat(dense().marginals().unwrap()),
        "marginals",
    );
    let mut observables = Vec::new();
    for a in 0..4 {
        for b in (0..4).filter(|&b| b != a) {
            for first in [PauliTerm::x(a), PauliTerm::y(a), PauliTerm::z(a)] {
                for second in [PauliTerm::x(b), PauliTerm::y(b), PauliTerm::z(b)] {
                    observables.push(vec![first, second]);
                }
            }
        }
    }
    close(
        &auto().expectation_values(&observables).unwrap(),
        &dense().expectation_values(&observables).unwrap(),
        "expectation_values",
    );
    close(
        &[auto().entanglement_entropy(&[0, 1]).unwrap().entropy],
        &[dense().entanglement_entropy(&[0, 1]).unwrap().entropy],
        "entanglement_entropy",
    );
    auto()
        .classical_shadows(ShadowEnsemble::LocalPauli, 8)
        .unwrap();

    let batch = run_batch(std::slice::from_ref(&circuit), BackendKind::Auto, 3).unwrap();
    close(
        &probabilities(batch.into_iter().next().unwrap()),
        &probabilities(auto().run().unwrap()),
        "run_batch",
    );
}

#[test]
fn a_guarded_matrix_gate_is_rewritten_under_its_guard() {
    let source = |x: &str, h: &str| {
        format!(
            "bit[3] c;\n{h} q[0];\nc[0] = measure q[0];\n\
             if (c[0]) {{ {x} q[1]; }}\ncx q[1], q[2];\nc[1] = measure q[1];\nc[2] = measure q[2];\n"
        )
    };
    let circuit = wide(&source("U(pi,0,pi)", "U(pi/2,0,pi)"));
    let result = simulate(&circuit).seed(11).shots(200).unwrap();
    assert!(result.shots.iter().all(|s| s[0] == s[1] && s[1] == s[2]));
    assert!(result.shots.iter().any(|s| s[0]) && result.shots.iter().any(|s| !s[0]));
}

#[test]
fn a_state_vector_keeps_the_phase_the_matrix_carries() {
    let circuit = wide("U(pi/2,0,pi) q[0];");
    let state = simulate(&circuit).seed(1).state_vector().unwrap();
    // `U(pi/2, 0, pi)` is a Hadamard times `e^{i pi/4}`.
    for amplitude in &state[..2] {
        assert!((amplitude.re - 0.5).abs() < 1e-12 && (amplitude.im - 0.5).abs() < 1e-12);
    }
}

#[test]
fn circuits_outside_the_rewrite_keep_their_own_form() {
    let limits = ResolvedLimits::process_default();
    let form = |circuit: &Circuit| named_clifford_form(circuit, &limits);
    assert!(form(&wide("U(pi/2,0,pi) q[0];\ncx q[0], q[1];")).is_some());
    assert!(form(&wide("rz(pi/2 + 1e-9) q[0];\ncx q[0], q[1];")).is_none());
    assert!(form(&wide("U(pi/2,0,pi) q[0];\nt q[1];")).is_none());
    assert!(form(&layered(N, "h", "s", true)).is_none());

    // A scaled matrix is no Clifford, though it is one up to its scale.
    let two = num_complex::Complex64::new(2.0, 0.0);
    let zero = num_complex::Complex64::new(0.0, 0.0);
    for gate in [
        Gate::Fused(Box::new([[two, zero], [zero, two]])),
        Gate::Fused(Box::new([[zero, two], [two, zero]])),
    ] {
        let mut scaled = Circuit::new(N, 0);
        scaled.add_gate(gate, &[0]);
        scaled.add_gate(Gate::Cx, &[0, 1]);
        assert!(form(&scaled).is_none());
    }

    // An explicit backend runs the circuit as written, and the plan says so.
    let matrices = layered(N, "U(pi/2,0,pi)", "s", true);
    let plan = simulate(&matrices).plan(Query::Shots(10)).unwrap();
    assert!(
        plan.alternatives
            .iter()
            .any(|(backend, _)| *backend == ResolvedBackend::Stabilizer)
    );
    assert!(
        simulate(&matrices)
            .backend(BackendKind::Stabilizer)
            .seed(1)
            .shots(10)
            .is_err()
    );
}

#[test]
fn a_narrow_circuit_stays_on_its_dense_run_unless_the_cap_is_below_it() {
    let circuit = layered(N - 1, "U(pi/2,0,pi)", "s", true);
    let plan = simulate(&circuit).plan(Query::Shots(10)).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Statevector);
    let capped = Limits::new().max_statevector_qubits(N - 2);
    let plan = simulate(&circuit)
        .limits(capped)
        .plan(Query::Shots(10))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::CompiledStabilizer);
}

#[test]
fn a_weighted_observable_keeps_its_variance_where_a_dense_run_fits() {
    let observable = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0)]),
        (0.25, vec![PauliTerm::x(1), PauliTerm::x(2)]),
    ])
    .unwrap();
    let circuit = layered(N, "U(pi/2,0,pi)", "s", false);
    let request = || simulate(&circuit).seed(5);
    let result = request().observable_expectation(&observable).unwrap();
    assert!(result.variance.is_some());
    let plan = request().plan(Query::Observable(&observable)).unwrap();
    assert_eq!(plan.backend, result.metadata.backend);

    let wide = layered(40, "U(pi/2,0,pi)", "s", false);
    let request = || simulate(&wide).seed(5);
    let result = request()
        .require_exact()
        .observable_expectation(&observable)
        .unwrap();
    let plan = request().plan(Query::Observable(&observable)).unwrap();
    assert_eq!(plan.backend, result.metadata.backend);
}

/// A prepared circuit leaves its held route on the bindings `Auto` reads as Clifford.
#[test]
fn a_prepared_circuit_bound_to_clifford_angles_answers_as_simulate() {
    use crate::circuit::Parameters;
    use std::f64::consts::{FRAC_PI_2, PI};
    let mut template = Circuit::new(N, N);
    for layer in 0..2 {
        for q in 0..N {
            template.add_gate(Gate::Ry(0.1 * (q + 1) as f64), &[q]);
            template.add_gate(Gate::Rz(0.2 * (q + layer + 1) as f64), &[q]);
        }
        for q in 0..N - 1 {
            template.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let unitary = template.clone();
    for q in 0..N {
        template.add_measure(q, q);
    }
    let slots = Parameters::all_rotations(&template).num_slots();
    let clifford: Vec<f64> = (0..slots).map(|i| [FRAC_PI_2, PI, 0.0][i % 3]).collect();
    let generic: Vec<f64> = (0..slots).map(|i| 0.3 + 0.1 * i as f64).collect();
    let observables = z_string(N);

    let params = Parameters::all_rotations(&template);
    let mut measured = crate::PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    let mut pure = crate::PreparedCircuit::new(unitary.clone(), params.clone()).unwrap();
    for values in [&generic, &clifford, &generic] {
        let bound = params.bind(&template, values).unwrap();
        let want = simulate(&bound).seed(9).shots(40).unwrap();
        let got = measured.shots(values, 40, 9).unwrap();
        assert_eq!(got.shots, want.shots);
        assert_eq!(got.metadata.backend, want.metadata.backend);
        let want = simulate(&bound).seed(9).sample_counts(40).unwrap();
        assert_eq!(
            measured.sample_counts(values, 40, 9).unwrap().counts,
            want.counts
        );

        let bound = params.bind(&unitary, values).unwrap();
        let want = simulate(&bound).seed(9).run().unwrap();
        let got = pure.run(values, 9).unwrap();
        assert_eq!(got.metadata.backend, want.metadata.backend);
        let want = simulate(&bound)
            .seed(9)
            .expectation_values(&observables)
            .unwrap();
        let got = pure.expectation_values(values, &observables, 9).unwrap();
        for (got, want) in got.iter().zip(&want) {
            assert!((got - want).abs() < 1e-10, "{got} against {want}");
        }
    }
}
