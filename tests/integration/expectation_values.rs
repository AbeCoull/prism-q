//! Public API coverage for `run_expectation_values` and
//! `Simulate::expectation_values`.

use crate::common;
use common::circuits::bell;

use prism_q::gates::Gate;
use prism_q::sim::{run_expectation_values, run_observable_expectation};
use prism_q::{
    BackendKind, Circuit, NoiseModel, PauliAxis, PauliObservable, PauliTerm, ResolvedBackend,
    SpdTruncation, density_matrix_expectation_values, simulate,
};

const TOL: f64 = 1e-10;

#[test]
fn clifford_expectations_are_exact() {
    // Bell state: <ZZ>=<XX>=1, <YY>=-1, <Z0>=0, and the empty (identity) = 1.
    let vals = run_expectation_values(
        &bell(),
        &[
            vec![PauliTerm::z(0), PauliTerm::z(1)],
            vec![PauliTerm::x(0), PauliTerm::x(1)],
            vec![PauliTerm::y(0), PauliTerm::y(1)],
            vec![PauliTerm::z(0)],
            vec![],
        ],
        42,
    )
    .unwrap();
    common::assert_probs_close(&vals, &[1.0, 1.0, -1.0, 0.0, 1.0], TOL, "expectation");
}

#[test]
fn plus_state_single_qubit() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    let vals = run_expectation_values(
        &c,
        &[
            vec![PauliTerm::x(0)],
            vec![PauliTerm::y(0)],
            vec![PauliTerm::z(0)],
        ],
        42,
    )
    .unwrap();
    common::assert_probs_close(&vals, &[1.0, 0.0, 0.0], TOL, "expectation");
}

#[test]
fn non_clifford_statevector_route_matches_analytic() {
    let theta = 0.7_f64;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(theta), &[0]);
    // Rx(theta)|0>: <X>=0, <Y>=-sin(theta), <Z>=cos(theta).
    let vals = run_expectation_values(
        &c,
        &[
            vec![PauliTerm::x(0)],
            vec![PauliTerm::y(0)],
            vec![PauliTerm::z(0)],
        ],
        42,
    )
    .unwrap();
    common::assert_probs_close(&vals, &[0.0, -theta.sin(), theta.cos()], TOL, "expectation");
}

#[test]
fn clifford_route_matches_statevector_route() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::S, &[0]);
    let observables = [
        vec![PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)],
        vec![PauliTerm::z(0), PauliTerm::z(2)],
        vec![PauliTerm::new(1, PauliAxis::X)],
    ];
    let auto = run_expectation_values(&c, &observables, 42).unwrap();
    let sv = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    common::assert_probs_close(&auto, &sv, TOL, "expectation");
}

#[test]
fn clifford_t_deterministic_pauli_matches_statevector() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[1]);
    let observables = [
        vec![PauliTerm::x(0), PauliTerm::x(1)],
        vec![PauliTerm::z(0)],
    ];
    let sv = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    let spd = simulate(&c)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        })
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    common::assert_probs_close(&spd, &sv, 1e-9, "expectation");
}

#[test]
fn stochastic_pauli_seeds_each_observable_independently() {
    // H,T,H gives a stochastic estimate; two identical observables must draw
    // from distinct sample streams rather than sharing one seed.
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::H, &[0]);
    let z0 = vec![PauliTerm::z(0)];
    let vals = simulate(&c)
        .backend(BackendKind::StochasticPauli { num_samples: 64 })
        .seed(42)
        .expectation_values(&[z0.clone(), z0])
        .unwrap();
    assert!(vals[0] != vals[1], "identical observables shared a seed");
}

#[test]
fn invalid_observable_is_rejected() {
    use prism_q::PrismError::{InvalidParameter, InvalidQubit};
    let c = bell();
    assert!(matches!(
        run_expectation_values(&c, &[vec![PauliTerm::z(5)]], 42).unwrap_err(),
        InvalidQubit { .. }
    ));
    assert!(matches!(
        run_expectation_values(&c, &[vec![PauliTerm::z(0), PauliTerm::x(0)]], 42).unwrap_err(),
        InvalidParameter { .. }
    ));
}

#[test]
fn non_unitary_circuit_is_rejected() {
    let qasm = "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nh q[0];\nc[0] = measure q[0];";
    let c = prism_q::circuit::openqasm::parse(qasm).unwrap();
    let observables: [&[Vec<PauliTerm>]; 2] = [&[], &[vec![PauliTerm::z(0)]]];
    for backend in [
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        },
        BackendKind::StochasticPauli { num_samples: 16 },
    ] {
        for obs in observables {
            let err = simulate(&c)
                .backend(backend.clone())
                .seed(42)
                .expectation_values(obs)
                .unwrap_err();
            assert!(
                matches!(err, prism_q::PrismError::IncompatibleBackend { .. }),
                "{backend:?} accepted a non-unitary circuit"
            );
        }
    }
}

// ===== backends that hold a polynomial-size state =====

/// Observables that mix all three axes over a non-Clifford, entangled state.
/// Wide enough that a backend confusing qubit order or dropping a factor
/// cannot land on the statevector value by accident.
fn mixed_axis_observables() -> [Vec<PauliTerm>; 5] {
    [
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::y(3)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(2)],
        vec![
            PauliTerm::y(0),
            PauliTerm::x(2),
            PauliTerm::z(4),
            PauliTerm::y(5),
        ],
        vec![],
    ]
}

fn entangled_non_clifford(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.3 + 0.15 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::Cx, &[0, n - 1]);
    c
}

fn assert_matches_statevector(label: &str, backend: BackendKind, circuit: &Circuit) {
    let observables = mixed_axis_observables();
    let sv = simulate(circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    let got = simulate(circuit)
        .backend(backend)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    common::assert_probs_close(&got, &sv, 1e-9, label);
}

#[test]
fn mps_expectation_values_match_statevector() {
    assert_matches_statevector(
        "mps expectation",
        BackendKind::Mps {
            max_bond_dim: 1 << 8,
        },
        &entangled_non_clifford(6),
    );
}

// SWAP routing permutes the site layout, so the observable's logical qubits
// no longer index the sites they started on.
#[test]
fn mps_expectation_values_survive_swap_routing() {
    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.25 * (q + 1) as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Cx, &[1, 4]);
    assert_matches_statevector(
        "mps expectation swap routed",
        BackendKind::Mps {
            max_bond_dim: 1 << 8,
        },
        &c,
    );
}

#[test]
fn sparse_expectation_values_match_statevector() {
    assert_matches_statevector(
        "sparse expectation",
        BackendKind::Sparse,
        &entangled_non_clifford(6),
    );
}

#[test]
fn factored_expectation_values_match_statevector() {
    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.4 + 0.1 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Cx, &[4, 5]);
    assert_matches_statevector("factored expectation blocks", BackendKind::Factored, &c);
}

#[test]
fn factored_expectation_values_match_statevector_when_fully_merged() {
    assert_matches_statevector(
        "factored expectation merged",
        BackendKind::Factored,
        &entangled_non_clifford(6),
    );
}

// The product state factorizes an observable into one closed-form factor per
// qubit. The statevector is the reference for the signs, which is the half of
// those closed forms hand algebra gets wrong.
#[test]
fn product_expectation_values_match_statevector() {
    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.35 + 0.2 * q as f64), &[q]);
        c.add_gate(Gate::Rz(0.15 + 0.25 * q as f64), &[q]);
    }
    c.add_gate(Gate::T, &[3]);
    assert_matches_statevector("product expectation", BackendKind::ProductState, &c);
}

// Every single-qubit axis on every axis eigenstate, so a swapped sign or a
// swapped real and imaginary part in one closed form cannot hide behind the
// others averaging out.
#[test]
fn product_expectation_values_cover_each_axis_eigenstate() {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::Z, &[3]);
    c.add_gate(Gate::H, &[4]);
    c.add_gate(Gate::S, &[4]);
    c.add_gate(Gate::H, &[5]);
    c.add_gate(Gate::Sdg, &[5]);

    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    let observables: Vec<Vec<PauliTerm>> = (0..6)
        .flat_map(|q| axes.iter().map(move |&axis| vec![PauliTerm::new(q, axis)]))
        .collect();

    // q0 |0>, q1 |+>, q2 |1>, q3 |->, q4 |+i>, q5 |-i>.
    #[rustfmt::skip]
    let want = [
        0.0, 0.0, 1.0,
        1.0, 0.0, 0.0,
        0.0, 0.0, -1.0,
        -1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, -1.0, 0.0,
    ];
    let got = simulate(&c)
        .backend(BackendKind::ProductState)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    common::assert_probs_close(&got, &want, TOL, "expectation");
}

// The tensor network contracts to a dense statevector by construction, so it
// has no native observable path. The rejection has to name the backend that
// cannot serve the request, not the route that selected it.
#[test]
fn tensor_network_expectation_values_match_statevector() {
    assert_matches_statevector(
        "tensor network expectation",
        BackendKind::TensorNetwork,
        &entangled_non_clifford(6),
    );
}

// ---- batched traversal vs the per-observable loop ----

// Each of these backends evaluates a batch of observables in one pass over its
// state and a batch of one with the single-observable reduction. Batching
// reassociates the sum across observables and never within one, so the two must
// agree. The list alternates between the Z-only family and the family carrying
// an X or Y factor, since the batched pass splits on exactly that and has to
// interleave the halves back into request order; the empty observable is the
// identity, which touches no site at all. Comparing against the same backend
// one observable at a time rather than against the statevector, because a
// cross-backend check cannot witness a shared batched helper breaking.
fn batch_observables() -> [Vec<PauliTerm>; 6] {
    [
        vec![PauliTerm::x(0), PauliTerm::y(1)],
        vec![PauliTerm::z(2), PauliTerm::z(5)],
        vec![PauliTerm::y(4)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(3)],
        vec![],
        vec![PauliTerm::x(3), PauliTerm::z(5)],
    ]
}

fn assert_batch_matches_per_observable_loop(label: &str, backend: BackendKind, circuit: &Circuit) {
    let observables = batch_observables();
    let batched = simulate(circuit)
        .backend(backend.clone())
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    let one_at_a_time: Vec<f64> = observables
        .iter()
        .map(|obs| {
            simulate(circuit)
                .backend(backend.clone())
                .seed(42)
                .expectation_values(std::slice::from_ref(obs))
                .unwrap()[0]
        })
        .collect();
    common::assert_probs_close(&batched, &one_at_a_time, 1e-12, label);
}

#[test]
fn factored_batch_matches_the_per_observable_loop() {
    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.4 + 0.1 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Cx, &[4, 5]);
    assert_batch_matches_per_observable_loop("factored batch blocks", BackendKind::Factored, &c);
    assert_batch_matches_per_observable_loop(
        "factored batch merged",
        BackendKind::Factored,
        &entangled_non_clifford(6),
    );
}

#[test]
fn sparse_batch_matches_the_per_observable_loop() {
    assert_batch_matches_per_observable_loop(
        "sparse batch",
        BackendKind::Sparse,
        &entangled_non_clifford(6),
    );
}

// The identity environment right of an observable's last site is closed against
// the swept environment as a trace, so it enters transposed. A chain of real
// site tensors makes both matrices real symmetric and hides a wrong transpose;
// the diagonal T alone does not help, because its phase cancels in the
// environment contraction. Rx after T is what puts an imaginary part in the
// environments, and the statevector value is the independent authority for it.
fn complex_environment_chain(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.3 + 0.15 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::T, &[q]);
        c.add_gate(Gate::Rx(0.2 + 0.1 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, n - 1]);
    c.add_gate(Gate::Cx, &[2, 4]);
    c
}

#[test]
fn mps_batch_matches_the_per_observable_loop() {
    let mps = BackendKind::Mps {
        max_bond_dim: 1 << 8,
    };
    assert_batch_matches_per_observable_loop("mps batch", mps.clone(), &entangled_non_clifford(6));
    assert_batch_matches_per_observable_loop(
        "mps batch complex environments",
        mps.clone(),
        &complex_environment_chain(6),
    );
    assert_matches_statevector(
        "mps expectation complex environments",
        mps,
        &complex_environment_chain(6),
    );
}

// SWAP routing permutes the site layout, so the first and last site an
// observable touches are not its first and last logical qubit, and the shared
// identity environments are read at the routed positions.
#[test]
fn mps_batch_matches_the_per_observable_loop_under_swap_routing() {
    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.25 * (q + 1) as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Cx, &[1, 4]);
    assert_batch_matches_per_observable_loop(
        "mps batch swap routed",
        BackendKind::Mps {
            max_bond_dim: 1 << 8,
        },
        &c,
    );
}

#[test]
fn density_matrix_batch_matches_the_per_observable_loop() {
    let circuit = entangled_non_clifford(6);
    let observables = batch_observables();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let batched =
        density_matrix_expectation_values(&circuit, &observables, Some(&noise), 42).unwrap();
    let one_at_a_time: Vec<f64> = observables
        .iter()
        .map(|obs| {
            density_matrix_expectation_values(&circuit, std::slice::from_ref(obs), Some(&noise), 42)
                .unwrap()[0]
        })
        .collect();
    common::assert_probs_close(&batched, &one_at_a_time, 1e-12, "density matrix batch");
}

// The native path validates observables before it runs, so a bad qubit index
// costs nothing on a circuit the statevector could not hold.
#[test]
fn invalid_observable_is_rejected_on_the_native_path() {
    use prism_q::PrismError::{InvalidParameter, InvalidQubit};
    let c = entangled_non_clifford(5);
    let mps = BackendKind::Mps {
        max_bond_dim: 1 << 8,
    };
    assert!(matches!(
        simulate(&c)
            .backend(mps.clone())
            .seed(42)
            .expectation_values(&[vec![PauliTerm::z(9)]])
            .unwrap_err(),
        InvalidQubit { .. }
    ));
    assert!(matches!(
        simulate(&c)
            .backend(mps)
            .seed(42)
            .expectation_values(&[vec![PauliTerm::z(0), PauliTerm::x(0)]])
            .unwrap_err(),
        InvalidParameter { .. }
    ));
}

#[test]
fn statevector_route_matches_scalar_reference_above_the_parallel_norm_threshold() {
    // 2^16 amplitudes is where the dense route's normalization pass switches to
    // a parallel SIMD reduction, and 2^12 is below it. Both must agree with a
    // scalar sweep of the exported amplitudes.
    use prism_q::backend::Backend;
    use prism_q::backend::statevector::StatevectorBackend;
    use prism_q::circuits;

    for n in [12usize, 16] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, 42);
        let observables: Vec<Vec<PauliTerm>> = vec![
            vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::x(n / 2)],
        ];
        let got = run_expectation_values(&circuit, &observables, 42).unwrap();

        let mut backend = StatevectorBackend::new(42);
        prism_q::sim::run_on(&mut backend, &circuit).unwrap();
        let state = backend.export_statevector().unwrap();
        let norm: f64 = state.iter().map(|a| a.norm_sqr()).sum();

        let zz = 1usize | (1usize << (n - 1));
        let mut expect_zz = 0.0f64;
        for (i, amp) in state.iter().enumerate() {
            let sign = if (i & zz).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            expect_zz += sign * amp.norm_sqr();
        }
        let xmask = 1usize << (n / 2);
        let mut expect_x = 0.0f64;
        for (i, amp) in state.iter().enumerate() {
            expect_x += (state[i ^ xmask].conj() * amp).re;
        }

        common::assert_probs_close(
            &got,
            &[expect_zz / norm, expect_x / norm],
            TOL,
            "expectation",
        );
    }
}

// A batch of observables shares one traversal of the amplitude buffer, while a
// batch of one keeps the single-observable reduction. The two must agree, and
// the batch must return values in request order: the shared pass splits the
// list into a Z-only family and a family carrying an X or Y factor, then
// interleaves them back. Sizes straddle the parallel threshold at 2^16, and the
// observable order alternates between the two families so a mismatched
// interleave cannot pass.
#[test]
fn batched_observables_match_one_at_a_time() {
    use prism_q::circuits;

    for n in [12usize, 16, 17] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, 42);
        let observables: Vec<Vec<PauliTerm>> = vec![
            vec![PauliTerm::x(0), PauliTerm::y(1)],
            vec![PauliTerm::z(2), PauliTerm::z(n - 1)],
            vec![PauliTerm::y(n / 2)],
            vec![PauliTerm::z(n - 2)],
            vec![],
        ];

        let batched = run_expectation_values(&circuit, &observables, 42).unwrap();
        let one_at_a_time: Vec<f64> = observables
            .iter()
            .map(|obs| run_expectation_values(&circuit, std::slice::from_ref(obs), 42).unwrap()[0])
            .collect();

        common::assert_probs_close(&batched, &one_at_a_time, TOL, "expectation");
    }
}

// ---- Weighted observables ----

#[test]
fn grouped_observable_matches_the_per_term_weighted_sum() {
    use prism_q::circuits;

    for n in [8usize, 12] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, 42);
        let terms = circuits::jordan_wigner_hamiltonian(n, 300, 42);
        let observable = PauliObservable::from_terms(terms).unwrap();
        assert!(observable.num_groups() < observable.num_terms());

        let grouped = run_observable_expectation(&circuit, &observable, 42).unwrap();
        assert!(grouped.variance.is_some());
        assert_eq!(
            grouped.group_variances.as_ref().unwrap().len(),
            observable.num_groups()
        );

        let obs_vecs: Vec<Vec<PauliTerm>> = observable
            .terms()
            .iter()
            .map(|(_, factors)| factors.clone())
            .collect();
        let values = run_expectation_values(&circuit, &obs_vecs, 42).unwrap();
        let weighted: f64 = observable
            .terms()
            .iter()
            .zip(&values)
            .map(|((c, _), v)| c * v)
            .sum();
        assert!(
            (grouped.mean - weighted).abs() < 1e-12,
            "grouped mean {} vs per-term weighted sum {} at n={n}",
            grouped.mean,
            weighted
        );
    }
}

// Z-string products carry no phase, so <H^2> expands client-side through the
// per-term path and pins the single-group variance to Var(H) exactly.
#[test]
fn single_group_variance_matches_the_operator_square() {
    use prism_q::circuits;

    let n = 6;
    let circuit = circuits::hardware_efficient_ansatz(n, 2, 7);
    let strings: Vec<(f64, usize)> = vec![
        (0.5, 0b000001),
        (-1.25, 0b001010),
        (2.0, 0b110100),
        (0.75, 0b000110),
    ];
    let factors_of = |mask: usize| -> Vec<PauliTerm> {
        (0..n)
            .filter(|q| mask >> q & 1 == 1)
            .map(PauliTerm::z)
            .collect()
    };
    let observable =
        PauliObservable::from_terms(strings.iter().map(|&(c, mask)| (c, factors_of(mask))))
            .unwrap();
    assert_eq!(observable.num_groups(), 1);

    let result = run_observable_expectation(&circuit, &observable, 42).unwrap();

    let mut square_terms: Vec<Vec<PauliTerm>> = Vec::new();
    let mut square_coefficients = Vec::new();
    for &(ca, ma) in &strings {
        for &(cb, mb) in &strings {
            square_terms.push(factors_of(ma ^ mb));
            square_coefficients.push(ca * cb);
        }
    }
    let values = run_expectation_values(&circuit, &square_terms, 42).unwrap();
    let h_square: f64 = square_coefficients
        .iter()
        .zip(&values)
        .map(|(c, v)| c * v)
        .sum();
    let expected = h_square - result.mean * result.mean;
    assert!(
        (result.variance.unwrap() - expected).abs() < 1e-10,
        "grouped variance {} vs <H^2>-<H>^2 = {expected}",
        result.variance.unwrap()
    );
}

#[test]
fn clifford_route_reports_the_weighted_mean_without_variance() {
    let observable = PauliObservable::from_terms([
        (2.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-1.0, vec![PauliTerm::x(0), PauliTerm::x(1)]),
        (0.5, vec![]),
    ])
    .unwrap();
    let result = run_observable_expectation(&bell(), &observable, 42).unwrap();
    assert!((result.mean - 1.5).abs() < TOL);
    assert!(result.variance.is_none());
    assert!(result.std_error.is_none());
}

#[test]
fn explicit_statevector_reaches_the_grouped_route_on_clifford_circuits() {
    let observable = PauliObservable::from_terms([
        (2.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-1.0, vec![PauliTerm::x(0), PauliTerm::x(1)]),
        (0.5, vec![]),
    ])
    .unwrap();
    let result = simulate(&bell())
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&observable)
        .unwrap();
    assert!((result.mean - 1.5).abs() < TOL);
    // ZZ and XX split into two groups, and each is deterministic on the Bell
    // state, so every group variance vanishes.
    let group_variances = result.group_variances.unwrap();
    assert_eq!(group_variances.len(), 2);
    assert!(result.variance.unwrap().abs() < TOL);
}

#[test]
fn cross_backend_weighted_means_agree() {
    use prism_q::circuits;

    let n = 6;
    let circuit = circuits::hardware_efficient_ansatz(n, 1, 3);
    let terms = circuits::jordan_wigner_hamiltonian(n, 60, 5);
    let observable = PauliObservable::from_terms(terms).unwrap();

    let reference = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&observable)
        .unwrap();
    assert!(reference.variance.is_some());

    for kind in [
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::DensityMatrix,
        BackendKind::Factored,
    ] {
        let result = simulate(&circuit)
            .backend(kind.clone())
            .seed(42)
            .observable_expectation(&observable)
            .unwrap();
        assert!(
            (result.mean - reference.mean).abs() < 1e-9,
            "{kind:?} mean {} vs statevector {}",
            result.mean,
            reference.mean
        );
        assert!(result.variance.is_none(), "{kind:?} has no grouped route");
    }
}

#[test]
fn noisy_route_matches_density_matrix_expectations() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);

    let observable = PauliObservable::from_terms([
        (2.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(0)]),
    ])
    .unwrap();

    let result = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .observable_expectation(&observable)
        .unwrap();

    let obs_vecs: Vec<Vec<PauliTerm>> = observable
        .terms()
        .iter()
        .map(|(_, factors)| factors.clone())
        .collect();
    let values = density_matrix_expectation_values(&circuit, &obs_vecs, Some(&noise), 42).unwrap();
    let weighted: f64 = observable
        .terms()
        .iter()
        .zip(&values)
        .map(|((c, _), v)| c * v)
        .sum();
    assert!((result.mean - weighted).abs() < 1e-12);
    assert!(result.variance.is_none());
}

#[test]
fn initial_state_route_returns_the_weighted_mean() {
    use num_complex::Complex64;

    let s = std::f64::consts::FRAC_1_SQRT_2;
    let plus = [Complex64::new(s, 0.0), Complex64::new(s, 0.0)];
    let theta = 0.7_f64;
    let mut circuit = Circuit::new(1, 0);
    circuit.add_gate(Gate::Rz(theta), &[0]);

    let observable = PauliObservable::from_terms([(2.0, vec![PauliTerm::x(0)])]).unwrap();
    let result = simulate(&circuit)
        .initial_state(&plus)
        .seed(42)
        .observable_expectation(&observable)
        .unwrap();
    assert!((result.mean - 2.0 * theta.cos()).abs() < TOL);
    assert!(result.variance.is_none());
}

// Readout error acts on the measurement record, which an observable never
// sees, so a model carrying it is rejected the way `run` and `marginals`
// reject it rather than answered with a value `shots` would disagree with.
fn readout_fixture() -> (Circuit, NoiseModel, NoiseModel) {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::Ry(0.8), &[0]);
    circuit.add_gate(Gate::Ry(2.0), &[1]);
    let clean = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let mut with_readout = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    with_readout.with_readout_error(0.3, 0.0);
    (circuit, clean, with_readout)
}

// Leading Ry and Rx layers make all four Pauli letters reachable on every qubit;
// backward from `Z_0`, the Hadamard gives `X_0`, the CX ladder spreads it to `X`
// across the register, and each Rz then splits every term into two live branches,
// reaching `2^rotations`.
fn branching_ladder(rotations: usize) -> Circuit {
    let mut c = Circuit::new(rotations, 0);
    for q in 0..rotations {
        c.add_gate(Gate::Ry(0.4), &[q]);
    }
    for q in 0..rotations {
        c.add_gate(Gate::Rx(0.5), &[q]);
    }
    for q in 0..rotations {
        c.add_gate(Gate::Rz(0.7), &[q]);
    }
    for q in 1..rotations {
        c.add_gate(Gate::Cx, &[0, q]);
    }
    c.add_gate(Gate::H, &[0]);
    c
}

#[test]
fn budgeted_spd_is_reachable_from_the_builder() {
    use prism_q::PrismError;
    use prism_q::engines::unified_pauli::run_spd_observable_budgeted;

    let observables = [vec![PauliTerm::z(0)]];
    let grows = branching_ladder(21);

    let threshold = simulate(&grows)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        })
        .seed(42)
        .expectation_values(&observables);
    assert!(
        matches!(threshold, Err(PrismError::BackendUnsupported { .. })),
        "a threshold that prunes nothing should die at the term ceiling, got {threshold:?}"
    );

    let budget = 1 << 12;
    let reported = simulate(&grows)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Budget { max_terms: budget },
        })
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    let direct = run_spd_observable_budgeted(&grows, &observables[0], budget).unwrap();
    assert_eq!(reported.values[0], direct.mean);
    assert_eq!(
        reported.metadata.backend,
        ResolvedBackend::DeterministicPauli
    );
    assert!(!reported.metadata.is_exact());
    assert!(direct.total_discarded > 0.0);

    // A sum that never passes the budget discards nothing, so the same
    // selection is exact and the statevector agrees term for term.
    let held = branching_ladder(12);
    let values = simulate(&held)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Budget { max_terms: budget },
        })
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    let reference = simulate(&held)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    assert_eq!(
        run_spd_observable_budgeted(&held, &observables[0], budget)
            .unwrap()
            .total_discarded,
        0.0
    );
    common::assert_probs_close(&values, &reference, TOL, "expectation");
}

#[test]
fn a_zero_budget_is_rejected_rather_than_dropping_everything() {
    use prism_q::PrismError;
    let circuit = branching_ladder(8);
    let result = simulate(&circuit)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Budget { max_terms: 0 },
        })
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(0)]]);
    match result {
        Err(PrismError::InvalidParameter { message }) => {
            assert!(message.contains("term budget"), "{message}")
        }
        other => panic!("expected a zero budget to be rejected: {other:?}"),
    }
}

#[test]
fn budgeted_spd_marginals_hold_the_term_count() {
    use prism_q::circuits;

    let circuit = circuits::clifford_t_circuit(10, 20, 0.6, 42);
    let budget = simulate(&circuit)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Budget { max_terms: 1 << 12 },
        })
        .seed(42)
        .marginals()
        .unwrap();
    let reference = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();

    assert_eq!(budget.marginals.len(), circuit.num_qubits);
    for (q, ((p0, _), (r0, _))) in budget
        .marginals
        .iter()
        .zip(&reference.marginals)
        .enumerate()
    {
        assert!((p0 - r0).abs() < 1e-9, "qubit {q}: {p0} vs {r0}");
    }
}

fn assert_marginals_match_statevector(circuit: &Circuit, got: &[(f64, f64)]) {
    let reference = simulate(circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(got.len(), reference.marginals.len());
    for (q, (a, b)) in got.iter().zip(&reference.marginals).enumerate() {
        assert!(
            (a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12,
            "qubit {q}: {a:?} vs {b:?}"
        );
    }
}

#[test]
fn auto_marginals_leave_a_pauli_sum_past_the_term_ceiling_to_the_statevector() {
    use prism_q::{PrismError, run_spd};

    let mut ladder = Circuit::new(21, 0);
    for q in 0..21 {
        ladder.add_gate(Gate::H, &[q]);
    }
    for q in 0..21 {
        ladder.add_gate(Gate::T, &[q]);
    }
    for q in 0..21 {
        ladder.add_gate(Gate::H, &[q]);
    }
    for q in 0..21 {
        ladder.add_gate(Gate::T, &[q]);
    }
    for q in 0..21 {
        ladder.add_gate(Gate::T, &[q]);
    }
    for q in 1..21 {
        ladder.add_gate(Gate::Cx, &[0, q]);
    }
    ladder.add_gate(Gate::H, &[0]);
    assert!(matches!(
        run_spd(&ladder, 0.0, 65536),
        Err(PrismError::BackendUnsupported { .. })
    ));

    let auto = simulate(&ladder).seed(42).marginals().unwrap();
    assert_ne!(auto.metadata.backend, ResolvedBackend::DeterministicPauli);
    assert!(auto.metadata.is_exact());
    assert_marginals_match_statevector(&ladder, &auto.marginals);
}

#[test]
fn auto_marginals_read_a_few_t_gates_off_the_clifford_register() {
    let n = 16;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::T, &[q]);
    }
    for q in 0..n {
        c.add_gate(if q % 3 == 0 { Gate::S } else { Gate::H }, &[q]);
    }
    for q in (0..n - 1).step_by(2) {
        c.add_gate(Gate::Cx, &[q + 1, q]);
    }
    assert_eq!(c.t_count(), 8);

    let auto = simulate(&c).seed(42).marginals().unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::StabilizerRank);
    assert!(auto.metadata.is_exact());
    assert_marginals_match_statevector(&c, &auto.marginals);
}

#[test]
fn density_matrix_serves_expectation_values_without_noise() {
    let circuit = bell();
    let observables = [
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
        vec![PauliTerm::y(0)],
    ];

    let reported = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();

    common::assert_probs_close(&reported.values, &[1.0, 1.0, 0.0], TOL, "expectation");
    assert_eq!(reported.metadata.backend, ResolvedBackend::DensityMatrix);
}

// Each block of `block` qubits conserves its own Z parity through the `CZ` layers, so
// symmetry tapering removes one qubit per block.
fn block_parity_circuit(n: usize, block: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Rz(0.31 + 0.17 * (q + layer) as f64), &[q]);
        }
        for q in (0..n).filter(|q| q % block != block - 1) {
            let pair = [PauliTerm::x(q), PauliTerm::x(q + 1)];
            c.add_pauli_rotation(0.43 + 0.11 * (q + 2 * layer) as f64, &pair);
        }
        for q in 0..n {
            c.add_gate(Gate::Cz, &[q, (q + 1) % n]);
        }
    }
    c
}

// The statevector route never tapers a plain expectation, so it is the reference.
#[test]
fn tapered_expectations_match_the_statevector_through_cz() {
    for (kind, n, block) in [
        (BackendKind::DensityMatrix, 10, 10),
        (BackendKind::DensityMatrix, 10, 5),
        (BackendKind::Auto, 12, 4),
        (BackendKind::Auto, 12, 3),
    ] {
        let circuit = block_parity_circuit(n, block, 3);
        let mut obs = PauliObservable::new();
        for q in (0..n).filter(|q| q % block != block - 1) {
            let weight = 1.0 + 0.1 * q as f64;
            obs.add_term(weight, vec![PauliTerm::x(q), PauliTerm::y(q + 1)])
                .unwrap();
            obs.add_term(weight, vec![PauliTerm::x(q), PauliTerm::x(q + 1)])
                .unwrap();
        }
        let run = |kind: BackendKind| {
            simulate(&circuit)
                .backend(kind)
                .seed(42)
                .observable_variance(&obs)
                .unwrap()
        };
        let mean = |kind: BackendKind| {
            simulate(&circuit)
                .backend(kind)
                .seed(42)
                .observable_expectation(&obs)
                .unwrap()
                .mean
        };
        let (want, got) = (run(BackendKind::Statevector), run(kind.clone()));
        let label = format!("{kind:?} {n}q in blocks of {block}");
        assert!((mean(kind.clone()) - want.mean).abs() < TOL, "{label}");
        assert!((got.mean - want.mean).abs() < TOL, "{label}");
        assert!((got.variance - want.variance).abs() < TOL, "{label}");
    }
}

#[test]
fn expectation_values_reject_readout_error() {
    use prism_q::PrismError;
    let (circuit, clean, with_readout) = readout_fixture();
    let observables = [vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
    match simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&with_readout)
        .seed(42)
        .expectation_values(&observables)
    {
        Err(PrismError::InvalidParameter { message }) => assert!(
            message.starts_with("expectation values") && message.contains("shots"),
            "the rejection names the terminal and one that applies readout, got {message}"
        ),
        other => panic!("expected expectation values to reject readout error: {other:?}"),
    }
    let values = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&clean)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    assert_eq!(values.len(), 2);
}

#[test]
fn observable_expectation_rejects_readout_error() {
    use prism_q::PrismError;
    let (circuit, clean, with_readout) = readout_fixture();
    let observable =
        PauliObservable::from_terms([(0.5, vec![PauliTerm::z(0)]), (1.5, vec![PauliTerm::z(1)])])
            .unwrap();
    match simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&with_readout)
        .seed(42)
        .observable_expectation(&observable)
    {
        Err(PrismError::InvalidParameter { message }) => assert!(
            message.starts_with("observable expectation") && message.contains("shots"),
            "the rejection names the terminal and one that applies readout, got {message}"
        ),
        other => panic!("expected observable expectation to reject readout error: {other:?}"),
    }
    let result = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&clean)
        .seed(42)
        .observable_expectation(&observable)
        .unwrap();
    assert!(result.mean.is_finite());
}

// ===== resets on the density matrix =====

/// `H q0; CX q0 q1; reset q0`: the reset leaves q0 in |0> and q1 maximally mixed.
fn reset_bell() -> (Circuit, Circuit) {
    let without_reset = bell();
    let mut with_reset = bell();
    with_reset.add_reset(0);
    (with_reset, without_reset)
}

fn assert_same_provenance(got: &prism_q::RunMetadata, want: &prism_q::RunMetadata) {
    assert_eq!(got.reason, want.reason);
    assert_eq!(got.backend, want.backend);
    assert_eq!(got.engine, want.engine);
    assert_eq!(got.exactness, want.exactness);
    assert_eq!(got.placement, want.placement);
}

#[test]
fn density_matrix_reset_reports_the_reset_free_metadata() {
    let (circuit, reference) = reset_bell();
    let observables = [vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
    let reported = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    let baseline = simulate(&reference)
        .backend(BackendKind::DensityMatrix)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    common::assert_probs_close(&reported.values, &[1.0, 0.0], TOL, "expectation");
    assert_eq!(
        reported.metadata.reason,
        prism_q::RouteRule::ExplicitBackend
    );
    assert_same_provenance(&reported.metadata, &baseline.metadata);
    let plan = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .seed(42)
        .plan(prism_q::Query::Expectation(&observables))
        .unwrap();
    assert_eq!(
        (plan.backend, plan.rule),
        (reported.metadata.backend, reported.metadata.reason)
    );

    let observable =
        PauliObservable::from_terms([(0.5, vec![PauliTerm::z(0)]), (2.0, vec![PauliTerm::z(1)])])
            .unwrap();
    let weighted = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .seed(42)
        .require_exact()
        .observable_expectation(&observable)
        .unwrap();
    let weighted_baseline = simulate(&reference)
        .backend(BackendKind::DensityMatrix)
        .seed(42)
        .observable_expectation(&observable)
        .unwrap();
    assert!((weighted.mean - 0.5).abs() < TOL, "mean {}", weighted.mean);
    assert_same_provenance(&weighted.metadata, &weighted_baseline.metadata);

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let noisy = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(noisy.metadata.reason, prism_q::RouteRule::ExactMixture);
}

#[test]
fn density_matrix_reset_honours_limits() {
    let (circuit, _) = reset_bell();
    let err = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .limits(prism_q::Limits::new().max_density_matrix_qubits(1))
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(0)]])
        .unwrap_err();
    assert!(
        matches!(err, prism_q::PrismError::ResourceLimit(_)),
        "expected the request limit to reject the run, got {err:?}"
    );
}

#[test]
fn density_matrix_reset_starts_from_the_initial_state() {
    use num_complex::Complex64;
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_reset(0);
    let mut start = vec![Complex64::new(0.0, 0.0); 4];
    start[2] = Complex64::new(1.0, 0.0);
    let values = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .initial_state(&start)
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]])
        .unwrap();
    common::assert_probs_close(&values, &[1.0, -1.0], TOL, "expectation");
}

#[test]
fn density_matrix_reset_from_a_start_state_reports_the_reset_free_rule() {
    use num_complex::Complex64;
    let (circuit, reference) = reset_bell();
    let mut start = vec![Complex64::new(0.0, 0.0); 4];
    start[2] = Complex64::new(1.0, 0.0);
    let observables = [vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
    let reported = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .initial_state(&start)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    let baseline = simulate(&reference)
        .backend(BackendKind::DensityMatrix)
        .initial_state(&start)
        .seed(42)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(reported.metadata.reason, prism_q::RouteRule::StartState);
    assert_same_provenance(&reported.metadata, &baseline.metadata);

    let plan = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .initial_state(&start)
        .seed(42)
        .plan(prism_q::Query::Expectation(&observables))
        .unwrap();
    let reference_plan = simulate(&reference)
        .backend(BackendKind::DensityMatrix)
        .initial_state(&start)
        .seed(42)
        .plan(prism_q::Query::Expectation(&observables))
        .unwrap();
    assert_eq!(plan.rule, prism_q::RouteRule::StartState);
    assert_eq!(
        (plan.backend, plan.rule),
        (reference_plan.backend, reference_plan.rule)
    );
}

#[test]
fn reset_rejection_names_the_density_matrix() {
    let (circuit, _) = reset_bell();
    let err = simulate(&circuit)
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(0)]])
        .unwrap_err();
    match err {
        prism_q::PrismError::IncompatibleBackend { reason, .. } => assert!(
            reason.contains("`BackendKind::DensityMatrix` evolves resets"),
            "got {reason}"
        ),
        other => panic!("expected IncompatibleBackend, got {other:?}"),
    }
}

#[test]
fn sampled_noisy_expectations_match_density_matrix() {
    use prism_q::{GateFilter, NoiseBuilder, NoiseChannel};

    let n = 8;
    let mut circuit = Circuit::new(n, 0);
    for _layer in 0..2 {
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.45), &[q]);
        }
        for q in (0..n - 1).step_by(2) {
            circuit.add_gate(Gate::Rzz(0.35), &[q, q + 1]);
        }
        for q in (1..n - 1).step_by(2) {
            circuit.add_gate(Gate::Rzz(0.35), &[q, q + 1]);
        }
    }
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        )
        .after_gates(
            GateFilter::all().arity(2),
            NoiseChannel::Depolarizing { p: 0.04 },
        )
        .build(&circuit)
        .unwrap();

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(3)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::y(2), PauliTerm::z(5)],
    ];

    let exact = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();

    for kind in [
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::Factored,
        BackendKind::Sparse,
        BackendKind::TensorNetwork,
    ] {
        let sampled = simulate(&circuit)
            .backend(kind.clone())
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&observables, 400)
            .unwrap();
        assert_eq!(sampled.values.len(), observables.len());
        let errors = sampled
            .std_errors
            .as_ref()
            .expect("sampled expectations report standard errors");
        assert_eq!(errors.len(), observables.len());
        assert_eq!(sampled.metadata.shots, Some(400));
        assert!(!sampled.metadata.is_exact());
        for (i, ((&got, &err), &want)) in sampled.values.iter().zip(errors).zip(&exact).enumerate()
        {
            let bound = (4.5 * err).max(0.05);
            assert!(
                (got - want).abs() <= bound,
                "{kind:?} obs {i}: got {got} +/- {err} vs exact {want} (bound {bound})"
            );
        }
    }
}

#[test]
fn sampled_noisy_expectations_validation_errors() {
    use prism_q::{NoiseModel, PrismError};

    let mut circuit = Circuit::new(2, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let obs = [vec![PauliTerm::z(0)]];
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);

    assert!(matches!(
        simulate(&circuit)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&obs, 0),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        simulate(&circuit)
            .noise(&noise)
            .require_exact()
            .seed(42)
            .expectation_values_sampled(&obs, 8),
        Err(PrismError::IncompatibleBackend { .. })
    ));
    assert!(matches!(
        simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&obs, 8),
        Err(PrismError::IncompatibleBackend { .. })
    ));

    let mut measured = circuit.clone();
    measured.add_measure(0, 0);
    let mut readout_noise = NoiseModel::uniform_depolarizing(&measured, 0.05);
    readout_noise.with_readout_error(0.05, 0.05);
    assert!(matches!(
        simulate(&measured)
            .noise(&readout_noise)
            .seed(42)
            .expectation_values_sampled(&obs, 8),
        Err(PrismError::IncompatibleBackend { .. })
    ));

    // Leakage channels are rejected on Pauli observables.
    let leak_noise = prism_q::NoiseBuilder::new()
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::Leakage { p: 0.05 },
        )
        .build(&circuit)
        .unwrap();
    assert!(matches!(
        simulate(&circuit)
            .noise(&leak_noise)
            .seed(42)
            .expectation_values_sampled(&obs, 8),
        Err(PrismError::IncompatibleBackend { .. })
    ));

    // Invalid and duplicate qubits in observables.
    assert!(matches!(
        simulate(&circuit)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&[vec![PauliTerm::z(9)]], 4),
        Err(PrismError::InvalidQubit { .. })
    ));
    assert!(matches!(
        simulate(&circuit)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&[vec![PauliTerm::z(0), PauliTerm::x(0)]], 4),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Initial density matrix is rejected.
    let mut dm = vec![num_complex::Complex64::new(0.0, 0.0); 16];
    dm[0] = num_complex::Complex64::new(1.0, 0.0);
    assert!(matches!(
        simulate(&circuit)
            .initial_density_matrix(&dm)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&obs, 4),
        Err(PrismError::IncompatibleBackend { .. })
    ));
}

#[test]
fn sampled_expectations_edge_cases_and_routes() {
    use num_complex::Complex64;
    use prism_q::NoiseModel;

    // Single trajectory, empty observables, identity observable, noiseless run.
    let mut bell = Circuit::new(2, 0);
    bell.add_gate(Gate::H, &[0]);
    bell.add_gate(Gate::Cx, &[0, 1]);

    let empty = simulate(&bell)
        .seed(42)
        .expectation_values_sampled(&[], 1)
        .unwrap();
    assert!(empty.values.is_empty());
    assert_eq!(empty.std_errors.as_deref(), Some(&[][..]));

    let single = simulate(&bell)
        .seed(42)
        .expectation_values_sampled(&[vec![], vec![PauliTerm::z(0), PauliTerm::z(1)]], 1)
        .unwrap();
    assert!((single.values[0] - 1.0).abs() < 1e-12);
    assert!((single.values[1] - 1.0).abs() < 1e-12);
    assert_eq!(single.std_errors.as_deref(), Some(&[0.0, 0.0][..]));

    // Clifford + Pauli noise on Stabilizer and FactoredStabilizer, plus ProductState.
    let noise = NoiseModel::uniform_depolarizing(&bell, 0.05);
    let obs = vec![vec![PauliTerm::z(0), PauliTerm::z(1)]];
    let exact = simulate(&bell)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for kind in [BackendKind::Stabilizer, BackendKind::FactoredStabilizer] {
        let got = simulate(&bell)
            .backend(kind)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&obs, 400)
            .unwrap();
        let err = got.std_errors.as_ref().unwrap()[0];
        assert!((got.values[0] - exact[0]).abs() <= (4.5 * err).max(0.05));
    }

    let mut prod = Circuit::new(2, 0);
    prod.add_gate(Gate::Ry(0.7), &[0]);
    prod.add_gate(Gate::Rx(0.4), &[1]);
    let prod_noise = NoiseModel::uniform_depolarizing(&prod, 0.05);
    let prod_got = simulate(&prod)
        .backend(BackendKind::ProductState)
        .noise(&prod_noise)
        .seed(42)
        .expectation_values_sampled(&obs, 200)
        .unwrap();
    let prod_exact = simulate(&prod)
        .backend(BackendKind::DensityMatrix)
        .noise(&prod_noise)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    let prod_err = prod_got.std_errors.as_ref().unwrap()[0];
    assert!((prod_got.values[0] - prod_exact[0]).abs() <= (4.5 * prod_err).max(0.05));

    // Reset circuit compared against exact DensityMatrix.
    let mut reset_c = Circuit::new(2, 0);
    reset_c.add_gate(Gate::H, &[0]);
    reset_c.add_gate(Gate::Cx, &[0, 1]);
    reset_c.add_reset(0);
    reset_c.add_gate(Gate::Ry(0.6), &[0]);
    let reset_noise = NoiseModel::uniform_depolarizing(&reset_c, 0.04);
    let reset_obs = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
    let reset_exact = simulate(&reset_c)
        .backend(BackendKind::DensityMatrix)
        .noise(&reset_noise)
        .seed(42)
        .expectation_values(&reset_obs)
        .unwrap();
    let reset_got = simulate(&reset_c)
        .backend(BackendKind::Statevector)
        .noise(&reset_noise)
        .seed(42)
        .expectation_values_sampled(&reset_obs, 400)
        .unwrap();
    for (i, ((&g, &e), &w)) in reset_got
        .values
        .iter()
        .zip(reset_got.std_errors.as_ref().unwrap())
        .zip(&reset_exact)
        .enumerate()
    {
        assert!(
            (g - w).abs() <= (4.5 * e).max(0.06),
            "reset obs {i}: got {g} +/- {e} vs {w}"
        );
    }

    // Initial state on Auto (Clifford circuit) routes to Statevector instead of Stabilizer.
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let amps = vec![
        Complex64::new(s, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(s, 0.0),
    ];
    let init_auto = simulate(&bell)
        .initial_state(&amps)
        .noise(&noise)
        .seed(42)
        .expectation_values_sampled(&obs, 32)
        .unwrap();
    let init_sv = simulate(&bell)
        .backend(BackendKind::Statevector)
        .initial_state(&amps)
        .noise(&noise)
        .seed(42)
        .expectation_values_sampled(&obs, 32)
        .unwrap();
    assert_eq!(init_auto.values, init_sv.values);
    assert_eq!(init_auto.std_errors, init_sv.std_errors);

    // Determinism across repeated calls with the same seed.
    let run_a = simulate(&bell)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(99)
        .expectation_values_sampled(&obs, 64)
        .unwrap();
    let run_b = simulate(&bell)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(99)
        .expectation_values_sampled(&obs, 64)
        .unwrap();
    assert_eq!(run_a.values, run_b.values);
    assert_eq!(run_a.std_errors, run_b.std_errors);
}
