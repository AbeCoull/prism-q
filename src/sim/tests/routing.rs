use super::super::dispatch::min_clifford_prefix_gates;
use super::*;

// The probability-route planner is the single source of the auto routing
// precedence; every entry point (run, shots, counts via the terminal
// candidate) consults it. Pin the route for representative circuits so a
// precedence change is a deliberate edit here, not silent drift.
#[test]
fn probability_route_precedence_is_pinned() {
    let ghz = make_clifford_circuit();
    assert!(matches!(
        plan_probability_route(&BackendKind::Auto, &ghz, &ResolvedLimits::process_default()),
        ProbabilityRoute::Direct { .. }
    ));

    let mut clifford_t = Circuit::new(16, 0);
    clifford_t.add_gate(Gate::H, &[0]);
    for i in 0..15 {
        clifford_t.add_gate(Gate::Cx, &[i, i + 1]);
    }
    clifford_t.add_gate(Gate::T, &[1]);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &clifford_t,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Direct { .. }
    ));

    let mut general = Circuit::new(4, 0);
    general.add_gate(Gate::H, &[0]);
    general.add_gate(Gate::Rx(0.3), &[1]);
    general.add_gate(Gate::Cx, &[0, 1]);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &general,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Direct { .. }
    ));

    let candidate_is_direct = |c: &Circuit| {
        matches!(
            plan_probability_route(&BackendKind::Auto, c, &ResolvedLimits::process_default()),
            ProbabilityRoute::Direct { .. }
        )
    };
    for circuit in [&ghz, &clifford_t, &general] {
        if auto_terminal_statevector_candidate(circuit, &ResolvedLimits::process_default()) {
            assert!(candidate_is_direct(circuit));
        }
    }
}

#[test]
fn factored_stabilizer_route_starts_at_16_qubits_with_pair_blocks() {
    let at_floor = crate::circuits::local_clifford_blocks(8, 2, 20, 42);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &at_floor,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::FactoredStabilizer
    ));
    let below_floor = crate::circuits::local_clifford_blocks(7, 2, 20, 42);
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &below_floor,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
    let mut singles = Circuit::new(16, 0);
    for q in 0..16 {
        singles.add_gate(Gate::H, &[q]);
    }
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &singles,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
}

#[test]
fn explicit_factored_stabilizer_runs_decomposable_circuits_whole() {
    let limits = ResolvedLimits::process_default();
    for circuit in [
        crate::circuits::local_clifford_blocks(4, 2, 20, 42),
        crate::circuits::local_clifford_blocks(8, 2, 20, 42),
    ] {
        let n = circuit.num_qubits;
        assert!(matches!(
            plan_probability_route(&BackendKind::FactoredStabilizer, &circuit, &limits),
            ProbabilityRoute::FactoredStabilizer
        ));
        assert!(
            matches!(
                plan_probability_route(&BackendKind::Stabilizer, &circuit, &limits),
                ProbabilityRoute::Decomposed(_)
            ),
            "{n}q: an explicit tableau keeps the block split"
        );
        let outcome = run_with(BackendKind::FactoredStabilizer, &circuit, 42, &limits).unwrap();
        assert_eq!(
            outcome.metadata.backend,
            ResolvedBackend::FactoredStabilizer
        );
        assert_eq!(outcome.metadata.reason, RouteRule::ExplicitBackend);
        let mut statevector = StatevectorBackend::new(42);
        let reference = crate::sim::run_on(&mut statevector, &circuit).unwrap();
        let got = outcome.probabilities.unwrap().to_vec();
        let want = reference.probabilities.unwrap().to_vec();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-12, "{n}q: {a} against {b}");
        }
    }
}

// The decomposition bypass in `try_native_terminal_backend` is scoped to
// the product state. Pin both halves: a product circuit reaches the native
// sampler even though its route is decomposed, and a decomposable circuit
// on any other backend keeps the block split it had before.
#[test]
fn only_the_product_state_takes_the_native_sampler_past_decomposition() {
    let mut product = Circuit::new(12, 0);
    for q in 0..12 {
        product.add_gate(Gate::Ry(0.3 + 0.1 * q as f64), &[q]);
    }
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &product,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
    for kind in [BackendKind::Auto, BackendKind::ProductState] {
        let backend =
            try_native_terminal_backend(&kind, &product, 42, &ResolvedLimits::process_default())
                .unwrap();
        assert_eq!(
            backend.map(|b| b.name()),
            Some("productstate"),
            "{kind:?} did not reach the product sampler"
        );
    }

    let mut blocks = Circuit::new(10, 0);
    for pair in 0..5 {
        blocks.add_gate(Gate::Ry(0.2 + 0.1 * pair as f64), &[2 * pair]);
        blocks.add_gate(Gate::Cx, &[2 * pair, 2 * pair + 1]);
    }
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Sparse,
            &blocks,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Decomposed(_)
    ));
    for kind in [
        BackendKind::Sparse,
        BackendKind::Factored,
        BackendKind::Mps { max_bond_dim: 32 },
    ] {
        assert!(
            try_native_terminal_backend(&kind, &blocks, 42, &ResolvedLimits::process_default())
                .unwrap()
                .is_none(),
            "{kind:?} left the decomposed route"
        );
    }
}
#[test]
fn test_circuit_is_clifford_only() {
    assert!(make_clifford_circuit().is_clifford_only());
    assert!(!make_general_circuit().is_clifford_only());
    assert!(!make_product_circuit().is_clifford_only());
}

#[test]
fn test_circuit_has_entangling_gates() {
    assert!(make_clifford_circuit().has_entangling_gates());
    assert!(make_general_circuit().has_entangling_gates());
    assert!(!make_product_circuit().has_entangling_gates());
}

#[test]
fn test_auto_selects_product() {
    let circuit = make_product_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "productstate");
}

#[test]
fn test_auto_selects_stabilizer() {
    let circuit = make_clifford_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "stabilizer");
}

#[test]
fn test_auto_selects_statevector() {
    let circuit = make_general_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "statevector");
}

#[test]
fn test_run_with_auto_matches_explicit() {
    let circuit = make_general_circuit();
    let auto_result = run_with(
        BackendKind::Auto,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, b) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_run_with_explicit_backends() {
    let circuit = make_clifford_circuit();
    let limits = ResolvedLimits::process_default();
    let sv = run_with(BackendKind::Statevector, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    for kind in [
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
    ] {
        let got = run_with(kind, &circuit, 42, &limits)
            .unwrap()
            .probabilities
            .unwrap()
            .to_vec();
        crate::test_support::assert_probs_close(&got, &sv, 1e-10);
    }
}

#[test]
fn test_run_auto_clifford_probs_match_statevector() {
    let circuit = make_clifford_circuit();
    let auto_result = run(&circuit, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &circuit).unwrap();
    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, b) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn test_run_qasm() {
    let qasm = "OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];";
    let result = run_qasm(qasm, 42).unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    assert!((probs[0] - 0.5).abs() < 1e-10);
    assert!((probs[3] - 0.5).abs() < 1e-10);
}

#[test]
fn test_empty_circuit_is_clifford_and_no_entangling() {
    let c = Circuit::new(2, 0);
    assert!(c.is_clifford_only());
    assert!(!c.has_entangling_gates());
}

#[test]
fn test_validate_stabilizer_rejects_non_clifford() {
    let circuit = make_general_circuit(); // has T gate
    let result = run_with(
        BackendKind::Stabilizer,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_product_rejects_entangling() {
    let circuit = make_clifford_circuit(); // has CX
    let result = run_with(
        BackendKind::ProductState,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(
        err,
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_passes_for_compatible() {
    let clifford = make_clifford_circuit();
    assert!(
        run_with(
            BackendKind::Stabilizer,
            &clifford,
            42,
            &ResolvedLimits::process_default()
        )
        .is_ok()
    );

    let product = make_product_circuit();
    assert!(
        run_with(
            BackendKind::ProductState,
            &product,
            42,
            &ResolvedLimits::process_default()
        )
        .is_ok()
    );
}

#[test]
fn test_auto_moderate_qubit_count_uses_statevector() {
    let mut circuit = Circuit::new(20, 0);
    for q in 0..10 {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "statevector");
}

#[test]
fn test_auto_selects_factored_with_partial_independence() {
    let mut circuit = Circuit::new(10, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        true,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "factored");
}

#[test]
fn test_auto_ignores_partial_independence_when_no_entangling() {
    let circuit = make_product_circuit();
    let backend = resolve_backend(
        &BackendKind::Auto,
        &circuit,
        true,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend.name(), "productstate");
}

#[test]
fn test_classical_only_skips_probabilities() {
    let qasm =
        "OPENQASM 3.0;\nqubit[2] q;\nbit[1] c;\nh q[0];\ncx q[0], q[1];\nc[0] = measure q[0];";
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with_internal(
        BackendKind::Statevector,
        &circuit,
        42,
        SimOptions::classical_only(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!(result.probabilities.is_none());
    assert_eq!(result.classical_bits.len(), 1);
}

#[test]
fn test_default_options_include_probabilities() {
    let circuit = make_general_circuit();
    let result = run_with_internal(
        BackendKind::Statevector,
        &circuit,
        42,
        SimOptions::default(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!(result.probabilities.is_some());
}

#[test]
fn test_run_on_always_computes_probabilities() {
    let circuit = make_clifford_circuit();
    let mut backend = StatevectorBackend::new(42);
    let result = run_on(&mut backend, &circuit).unwrap();
    assert!(result.probabilities.is_some());
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-10);
}

#[test]
fn test_temporal_clifford_matches_statevector() {
    let mut c = Circuit::new(10, 0);

    // Clifford prefix: 22 gates (above min_clifford_prefix_gates(10)=20)
    for i in 0..10 {
        c.add_gate(Gate::H, &[i]);
    }
    for i in 0..9 {
        c.add_gate(Gate::Cx, &[i, i + 1]);
    }
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Sdg, &[3]);
    c.add_gate(Gate::SX, &[7]);

    // Non-Clifford tail
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Rx(0.7), &[1]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Rz(1.2), &[2]);

    let (prefix, _tail) = c.clifford_prefix_split().unwrap();
    assert!(prefix.gate_count() >= min_clifford_prefix_gates(c.num_qubits));

    let auto_result = run(&c, 42).unwrap();

    // Pure statevector reference (no temporal decomposition)
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &c).unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    assert_eq!(auto_probs.len(), sv_probs.len());
    for (a, s) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!(
            (a - s).abs() < 1e-10,
            "temporal decomp mismatch: auto={a}, sv={s}"
        );
    }
}

#[test]
fn test_temporal_clifford_complex_circuit_matches_sv() {
    // 3q circuit: prefix too short for temporal (min_clifford_prefix_gates(3)=16)
    // but auto must still match statevector.
    let mut c = Circuit::new(3, 0);

    // Clifford prefix with i-phase generators
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Y, &[1]);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::SXdg, &[2]);
    c.add_gate(Gate::Cz, &[1, 2]);
    c.add_gate(Gate::Swap, &[0, 2]);
    c.add_gate(Gate::S, &[1]);

    // Non-Clifford tail
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Ry(0.3), &[1]);
    c.add_gate(Gate::Cx, &[1, 2]);

    let auto_result = run(&c, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &c).unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, s) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!(
            (a - s).abs() < 1e-10,
            "complex temporal mismatch: auto={a}, sv={s}"
        );
    }
}

#[test]
fn test_temporal_clifford_skipped_when_prefix_too_short() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[0]); // 2 Clifford gates < min_clifford_prefix_gates(2)=16

    let auto_result = run(&c, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let sv_result = run_on(&mut sv, &c).unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (a, s) in auto_probs.iter().zip(sv_probs.iter()) {
        assert!((a - s).abs() < 1e-10);
    }
}

#[test]
fn test_decomposed_random_blocks_matches_monolithic() {
    let circuit = crate::circuits::independent_random_blocks(10, 2, 5, 0xDEAD_BEEF);
    let decomposed = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let mut sv = StatevectorBackend::new(42);
    let monolithic = run_on(&mut sv, &circuit).unwrap();
    let d_probs = decomposed.probabilities.unwrap().to_vec();
    let m_probs = monolithic.probabilities.unwrap().to_vec();
    assert_eq!(d_probs.len(), m_probs.len());
    for (d, m) in d_probs.iter().zip(m_probs.iter()) {
        assert!(
            (d - m).abs() < 1e-10,
            "mismatch: decomposed={d}, monolithic={m}"
        );
    }
}

#[test]
fn test_per_block_clifford_dispatch() {
    let mut c = Circuit::new(6, 0);

    // Block A (Clifford): GHZ state on qubits 0,1,2
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::S, &[0]);

    // Block B (non-Clifford): qubits 3,4,5
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::T, &[3]);
    c.add_gate(Gate::Cx, &[3, 4]);
    c.add_gate(Gate::Rx(0.7), &[5]);
    c.add_gate(Gate::Cx, &[4, 5]);

    let components = c.independent_subsystems();
    assert_eq!(components.len(), 2);

    let parts = c.partition_subcircuits(&components);
    let sub_a = &parts[0].0;
    assert!(sub_a.is_clifford_only());
    let backend_a = resolve_backend(
        &BackendKind::Auto,
        sub_a,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(42, &ResolvedLimits::process_default());
    assert_eq!(backend_a.name(), "stabilizer");

    let sub_b = &parts[1].0;
    assert!(!sub_b.is_clifford_only());
    let backend_b = resolve_backend(
        &BackendKind::Auto,
        sub_b,
        false,
        &ResolvedLimits::process_default(),
    )
    .build(43, &ResolvedLimits::process_default());
    assert_eq!(backend_b.name(), "statevector");

    // End-to-end: auto (decomposed) must match monolithic statevector
    let auto_result = run(&c, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let mono_result = run_on(&mut sv, &c).unwrap();
    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let mono_probs = mono_result.probabilities.unwrap().to_vec();
    assert_eq!(auto_probs.len(), mono_probs.len());
    for (a, m) in auto_probs.iter().zip(mono_probs.iter()) {
        assert!((a - m).abs() < 1e-10, "prob mismatch: auto={a}, mono={m}");
    }
}

#[test]
fn test_decomposed_bell_pairs_matches_monolithic() {
    let circuit = crate::circuits::independent_bell_pairs(10);
    let decomposed = run(&circuit, 42).unwrap();
    let mut sv = StatevectorBackend::new(42);
    let monolithic = run_on(&mut sv, &circuit).unwrap();
    let d_probs = decomposed.probabilities.unwrap().to_vec();
    let m_probs = monolithic.probabilities.unwrap().to_vec();
    assert_eq!(d_probs.len(), m_probs.len());
    for (d, m) in d_probs.iter().zip(m_probs.iter()) {
        assert!(
            (d - m).abs() < 1e-10,
            "mismatch: decomposed={d}, monolithic={m}"
        );
    }
}

fn conditional_x(condition: ClassicalCondition, target: usize) -> Instruction {
    Instruction::Conditional {
        condition,
        gate: Gate::X,
        targets: smallvec![target],
    }
}

// Runs `build` at 7 qubits, under the decomposition floor, and at `wide`, where the
// idle qubits split the circuit into blocks. Both must give `expected`.
fn assert_decomposed_bits(
    wide: usize,
    bits: usize,
    build: impl Fn(&mut Circuit),
    expected: &[bool],
) -> RunOutcome {
    let run_at = |n: usize| {
        let mut c = Circuit::new(n, bits);
        build(&mut c);
        simulate(&c).seed(42).run().unwrap()
    };
    let whole = run_at(7);
    assert_ne!(whole.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(whole.classical_bits, expected, "7 qubits");
    let split = run_at(wide);
    assert_eq!(split.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(split.classical_bits, expected, "{wide} qubits");
    split
}

#[test]
fn decomposed_register_condition_reads_a_partly_measured_register() {
    let split = assert_decomposed_bits(
        8,
        2,
        |c| {
            c.add_gate(Gate::X, &[0]);
            c.add_measure(0, 0);
            c.instructions.push(conditional_x(
                ClassicalCondition::RegisterEquals {
                    offset: 0,
                    size: 2,
                    value: 1,
                },
                1,
            ));
        },
        &[true, false],
    );
    assert!((split.probabilities.unwrap().get(0b11) - 1.0).abs() < 1e-12);
}

#[test]
fn decomposed_register_condition_reads_a_register_measured_out_of_order() {
    assert_decomposed_bits(
        8,
        3,
        |c| {
            c.add_gate(Gate::X, &[1]);
            c.add_measure(1, 1);
            c.add_measure(0, 0);
            c.instructions.push(conditional_x(
                ClassicalCondition::RegisterEquals {
                    offset: 0,
                    size: 2,
                    value: 2,
                },
                2,
            ));
            c.add_measure(2, 2);
        },
        &[false, true, true],
    );
}

// An empty register reads as 0 whatever its offset, so the guard is constant.
#[test]
fn decomposed_zero_size_register_condition_is_constant() {
    let build = |equals: bool| {
        move |c: &mut Circuit| {
            let (offset, size, value) = (2, 0, 0);
            c.add_gate(Gate::H, &[0]);
            c.add_gate(Gate::Cx, &[0, 1]);
            c.add_gate(Gate::X, &[2]);
            c.add_measure(2, 0);
            c.instructions.push(conditional_x(
                if equals {
                    ClassicalCondition::RegisterEquals {
                        offset,
                        size,
                        value,
                    }
                } else {
                    ClassicalCondition::RegisterNotEquals {
                        offset,
                        size,
                        value,
                    }
                },
                3,
            ));
            c.add_measure(3, 1);
        }
    };
    assert_decomposed_bits(12, 3, build(true), &[true, true, false]);
    assert_decomposed_bits(12, 3, build(false), &[true, false, false]);
}

#[test]
fn decomposed_guards_read_bits_no_measurement_writes() {
    assert_decomposed_bits(
        8,
        5,
        |c| {
            c.instructions
                .push(conditional_x(ClassicalCondition::BitIsZero(1), 1));
            c.instructions
                .push(conditional_x(ClassicalCondition::BitIsOne(0), 2));
            c.instructions.push(conditional_x(
                ClassicalCondition::Parity {
                    bits: Box::new([0, 1]),
                    expected: false,
                },
                3,
            ));
            c.add_measure(1, 2);
            c.add_measure(2, 3);
            c.add_measure(3, 4);
        },
        &[false, false, true, false, true],
    );
}

#[test]
fn decomposed_reused_bit_keeps_the_later_measurement() {
    assert_decomposed_bits(
        10,
        1,
        |c| {
            c.add_gate(Gate::X, &[0]);
            c.add_measure(c.num_qubits - 1, 0);
            c.add_measure(0, 0);
        },
        &[true],
    );
}

#[test]
fn decomposed_reused_bit_keeps_the_later_measurement_on_every_shot() {
    let mut c = Circuit::new(10, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(9, 0);
    c.add_measure(0, 0);
    c.add_gate(Gate::X, &[3]);
    let result = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(42)
        .shots(8)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(result.shots, vec![vec![true]; 8]);
}

#[test]
fn decomposed_guard_reads_the_writer_that_precedes_it() {
    assert_decomposed_bits(
        10,
        2,
        |c| {
            c.add_gate(Gate::X, &[0]);
            c.add_measure(0, 0);
            c.instructions
                .push(conditional_x(ClassicalCondition::BitIsOne(0), 4));
            c.add_measure(2, 0);
            c.add_measure(4, 1);
        },
        &[false, true],
    );
}

// One classical bit written from both halves keeps the circuit whole, and the
// halves still count as partial independence for the backend choice.
#[test]
fn blocks_sharing_a_classical_bit_still_route_to_factored() {
    let mut c = Circuit::new(10, 1);
    for base in [0, 5] {
        for q in base..base + 4 {
            c.add_gate(Gate::Rx(0.3), &[q]);
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c.add_measure(5, 0);
    c.add_measure(0, 0);
    let (decompose, partial) = analyze_independence(&c);
    assert!(decompose.is_none());
    assert!(partial);
    let outcome = simulate(&c).seed(42).run().unwrap();
    assert_eq!(outcome.metadata.backend, ResolvedBackend::Factored);
}

// The QFT of the uniform superposition is |000>, so only the X on q0 shows.
#[test]
fn decomposed_qft_block_off_qubit_zero_acts_on_its_own_qubits() {
    let probs_at = |n: usize| {
        let mut c = Circuit::new(n, 0);
        c.add_gate(Gate::X, &[0]);
        for q in 3..6 {
            c.add_gate(Gate::H, &[q]);
        }
        c.add_gate(
            Gate::QftBlock {
                start: 3,
                num: 3,
                inverse: false,
                swaps: true,
                big_endian: false,
            },
            &[3, 4, 5],
        );
        let outcome = simulate(&c).seed(42).run().unwrap();
        assert_eq!(
            outcome.metadata.backend == ResolvedBackend::Decomposed,
            n >= MIN_DECOMPOSITION_QUBITS
        );
        outcome.probabilities.unwrap().to_vec()
    };
    for n in [7, 12] {
        let probs = probs_at(n);
        for (index, &p) in probs.iter().enumerate() {
            let want = if index == 1 { 1.0 } else { 0.0 };
            assert!((p - want).abs() < 1e-10, "{n} qubits, index {index}: {p}");
        }
    }
}

#[test]
fn test_measurement_normalization_statevector() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-10,
        "statevector post-measurement probs sum to {sum}, expected 1.0"
    );
}

#[test]
fn test_measurement_normalization_mps() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Mps { max_bond_dim: 64 },
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-10,
        "MPS post-measurement probs sum to {sum}, expected 1.0"
    );
}

#[test]
fn test_measurement_normalization_sparse() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Sparse,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-10,
        "sparse post-measurement probs sum to {sum}, expected 1.0"
    );
}

#[test]
fn test_conditional_gate_execution() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[1] c;
        x q[0];
        c[0] = measure q[0];
        if (c[0]) x q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    // q[0] measured as 1, so if-gate fires, q[1] flipped to |1⟩
    // Final state: |11⟩ = index 3
    let probs = result.probabilities.unwrap().to_vec();
    assert!(
        probs[3] > 0.99,
        "conditional gate should flip q[1]: probs={probs:?}"
    );
    assert!(result.classical_bits[0]);
}
