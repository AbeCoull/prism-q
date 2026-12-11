use super::*;

fn prepared_keys(kind: &BackendKind, template: &Circuit) -> (&'static str, &'static str) {
    let route = prepared_route(kind, template, None).expect("a direct route");
    (
        prepared_values_key(&route.values),
        prepared_observable_key(&route.observable),
    )
}

fn assert_prepared_matches(kind: BackendKind, template: Circuit, params: Parameters) {
    let label = format!("{kind:?}");
    let values = params.values(&template).unwrap();
    let state = unfused_state(&params.bind(&template, &values).unwrap());
    let obs = observables(template.num_qubits);
    let observable = many_term_observable(template.num_qubits);
    let mut prepared = PreparedCircuit::with_backend(template, params, kind).unwrap();
    let got = prepared.expectation_values(&values, &obs, SEED).unwrap();
    let want: Vec<f64> = obs.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close(&label, &got, &want, 1e-9);
    let mean = prepared
        .observable_expectation(&values, &observable, SEED)
        .unwrap()
        .mean;
    assert!(
        (mean - observable_value(&state, &observable)).abs() < 1e-9,
        "{label}"
    );
}

#[test]
fn prepared_routes_match_the_unfused_statevector() {
    let n = 6;
    let template = dense(n);
    assert_eq!(
        prepared_keys(&BackendKind::Statevector, &template),
        ("PreparedValues::Held", "PreparedObservable::Grouped")
    );
    assert_prepared_matches(
        BackendKind::Statevector,
        template.clone(),
        Parameters::all_rotations(&template),
    );

    let mps = BackendKind::Mps { max_bond_dim: 64 };
    assert_eq!(
        prepared_keys(&mps, &template),
        ("PreparedValues::Held", "PreparedObservable::Held")
    );
    assert_prepared_matches(mps, template.clone(), Parameters::all_rotations(&template));

    let fixed = clifford(n);
    assert_eq!(
        prepared_keys(&BackendKind::Auto, &fixed),
        ("PreparedValues::Simulate", "PreparedObservable::Simulate")
    );
    assert_prepared_matches(BackendKind::Auto, fixed, Parameters::new(0));
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches its route only under --cfg prism_lowered_thresholds"
)]
fn prepared_tensor_first_matches_the_unfused_statevector() {
    let template = dense(6);
    assert_eq!(
        prepared_keys(&BackendKind::Auto, &template).0,
        "PreparedValues::TensorFirst"
    );
    assert_prepared_matches(
        BackendKind::Auto,
        template.clone(),
        Parameters::all_rotations(&template),
    );
}

/// `rounds` rounds over `2k` data qubits and `k` ancillas (`n = 3k`): rotations, a
/// brick of CX gates, then each ancilla reads the parity of its data pair, is measured,
/// flips the pair's first qubit on a 1, and resets; a terminal readout of the data
/// follows.
fn parity_rounds(n: usize, rounds: usize) -> Circuit {
    let anc = n / 3;
    let data = 2 * anc;
    let mut c = Circuit::new(n, rounds * anc + data);
    for r in 0..rounds {
        for q in 0..data {
            c.add_gate(Gate::Ry(0.31 + 0.23 * (q + 3 * r) as f64), &[q]);
            c.add_gate(Gate::Rz(0.17 + 0.41 * (q + r) as f64), &[q]);
        }
        for q in ((r % 2)..data - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for j in 0..anc {
            let (a, bit) = (data + j, r * anc + j);
            c.add_gate(Gate::Cx, &[2 * j, a]);
            c.add_gate(Gate::Cx, &[2 * j + 1, a]);
            c.add_measure(a, bit);
            c.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(bit),
                gate: Gate::X,
                targets: crate::circuit::smallvec![2 * j],
            });
            c.add_reset(a);
        }
    }
    for q in 0..data {
        c.add_measure(q, rounds * anc + q);
    }
    c
}

/// Three rotated data qubits read by ancilla 3 each round, the span shaped by `span`
/// and every span but the last closed by `close`.
fn three_source_rounds(
    rounds: usize,
    span: impl Fn(&mut Circuit, usize),
    close: impl Fn(&mut Circuit, usize, usize),
) -> Circuit {
    let mut c = Circuit::new(4, rounds + 3);
    for r in 0..rounds {
        for q in 0..3 {
            c.add_gate(Gate::Ry(0.4 + 0.3 * (q + r) as f64), &[q]);
        }
        c.add_gate(Gate::Cx, &[0, 1]);
        span(&mut c, 3);
        c.add_measure(3, r);
        if r + 1 < rounds {
            close(&mut c, 3, r);
        }
    }
    for q in 0..3 {
        c.add_measure(q, rounds + q);
    }
    c
}

fn pick_up_all(c: &mut Circuit, a: usize) {
    for d in 0..3 {
        c.add_gate(Gate::Cx, &[d, a]);
    }
}

fn reset_after(c: &mut Circuit, a: usize, _bit: usize) {
    c.add_reset(a);
}

fn active_reset_after(c: &mut Circuit, a: usize, bit: usize) {
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(bit),
        gate: Gate::X,
        targets: crate::circuit::smallvec![a],
    });
}

fn flip_then_pick_up(c: &mut Circuit, a: usize) {
    c.add_gate(Gate::X, &[a]);
    pick_up_all(c, a);
}

// The rewrite reaches only `Auto`, so explicit `Statevector` walks the circuit as
// written: the same outcome law on a register wider by the ancillas. The three-source
// cases end on a span with no reset.
fn assert_parity_ancilla_rewrite_matches_walk(label: &str, circuit: &Circuit, shots: usize) {
    let rewritten =
        rewrite_parity_ancillas(circuit).unwrap_or_else(|| panic!("{label}: the pass declined"));
    assert!(rewritten.num_qubits < circuit.num_qubits, "{label}: width");
    let new = simulate(circuit).seed(SEED).shots(shots).unwrap();
    let old = simulate(circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_same_frequencies(label, &new, &old);
    for bit in 0..circuit.num_classical_bits {
        let ones = |r: &ShotsResult| r.shots.iter().filter(|s| s[bit]).count() as f64;
        let (a, b) = (ones(&new) / shots as f64, ones(&old) / shots as f64);
        let p = (a + b) / 2.0;
        let bound = 5.0 * (p * (1.0 - p) * 2.0 / shots as f64).sqrt() + 1.0 / shots as f64;
        assert!(
            (a - b).abs() <= bound,
            "{label}: bit {bit} at {a} against {b}"
        );
    }
}

#[test]
fn parity_ancilla_rewrite_matches_the_unrewritten_walk() {
    assert_parity_ancilla_rewrite_matches_walk("parity rounds 12q", &parity_rounds(12, 3), 20_000);
}

#[test]
fn parity_ancilla_rewrite_matches_the_unrewritten_walk_18q() {
    assert_parity_ancilla_rewrite_matches_walk("parity rounds 18q", &parity_rounds(18, 3), 2_000);
}

#[test]
fn parity_ancilla_rewrite_matches_the_unrewritten_walk_three_sources() {
    for (label, circuit, shots) in [
        (
            "three sources",
            three_source_rounds(1, pick_up_all, reset_after),
            20_000,
        ),
        (
            "a flip in the span",
            three_source_rounds(2, flip_then_pick_up, reset_after),
            20_000,
        ),
    ] {
        assert_parity_ancilla_rewrite_matches_walk(label, &circuit, shots);
    }
}

#[test]
fn parity_ancilla_rewrite_matches_the_unrewritten_walk_four_rounds() {
    let circuit = three_source_rounds(4, pick_up_all, reset_after);
    assert_parity_ancilla_rewrite_matches_walk("four rounds", &circuit, 20_000);
}

#[test]
fn parity_ancilla_rewrite_matches_the_unrewritten_walk_active_reset() {
    let circuit = three_source_rounds(3, pick_up_all, active_reset_after);
    assert_parity_ancilla_rewrite_matches_walk("active reset", &circuit, 20_000);
}

#[test]
fn the_parity_rewrite_plans_the_width_it_runs() {
    let circuit = parity_rounds(18, 3);
    let rewritten = rewrite_parity_ancillas(&circuit).unwrap();
    assert_eq!(rewritten.num_qubits, 12);
    // Under a 15-qubit statevector cap only the rewritten width fits a dense state.
    let result = assert_plan_matches_run("parity rounds", &circuit, statevector_cap(15), 200);
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
    let plan = |kind: BackendKind| {
        simulate(&circuit)
            .backend(kind)
            .limits(statevector_cap(15))
            .plan(Query::Shots(200))
            .unwrap()
    };
    let auto = plan(BackendKind::Auto);
    assert_eq!(auto.backend, ResolvedBackend::Statevector);
    assert!(auto.would_fail.is_none());
    assert!(plan(BackendKind::Statevector).would_fail.is_some());

    // One thread, so every pass ticks on the counting thread.
    let ticks = |c: &Circuit| {
        let count = || {
            crate::backend::statevector::sweeps::take_ticks();
            let shots = simulate(c).seed(SEED).shots(200).unwrap().shots;
            (shots, crate::backend::statevector::sweeps::take_ticks())
        };
        #[cfg(feature = "parallel")]
        let count = || crate::ThreadPool::with_threads(1).unwrap().install(count);
        count()
    };
    assert_eq!(ticks(&circuit), ticks(&rewritten));
}

#[test]
fn a_clifford_parity_memory_keeps_the_compiled_sampler() {
    let mut circuit = parity_rounds(9, 3);
    circuit.instructions.retain(|inst| {
        !matches!(
            inst,
            Instruction::Gate {
                gate: Gate::Ry(_) | Gate::Rz(_),
                ..
            }
        )
    });
    for q in 0..6 {
        circuit.instructions.insert(
            0,
            Instruction::Gate {
                gate: Gate::H,
                targets: crate::circuit::smallvec![q],
            },
        );
    }
    assert!(rewrite_parity_ancillas(&circuit).is_some());
    assert_eq!(
        source_key(&BackendKind::Auto, &circuit, 10_000),
        "ShotSource::CompiledDeferred"
    );
}

// Each circuit breaks one rule of the grammar on its only ancilla, so `Auto` walks it
// as written and matches explicit `Statevector` shot for shot.
#[test]
fn a_declined_parity_circuit_walks_as_written() {
    let cases: [(&str, Circuit); 4] = [
        (
            "h on the ancilla",
            three_source_rounds(
                2,
                |c, a| {
                    pick_up_all(c, a);
                    c.add_gate(Gate::H, &[a]);
                },
                reset_after,
            ),
        ),
        (
            "rz on a frozen source",
            three_source_rounds(
                2,
                |c, a| {
                    pick_up_all(c, a);
                    c.add_gate(Gate::Rz(0.3), &[0]);
                },
                reset_after,
            ),
        ),
        (
            "ancilla as a control",
            three_source_rounds(
                2,
                |c, a| {
                    pick_up_all(c, a);
                    c.add_gate(Gate::Cx, &[a, 0]);
                },
                reset_after,
            ),
        ),
        (
            "second measurement",
            three_source_rounds(2, pick_up_all, |c, a, bit| c.add_measure(a, bit)),
        ),
    ];
    for (label, circuit) in cases {
        assert!(
            rewrite_parity_ancillas(&circuit).is_none(),
            "{label}: the pass fired"
        );
        let run = |kind: BackendKind| {
            simulate(&circuit)
                .backend(kind)
                .seed(SEED)
                .shots(2_000)
                .unwrap()
                .shots
        };
        assert_eq!(
            run(BackendKind::Auto),
            run(BackendKind::Statevector),
            "{label}"
        );
    }
}

#[test]
fn auto_real_statevector_matches_the_unfused_statevector() {
    let n = 10;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.31 * (q + 1) as f64), &[q]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Cx, &[q, (q + 3) % n]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Ry(-0.19 * (q + 2) as f64), &[q]);
    }
    let limits = Limits::new().max_statevector_qubits(9).max_sparse_qubits(8);

    let plan = simulate(&circuit).limits(limits).plan(Query::Run).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(plan.rule, RouteRule::RealStatevector);
    assert_eq!(plan.exactness, PlannedExactness::Exact);
    assert!(plan.would_fail.is_none());

    let result = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(result.metadata.reason, RouteRule::RealStatevector);
    assert_close(
        "auto real statevector run",
        &result.probabilities.unwrap().to_vec(),
        &unfused_probs(&circuit),
        EPS,
    );

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(4)],
        vec![PauliTerm::y(2), PauliTerm::y(5)],
    ];
    let exp_plan = simulate(&circuit)
        .limits(limits)
        .plan(Query::Expectation(&observables))
        .unwrap();
    assert_eq!(exp_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(exp_plan.rule, RouteRule::RealStatevector);

    let exp = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(exp.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(exp.metadata.reason, RouteRule::RealStatevector);
    let state = unfused_state(&circuit);
    let expected: Vec<f64> = observables.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close(
        "auto real statevector expectations",
        &exp.values,
        &expected,
        EPS,
    );

    let measured = measure_all(&circuit);
    let shot_plan = simulate(&measured)
        .limits(limits)
        .plan(Query::Shots(4_000))
        .unwrap();
    assert_eq!(shot_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(shot_plan.rule, RouteRule::NativeSampling);
    let shots = simulate(&measured)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(4_000)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(shots.metadata.reason, RouteRule::NativeSampling);
    assert_counts_follow(
        "auto real statevector shots",
        &shot_counts(&shots),
        &unfused_probs(&circuit),
        4_000,
    );
}

#[test]
#[cfg_attr(
    not(prism_lowered_thresholds),
    ignore = "reaches CPU real promotion below the cap at small width only under --cfg prism_lowered_thresholds"
)]
fn auto_below_cap_cpu_real_statevector_matches_the_unfused_statevector() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.27 * (q + 1) as f64), &[q]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Cx, &[q, (q + 3) % n]);
    }
    circuit.add_gate(Gate::mcu(Gate::Ry(0.45).matrix_2x2(), 2), &[0, 2, 4]);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Ry(-0.13 * (q + 2) as f64), &[q]);
    }

    let plan = simulate(&circuit).plan(Query::Run).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(plan.rule, RouteRule::RealStatevector);

    let result = simulate(&circuit).seed(SEED).run().unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::RealStatevector);
    assert_eq!(result.metadata.reason, RouteRule::RealStatevector);
    assert_close(
        "cpu real statevector run below the cap",
        &result.probabilities.unwrap().to_vec(),
        &unfused_probs(&circuit),
        EPS,
    );

    let sv_plan = simulate(&circuit).plan(Query::StateVector).unwrap();
    assert_eq!(sv_plan.backend, ResolvedBackend::RealStatevector);
    assert_eq!(sv_plan.rule, RouteRule::RealStatevector);
    let sv_out = simulate(&circuit).seed(SEED).state_vector().unwrap();
    let want_state = unfused_state(&circuit);
    for (i, (got, want)) in sv_out.iter().zip(&want_state).enumerate() {
        assert!(
            (got - want).norm() < EPS,
            "cpu real statevector below the cap amp[{i}]: got {got}, want {want}"
        );
    }
}

#[test]
fn auto_hypergraph_cubic_phase_matches_the_unfused_statevector() {
    let n = 5;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::Cz, &[0, 1]);
    let ccz = Gate::mcu(Gate::Z.matrix_2x2(), 2);
    circuit.add_gate(ccz.clone(), &[0, 1, 2]);
    circuit.add_gate(ccz.clone(), &[1, 3, 4]);
    circuit.add_gate(ccz, &[0, 2, 4]);
    let limits = Limits::new().max_statevector_qubits(4);

    let observables = vec![
        vec![PauliTerm::x(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(0), PauliTerm::y(4)],
        vec![PauliTerm::z(3)],
    ];
    let plan = simulate(&circuit)
        .limits(limits)
        .plan(Query::Expectation(&observables))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::CubicPhase);
    assert_eq!(plan.rule, RouteRule::CubicPhaseHypergraph);
    assert_eq!(plan.exactness, PlannedExactness::Exact);

    let exp = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(exp.metadata.backend, ResolvedBackend::CubicPhase);
    assert_eq!(exp.metadata.reason, RouteRule::CubicPhaseHypergraph);
    let state = unfused_state(&circuit);
    let expected: Vec<f64> = observables.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close("auto hypergraph expectations", &exp.values, &expected, EPS);

    let marg_plan = simulate(&circuit)
        .limits(limits)
        .plan(Query::Marginals)
        .unwrap();
    assert_eq!(marg_plan.backend, ResolvedBackend::CubicPhase);
    assert_eq!(marg_plan.rule, RouteRule::CubicPhaseHypergraph);
    let marg = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(marg.metadata.backend, ResolvedBackend::CubicPhase);
    assert_close(
        "auto hypergraph marginals",
        &flatten(&marg.marginals),
        &marginals_of(&unfused_probs(&circuit), n),
        EPS,
    );
}

fn symmetric_bipartite_orbit_circuit() -> Circuit {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for a in 0..3 {
        for b in 3..6 {
            circuit.add_gate(Gate::Rzz(0.37), &[a, b]);
        }
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.41), &[q]);
    }
    circuit
}

#[test]
fn auto_orbit_quotient_matches_the_unfused_statevector() {
    let circuit = symmetric_bipartite_orbit_circuit();
    let n = circuit.num_qubits;
    let limits = Limits::new().max_statevector_qubits(5);
    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(3)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
    ];

    let plan = simulate(&circuit)
        .limits(limits)
        .plan(Query::Expectation(&observables))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(plan.rule, RouteRule::OrbitSymmetry);
    assert_eq!(plan.exactness, PlannedExactness::Exact);

    let exp = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(exp.metadata.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(exp.metadata.reason, RouteRule::OrbitSymmetry);
    let state = unfused_state(&circuit);
    let expected: Vec<f64> = observables.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close("auto orbit expectations", &exp.values, &expected, EPS);

    let marg_plan = simulate(&circuit)
        .limits(limits)
        .plan(Query::Marginals)
        .unwrap();
    assert_eq!(marg_plan.backend, ResolvedBackend::OrbitQuotient);
    let marg = simulate(&circuit)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(marg.metadata.backend, ResolvedBackend::OrbitQuotient);
    assert_close(
        "auto orbit marginals",
        &flatten(&marg.marginals),
        &marginals_of(&unfused_probs(&circuit), n),
        EPS,
    );
}

#[test]
fn auto_orbit_quotient_shots_follow_the_statevector() {
    let circuit = symmetric_bipartite_orbit_circuit();
    let measured = measure_all(&circuit);
    let limits = Limits::new().max_statevector_qubits(5);
    let resolved = ResolvedLimits::resolve(Some(&limits));

    let (route, _) =
        decide_shots_with_probe(&BackendKind::Auto, &measured, 4_000, &resolved).unwrap();
    let source =
        prepare_shot_source_for_route(&BackendKind::Auto, &measured, route, None, SEED, &resolved)
            .unwrap();
    assert_eq!(shot_source_key(&source), "ShotSource::OrbitQuotient");

    let plan = simulate(&measured)
        .limits(limits)
        .plan(Query::Shots(4_000))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(plan.rule, RouteRule::OrbitSymmetry);

    let shots = simulate(&measured)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(4_000)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::OrbitQuotient);
    assert_eq!(shots.metadata.reason, RouteRule::OrbitSymmetry);
    assert_counts_follow(
        "auto orbit shots",
        &shot_counts(&shots),
        &unfused_probs(&circuit),
        4_000,
    );
}

#[test]
fn auto_zx_teleport_compiled_shots_follow_the_statevector() {
    let mut circuit = Circuit::new(3, 0);
    for q in 0..3 {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Tdg, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 2]);

    let measured = measure_all(&circuit);
    assert_eq!(
        source_key(&BackendKind::Auto, &measured, 4_000),
        "ShotSource::TeleportedCompiled"
    );

    let plan = simulate(&measured).plan(Query::Shots(4_000)).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::CompiledStabilizer);
    assert_eq!(plan.rule, RouteRule::ZxPhaseTeleport);
    assert_eq!(plan.engine, Some(Engine::CompiledSampler));

    let shots = simulate(&measured)
        .require_exact()
        .seed(SEED)
        .shots(4_000)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::CompiledStabilizer);
    assert_eq!(shots.metadata.reason, RouteRule::ZxPhaseTeleport);
    assert_counts_follow(
        "auto zx teleport compiled shots",
        &shot_counts(&shots),
        &unfused_probs(&circuit),
        4_000,
    );

    let obs = vec![
        vec![PauliTerm::z(0), PauliTerm::z(2)],
        vec![PauliTerm::x(1)],
    ];
    let exp_plan = simulate(&circuit).plan(Query::Expectation(&obs)).unwrap();
    assert_eq!(exp_plan.backend, ResolvedBackend::DeterministicPauli);
    assert_eq!(exp_plan.rule, RouteRule::ZxPhaseTeleport);
    let exp = simulate(&circuit)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(exp.metadata.backend, ResolvedBackend::DeterministicPauli);
    assert_eq!(exp.metadata.reason, RouteRule::ZxPhaseTeleport);
    let state = unfused_state(&circuit);
    let expected: Vec<f64> = obs.iter().map(|o| pauli_value(&state, o)).collect();
    assert_close("auto zx teleport expectations", &exp.values, &expected, EPS);
}

#[test]
fn auto_subspace_shots_follow_the_statevector() {
    // 8-qubit (1up, 1dn) bipartite U(1) circuit: dim_sub = C(4,1)*C(4,1) = 16 fits inside a
    // 6-qubit statevector cap (64 >= 16) while exceeding dense cap (8 > 6).
    let mut circuit = Circuit::new(8, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::X, &[4]);
    for layer in 0..2 {
        let t = 0.27 + 0.13 * layer as f64;
        for &(a, b) in &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)] {
            circuit.add_pauli_rotation(t, &[PauliTerm::x(a), PauliTerm::x(b)]);
            circuit.add_pauli_rotation(t, &[PauliTerm::y(a), PauliTerm::y(b)]);
        }
        for site in 0..4 {
            circuit.add_gate(Gate::Rzz(0.31 + 0.07 * site as f64), &[site, site + 4]);
        }
    }
    let measured = measure_all(&circuit);
    let limits = Limits::new().max_statevector_qubits(6);
    let resolved = ResolvedLimits::resolve(Some(&limits));

    let (route, _) =
        decide_shots_with_probe(&BackendKind::Auto, &measured, 4_000, &resolved).unwrap();
    let source =
        prepare_shot_source_for_route(&BackendKind::Auto, &measured, route, None, SEED, &resolved)
            .unwrap();
    assert_eq!(shot_source_key(&source), "ShotSource::Subspace");

    let plan = simulate(&measured)
        .limits(limits)
        .plan(Query::Shots(4_000))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Statevector);
    assert_eq!(plan.rule, RouteRule::TerminalStatevector);
    assert_eq!(plan.exactness, PlannedExactness::Exact);
    assert!(plan.would_fail.is_none());

    let shots = simulate(&measured)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(4_000)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::Statevector);
    assert_eq!(shots.metadata.reason, RouteRule::TerminalStatevector);
    assert_counts_follow(
        "auto subspace shots",
        &shot_counts(&shots),
        &unfused_probs(&circuit),
        4_000,
    );
}
