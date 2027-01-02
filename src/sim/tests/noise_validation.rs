use super::*;

#[test]
fn test_stabilizer_rank_dispatch() {
    let circuit = make_general_circuit();
    let result = run_with(
        BackendKind::StabilizerRank,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    assert_eq!(probs.len(), 8);
    let total: f64 = probs.iter().sum();
    assert!((total - 1.0).abs() < 1e-10);

    let sv_result = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (i, (sr, sv)) in probs.iter().zip(sv_probs.iter()).enumerate() {
        assert!(
            (sr - sv).abs() < 1e-10,
            "prob[{i}]: stab_rank={sr}, statevector={sv}"
        );
    }
}

// The grid spellings of T count as T and the rank engine answers them the way
// it answers `T`; an angle off the grid is not Clifford+T at all.
#[test]
fn rz_quarter_pi_spelling_routes_like_t() {
    use std::f64::consts::FRAC_PI_4;
    let mut named = Circuit::new(16, 0);
    named.add_gate(Gate::H, &[0]);
    for i in 0..15 {
        named.add_gate(Gate::Cx, &[i, i + 1]);
    }
    let spell = |gate: Gate| {
        let mut c = named.clone();
        c.add_gate(gate, &[1]);
        c
    };
    let reference = run_with(
        BackendKind::Statevector,
        &spell(Gate::T),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_probs = reference.probabilities.unwrap().to_vec();

    for circuit in [
        spell(Gate::T),
        spell(Gate::Rz(FRAC_PI_4)),
        spell(Gate::P(FRAC_PI_4)),
        spell(Gate::Rz(FRAC_PI_4 + std::f64::consts::TAU)),
    ] {
        assert!(circuit.is_clifford_plus_t());
        assert!(circuit.has_t_gates());
        assert_eq!(circuit.t_count(), 1);
        let rank = run_with(
            BackendKind::StabilizerRank,
            &circuit,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        assert_eq!(rank.metadata.backend, ResolvedBackend::StabilizerRank);
        let probs = rank.probabilities.unwrap().to_vec();
        for (i, (a, s)) in probs.iter().zip(&sv_probs).enumerate() {
            assert!(
                (a - s).abs() < 1e-10,
                "prob[{i}]: stab_rank={a}, statevector={s}"
            );
        }
    }

    let off_grid = spell(Gate::Rz(0.3));
    assert!(!off_grid.is_clifford_plus_t());
    assert!(!off_grid.has_t_gates());
    assert!(matches!(
        plan_probability_route(
            &BackendKind::Auto,
            &off_grid,
            &ResolvedLimits::process_default()
        ),
        ProbabilityRoute::Direct { .. }
    ));
}

#[test]
fn test_stabilizer_rank_rejects_no_t() {
    let circuit = make_clifford_circuit();
    let result = run_with(
        BackendKind::StabilizerRank,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    );
    assert!(result.is_err());
}

#[test]
fn test_auto_clifford_plus_t_probabilities() {
    let circuit = make_general_circuit();
    assert!(circuit.is_clifford_plus_t());
    assert!(circuit.has_t_gates());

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
    for (i, (a, s)) in auto_probs.iter().zip(sv_probs.iter()).enumerate() {
        assert!(
            (a - s).abs() < 1e-10,
            "prob[{i}]: auto={a}, statevector={s}"
        );
    }
}

#[test]
fn test_auto_clifford_plus_t_shots() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);

    let result = run_shots_with(
        BackendKind::Auto,
        &c,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 100);
    for shot in &result.shots {
        assert_eq!(shot.len(), 2);
    }
}

#[test]
fn test_decomposed_mixed_clifford_and_t() {
    // Two independent subsystems: q0-q1 (Clifford+T), q2-q3 (Clifford-only)
    // Under decomposition, q2-q3 should route to Stabilizer, q0-q1 to StabilizerRank
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);

    let subs = c.independent_subsystems();
    assert_eq!(subs.len(), 2);

    let auto_result = run_with(
        BackendKind::Auto,
        &c,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let sv_result = run_with(
        BackendKind::Statevector,
        &c,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    let auto_probs = auto_result.probabilities.unwrap().to_vec();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();
    for (i, (a, s)) in auto_probs.iter().zip(sv_probs.iter()).enumerate() {
        assert!(
            (a - s).abs() < 1e-10,
            "prob[{i}]: auto={a}, statevector={s}"
        );
    }
}

#[test]
fn test_run_shots_with_noise_clifford_uses_compiled() {
    let n = 10;
    let mut circuit = crate::circuits::ghz_circuit(n);
    circuit.measure_all();
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let result = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &noise,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 100);
    assert!(result.shots[0].len() == n);
}

#[test]
fn test_run_shots_with_noise_statevector_brute() {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let result = run_shots_with_noise(
        BackendKind::Statevector,
        &circuit,
        &noise,
        50,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 50);
    assert_eq!(result.shots[0].len(), 3);
}

#[test]
fn test_run_shots_with_noise_auto_non_clifford() {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.001);
    let result = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &noise,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 100);
}

#[cfg(feature = "gpu")]
#[test]
fn test_run_shots_with_stabilizer_gpu_falls_back_for_reset_circuits() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_reset(0);
    circuit.add_measure(0, 0);

    let cpu = run_shots_with(
        BackendKind::Stabilizer,
        &circuit,
        8,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_shots_with(
        BackendKind::StabilizerGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        },
        &circuit,
        8,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    assert_eq!(gpu.shots, cpu.shots);
}

#[cfg(feature = "gpu")]
#[test]
fn test_run_shots_with_stabilizer_gpu_falls_back_for_conditionals() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: crate::circuit::smallvec![1],
    });
    circuit.add_measure(1, 1);

    let cpu = run_shots_with(
        BackendKind::Stabilizer,
        &circuit,
        256,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_shots_with(
        BackendKind::StabilizerGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        },
        &circuit,
        256,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    assert_eq!(gpu.shots, cpu.shots);
}

#[cfg(feature = "gpu")]
#[test]
fn test_run_shots_with_noise_stabilizer_gpu_matches_stabilizer() {
    let n = 8;
    let mut circuit = crate::circuits::ghz_circuit(n);
    circuit.measure_all();
    let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);

    let cpu = run_shots_with_noise(
        BackendKind::Stabilizer,
        &circuit,
        &noise,
        128,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_shots_with_noise(
        BackendKind::StabilizerGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        },
        &circuit,
        &noise,
        128,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    assert_eq!(gpu.shots, cpu.shots);
}

#[test]
fn test_run_marginals_bell_pair() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let m = run_marginals(&c, 42).unwrap();
    assert_eq!(m.len(), 2);
    assert!((m[0].0 - 0.5).abs() < 1e-10);
    assert!((m[0].1 - 0.5).abs() < 1e-10);
    assert!((m[1].0 - 0.5).abs() < 1e-10);
    assert!((m[1].1 - 0.5).abs() < 1e-10);
}

#[test]
fn test_run_marginals_x_gate() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    let m = run_marginals(&c, 42).unwrap();
    assert!((m[0].0 - 0.0).abs() < 1e-10);
    assert!((m[0].1 - 1.0).abs() < 1e-10);
    assert!((m[1].0 - 1.0).abs() < 1e-10);
    assert!((m[1].1 - 0.0).abs() < 1e-10);
}

#[test]
fn test_run_handles_backend_probability_failures() {
    let circuit = Circuit::new(1, 0);

    let mut unsupported = ProbabilityFailureBackend::new(ProbabilityFailure::Unsupported);
    let result = run_on(&mut unsupported, &circuit).unwrap();
    assert!(result.classical_bits.is_empty());
    assert!(result.probabilities.is_none());

    let mut invalid = ProbabilityFailureBackend::new(ProbabilityFailure::Invalid);
    let err = run_on(&mut invalid, &circuit).unwrap_err();

    assert!(matches!(err, PrismError::InvalidParameter { .. }));
}

#[test]
fn test_run_marginals_rejects_missing_probability_output() {
    // FactoredStabilizer now answers marginals natively via pauli_expectations even past
    // the 64-qubit probability cap.
    let wide_clifford = Circuit::new(65, 0);
    let run_result = simulate(&wide_clifford)
        .backend(BackendKind::FactoredStabilizer)
        .seed(42)
        .run()
        .unwrap();
    assert!(run_result.probabilities.is_none());
    let marg = simulate(&wide_clifford)
        .backend(BackendKind::FactoredStabilizer)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(marg.metadata.backend, ResolvedBackend::FactoredStabilizer);
    assert_eq!(marg.marginals.len(), 65);
    assert!(
        marg.marginals
            .iter()
            .all(|&(p0, p1)| p0 == 1.0 && p1 == 0.0)
    );

    // A decomposed non-Clifford register past 64 qubits still uses MarginalRoute::Probabilities
    // and rejects cleanly when no probability output is available.
    let mut wide_decomposed = Circuit::new(66, 0);
    for pair in 0..33 {
        wide_decomposed.add_gate(Gate::Ry(0.3), &[2 * pair]);
        wide_decomposed.add_gate(Gate::Cx, &[2 * pair, 2 * pair + 1]);
    }
    let err = simulate(&wide_decomposed)
        .backend(BackendKind::Factored)
        .seed(42)
        .marginals()
        .unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));
}

#[test]
fn test_run_marginals_clifford_t_spd_path() {
    let c = crate::circuits::clifford_t_circuit(14, 10, 0.1, 42);
    let m_spd = run_marginals(&c, 42).unwrap();
    assert_eq!(m_spd.len(), 14);
    for (p0, p1) in &m_spd {
        assert!(*p0 >= 0.0 && *p0 <= 1.0);
        assert!((p0 + p1 - 1.0).abs() < 1e-10);
    }

    let m_sv = run_marginals_with(
        BackendKind::Statevector,
        &c,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    for i in 0..14 {
        assert!(
            (m_spd[i].0 - m_sv[i].0).abs() < 1e-6,
            "qubit {i}: SPD p0={} vs SV p0={}",
            m_spd[i].0,
            m_sv[i].0
        );
    }
}

#[test]
fn auto_marginals_route_clifford_t_by_the_spd_budget() {
    let mut fits_spd = Circuit::new(22, 0);
    for q in 0..22 {
        fits_spd.add_gate(Gate::H, &[q]);
        fits_spd.add_gate(Gate::T, &[q]);
    }
    for q in 0..21 {
        fits_spd.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for i in 0..21 {
        let q = (7 * i + 3) % 22;
        fits_spd.add_gate(Gate::T, &[q]);
        fits_spd.add_gate(Gate::Cx, &[q, (q + 11) % 22]);
    }
    for (circuit, spd) in [
        (fits_spd, true),
        (crate::circuits::clifford_t_circuit(12, 12, 0.3, 42), false),
        (crate::circuits::clifford_t_circuit(12, 12, 0.5, 42), false),
    ] {
        let auto = simulate(&circuit).seed(42).marginals().unwrap();
        assert_eq!(
            auto.metadata.backend == ResolvedBackend::DeterministicPauli,
            spd,
            "{:?}",
            auto.metadata.backend
        );
        let sv = run_marginals_with(
            BackendKind::Statevector,
            &circuit,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        for (q, (a, s)) in auto.marginals.iter().zip(&sv).enumerate() {
            assert!((a.0 - s.0).abs() < 1e-10, "qubit {q}: {} vs {}", a.0, s.0);
        }
    }
}

// ---- Dispatch validation ----

#[test]
fn test_simulate_builder_run_matches_run() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.31), &[2]);

    let expected = run(&c, 42).unwrap();
    let actual = simulate(&c).seed(42).run().unwrap();

    assert_eq!(actual.classical_bits, expected.classical_bits);
    assert_eq!(
        actual.probabilities.unwrap().to_vec(),
        expected.probabilities.unwrap().to_vec()
    );
}

#[test]
fn test_simulate_builder_sample_counts_matches_run_counts() {
    let mut c = Circuit::new(4, 4);
    c.add_gate(Gate::Ry(0.25), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rx(0.17), &[2]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_measure(2, 2);
    c.add_measure(3, 3);

    let expected = run_counts(&c, 256, 42).unwrap();
    let actual = simulate(&c).seed(42).sample_counts(256).unwrap();

    assert_eq!(actual.num_classical_bits, c.num_classical_bits);
    assert_eq!(actual.counts, expected);
}

#[test]
fn test_simulate_builder_marginals_matches_run_marginals() {
    let c = crate::circuits::clifford_t_circuit(14, 10, 0.1, 42);
    let expected = run_marginals(&c, 42).unwrap();
    let actual = simulate(&c).seed(42).marginals().unwrap();

    assert_eq!(actual.marginals.len(), expected.len());
    for (a, b) in actual.marginals.iter().zip(expected.iter()) {
        assert!((a.0 - b.0).abs() < 1e-12);
        assert!((a.1 - b.1).abs() < 1e-12);
    }
}

#[test]
fn test_validate_factored_stabilizer_rejects_non_clifford() {
    let circuit = make_general_circuit();
    assert!(matches!(
        run_with(
            BackendKind::FactoredStabilizer,
            &circuit,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_stabilizer_rank_rejects_no_t_gates() {
    let circuit = make_clifford_circuit();
    assert!(matches!(
        run_with(
            BackendKind::StabilizerRank,
            &circuit,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_validate_factored_stabilizer_accepts_clifford() {
    let circuit = make_clifford_circuit();
    let limits = ResolvedLimits::process_default();
    let got = run_with(BackendKind::FactoredStabilizer, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let sv = run_with(BackendKind::Statevector, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    crate::test_support::assert_probs_close(&got, &sv, 1e-10);
}

// ---- Pauli backend error paths ----

#[test]
fn test_pauli_backends_reject_mid_circuit_measurements() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        c[0] = measure q[0];
        cx q[0], q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();

    assert!(matches!(
        run_shots_with(
            BackendKind::StochasticPauli { num_samples: 100 },
            &circuit,
            10,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
    assert!(matches!(
        run_shots_with(
            BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 1e-3,
                    max_terms: 1000
                }
            },
            &circuit,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

// ---- Noisy simulation error paths ----

#[test]
fn test_pauli_backends_reject_generic_run() {
    let c = crate::circuits::clifford_t_circuit(4, 2, 0.1, 42);

    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::StochasticPauli { num_samples: 100 })
            .seed(42)
            .run()
            .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0
                }
            })
            .seed(42)
            .run()
            .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_pauli_backends_return_marginals_through_builder() {
    let c = crate::circuits::clifford_t_circuit(4, 2, 0.1, 42);

    let spp = simulate(&c)
        .backend(BackendKind::StochasticPauli { num_samples: 1_000 })
        .seed(42)
        .marginals()
        .unwrap();
    let spd = simulate(&c)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        })
        .seed(42)
        .marginals()
        .unwrap();

    assert_eq!(spp.marginals.len(), c.num_qubits);
    assert_eq!(spd.marginals.len(), c.num_qubits);
    assert!(
        spp.marginals
            .iter()
            .chain(spd.marginals.iter())
            .all(|(p0, p1)| *p0 >= 0.0 && *p0 <= 1.0 && (p0 + p1 - 1.0).abs() < 1e-10)
    );
}

// A controlled phase lowers to Z rotations, so the rejection case is a
// controlled Hadamard.
#[test]
fn test_pauli_marginals_reject_gates_outside_the_rotation_family() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 2,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &[0, 1],
    );

    for err in pauli_marginal_errors(&c) {
        assert!(
            matches!(err, PrismError::BackendUnsupported { .. }),
            "{err:?}"
        );
    }

    let mut supported = Circuit::new(1, 0);
    supported.add_gate(Gate::H, &[0]);
    supported.add_gate(Gate::Rz(0.25), &[0]);
    supported.add_gate(Gate::Rx(0.25), &[0]);
    assert_eq!(
        simulate(&supported)
            .backend(BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0
                }
            })
            .seed(42)
            .marginals()
            .unwrap()
            .marginals
            .len(),
        1
    );
}

#[test]
fn test_pauli_marginals_reject_measurements_resets_and_conditionals() {
    let mut measured = Circuit::new(1, 1);
    measured.add_gate(Gate::H, &[0]);
    measured.add_gate(Gate::T, &[0]);
    measured.add_measure(0, 0);

    let mut reset = Circuit::new(1, 0);
    reset.add_gate(Gate::T, &[0]);
    reset.add_reset(0);

    let mut conditional = Circuit::new(2, 1);
    conditional.add_measure(0, 0);
    conditional.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::T,
        targets: smallvec![1],
    });

    for circuit in [&measured, &reset, &conditional] {
        for err in pauli_marginal_errors(circuit) {
            assert!(
                matches!(err, PrismError::IncompatibleBackend { .. }),
                "{err:?}"
            );
        }
    }
}

#[test]
fn test_noise_rejects_stabilizer_rank() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StabilizerRank,
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_noise_rejects_pauli_backends() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);

    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StochasticPauli { num_samples: 100 },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 1e-3,
                    max_terms: 1000
                }
            },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_noise_stabilizer_rejects_non_pauli_noise() {
    let circuit = make_clifford_circuit();
    let nm = noise::NoiseModel {
        after_gate: {
            let mut ag = vec![Vec::new(); circuit.instructions.len()];
            ag[0].push(noise::NoiseEvent {
                channel: noise::NoiseChannel::AmplitudeDamping { gamma: 0.1 },
                qubits: smallvec![0],
            });
            ag
        },
        readout: vec![None; circuit.num_classical_bits],
    };
    let err = run_shots_with_noise(
        BackendKind::Stabilizer,
        &circuit,
        &nm,
        10,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap_err();
    match err {
        crate::error::PrismError::IncompatibleBackend { reason, .. } => {
            assert!(reason.contains("Statevector"));
            assert!(reason.contains("Sparse"));
            assert!(reason.contains("Factored"));
        }
        other => panic!("expected IncompatibleBackend, got {other:?}"),
    }
}

#[test]
fn test_noise_auto_general_noise_avoids_stabilizer_dispatch() {
    let circuit = make_clifford_circuit();
    let nm = noise::NoiseModel::with_amplitude_damping(&circuit, 0.1);
    let result = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &nm,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Statevector);
}

#[cfg(feature = "gpu")]
#[test]
fn test_noise_stabilizer_gpu_rejects_non_pauli_noise() {
    let circuit = make_clifford_circuit();
    let nm = noise::NoiseModel {
        after_gate: {
            let mut ag = vec![Vec::new(); circuit.instructions.len()];
            ag[0].push(noise::NoiseEvent {
                channel: noise::NoiseChannel::AmplitudeDamping { gamma: 0.1 },
                qubits: smallvec![0],
            });
            ag
        },
        readout: vec![None; circuit.num_classical_bits],
    };
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StabilizerGpu {
                context: crate::gpu::GpuContext::stub_for_tests(),
            },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[test]
fn test_noise_stabilizer_rejects_non_clifford() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::Stabilizer,
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

#[cfg(feature = "gpu")]
#[test]
fn test_noise_stabilizer_gpu_rejects_non_clifford() {
    let circuit = make_general_circuit();
    let nm = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    assert!(matches!(
        run_shots_with_noise(
            BackendKind::StabilizerGpu {
                context: crate::gpu::GpuContext::stub_for_tests(),
            },
            &circuit,
            &nm,
            10,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap_err(),
        crate::error::PrismError::IncompatibleBackend { .. }
    ));
}

// ---- Backend smoke tests ----

fn assert_probs_match(kind: BackendKind, circuit: &Circuit, expected: &[f64], tol: f64) {
    let label = format!("{kind:?}");
    let result = run_with(kind, circuit, 42, &ResolvedLimits::process_default()).unwrap();
    let probs = result.probabilities.unwrap().to_vec();
    assert_eq!(probs.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, b)) in probs.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < tol,
            "{label}: prob[{i}] = {a}, expected {b}"
        );
    }
}

#[test]
fn test_smoke_all_backends_clifford() {
    let circuit = make_clifford_circuit();
    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();

    for kind in [
        BackendKind::Stabilizer,
        BackendKind::FactoredStabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::TensorNetwork,
        BackendKind::Factored,
    ] {
        assert_probs_match(kind, &circuit, &sv_probs, 1e-8);
    }
}

#[test]
fn test_smoke_all_backends_general() {
    let circuit = make_general_circuit();
    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();

    for kind in [
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::TensorNetwork,
        BackendKind::Factored,
    ] {
        assert_probs_match(kind, &circuit, &sv_probs, 1e-8);
    }
}

#[test]
fn test_smoke_product_state() {
    let circuit = make_product_circuit();
    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();
    assert_probs_match(BackendKind::ProductState, &circuit, &sv_probs, 1e-8);
}

#[test]
fn test_smoke_stabilizer_rank() {
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_gate(Gate::T, &[2]);

    let sv_probs = run_with(
        BackendKind::Statevector,
        &circuit,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .probabilities
    .unwrap()
    .to_vec();
    assert_probs_match(BackendKind::StabilizerRank, &circuit, &sv_probs, 1e-6);
}

// Past the statevector cap `Auto` settles a template on a truncated MPS, while
// `simulate` contracts shallow observables exactly.
#[test]
fn prepared_expectations_past_the_cap_match_simulate() {
    let n = 40;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    let partner = |q: usize| n / 2 + (7 * q + 3) % (n / 2);
    for q in 0..n {
        circuit.add_gate(Gate::Rzz(0.5 + 0.01 * q as f64), &[q, (q + 1) % n]);
    }
    for q in 0..n / 2 {
        circuit.add_gate(Gate::Rzz(0.7 - 0.01 * q as f64), &[q, partner(q)]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.4 + 0.01 * q as f64), &[q]);
    }
    let observable = PauliObservable::from_terms(
        (0..n / 2).map(|q| (1.0, vec![PauliTerm::z(q), PauliTerm::z(partner(q))])),
    )
    .unwrap();
    let terms: Vec<Vec<PauliTerm>> = observable.terms().iter().map(|(_, t)| t.clone()).collect();
    let params = crate::Parameters::all_rotations(&circuit);
    let values = params.values(&circuit).unwrap();

    let direct = simulate(&circuit)
        .seed(42)
        .expectation_values(&terms)
        .unwrap();
    let exact = simulate(&circuit)
        .backend(BackendKind::TensorNetwork)
        .seed(42)
        .expectation_values(&terms)
        .unwrap();
    for (got, want) in direct.iter().zip(&exact) {
        assert!((got - want).abs() < 1e-10, "{got} vs {want}");
    }
    let route = prepared_route(&BackendKind::Auto, &circuit, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Simulate));
    let mut prepared = crate::PreparedCircuit::new(circuit, params).unwrap();
    let bound = prepared.expectation_values(&values, &terms, 42).unwrap();
    for (got, want) in bound.iter().zip(&direct) {
        assert!((got - want).abs() < 1e-10, "{got} vs {want}");
    }
    let weighted = prepared
        .observable_expectation(&values, &observable, 42)
        .unwrap();
    assert!((weighted.mean - direct.iter().sum::<f64>()).abs() < 1e-10);
}

// The prepared expectation terminals exist to skip dispatch and fusion per
// binding. A settle that declined everywhere would still pass every agreement
// test against `simulate`, so pin who answers.
#[test]
fn prepared_expectations_answer_from_the_held_backend() {
    let ansatz = crate::circuits::hardware_efficient_ansatz(12, 2, 42);
    let route = prepared_route(&BackendKind::Auto, &ansatz, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Held));
    assert!(matches!(route.observable, PreparedObservable::Grouped));

    let wide = crate::circuits::hardware_efficient_ansatz(TENSOR_ROUTE_MIN_QUBITS, 1, 42);
    let route = prepared_route(&BackendKind::Auto, &wide, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::TensorFirst));
    assert!(matches!(route.observable, PreparedObservable::Grouped));

    let kind = BackendKind::Mps { max_bond_dim: 64 };
    let route = prepared_route(&kind, &ansatz, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Held));
    assert!(matches!(route.observable, PreparedObservable::Held));

    let mut measured = Circuit::new(12, 1);
    measured.instructions = ansatz.instructions.clone();
    measured.add_measure(0, 0);
    let route = prepared_route(&BackendKind::Auto, &measured, None).expect("direct route");
    assert!(matches!(route.values, PreparedValues::Simulate));
    assert!(matches!(route.observable, PreparedObservable::Simulate));
}

#[test]
fn noisy_clifford_counts_are_the_histogram_of_the_shots() {
    let layers = |n: usize, depth: usize| crate::circuits::clifford_heavy_circuit(n, depth, 42);
    let mut remapped = layers(70, 6);
    remapped.num_classical_bits = 80;
    for q in 0..70 {
        remapped.add_measure(q, (q * 2) % 75);
    }
    let mut frame = Circuit::new(6, 6);
    frame.add_gate(Gate::H, &[0]);
    frame.measure_all();
    let mut reset = layers(6, 6);
    reset.num_classical_bits = 7;
    reset.add_measure(0, 6);
    reset.add_reset(0);
    for q in 0..6 {
        reset.add_measure(q, q);
    }
    let mut guarded = layers(6, 6);
    guarded.num_classical_bits = 9;
    for q in 0..3 {
        guarded.add_measure(q, 6 + q);
    }
    guarded.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::RegisterEquals {
            offset: 6,
            size: 3,
            value: 5,
        },
        gate: Gate::X,
        targets: smallvec![4],
    });
    for q in 0..6 {
        guarded.add_measure(q, q);
    }

    for (name, circuit, engine) in [
        ("remapped", remapped, Engine::NoisyCompiledSampler),
        ("frame", frame, Engine::FrameSampler),
        ("reset", reset, Engine::NoisyCompiledSampler),
        ("guarded", guarded, Engine::NoisyCompiledSampler),
    ] {
        let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
        noise.with_readout_error(0.02, 0.05);
        for num_shots in [0, 1, 65, 3000] {
            let request = || simulate(&circuit).noise(&noise).seed(42);
            let shots = request().shots(num_shots).unwrap();
            let counts = request().sample_counts(num_shots).unwrap();
            assert_eq!(counts.counts, shots.counts(), "{name} {num_shots}");
            assert_eq!(counts.metadata.engine, Some(engine), "{name}");
            assert_eq!(
                format!("{:?}", counts.metadata),
                format!("{:?}", shots.metadata),
                "{name} {num_shots}"
            );
        }
    }
}
