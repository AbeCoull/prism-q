use super::*;

fn make_bell_with_measure() -> Circuit {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        c[1] = measure q[1];
    "#;
    crate::circuit::openqasm::parse(qasm).unwrap()
}

#[test]
fn test_shots_deterministic() {
    let circuit = make_bell_with_measure();
    let a = run_shots(&circuit, 10, 42).unwrap();
    let b = run_shots(&circuit, 10, 42).unwrap();
    assert_eq!(a.shots, b.shots);
}

#[test]
fn test_shots_distribution_convergence() {
    let circuit = make_bell_with_measure();
    let result = run_shots(&circuit, 10000, 42).unwrap();
    let counts = result.counts();
    let n_00 = counts.get(&vec![0u64]).copied().unwrap_or(0);
    let n_11 = counts.get(&vec![3u64]).copied().unwrap_or(0);
    let n_01 = counts.get(&vec![2u64]).copied().unwrap_or(0);
    let n_10 = counts.get(&vec![1u64]).copied().unwrap_or(0);
    assert!(
        (4500..=5500).contains(&n_00),
        "|00> count {n_00} outside [4500, 5500]"
    );
    assert!(
        (4500..=5500).contains(&n_11),
        "|11> count {n_11} outside [4500, 5500]"
    );
    assert_eq!(n_01, 0, "|01> should never appear in Bell state");
    assert_eq!(n_10, 0, "|10> should never appear in Bell state");
}

#[test]
fn test_shots_single_valid_outcome() {
    let circuit = make_bell_with_measure();
    let shots_result = run_shots(&circuit, 1, 42).unwrap();
    let shot = &shots_result.shots[0];
    assert_eq!(shot[0], shot[1], "Bell state: both bits must agree");
}

#[test]
fn test_shots_all_zero() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[3] q;
        bit[3] c;
        c[0] = measure q[0];
        c[1] = measure q[1];
        c[2] = measure q[2];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_shots(&circuit, 100, 42).unwrap();
    for (i, shot) in result.shots.iter().enumerate() {
        assert!(
            shot.iter().all(|&b| !b),
            "shot {i} should be all-zero: {shot:?}"
        );
    }
}

#[test]
fn test_shots_mid_circuit_measurement() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        x q[0];
        c[0] = measure q[0];
        if (c[0]) x q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_shots(&circuit, 100, 42).unwrap();
    for (i, shot) in result.shots.iter().enumerate() {
        assert!(shot[0], "shot {i}: q[0] should always be 1");
        assert!(shot[1], "shot {i}: q[1] should always be 1 (conditional)");
    }
}

#[test]
fn test_shots_counts_sum() {
    let circuit = make_bell_with_measure();
    let result = run_shots(&circuit, 500, 42).unwrap();
    let counts = result.counts();
    let total: u64 = counts.values().sum();
    assert_eq!(total, 500);
}

#[test]
fn test_run_counts_factored_stabilizer() {
    let circuit = make_bell_with_measure();
    let counts = run_counts_with(
        BackendKind::FactoredStabilizer,
        &circuit,
        128,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let total: u64 = counts.values().sum();
    let bell_total = counts.get(&vec![0u64]).copied().unwrap_or(0)
        + counts.get(&vec![3u64]).copied().unwrap_or(0);

    assert_eq!(total, 128);
    assert_eq!(bell_total, 128);
}

#[test]
fn test_compiled_counts_follow_the_measurement_map() {
    let mut circuit = Circuit::new(3, 4);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_measure(0, 3);
    circuit.add_measure(1, 0);
    circuit.add_measure(2, 1);
    let allowed = [vec![0b1000u64], vec![0b1010u64]];

    for kind in [BackendKind::Auto, BackendKind::Stabilizer] {
        let (counts, _) = run_counts_with(
            kind.clone(),
            &circuit,
            256,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        assert_eq!(counts.values().sum::<u64>(), 256);
        for key in counts.keys() {
            assert!(allowed.contains(key), "{kind:?}: unexpected key {key:?}");
        }
        let shot_counts = run_shots_with(
            kind.clone(),
            &circuit,
            256,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap()
        .counts();
        let mut got: Vec<_> = counts.keys().collect();
        let mut want: Vec<_> = shot_counts.keys().collect();
        got.sort();
        want.sort();
        assert_eq!(got, want, "{kind:?}: counts and shots disagree on outcomes");
    }

    let mut overwrite = Circuit::new(2, 1);
    overwrite.add_gate(Gate::X, &[1]);
    overwrite.add_measure(0, 0);
    overwrite.add_measure(1, 0);
    let (counts, _) = run_counts_with(
        BackendKind::Stabilizer,
        &overwrite,
        64,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(
        counts.get(&vec![1u64]),
        Some(&64),
        "last write wins: {counts:?}"
    );
}

fn assert_unit_norm(state: &[num_complex::Complex64], label: &str) {
    let norm: f64 = state.iter().map(|a| a.norm_sqr()).sum();
    assert!(
        (norm - 1.0).abs() < 1e-10,
        "{label}: norm = {norm}, expected 1.0"
    );
}

#[test]
fn test_export_norm_statevector_bell() {
    let circuit = make_clifford_circuit();
    let mut backend = StatevectorBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "statevector/bell");
}

#[test]
fn test_export_norm_statevector_parametric() {
    let circuit = crate::circuits::hardware_efficient_ansatz(6, 3, 42);
    let mut backend = StatevectorBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "statevector/hea_6q");
}

#[test]
fn test_export_norm_stabilizer() {
    let circuit = make_clifford_circuit();
    let mut backend = StabilizerBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "stabilizer");
}

#[test]
fn test_export_norm_sparse() {
    let circuit = make_general_circuit();
    let mut backend = SparseBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "sparse");
}

#[test]
fn test_export_norm_mps() {
    let circuit = make_general_circuit();
    let mut backend = MpsBackend::new(64, 42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "mps");
}

#[test]
fn test_export_norm_product_state() {
    let circuit = make_product_circuit();
    let mut backend = ProductStateBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "productstate");
}

#[test]
fn test_export_norm_tensor_network() {
    let circuit = make_general_circuit();
    let mut backend = TensorNetworkBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    assert_unit_norm(&backend.export_statevector().unwrap(), "tensornetwork");
}

#[test]
fn test_export_norm_after_measurement() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[3] q;
        bit[1] c;
        h q[0];
        cx q[0], q[1];
        h q[2];
        c[0] = measure q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    for backend_kind in [
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
    ] {
        let label = format!("{backend_kind:?}/post-measure");
        let mut backend = resolve_backend(
            &backend_kind,
            &circuit,
            false,
            &ResolvedLimits::process_default(),
        )
        .build(42, &ResolvedLimits::process_default());
        run_on(backend.as_mut(), &circuit).unwrap();
        let state = backend.export_statevector().unwrap();
        assert_unit_norm(&state, &label);
    }
}

#[test]
fn test_export_norm_qft() {
    let circuit = crate::circuits::qft_circuit(8);
    for (kind, label) in [
        (BackendKind::Statevector, "statevector/qft8"),
        (BackendKind::Sparse, "sparse/qft8"),
        (BackendKind::Mps { max_bond_dim: 128 }, "mps/qft8"),
        (BackendKind::TensorNetwork, "tn/qft8"),
    ] {
        let mut backend =
            resolve_backend(&kind, &circuit, false, &ResolvedLimits::process_default())
                .build(42, &ResolvedLimits::process_default());
        run_on(backend.as_mut(), &circuit).unwrap();
        let state = backend.export_statevector().unwrap();
        assert_unit_norm(&state, label);
    }
}

// `make_general_circuit` entangles `{0, 1}` and leaves qubit 2 alone, so the
// export runs with two live sub-states rather than one.
#[test]
fn test_export_factored_tensors_multiple_blocks() {
    let circuit = make_general_circuit();
    let mut backend = crate::backend::factored::FactoredBackend::new(42);
    run_on(&mut backend, &circuit).unwrap();
    let state = backend.export_statevector().unwrap();
    assert_unit_norm(&state, "factored multi-block export");

    let mut sv = StatevectorBackend::new(42);
    run_on(&mut sv, &circuit).unwrap();
    let expected = sv.export_statevector().unwrap();
    assert_eq!(state.len(), expected.len());
    for (i, (a, e)) in state.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).norm() < 1e-12,
            "factored export[{i}]: expected {e}, got {a}"
        );
    }
}

#[test]
fn test_shots_random_convergence() {
    let circuit = make_bell_with_measure();
    let result = run_shots(&circuit, 10000, rand::random()).unwrap();
    let counts = result.counts();
    let n_00 = counts.get(&vec![0u64]).copied().unwrap_or(0);
    let n_11 = counts.get(&vec![3u64]).copied().unwrap_or(0);
    let n_01 = counts.get(&vec![2u64]).copied().unwrap_or(0);
    let n_10 = counts.get(&vec![1u64]).copied().unwrap_or(0);
    // p=0.5, n=10000 → σ=50. Bounds at ±10σ: failure prob < 10^-23.
    assert!(
        (4500..=5500).contains(&n_00),
        "|00> count {n_00} outside [4500, 5500]"
    );
    assert!(
        (4500..=5500).contains(&n_11),
        "|11> count {n_11} outside [4500, 5500]"
    );
    assert_eq!(n_01, 0, "|01> should never appear in Bell state");
    assert_eq!(n_10, 0, "|10> should never appear in Bell state");
}

#[test]
fn test_has_terminal_measurements_only() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    assert!(c.has_terminal_measurements_only());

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
    assert!(circuit.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[1] c;
        c[0] = measure q[0];
        h q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        x q[0];
        c[0] = measure q[0];
        if (c[0]) x q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());

    let qasm = r#"
        OPENQASM 3.0;
        qubit[1] q;
        bit[1] c;
        h q[0];
        c[0] = measure q[0];
        x q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());
}

#[test]
fn compiled_sampling_support_matches_the_separate_checks() {
    use crate::circuit::{ClassicalCondition, GuardedRegion, Instruction};
    let gate = |gate: Gate, q: usize| Instruction::Gate {
        gate,
        targets: smallvec![q],
    };
    let measure = |q: usize| Instruction::Measure {
        qubit: q,
        classical_bit: q,
    };
    let region = Instruction::Region(Box::new(GuardedRegion::new(
        ClassicalCondition::BitIsOne(0),
        vec![gate(Gate::H, 1)],
    )));
    let conditional = Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    };
    let cases = [
        vec![gate(Gate::H, 0), measure(0), measure(1)],
        vec![gate(Gate::H, 0)],
        vec![],
        vec![gate(Gate::T, 0), measure(0)],
        vec![measure(0), gate(Gate::H, 1), measure(1)],
        vec![
            Instruction::Reset { qubit: 1 },
            gate(Gate::H, 0),
            measure(0),
        ],
        vec![gate(Gate::H, 0), measure(0), conditional],
        vec![gate(Gate::H, 0), measure(0), region],
        vec![
            gate(Gate::H, 0),
            Instruction::Barrier {
                qubits: smallvec![0, 1],
            },
            measure(0),
            measure(1),
        ],
    ];
    for (i, instructions) in cases.into_iter().enumerate() {
        let mut c = Circuit::new(2, 2);
        c.instructions = instructions;
        let separate = c.is_clifford_only()
            && !c.has_resets()
            && c.has_terminal_measurements_only()
            && c.instructions
                .iter()
                .any(|inst| matches!(inst, Instruction::Measure { .. }));
        assert_eq!(
            supports_compiled_measurement_sampling(&c),
            separate,
            "case {i}"
        );
    }
}

#[test]
fn reset_keeps_terminal_sampling_only_on_uncoupled_qubits() {
    let mut leading = Circuit::new(70, 2);
    for q in 0..70 {
        leading.add_reset(q);
    }
    leading.add_gate(Gate::H, &[69]);
    leading.add_reset(69);
    leading.add_gate(Gate::H, &[0]);
    leading.add_gate(Gate::Cx, &[0, 68]);
    leading.add_reset(1);
    leading.add_measure(0, 0);
    leading.add_measure(68, 1);
    assert!(leading.has_terminal_measurements_only());
    assert!(leading.has_terminal_measurements_under_reset_channel());

    let mut coupled = Circuit::new(70, 2);
    coupled.add_gate(Gate::H, &[0]);
    coupled.add_gate(Gate::Cx, &[0, 68]);
    coupled.add_reset(68);
    coupled.add_measure(0, 0);
    coupled.add_measure(68, 1);
    assert!(!coupled.has_terminal_measurements_only());
    assert!(coupled.has_terminal_measurements_under_reset_channel());

    let mut late = coupled.clone();
    late.instructions.remove(2);
    late.instructions.insert(0, Instruction::Reset { qubit: 5 });
    late.instructions.insert(3, Instruction::Reset { qubit: 0 });
    assert!(!late.has_terminal_measurements_only());
}

#[test]
fn coupled_reset_shots_replay_per_shot_off_the_mixture() {
    let mut local = Circuit::new(3, 2);
    local.add_reset(0);
    local.add_reset(1);
    local.add_gate(Gate::H, &[2]);
    local.add_reset(2);
    local.add_gate(Gate::H, &[0]);
    local.add_gate(Gate::Cx, &[0, 1]);
    local.add_measure(0, 0);
    local.add_measure(1, 1);

    let mut coupled = Circuit::new(3, 2);
    coupled.add_gate(Gate::H, &[0]);
    coupled.add_gate(Gate::Cx, &[0, 1]);
    coupled.add_reset(0);
    coupled.add_gate(Gate::Cx, &[1, 0]);
    coupled.add_measure(0, 0);
    coupled.add_measure(1, 1);

    let terminal = |kind: &BackendKind, circuit: &Circuit| {
        !matches!(
            prepare_shot_source(kind, circuit, 64, 42, &ResolvedLimits::process_default()).unwrap(),
            ShotSource::PerShot
        )
    };
    for kind in [
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 16 },
        BackendKind::Sparse,
        BackendKind::Factored,
        BackendKind::TensorNetwork,
    ] {
        assert!(terminal(&kind, &local), "{kind:?}: local resets");
        assert!(!terminal(&kind, &coupled), "{kind:?}: coupled reset");
    }
    assert!(matches!(
        prepare_shot_source(
            &BackendKind::Statevector,
            &local,
            64,
            42,
            &ResolvedLimits::process_default()
        )
        .unwrap(),
        ShotSource::TerminalStatevector { .. }
    ));
    assert!(terminal(&BackendKind::DensityMatrix, &coupled));
}

#[test]
fn test_measurement_map() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[3] q;
        bit[3] c;
        c[2] = measure q[0];
        c[0] = measure q[2];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let map = circuit.measurement_map();
    assert_eq!(map, vec![(0, 2), (2, 0), (1, 1)]);
}

#[test]
fn test_fast_path_deterministic_x() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[1] q;
        bit[1] c;
        x q[0];
        c[0] = measure q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(circuit.has_terminal_measurements_only());
    let result = run_shots(&circuit, 100, 42).unwrap();
    for (i, shot) in result.shots.iter().enumerate() {
        assert!(shot[0], "shot {i}: X|0> should always measure 1");
    }
}

#[test]
fn test_fast_path_preserves_classical_bit_index() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[1] q;
        bit[3] c;
        x q[0];
        c[2] = measure q[0];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    let result = run_shots(&circuit, 16, 42).unwrap();
    assert_eq!(result.num_classical_bits, 3);
    for shot in &result.shots {
        assert_eq!(shot, &vec![false, false, true]);
    }
}

#[test]
fn test_terminal_statevector_sampling_matches_probability_path() {
    let mut c = Circuit::new(5, 5);
    for q in 0..5 {
        c.add_gate(Gate::Ry(0.17 + q as f64 * 0.11), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Rz(0.41), &[3]);
    c.add_gate(Gate::Rx(0.23), &[4]);
    c.add_measure(3, 1);
    c.add_measure(0, 4);

    let stripped = c.without_measurements();
    let reference = run_with_internal(
        BackendKind::Statevector,
        &stripped,
        42,
        SimOptions::default(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = reference.probabilities.unwrap();
    let expected = shots::sample_shots(&probs, &c.measurement_map(), c.num_classical_bits, 256, 42);

    let actual = run_shots_with(
        BackendKind::Statevector,
        &c,
        256,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(actual.shots, expected);
}

#[test]
fn test_terminal_statevector_counts_match_probability_path_all_measured() {
    let mut c = Circuit::new(4, 4);
    c.add_gate(Gate::Ry(0.31), &[0]);
    c.add_gate(Gate::Ry(0.47), &[1]);
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::Rx(0.19), &[3]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_measure(2, 2);
    c.add_measure(3, 3);

    let stripped = c.without_measurements();
    let reference = run_with_internal(
        BackendKind::Statevector,
        &stripped,
        7,
        SimOptions::default(),
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let probs = reference.probabilities.unwrap();
    let expected_shots =
        shots::sample_shots(&probs, &c.measurement_map(), c.num_classical_bits, 512, 7);
    let expected = ShotsResult::from_shots(expected_shots, c.num_classical_bits).counts();

    let actual = run_counts_with(
        BackendKind::Statevector,
        &c,
        512,
        7,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(actual, expected);
}

#[test]
fn test_terminal_statevector_duplicate_classical_bit_uses_last_measurement() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_measure(1, 0);

    let shots = run_shots_with(
        BackendKind::Statevector,
        &c,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    for shot in &shots.shots {
        assert_eq!(shot, &vec![false]);
    }

    let counts = run_counts_with(
        BackendKind::Statevector,
        &c,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(counts.get(&vec![0]), Some(&16));
}

#[test]
fn test_terminal_statevector_counts_wide_classical_register() {
    let mut c = Circuit::new(2, 72);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 70);

    let counts = run_counts_with(
        BackendKind::Statevector,
        &c,
        10,
        11,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let mut expected = vec![0u64; 2];
    expected[1] = 1u64 << 6;
    assert_eq!(counts.get(&expected), Some(&10));
}

#[test]
fn test_terminal_statevector_subset_counts_sum_to_shots() {
    let mut c = Circuit::new(5, 5);
    for q in 0..5 {
        c.add_gate(Gate::Ry(0.21 + q as f64 * 0.07), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[3, 4]);
    c.add_measure(1, 4);
    c.add_measure(4, 0);

    let counts = run_counts_with(
        BackendKind::Statevector,
        &c,
        1024,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(counts.values().sum::<u64>(), 1024);
    assert!(counts.keys().all(|key| key[0] & !0b1_0001 == 0));
}

#[test]
fn test_fast_path_no_measurements() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    let result = run_shots(&c, 50, 42).unwrap();
    for shot in &result.shots {
        assert_eq!(shot.len(), 2);
        assert!(!shot[0] && !shot[1], "no measurements → all-false");
    }
}

#[test]
fn test_branched_shots_keep_the_measured_correlation() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        x q[1];
        c[1] = measure q[1];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());

    let result = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        200,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!(result.shots.iter().all(|shot| shot[0] != shot[1]));
    assert!(result.shots.iter().any(|shot| shot[0]));
    assert!(result.shots.iter().any(|shot| !shot[0]));
}

// The fixture takes the temporal-prefix shot branch with a decomposition, and
// each of its blocks routes through its own Clifford prefix. Every shot carries
// the bits and metadata of a separate run on its seed.
#[test]
fn temporal_prefix_block_shots_match_seeded_runs() {
    let kind = BackendKind::Auto;
    for block_size in [6usize, 8] {
        let circuit = crate::circuits::clifford_prefix_measured_blocks(2, block_size, 4, 7);
        assert!(has_temporal_clifford_opportunity(
            &kind,
            &circuit,
            &ResolvedLimits::process_default()
        ));
        let (Some((components, _)), _) = analyze_independence(&circuit) else {
            panic!("{block_size}: the blocks must decompose");
        };
        for (sub, _, _) in circuit.partition_subcircuits(&components) {
            assert!(matches!(
                plan_probability_route(&kind, &sub, &ResolvedLimits::process_default()),
                ProbabilityRoute::TemporalClifford { .. }
            ));
        }

        let shots = 40;
        let result = run_shots_with(
            kind.clone(),
            &circuit,
            shots,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        let mut metadata = None;
        for i in 0..shots {
            let single = run_with_internal(
                kind.clone(),
                &circuit,
                mix_seed(42, i),
                SimOptions::classical_only(),
                &ResolvedLimits::process_default(),
            )
            .unwrap();
            assert_eq!(result.shots[i], single.classical_bits, "shot {i}");
            metadata
                .get_or_insert_with(|| single.metadata.clone())
                .weaken_with(&single.metadata);
        }
        let mut expected = metadata.unwrap();
        expected.shots = Some(shots);
        expected.reason = RouteRule::PerShot;
        assert_eq!(
            simulate(&circuit).plan(Query::Shots(shots)).unwrap().rule,
            result.metadata.reason
        );
        assert_eq!(format!("{:?}", result.metadata), format!("{expected:?}"));
    }
}

// Noiseless mid-circuit shots on the statevector branch on outcomes. At 12
// qubits the two sides of a split run on separate workers and at 16 the walk
// stays serial; the suffix carries a condition and a reset. Auto and the
// explicit kind take the same walk, and the mid-circuit bit follows the
// prefix's Born probability.
#[test]
fn branched_shots_match_across_auto_and_the_explicit_statevector() {
    for (n, shots) in [(12usize, 2_000usize), (16, 64)] {
        let mut prefix = Circuit::new(n, n + 1);
        for layer in 0..2 {
            for q in 0..n {
                prefix.add_gate(Gate::Ry(0.31 + 0.07 * (q + layer) as f64), &[q]);
                prefix.add_gate(Gate::Rz(0.53 + 0.05 * q as f64), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                prefix.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        let p_mid = {
            let mut sv = StatevectorBackend::new(0);
            sv.init(n, 0).unwrap();
            sv.apply_instructions(&prefix.instructions).unwrap();
            sv.qubit_probability(0).unwrap()
        };

        let mut circuit = prefix;
        circuit.add_measure(0, n);
        circuit.instructions.push(Instruction::Conditional {
            condition: crate::circuit::ClassicalCondition::BitIsOne(n),
            gate: Gate::X,
            targets: smallvec![1],
        });
        circuit.add_reset(2);
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.29 + 0.13 * q as f64), &[q]);
        }
        for q in 0..n {
            circuit.add_measure(q, q);
        }

        let auto = run_shots_with(
            BackendKind::Auto,
            &circuit,
            shots,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        let explicit = run_shots_with(
            BackendKind::Statevector,
            &circuit,
            shots,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        assert_eq!(auto.metadata.backend, ResolvedBackend::Statevector);
        assert_eq!(auto.shots, explicit.shots, "{n}q");
        if shots >= 1_000 {
            let mid = auto.shots.iter().filter(|shot| shot[n]).count() as f64 / shots as f64;
            let sigma = (p_mid * (1.0 - p_mid) / shots as f64).sqrt();
            assert!(
                (mid - p_mid).abs() < 5.0 * sigma,
                "{n}q: {mid} against {p_mid}"
            );
        }
    }
}

// With shot `i` on `seed + i`, shot `i + 1` of a run seeded 42 was shot `i` of a
// run seeded 43, so averaging over consecutive seeds pooled near-copies.
#[test]
fn adjacent_run_seeds_draw_unrelated_shots() {
    let num_shots = 1000;
    let seeds: std::collections::HashSet<u64> = (0..num_shots)
        .flat_map(|i| [mix_seed(42, i), mix_seed(43, i)])
        .collect();
    assert_eq!(seeds.len(), 2 * num_shots, "shot seeds collide across runs");

    let n = 8;
    let mut circuit = Circuit::new(n, n + 1);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_measure(0, n);
    circuit.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(n),
        gate: Gate::X,
        targets: smallvec![1],
    });
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    assert!(!circuit.has_terminal_measurements_only());

    let shots = 200;
    let a = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        shots,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let b = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        shots,
        43,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    for shift in 1..=4 {
        let aligned = (0..shots - shift)
            .filter(|&i| a.shots[i + shift] == b.shots[i] || a.shots[i] == b.shots[i + shift])
            .count();
        assert!(
            aligned < shots / 10,
            "runs seeded 42 and 43 agree at {aligned} positions under shift {shift}"
        );
    }
}

#[test]
fn test_shots_decomposed_cached() {
    let qasm = r#"
        OPENQASM 3.0;
        qubit[8] q;
        bit[8] c;
        h q[0];
        cx q[0], q[1];
        c[0] = measure q[0];
        x q[1];
        c[1] = measure q[1];
        h q[4];
        cx q[4], q[5];
        c[4] = measure q[4];
        x q[5];
        c[5] = measure q[5];
    "#;
    let circuit = crate::circuit::openqasm::parse(qasm).unwrap();
    assert!(!circuit.has_terminal_measurements_only());
    let comps = circuit.independent_subsystems();
    assert!(comps.len() > 1, "circuit should decompose");

    let result = run_shots_with(
        BackendKind::Statevector,
        &circuit,
        10,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 10);
    for shot in &result.shots {
        assert_eq!(shot.len(), 8);
    }
}

#[test]
fn test_shots_temporal_clifford_fallback() {
    let mut c = Circuit::new(4, 4);
    for i in 0..4 {
        c.add_gate(Gate::H, &[i]);
    }
    for i in 0..3 {
        c.add_gate(Gate::Cx, &[i, i + 1]);
    }
    c.add_gate(Gate::T, &[0]);
    c.add_measure(0, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_measure(1, 1);

    let result = run_shots_with(
        BackendKind::Auto,
        &c,
        10,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(result.shots.len(), 10);
    for shot in &result.shots {
        assert_eq!(shot.len(), 4);
    }
}

fn wide_terminal_block_circuit(n: usize, strided: bool) -> Circuit {
    let mut circuit = crate::circuits::disjoint_block_layers_circuit(n, 10, 3, 42);
    if strided {
        for inst in &mut circuit.instructions {
            if let Instruction::Gate { targets, .. } = inst {
                for target in targets {
                    *target = *target / 10 + (*target % 10) * (n / 10);
                }
            }
        }
    }
    circuit.num_classical_bits = n + 3;
    for q in (0..n).rev() {
        circuit.add_measure(q, n - q);
    }
    circuit.add_measure(0, n);
    circuit
}

#[test]
fn wide_terminal_blocks_preserve_replayed_shots_and_counts() {
    let limits = ResolvedLimits::process_default();
    for n in [70, 100, 200] {
        for strided in [false, true] {
            let circuit = wide_terminal_block_circuit(n, strided);
            for seed in [42, 43] {
                let expected: Vec<Vec<bool>> = (0..32)
                    .map(|shot| {
                        run_with_internal(
                            BackendKind::Auto,
                            &circuit,
                            mix_seed(seed, shot),
                            SimOptions::classical_only(),
                            &limits,
                        )
                        .unwrap()
                        .classical_bits
                    })
                    .collect();
                let actual =
                    run_shots_with(BackendKind::Auto, &circuit, 32, seed, &limits).unwrap();
                assert_eq!(actual.shots, expected, "{n}q, strided={strided}");
                assert_eq!(actual.metadata.backend, ResolvedBackend::Decomposed);
                assert_eq!(actual.metadata.reason, RouteRule::PerShot);
                assert_eq!(actual.metadata.blocks.len(), n / 10);
                let (counts, metadata) =
                    run_counts_with(BackendKind::Auto, &circuit, 32, seed, &limits).unwrap();
                assert_eq!(counts, actual.counts());
                assert_eq!(metadata.backend, actual.metadata.backend);
                assert!(actual.shots.iter().all(|shot| !shot[0] && !shot[n + 1]));
            }
        }
    }
}

#[test]
fn wide_terminal_blocks_accept_empty_and_single_shots() {
    let circuit = wide_terminal_block_circuit(70, true);
    let limits = ResolvedLimits::process_default();
    for count in [0, 1] {
        let shots = run_shots_with(BackendKind::Auto, &circuit, count, 42, &limits).unwrap();
        assert_eq!(shots.shots.len(), count);
        let (counts, _) = run_counts_with(BackendKind::Auto, &circuit, count, 42, &limits).unwrap();
        assert_eq!(counts.values().sum::<u64>(), count as u64);
    }
}

#[test]
fn wide_terminal_blocks_allow_unmeasured_components() {
    let mut circuit = wide_terminal_block_circuit(70, false);
    circuit
        .instructions
        .retain(|inst| !matches!(inst, Instruction::Measure { qubit, .. } if *qubit >= 60));
    let limits = ResolvedLimits::process_default();
    let actual = run_shots_with(BackendKind::Auto, &circuit, 16, 42, &limits).unwrap();
    for (shot, bits) in actual.shots.iter().enumerate() {
        let expected = run_with_internal(
            BackendKind::Auto,
            &circuit,
            mix_seed(42, shot),
            SimOptions::classical_only(),
            &limits,
        )
        .unwrap();
        assert_eq!(*bits, expected.classical_bits);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn wide_terminal_blocks_preserve_replay_above_the_parallel_floor() {
    crate::ThreadPool::with_threads(1).unwrap().install(|| {
        let mut circuit = crate::circuits::disjoint_block_layers_circuit(80, 16, 3, 42);
        circuit.num_classical_bits = 80;
        for q in (0..80).rev() {
            circuit.add_measure(q, q);
        }
        let limits = ResolvedLimits::process_default();
        let actual = run_shots_with(BackendKind::Auto, &circuit, 4, 42, &limits).unwrap();
        for (shot, bits) in actual.shots.iter().enumerate() {
            let expected = run_with_internal(
                BackendKind::Auto,
                &circuit,
                mix_seed(42, shot),
                SimOptions::classical_only(),
                &limits,
            )
            .unwrap();
            assert_eq!(*bits, expected.classical_bits);
        }
    });
}

#[cfg(feature = "parallel")]
#[test]
fn wide_terminal_blocks_preserve_shots_across_thread_counts() {
    let circuit = wide_terminal_block_circuit(100, true);
    let run = |threads| {
        crate::ThreadPool::with_threads(threads)
            .unwrap()
            .install(|| {
                run_shots_with(
                    BackendKind::Auto,
                    &circuit,
                    257,
                    42,
                    &ResolvedLimits::process_default(),
                )
                .unwrap()
            })
    };
    assert_eq!(run(1).shots, run(4).shots);
}
