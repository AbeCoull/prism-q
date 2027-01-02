use super::*;
use crate::test_support::gate_only_statevector_probabilities;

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

/// Every single-bit marginal and pair parity of `bits` against `probs`, bit `i` of an
/// outcome index being `bits[i]`.
#[track_caller]
fn assert_bits_follow(label: &str, shots: &[Vec<bool>], bits: &[usize], probs: &[f64]) {
    assert_eq!(probs.len(), 1 << bits.len());
    for i in 0..bits.len() {
        for j in i..bits.len() {
            let mask = (1usize << i) | (1usize << j);
            let expected: f64 = probs
                .iter()
                .enumerate()
                .filter(|(index, _)| (index & mask).count_ones() == 1)
                .map(|(_, p)| p)
                .sum();
            let hits = shots
                .iter()
                .filter(|shot| shot[bits[i]] ^ (i != j && shot[bits[j]]))
                .count();
            let n = shots.len() as f64;
            let bound = 5.0 * (n * expected * (1.0 - expected)).max(0.0).sqrt() + 1e-6 * n;
            assert!(
                (hits as f64 - n * expected).abs() <= bound,
                "{label}: bits {i} and {j} odd {hits} times, expected {}",
                n * expected
            );
        }
    }
}

fn dense_block(circuit: &mut Circuit, qubits: &[usize], phase: f64) {
    for layer in 0..2 {
        for (i, &q) in qubits.iter().enumerate() {
            circuit.add_gate(Gate::Rx(phase + 0.13 * (i + layer) as f64), &[q]);
        }
        for pair in qubits.windows(2) {
            circuit.add_gate(Gate::Rzz(0.4 + phase), &[pair[0], pair[1]]);
            circuit.add_gate(Gate::Cx, &[pair[0], pair[1]]);
        }
    }
}

fn block_executions<R>(run: impl FnOnce() -> R) -> (R, usize) {
    decomposed::BLOCK_EXECUTIONS.with(|c| c.set(0));
    let result = run();
    (result, decomposed::BLOCK_EXECUTIONS.with(|c| c.get()))
}

#[test]
fn padded_dense_block_samples_once_and_follows_the_unpadded_circuit() {
    const ACTIVE: usize = 20;
    let mut unpadded = Circuit::new(ACTIVE, 0);
    dense_block(&mut unpadded, &(0..ACTIVE).collect::<Vec<_>>(), 0.35);

    let active: Vec<usize> = (0..ACTIVE).map(|i| 5 * i + 2).collect();
    let mut padded = Circuit::new(100, 100);
    dense_block(&mut padded, &active, 0.35);
    let bit_of = |q: usize| (37 * q + 11) % 100;
    for q in 0..100 {
        padded.add_measure(q, bit_of(q));
    }

    let (result, executions) = block_executions(|| run_shots(&padded, 4000, 42).unwrap());
    assert_eq!(executions, 81);
    assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
    assert_eq!(result.metadata.blocks.len(), 81);
    let bits: Vec<usize> = active.iter().map(|&q| bit_of(q)).collect();
    assert_bits_follow(
        "padded",
        &result.shots,
        &bits,
        &gate_only_statevector_probabilities(&unpadded),
    );
    for bit in (0..100).filter(|bit| !bits.contains(bit)) {
        assert!(result.shots.iter().all(|shot| !shot[bit]), "idle bit {bit}");
    }
    assert_eq!(result.shots, run_shots(&padded, 4000, 42).unwrap().shots);
    assert_ne!(result.shots, run_shots(&padded, 4000, 43).unwrap().shots);
}

/// Dense blocks on 3 and 5 qubits, a GHZ block, a rotated qubit and idle qubits.
fn mixed_block_circuit(n: usize) -> (Circuit, Vec<Vec<usize>>) {
    let blocks = vec![
        vec![0, 30, 7],
        vec![1, 12, 23, 34, 45],
        vec![50, 40, 60, 2],
        vec![33],
        vec![44],
    ];
    let mut circuit = Circuit::new(n, n + 3);
    dense_block(&mut circuit, &blocks[0], 0.3);
    dense_block(&mut circuit, &blocks[1], 0.9);
    circuit.add_gate(Gate::H, &[blocks[2][0]]);
    for pair in blocks[2].windows(2) {
        circuit.add_gate(Gate::Cx, &[pair[0], pair[1]]);
    }
    circuit.add_gate(Gate::Ry(0.8), &[33]);
    circuit.add_gate(Gate::H, &[44]);
    for q in (0..n).rev() {
        circuit.add_measure(q, n - q);
    }
    (circuit, blocks)
}

fn block_probs(circuit: &Circuit, block: &[usize]) -> Vec<f64> {
    let mut alone = Circuit::new(block.len(), 0);
    for inst in &circuit.instructions {
        if let Instruction::Gate { gate, targets } = inst
            && block.contains(&targets[0])
        {
            let local: Vec<usize> = targets
                .iter()
                .map(|t| block.iter().position(|q| q == t).unwrap())
                .collect();
            alone.add_gate(gate.clone(), &local);
        }
    }
    gate_only_statevector_probabilities(&alone)
}

#[test]
fn mixed_terminal_blocks_follow_each_block_and_stay_independent() {
    let n = 70;
    let shots = 20_000;
    let (circuit, blocks) = mixed_block_circuit(n);
    let kinds = [
        BackendKind::Auto,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 16 },
        BackendKind::TensorNetwork,
    ];
    for kind in kinds {
        let limits = ResolvedLimits::process_default();
        let result = run_shots_with(kind.clone(), &circuit, shots, 42, &limits).unwrap();
        assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
        if kind.is_auto() {
            for family in [
                ResolvedBackend::Statevector,
                ResolvedBackend::CompiledStabilizer,
            ] {
                assert!(result.metadata.blocks.contains(&family), "{family:?}");
            }
            assert!(
                result
                    .metadata
                    .blocks
                    .contains(&ResolvedBackend::ProductState)
            );
        }
        for block in &blocks {
            let bits: Vec<usize> = block.iter().map(|&q| n - q).collect();
            let label = format!("{kind:?} {block:?}");
            assert_bits_follow(&label, &result.shots, &bits, &block_probs(&circuit, block));
        }
        for (a, b) in [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)] {
            let pair = [blocks[a][0], blocks[b][0]];
            let (pa, pb) = (
                block_probs(&circuit, &blocks[a]),
                block_probs(&circuit, &blocks[b]),
            );
            let one = |probs: &[f64]| probs.iter().skip(1).step_by(2).sum::<f64>();
            let (pa, pb) = (one(&pa), one(&pb));
            let joint = [
                (1.0 - pa) * (1.0 - pb),
                pa * (1.0 - pb),
                (1.0 - pa) * pb,
                pa * pb,
            ];
            let bits = pair.map(|q| n - q);
            assert_bits_follow(&format!("{kind:?} {pair:?}"), &result.shots, &bits, &joint);
        }
        let (counts, _) = run_counts_with(kind, &circuit, shots, 42, &limits).unwrap();
        assert_eq!(counts, result.counts());
    }
}

#[test]
fn a_bit_shared_by_two_blocks_keeps_its_last_measurement() {
    for swapped in [false, true] {
        let blocks = [vec![0, 31, 7], vec![12, 45]];
        let mut circuit = Circuit::new(70, 5);
        dense_block(&mut circuit, &blocks[0], 0.3);
        dense_block(&mut circuit, &blocks[1], 1.1);
        for (qubit, bit) in [(31, 1), (7, 2), (45, 3), (60, 4)] {
            circuit.add_measure(qubit, bit);
        }
        let order = if swapped { [12, 0] } else { [0, 12] };
        for qubit in order {
            circuit.add_measure(qubit, 0);
        }
        let result = run_shots(&circuit, 20_000, 42).unwrap();
        assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
        let (block, bits) = if swapped {
            (&blocks[0], vec![0, 1, 2])
        } else {
            (&blocks[1], vec![0, 3])
        };
        let probs = block_probs(&circuit, block);
        let label = format!("swapped={swapped}");
        assert_bits_follow(&label, &result.shots, &bits, &probs);
    }
}

#[test]
fn wide_blocks_with_a_reset_or_mid_circuit_measurement_replay_each_shot() {
    let limits = ResolvedLimits::process_default();
    let measured = |circuit: &mut Circuit| {
        for q in 0..70 {
            circuit.add_measure(q, 69 - q);
        }
    };
    let mut reset = Circuit::new(70, 70);
    reset.add_gate(Gate::Rx(0.7), &[5]);
    reset.add_reset(5);
    dense_block(&mut reset, &[5, 40, 11], 0.6);
    measured(&mut reset);
    assert!(reset.has_terminal_measurements_only());

    let mut mid_circuit = Circuit::new(70, 71);
    dense_block(&mut mid_circuit, &[5, 40, 11], 0.6);
    mid_circuit.add_measure(40, 70);
    dense_block(&mut mid_circuit, &[5, 40, 11], 0.2);
    measured(&mut mid_circuit);

    for circuit in [reset, mid_circuit] {
        let result = run_shots(&circuit, 24, 42).unwrap();
        for (shot, bits) in result.shots.iter().enumerate() {
            let replayed = run_with_internal(
                BackendKind::Auto,
                &circuit,
                mix_seed(42, shot),
                SimOptions::classical_only(),
                &limits,
            )
            .unwrap();
            assert_eq!(*bits, replayed.classical_bits, "shot {shot}");
        }
    }
}

#[test]
fn wide_tensor_network_blocks_replay_the_shots_a_dense_contraction_outweighs() {
    let limits = ResolvedLimits::process_default();
    let network = BackendPlan::TensorNetwork {
        tolerance: None,
        tci: None,
    };
    let measured = |width, measures| {
        let mut block = Circuit::new(width, width);
        for q in 0..measures {
            block.add_measure(q, q);
        }
        block
    };
    let replays_within = |width, measures, shots, limits: &ResolvedLimits| {
        decomposed::replays_block(&network, &measured(width, measures), shots, limits)
    };
    let replays = |width, shots| replays_within(width, width, shots, &limits);
    assert!(replays(24, 2));
    // Shots at which the dense readout caught up with replay on chains.
    for (width, shots) in [(14, 10), (16, 27), (20, 254), (24, 2658), (26, 9434)] {
        assert!(replays(width, shots), "{width}q at {shots} shots");
    }
    assert!(!replays(24, 100_000));
    assert!(!replays(10, 2));
    // One measured qubit repays a twentieth of what the whole block would.
    assert!(replays_within(20, 1, 1000, &limits));
    assert!(!replays(20, 1000));
    assert!(!replays_within(20, 1, 20_000, &limits));
    // No dense readout past any of these limits, whatever the shot count.
    for tight in [
        Limits::new().max_probability_qubits(11),
        Limits::new().max_export_qubits(11),
        Limits::new().max_tn_peak_qubits(11),
    ] {
        let tight = ResolvedLimits::resolve(Some(&tight));
        assert!(replays_within(12, 12, 100_000, &tight));
        assert!(!replays_within(11, 11, 100_000, &tight));
    }
    let chain = BackendPlan::Mps {
        max_bond_dim: 16,
        exact: false,
    };
    for plan in [chain, BackendPlan::Sparse, BackendPlan::Factored] {
        assert!(!decomposed::replays_block(
            &plan,
            &measured(24, 24),
            2,
            &limits
        ));
    }

    let block: Vec<usize> = (0..24).map(|i| 3 * i).collect();
    let mut circuit = Circuit::new(72, 72);
    dense_block(&mut circuit, &block, 0.35);
    for q in 0..72 {
        circuit.add_measure(q, 71 - q);
    }
    assert_blocks_replay(&BackendKind::TensorNetwork, &circuit, 8, &limits);
}

/// Each shot of each block of `circuit` against a run of that block alone.
#[track_caller]
fn assert_blocks_replay(
    kind: &BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    limits: &ResolvedLimits,
) {
    let rows = run_shots_with(kind.clone(), circuit, num_shots, 42, limits).unwrap();
    assert_eq!(rows.metadata.backend, ResolvedBackend::Decomposed);
    let blocks = circuit.partition_subcircuits(&circuit.independent_subsystems());
    for (index, (block, _, classical_map)) in blocks.iter().enumerate() {
        for (shot, bits) in rows.shots.iter().enumerate() {
            let replayed = run_with_internal(
                kind.clone(),
                block,
                mix_seed(mix_seed(42, index), shot),
                SimOptions::classical_only(),
                limits,
            )
            .unwrap();
            for (&bit, &global) in replayed.classical_bits.iter().zip(classical_map) {
                assert_eq!(bits[global], bit, "{kind:?} block {index} shot {shot}");
            }
        }
    }
}

#[test]
fn wide_tci_blocks_replay_past_the_shots_that_build_a_surrogate() {
    let mut circuit = Circuit::new(66, 66);
    for block in 0..11 {
        let qubits: Vec<usize> = (6 * block..6 * block + 6).collect();
        for layer in 0..2 {
            for &q in &qubits {
                circuit.add_gate(Gate::Ry(0.3 + 0.37 * ((q + layer) % 7) as f64), &[q]);
            }
            for pair in qubits.windows(2) {
                circuit.add_gate(Gate::Cx, &[pair[0], pair[1]]);
            }
        }
    }
    for q in 0..66 {
        circuit.add_measure(q, 65 - q);
    }
    let kind = BackendKind::TensorNetworkTci {
        max_bond_dim: 64,
        tolerance: 1e-12,
    };
    // A block past the cap builds the surrogate from 200 shots.
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(5)));
    assert_blocks_replay(&kind, &circuit, 200, &limits);
}

#[test]
fn wide_tensor_network_blocks_run_under_a_peak_their_dense_readout_exceeds() {
    let mut circuit = Circuit::new(66, 66);
    dense_block(&mut circuit, &(0..12).collect::<Vec<_>>(), 0.35);
    for q in 0..66 {
        circuit.add_measure(q, 65 - q);
    }
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_tn_peak_qubits(8)));
    assert_blocks_replay(&BackendKind::TensorNetwork, &circuit, 200, &limits);
}

#[test]
fn wide_camps_blocks_sample_past_the_probability_cap() {
    let mut circuit = Circuit::new(68, 68);
    let block: Vec<usize> = (0..6).collect();
    dense_block(&mut circuit, &block, 0.35);
    for q in 0..68 {
        circuit.add_measure(q, 67 - q);
    }
    let kind = BackendKind::Camps { max_bond_dim: 32 };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(5)));
    let result = run_shots_with(kind, &circuit, 2000, 42, &limits).unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
    let bits: Vec<usize> = block.iter().map(|&q| 67 - q).collect();
    let probs = block_probs(&circuit, &block);
    assert_bits_follow("camps past the cap", &result.shots, &bits, &probs);
    assert!(result.shots.iter().all(|shot| !shot[..62].contains(&true)));
}

#[test]
fn wide_belief_propagation_blocks_with_a_cycle_replay() {
    let limits = ResolvedLimits::process_default();
    let kind = BackendKind::TensorNetworkBp { max_bond_dim: 8 };
    let plan = BackendPlan::TensorNetworkBp { max_bond_dim: 8 };
    let replays = |c: &Circuit| {
        let block = &c.partition_subcircuits(&c.independent_subsystems())[0].0;
        decomposed::replays_block(&plan, block, 40, &limits)
    };
    let mut circuit = Circuit::new(66, 66);
    dense_block(&mut circuit, &[0, 1, 2, 3], 0.35);
    assert!(!replays(&circuit));
    circuit.add_gate(Gate::Rzz(0.7), &[0, 3]);
    circuit.add_gate(Gate::Rx(0.4), &[2]);
    assert!(replays(&circuit));
    // A cycle beside a separate pair, as a shared classical bit can join them.
    let mut joined = Circuit::new(5, 5);
    for pair in [[0, 1], [1, 2], [3, 4]] {
        joined.add_gate(Gate::Rzz(0.7), &pair);
    }
    assert!(!decomposed::replays_block(&plan, &joined, 40, &limits));
    joined.add_gate(Gate::Rzz(0.7), &[0, 2]);
    assert!(decomposed::replays_block(&plan, &joined, 40, &limits));
    for q in 0..66 {
        circuit.add_measure(q, 65 - q);
    }
    assert_blocks_replay(&kind, &circuit, 40, &limits);
}

#[test]
fn wide_bounded_tensor_network_blocks_replay_past_the_dense_ceiling() {
    let mut circuit = Circuit::new(72, 72);
    dense_block(&mut circuit, &(0..24).collect::<Vec<_>>(), 0.35);
    for q in 0..72 {
        circuit.add_measure(q, 71 - q);
    }
    let kind = BackendKind::TensorNetworkBounded { tolerance: 1e-9 };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(20)));
    assert_blocks_replay(&kind, &circuit, 8, &limits);
}

#[test]
fn wide_terminal_blocks_follow_each_block() {
    for (n, strided) in [(70, false), (100, true)] {
        let circuit = wide_terminal_block_circuit(n, strided);
        let result = run_shots(&circuit, 8000, 42).unwrap();
        assert_eq!(result.metadata.backend, ResolvedBackend::Decomposed);
        assert_eq!(result.metadata.reason, RouteRule::PerShot);
        assert_eq!(result.metadata.blocks.len(), n / 10);
        for block in circuit.independent_subsystems() {
            let bits: Vec<usize> = block.iter().map(|&q| n - q).collect();
            let label = format!("{n}q, strided={strided}");
            assert_bits_follow(&label, &result.shots, &bits, &block_probs(&circuit, &block));
        }
        assert!(result.shots.iter().all(|shot| !shot[0] && !shot[n + 1]));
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
    let result = run_shots(&circuit, 4000, 42).unwrap();
    assert_eq!(result.metadata.blocks.len(), 7);
    assert!(
        result
            .shots
            .iter()
            .all(|shot| shot[..=10].iter().all(|&bit| !bit))
    );
    let block: Vec<usize> = (50..60).collect();
    let bits: Vec<usize> = block.iter().map(|&q| 70 - q).collect();
    let probs = block_probs(&circuit, &block);
    assert_bits_follow("measured block", &result.shots, &bits, &probs);
}

#[cfg(feature = "parallel")]
#[test]
fn wide_terminal_blocks_preserve_shots_across_thread_counts() {
    let dense = wide_terminal_block_circuit(100, true);
    let mut above_floor = Circuit::new(100, 100);
    dense_block(&mut above_floor, &(0..16).collect::<Vec<_>>(), 0.35);
    dense_block(&mut above_floor, &(20..38).collect::<Vec<_>>(), 0.8);
    for q in 0..100 {
        above_floor.add_measure(q, 99 - q);
    }
    // Past 65,536 shots the compiled sampler alone would split by worker count.
    let mixed = mixed_block_circuit(70).0;
    for (circuit, shots) in [(dense, 257), (above_floor, 3000), (mixed, 70_000)] {
        let run = |threads| {
            crate::ThreadPool::with_threads(threads)
                .unwrap()
                .install(|| run_shots(&circuit, shots, 42).unwrap())
        };
        assert!(run(1).shots == run(4).shots);
    }
}
