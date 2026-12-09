use super::*;

pub(super) fn reference_expectations(
    circuit: &Circuit,
    kind: crate::sim::BackendKind,
    noise: Option<&NoiseModel>,
    observables: &[Vec<PauliTerm>],
) -> Vec<f64> {
    let mut run = crate::sim::simulate(circuit).backend(kind);
    if let Some(noise) = noise {
        run = run.noise(noise);
    }
    run.seed(42).expectation_values(observables).unwrap()
}

fn native_axis_mix() -> Circuit {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Rx(0.41), &[0]);
    c.add_gate(Gate::Ry(-0.83), &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rz(0.29), &[1]);
    c.add_gate(Gate::Rx(0.2), &[1]);
    c.add_gate(Gate::Rx(-0.5), &[1]);
    c.add_gate(Gate::Ry(1.17), &[0]);
    c.add_gate(Gate::Rx(0.66), &[0]);
    c.add_gate(Gate::Rzz(0.66), &[1, 2]);
    c.add_gate(Gate::S, &[2]);
    c.add_gate(Gate::Rx(-1.9), &[2]);
    c.add_gate(Gate::Ry(0.37), &[2]);
    c.add_gate(Gate::Ry(0.52), &[2]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::SX, &[3]);
    c.add_gate(Gate::Ry(2.4), &[3]);
    c.add_gate(Gate::T, &[3]);
    c.add_gate(Gate::Rx(0.73), &[3]);
    c.add_gate(Gate::Cx, &[3, 0]);
    c.add_gate(Gate::Ry(-0.61), &[0]);
    c.add_gate(Gate::Rzz(-0.4), &[0, 2]);
    c.add_gate(Gate::Rx(1.05), &[2]);
    c
}

fn native_axis_observables() -> Vec<Vec<PauliTerm>> {
    let mut observables: Vec<Vec<PauliTerm>> = (0..4)
        .flat_map(|q| [PauliTerm::x(q), PauliTerm::y(q), PauliTerm::z(q)])
        .map(|term| vec![term])
        .collect();
    observables.push(vec![PauliTerm::x(0), PauliTerm::y(2)]);
    observables.push(vec![PauliTerm::z(1), PauliTerm::x(2), PauliTerm::y(3)]);
    observables.push(vec![PauliTerm::y(0), PauliTerm::z(3)]);
    observables
}

#[test]
fn native_axis_rotations_match_the_statevector_on_every_letter() {
    let circuit = native_axis_mix();
    let observables = native_axis_observables();
    let want = reference_expectations(
        &circuit,
        crate::sim::BackendKind::Statevector,
        None,
        &observables,
    );
    let noiseless = NoiseModel::with_amplitude_damping(&circuit, 0.0);
    for (obs, want) in observables.iter().zip(&want) {
        let exact = run_spd_observable(&circuit, obs, 0.0, 0).unwrap().mean;
        let cone = run_spd_observable_light_cone(&circuit, obs, 0.0, 0)
            .unwrap()
            .mean;
        let path = run_pauli_path_observable(&circuit, &noiseless, obs, 0.0, 0)
            .unwrap()
            .mean;
        for (label, got) in [("spd", exact), ("light cone", cone), ("path", path)] {
            assert!(
                (got - want).abs() < 1e-12,
                "{label} {obs:?}: {got} vs {want}"
            );
        }
    }
    assert!(want.iter().filter(|v| v.abs() > 1e-3).count() > 6);

    let weights = [0.5, -1.25, 2.0, 0.75];
    let weighted: Vec<(f64, &[PauliTerm])> = observables[12..]
        .iter()
        .chain(&observables[1..2])
        .zip(weights)
        .map(|(obs, w)| (w, obs.as_slice()))
        .collect();
    let joint = run_spd_weighted_observable_with(
        &circuit,
        &weighted,
        &SpdTruncation::Threshold {
            epsilon: 0.0,
            max_terms: 0,
        },
    )
    .unwrap();
    let joint_want: f64 = weights[..3]
        .iter()
        .zip(&want[12..])
        .map(|(w, v)| w * v)
        .sum::<f64>()
        + weights[3] * want[1];
    assert!((joint.mean - joint_want).abs() < 1e-12);

    let marginals = run_spd(&circuit, 0.0, 0).unwrap().expectations;
    for q in 0..4 {
        let want = want[3 * q + 2];
        assert!(
            (marginals[q] - want).abs() < 1e-12,
            "qubit {q}: {} vs {want}",
            marginals[q]
        );
    }
}

#[test]
fn consecutive_axis_rotations_merge_each_flip_into_a_term_already_present() {
    let (a, b) = (0.37, 1.1);
    let rotations: [fn(f64) -> Gate; 2] = [Gate::Rx, Gate::Ry];
    let anticommuting = [
        [PauliTerm::z(0), PauliTerm::y(0)],
        [PauliTerm::z(0), PauliTerm::x(0)],
    ];
    for (rotation, letters) in rotations.into_iter().zip(anticommuting) {
        let mut split = Circuit::new(1, 0);
        split.add_gate(rotation(a), &[0]);
        split.add_gate(rotation(b), &[0]);
        let mut joined = Circuit::new(1, 0);
        joined.add_gate(rotation(a + b), &[0]);
        for letter in letters {
            let obs = [letter];
            let split = run_spd_observable(&split, &obs, 0.0, 0).unwrap();
            let joined = run_spd_observable(&joined, &obs, 0.0, 0).unwrap();
            assert_eq!(split.peak_terms, 2);
            assert!((split.mean - joined.mean).abs() < 1e-12);
        }
        let z = run_spd_observable(&split, &[PauliTerm::z(0)], 0.0, 0).unwrap();
        assert!((z.mean - (a + b).cos()).abs() < 1e-12);
    }
}

#[test]
fn native_axis_rotations_match_the_density_matrix_under_noise() {
    let circuit = native_axis_mix();
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.04);
    let observables = native_axis_observables();
    let want = reference_expectations(
        &circuit,
        crate::sim::BackendKind::DensityMatrix,
        Some(&noise),
        &observables,
    );
    for (obs, want) in observables.iter().zip(&want) {
        let got = run_pauli_path_observable(&circuit, &noise, obs, 0.0, 0)
            .unwrap()
            .mean;
        assert!((got - want).abs() < 1e-12, "{obs:?}: {got} vs {want}");
    }
}

#[test]
fn branching_gate_count_is_unchanged_by_native_axis_rotations() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Rx(0.3), &[0]);
    circuit.add_gate(Gate::Ry(-0.7), &[1]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::T, &[1]);
    circuit.add_gate(Gate::Rzz(0.2), &[0, 1]);
    circuit.add_gate(Gate::Rx(1.4), &[1]);
    let obs = [PauliTerm::z(0)];
    assert_eq!(run_spd(&circuit, 0.0, 0).unwrap().t_count, 5);
    assert_eq!(
        run_spd_observable(&circuit, &obs, 0.0, 0).unwrap().t_count,
        5
    );
    assert_eq!(
        run_spd_observable_light_cone(&circuit, &obs, 0.0, 0)
            .unwrap()
            .t_count,
        5
    );
    assert_eq!(run_spp(&circuit, 16, 42).unwrap().t_count, 5);
}

pub(super) fn pauli_string_rotation(
    theta: f64,
    letters: &[(usize, PauliAxis)],
) -> (Gate, Vec<usize>) {
    let targets = letters.iter().map(|&(q, _)| q).collect();
    let axes = letters.iter().map(|&(_, axis)| axis).collect();
    (
        Gate::PauliRot(Box::new(crate::gates::PauliRotData { theta, axes })),
        targets,
    )
}

/// Clifford layers between `PauliRot` strings of weight 1 to 5 on shuffled targets,
/// with angles drawn from `(-pi, pi)` and pinned near `0`, `pi/2` and `+-pi`.
fn random_pauli_string_circuit(n: usize, rotations: usize, seed: u64) -> Circuit {
    use rand::RngExt;
    use rand::seq::SliceRandom;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let edge_angles = [
        std::f64::consts::PI - 1e-3,
        -std::f64::consts::PI + 1e-7,
        std::f64::consts::PI,
        std::f64::consts::FRAC_PI_2,
        -2e-9,
    ];
    let letters = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    let cliffords = [Gate::H, Gate::S, Gate::Sdg, Gate::SX, Gate::X];
    let mut c = Circuit::new(n, 0);
    let mut qubits: Vec<usize> = (0..n).collect();
    for k in 0..rotations {
        for q in 0..n {
            c.add_gate(
                cliffords[rng.random_range(0..cliffords.len())].clone(),
                &[q],
            );
        }
        qubits.shuffle(&mut rng);
        c.add_gate(Gate::Cx, &[qubits[0], qubits[1]]);
        let weight = 1 + k % 5.min(n);
        qubits.shuffle(&mut rng);
        let string: Vec<(usize, PauliAxis)> = qubits[..weight]
            .iter()
            .map(|&q| (q, letters[rng.random_range(0..3)]))
            .collect();
        let theta = if k % 4 == 3 {
            edge_angles[(k / 4) % edge_angles.len()]
        } else {
            rng.random_range(-std::f64::consts::PI..std::f64::consts::PI)
        };
        let (gate, targets) = pauli_string_rotation(theta, &string);
        c.add_gate(gate, &targets);
        if k % 3 == 1 {
            c.add_gate(Gate::Rx(rng.random_range(-1.0..1.0)), &[qubits[0]]);
        }
    }
    c
}

#[test]
fn pauli_string_rotations_match_the_statevector_and_their_lowering() {
    let n = 6;
    let mut observables: Vec<Vec<PauliTerm>> = (0..n)
        .flat_map(|q| [PauliTerm::x(q), PauliTerm::y(q), PauliTerm::z(q)])
        .map(|term| vec![term])
        .collect();
    observables.push(vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(5)]);
    observables.push(vec![PauliTerm::y(1), PauliTerm::y(4)]);
    let mut nonzero = 0;
    for seed in 0..12u64 {
        let circuit = random_pauli_string_circuit(n, 15, 42 + seed);
        let lowered = crate::circuit::expand_pauli_rotations(&circuit).into_owned();
        assert!(!lowered.instructions.iter().any(|inst| matches!(
            inst,
            Instruction::Gate {
                gate: Gate::PauliRot(_),
                ..
            }
        )));
        let want = reference_expectations(
            &circuit,
            crate::sim::BackendKind::Statevector,
            None,
            &observables,
        );
        let noise = NoiseModel::with_amplitude_damping(&circuit, 0.0);
        for (obs, want) in observables.iter().zip(&want) {
            let native = run_spd_observable(&circuit, obs, 0.0, 0).unwrap();
            let ladder = run_spd_observable(&lowered, obs, 0.0, 0).unwrap();
            let cone = run_spd_observable_light_cone(&circuit, obs, 0.0, 0)
                .unwrap()
                .mean;
            let path = run_pauli_path_observable(&circuit, &noise, obs, 0.0, 0)
                .unwrap()
                .mean;
            for (label, got) in [
                ("spd", native.mean),
                ("ladder", ladder.mean),
                ("light cone", cone),
                ("path", path),
            ] {
                assert!(
                    (got - want).abs() < 1e-10,
                    "seed {seed} {label} {obs:?}: {got} vs {want}"
                );
            }
            assert!(
                (native.mean - ladder.mean).abs() < 1e-12,
                "seed {seed} {obs:?}: {} vs {}",
                native.mean,
                ladder.mean
            );
            nonzero += usize::from(want.abs() > 1e-3);
        }
        let marginals = run_spd(&circuit, 0.0, 0).unwrap();
        let ladder_marginals = run_spd(&lowered, 0.0, 0).unwrap();
        assert_eq!(marginals.t_count, ladder_marginals.t_count);
        for q in 0..n {
            let want = want[3 * q + 2];
            let got = marginals.expectations[q];
            assert!(
                (got - want).abs() < 1e-10,
                "seed {seed} qubit {q}: {got} vs {want}"
            );
        }
    }
    assert!(nonzero > 40, "only {nonzero} observables away from zero");
}

#[test]
fn pauli_string_rotations_match_the_density_matrix_under_noise() {
    let circuit = random_pauli_string_circuit(4, 10, 7);
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.04);
    let observables = native_axis_observables();
    let want = reference_expectations(
        &circuit,
        crate::sim::BackendKind::DensityMatrix,
        Some(&noise),
        &observables,
    );
    for (obs, want) in observables.iter().zip(&want) {
        let got = run_pauli_path_observable(&circuit, &noise, obs, 0.0, 0)
            .unwrap()
            .mean;
        assert!((got - want).abs() < 1e-12, "{obs:?}: {got} vs {want}");
    }
    assert!(want.iter().filter(|v| v.abs() > 1e-3).count() > 4);
}

#[test]
fn consecutive_pauli_string_rotations_merge_each_flip_into_a_term_already_present() {
    let (a, b) = (0.37, -1.1);
    let string = [(0, PauliAxis::Y), (1, PauliAxis::X), (2, PauliAxis::Z)];
    let mut split = Circuit::new(3, 0);
    let mut joined = Circuit::new(3, 0);
    for (circuit, angles) in [(&mut split, &[a, b][..]), (&mut joined, &[a + b][..])] {
        for &theta in angles {
            let (gate, targets) = pauli_string_rotation(theta, &string);
            circuit.add_gate(gate, &targets);
        }
    }
    for obs in [
        vec![PauliTerm::z(0)],
        vec![PauliTerm::y(1), PauliTerm::z(2)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::y(2)],
    ] {
        let split = run_spd_observable(&split, &obs, 0.0, 0).unwrap();
        let joined = run_spd_observable(&joined, &obs, 0.0, 0).unwrap();
        assert_eq!(split.peak_terms, 2, "{obs:?}");
        assert!((split.mean - joined.mean).abs() < 1e-12, "{obs:?}");
    }
    // The flip of Z_0 carries an X letter, so only the cos branch survives on |000>.
    let z = run_spd_observable(&split, &[PauliTerm::z(0)], 0.0, 0).unwrap();
    assert!((z.mean - (a + b).cos()).abs() < 1e-12);
}

#[test]
fn pauli_string_rotations_agree_across_key_widths() {
    let layouts: [(usize, [usize; 5]); 3] = [
        (5, [0, 1, 2, 3, 4]),
        (128, [3, 63, 64, 100, 127]),
        (200, [63, 64, 128, 150, 199]),
    ];
    let small = random_pauli_string_circuit(5, 12, 11);
    let mut reference: Option<[f64; 4]> = None;
    for (n, qubits) in layouts {
        let mut circuit = Circuit::new(n, 0);
        for inst in &small.instructions {
            let Instruction::Gate { gate, targets } = inst else {
                unreachable!()
            };
            let mapped: Vec<usize> = targets.iter().map(|&q| qubits[q]).collect();
            circuit.add_gate(gate.clone(), &mapped);
        }
        let obs = [PauliTerm::x(qubits[1]), PauliTerm::z(qubits[3])];
        let exact = run_spd_observable(&circuit, &obs, 0.0, 0).unwrap().mean;
        let cone = run_spd_observable_light_cone(&circuit, &obs, 0.0, 0)
            .unwrap()
            .mean;
        let marginals = run_spd(&circuit, 0.0, 0).unwrap().expectations;
        let values = [exact, cone, marginals[qubits[0]], marginals[qubits[4]]];
        match reference {
            None => reference = Some(values),
            Some(expected) => {
                for (got, want) in values.iter().zip(expected) {
                    assert!((got - want).abs() < 1e-12, "{n} qubits: {got} vs {want}");
                }
            }
        }
    }
    assert!(reference.unwrap().iter().all(|v| v.abs() > 1e-6));
}

#[test]
fn a_pauli_string_rotation_counts_as_one_branching_gate() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::H, &[0]);
    let (gate, targets) = pauli_string_rotation(
        0.4,
        &[(0, PauliAxis::X), (2, PauliAxis::Y), (3, PauliAxis::Z)],
    );
    circuit.add_gate(gate, &targets);
    circuit.add_gate(Gate::T, &[1]);
    let obs = [PauliTerm::z(0)];
    assert_eq!(run_spd(&circuit, 0.0, 0).unwrap().t_count, 2);
    assert_eq!(
        run_spd_observable(&circuit, &obs, 0.0, 0).unwrap().t_count,
        2
    );
    assert_eq!(run_spp(&circuit, 16, 42).unwrap().t_count, 2);
}

#[test]
fn spp_pauli_string_rotations_draw_the_samples_of_their_lowering() {
    let n = 6;
    let observables = [
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(3)],
        vec![PauliTerm::y(1), PauliTerm::z(4)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(5)],
    ];
    let mut branched = 0;
    for seed in 0..8u64 {
        let circuit = random_pauli_string_circuit(n, 15, 42 + seed);
        let lowered = crate::circuit::expand_pauli_rotations(&circuit).into_owned();
        for obs in &observables {
            let native = run_spp_observable(&circuit, obs, 2_000, seed).unwrap();
            let ladder = run_spp_observable(&lowered, obs, 2_000, seed).unwrap();
            assert_eq!(
                (native.mean, native.variance, native.nonzero_fraction),
                (ladder.mean, ladder.variance, ladder.nonzero_fraction),
                "seed {seed} {obs:?}"
            );
            assert_eq!(native.t_count, ladder.t_count);
            branched += usize::from(native.variance > 1e-6);
        }
        let native = run_spp(&circuit, 500, seed).unwrap();
        let ladder = run_spp(&lowered, 500, seed).unwrap();
        assert_eq!(native.expectations, ladder.expectations, "seed {seed}");
        assert_eq!(native.std_errors, ladder.std_errors, "seed {seed}");
        assert_eq!(native.t_count, ladder.t_count);
    }
    assert!(branched > 16, "only {branched} runs branched");
}

#[test]
fn spp_pauli_string_rotations_converge_to_the_statevector() {
    let mut nonzero = 0;
    for (n, rotations, seed) in [
        (4, 10, 100),
        (5, 10, 101),
        (5, 8, 103),
        (6, 10, 104),
        (6, 12, 105),
    ] {
        let circuit = random_pauli_string_circuit(n, rotations, seed);
        let mut observables: Vec<Vec<PauliTerm>> = (0..n)
            .flat_map(|q| [PauliTerm::x(q), PauliTerm::y(q), PauliTerm::z(q)])
            .map(|term| vec![term])
            .collect();
        observables.push(vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(n - 1)]);
        let want = reference_expectations(
            &circuit,
            crate::sim::BackendKind::Statevector,
            None,
            &observables,
        );
        for (obs, want) in observables.iter().zip(&want) {
            let got = run_spp_observable(&circuit, obs, 20_000, 42).unwrap();
            assert!(
                (got.mean - want).abs() <= 5.0 * got.std_error + 2e-3,
                "{n}q seed {seed} {obs:?}: {} +- {} vs {want}",
                got.mean,
                got.std_error
            );
            nonzero += usize::from(want.abs() > 0.05);
        }
    }
    assert!(nonzero > 20, "only {nonzero} observables away from zero");
}

#[test]
fn spp_pauli_string_rotations_agree_across_key_widths() {
    let layouts: [(usize, [usize; 5]); 3] = [
        (5, [0, 1, 2, 3, 4]),
        (128, [3, 63, 64, 100, 127]),
        (200, [63, 64, 128, 150, 199]),
    ];
    let small = random_pauli_string_circuit(5, 12, 11);
    let mut reference = None;
    for (n, qubits) in layouts {
        let mut circuit = Circuit::new(n, 0);
        for inst in &small.instructions {
            let Instruction::Gate { gate, targets } = inst else {
                unreachable!()
            };
            let mapped: Vec<usize> = targets.iter().map(|&q| qubits[q]).collect();
            circuit.add_gate(gate.clone(), &mapped);
        }
        let lowered = crate::circuit::expand_pauli_rotations(&circuit).into_owned();
        let obs = [PauliTerm::x(qubits[1]), PauliTerm::z(qubits[3])];
        let native = run_spp_observable(&circuit, &obs, 4_000, 9).unwrap();
        let ladder = run_spp_observable(&lowered, &obs, 4_000, 9).unwrap();
        let values = (native.mean, native.variance);
        assert_eq!(values, (ladder.mean, ladder.variance), "{n} qubits");
        match reference {
            None => reference = Some(values),
            Some(expected) => assert_eq!(values, expected, "{n} qubits"),
        }
    }
    assert!(reference.unwrap().1 > 1e-6);
}

#[test]
fn clifford_angle_rotations_produce_no_ghost_terms_across_engines() {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

    let angles = [
        PI,
        -PI,
        FRAC_PI_2,
        -FRAC_PI_2,
        3.0 * FRAC_PI_2,
        TAU,
        PI + 1e-13,
        FRAC_PI_2 - 1e-13,
    ];
    let mut circuit = Circuit::new(3, 0);
    for q in 0..3 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for i in 0..24 {
        let theta = angles[i % angles.len()];
        match i % 7 {
            0 => circuit.add_gate(Gate::Rz(theta), &[i % 3]),
            1 => circuit.add_gate(Gate::P(theta), &[i % 3]),
            2 => circuit.add_gate(Gate::Rzz(theta), &[i % 3, (i + 1) % 3]),
            3 => circuit.add_gate(Gate::Rx(theta), &[i % 3]),
            4 => circuit.add_gate(Gate::Ry(theta), &[i % 3]),
            5 => {
                let (gate, targets) = pauli_string_rotation(
                    theta,
                    &[(0, PauliAxis::X), (1, PauliAxis::Y), (2, PauliAxis::Z)],
                );
                circuit.add_gate(gate, &targets);
            }
            _ => circuit.add_gate(u3(theta, FRAC_PI_2, -FRAC_PI_2), &[i % 3]),
        }
    }
    for q in 0..3 {
        circuit.add_gate(Gate::H, &[q]);
    }

    let obs = [PauliTerm::z(0), PauliTerm::x(1), PauliTerm::y(2)];
    let sv_want = reference_expectations(
        &circuit,
        crate::sim::BackendKind::Statevector,
        None,
        &[
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(1)],
            vec![PauliTerm::z(2)],
            obs.to_vec(),
        ],
    );

    let spd = run_spd(&circuit, 0.0, 0).unwrap();
    assert_eq!(spd.max_terms, 1);
    for (&got, &want) in spd.expectations.iter().zip(&sv_want[..3]) {
        assert!((got - want).abs() < 1e-11);
    }

    let spd_obs = run_spd_observable(&circuit, &obs, 0.0, 0).unwrap();
    assert_eq!(spd_obs.peak_terms, 1);
    assert!((spd_obs.mean - sv_want[3]).abs() < 1e-11);

    let cone_obs = run_spd_observable_light_cone(&circuit, &obs, 0.0, 0).unwrap();
    assert_eq!(cone_obs.peak_terms, 1);
    assert!((cone_obs.mean - sv_want[3]).abs() < 1e-11);

    let unital_noise = NoiseModel::uniform_depolarizing(&circuit, 0.03);
    let dm_unital = reference_expectations(
        &circuit,
        crate::sim::BackendKind::DensityMatrix,
        Some(&unital_noise),
        &[obs.to_vec()],
    )[0];
    let path_unital = run_pauli_path_observable(&circuit, &unital_noise, &obs, 0.0, 0).unwrap();
    assert_eq!(path_unital.peak_terms, 1);
    assert!((path_unital.mean - dm_unital).abs() < 1e-11);

    let damp_noise = NoiseModel::with_amplitude_damping(&circuit, 0.03);
    let dm_damp = reference_expectations(
        &circuit,
        crate::sim::BackendKind::DensityMatrix,
        Some(&damp_noise),
        &[obs.to_vec()],
    )[0];
    let path_damp = run_pauli_path_observable(&circuit, &damp_noise, &obs, 0.0, 0).unwrap();
    assert!((path_damp.mean - dm_damp).abs() < 1e-11);

    // Register excess rotation path (`2 * theta` hits `pi/2` and `pi`).
    for theta in [FRAC_PI_4, FRAC_PI_2] {
        let terms = propagate_register_rotations(1, 0, [(0, 1, 0, theta)].into_iter());
        assert_eq!(terms.len(), 1);
    }
}

#[test]
fn auto_marginals_uses_spd_exact_for_clifford_angle_rotations() {
    use std::f64::consts::{FRAC_PI_2, PI};

    // Exceed MAX_GAUGE_QUBITS (64) so Auto routes past CliffordRegister to MarginalRoute::Spd.
    let n = 65;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
    }
    for i in 0..24 {
        let q = i % n;
        let q_next = (i + 1) % n;
        circuit.add_gate(Gate::Rz(PI), &[q]);
        circuit.add_gate(Gate::Rzz(FRAC_PI_2), &[q, q_next]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    let result = crate::sim::simulate(&circuit).seed(42).marginals().unwrap();
    assert_eq!(
        result.metadata.backend,
        crate::sim::ResolvedBackend::DeterministicPauli
    );
    assert_eq!(result.metadata.reason, crate::sim::RouteRule::SpdExact);
}

#[test]
fn spp_clifford_angles_draw_zero_rng_and_preserve_unit_norm() {
    use std::f64::consts::{FRAC_PI_2, PI};

    for theta in [
        PI,
        -PI,
        FRAC_PI_2,
        -FRAC_PI_2,
        PI + 1e-13,
        FRAC_PI_2 - 1e-13,
    ] {
        let b = RotBranch::new(theta);
        assert!(
            b.p_keep == 1.0 || b.p_keep == 0.0,
            "theta={theta}: {}",
            b.p_keep
        );
        if b.p_keep == 1.0 {
            assert_eq!(b.keep_weight.abs(), 1.0);
        } else {
            assert_eq!(b.flip_weight_im.abs(), 1.0);
        }
    }

    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Rz(PI), &[0]);
    circuit.add_gate(Gate::Rzz(FRAC_PI_2), &[0, 1]);
    let (p_pi, t_pi) = pauli_string_rotation(PI, &[(0, PauliAxis::X), (2, PauliAxis::Z)]);
    circuit.add_gate(p_pi, &t_pi);
    let (p_half, t_half) =
        pauli_string_rotation(FRAC_PI_2, &[(1, PauliAxis::Y), (2, PauliAxis::X)]);
    circuit.add_gate(p_half, &t_half);
    circuit.add_gate(Gate::H, &[0]);

    let ops = coalesce_cliffords(&circuit);
    let obs = PauliVec::z_on_qubit(1, 0);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let _ = backward_propagate_coalesced(&ops, &obs, &mut rng);
    assert_eq!(rng.get_word_pos(), 0);

    let spp = run_spp_observable(&circuit, &[PauliTerm::z(0)], 64, 42).unwrap();
    assert_eq!(spp.variance, 0.0);
}

#[test]
fn small_non_clifford_angles_outside_identity_eps_still_branch() {
    use std::f64::consts::PI;

    for theta in [1e-10, PI + 1e-10] {
        let mut circuit = Circuit::new(1, 0);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::Rz(theta), &[0]);
        circuit.add_gate(Gate::H, &[0]);

        let spd = run_spd_observable(&circuit, &[PauliTerm::z(0)], 0.0, 0).unwrap();
        assert_eq!(spd.peak_terms, 2, "theta={theta}");

        let b = RotBranch::new(theta);
        assert!(
            b.p_keep > 0.0 && b.p_keep < 1.0,
            "theta={theta}: {}",
            b.p_keep
        );
    }
}

#[test]
fn prepared_spd_matches_light_cone_and_statevector_across_observables() {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Rz(PI), &[0]);
    circuit.add_gate(Gate::Rx(0.41), &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Ry(FRAC_PI_2), &[1]);
    circuit.add_gate(Gate::T, &[1]);
    circuit.add_gate(u3(0.35, -0.7, 1.2), &[2]);
    circuit.add_gate(Gate::cu(Gate::Rz(0.8).matrix_2x2()), &[2, 3]);
    let (p_gate, p_targets) = pauli_string_rotation(TAU, &[(0, PauliAxis::X), (3, PauliAxis::Y)]);
    circuit.add_gate(p_gate, &p_targets);
    let (p_gate2, p_targets2) =
        pauli_string_rotation(-0.37, &[(1, PauliAxis::Z), (2, PauliAxis::X)]);
    circuit.add_gate(p_gate2, &p_targets2);

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(0), PauliTerm::z(3)],
        vec![PauliTerm::z(2), PauliTerm::x(3)],
    ];
    let want = reference_expectations(
        &circuit,
        crate::sim::BackendKind::Statevector,
        None,
        &observables,
    );

    let prepared = PreparedSpd::new(&circuit, "light-cone SPD observable").unwrap();
    for (obs, sv_mean) in observables.iter().zip(want) {
        let from_prepared = prepared.eval_light_cone(obs, 1e-10, 16_384).unwrap();
        let direct = run_spd_observable_light_cone(&circuit, obs, 1e-10, 16_384).unwrap();
        assert_eq!(from_prepared.mean.to_bits(), direct.mean.to_bits());
        assert_eq!(from_prepared.t_count, direct.t_count);
        assert_eq!(from_prepared.peak_terms, direct.peak_terms);
        assert_eq!(
            from_prepared.total_discarded.to_bits(),
            direct.total_discarded.to_bits()
        );
        assert!((from_prepared.mean - sv_mean).abs() < 1e-9);
    }
}

#[test]
fn inverse_light_cone_bitset_handles_multi_word_empty_duplicate_and_oob() {
    for n in [0usize, 63, 64, 65, 128, 130] {
        let mut circuit = Circuit::new(n, 0);
        if n >= 2 {
            let last = n - 1;
            circuit.add_gate(Gate::H, &[0]);
            circuit.add_gate(Gate::T, &[last]);
            circuit.add_gate(Gate::Cx, &[0, last]);
            if n > 64 {
                circuit.add_gate(Gate::H, &[64]);
                circuit.add_gate(Gate::T, &[64]);
            }

            assert_eq!(
                inverse_light_cone(&circuit, &[]),
                vec![false; circuit.instructions.len()]
            );

            let cone_last = inverse_light_cone(&circuit, &[PauliTerm::z(last)]);
            let cone_dup = inverse_light_cone(&circuit, &[PauliTerm::z(last), PauliTerm::z(last)]);
            assert_eq!(cone_last, cone_dup);
            assert!(cone_last[0] && cone_last[1] && cone_last[2]);
            if n > 64 && last != 64 {
                assert!(!cone_last[3] && !cone_last[4]);
            }
        } else {
            assert_eq!(inverse_light_cone(&circuit, &[]), Vec::<bool>::new());
        }

        // Out-of-range observable qubit must not panic.
        let oob = inverse_light_cone(&circuit, &[PauliTerm::z(n + 100)]);
        assert_eq!(oob, vec![false; circuit.instructions.len()]);
    }
}
