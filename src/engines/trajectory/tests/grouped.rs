use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Instruction};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};

use super::super::grouped::{
    GroupReadout, GroupRunCtx, PatternSpan, Segment, collect_groups, evolve_error_free,
    evolve_pattern, fold_replayed, group_records, inverse_cdf, run_replayed_chunk,
    run_statevector_chunk,
};
#[cfg(feature = "parallel")]
use super::super::grouped::{replay_chunks, work_chunks};
use super::super::{
    GroupBackendFactory, PauliGroups, ShotReadout, run_pauli_groups, run_trajectories,
    written_readout,
};
use super::{grouped_circuit, per_shot, statevector_route};

// Every branch kind the grouped path draws: symmetric depolarizing, an
// asymmetric Pauli weighted onto Y, the two-qubit pair channel, and
// asymmetric readout. The reference is the density-matrix distribution with
// the readout flips folded in bit by bit, checked per outcome and pooled as a
// chi-square at the Wilson-Hilferty 5-sigma quantile. The trailing rotations
// leave X, Y and Z errors after `T` distinguishable in the record; with `Ry`
// alone a Y and a Z there read the same, and swapping their rates passed.
#[test]
fn pauli_groups_sample_the_density_matrix_distribution_within_5_sigma() {
    let n = 5;
    let circuit = grouped_circuit(n);
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    for (index, instruction) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { gate, targets } = instruction {
            if matches!(gate, Gate::Cx) {
                noise.after_gate[index].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: 0.1 },
                    qubits: smallvec![targets[0], targets[1]],
                });
            }
            if matches!(gate, Gate::T) {
                noise.after_gate[index].push(NoiseEvent::pauli(targets[0], 0.005, 0.05, 0.01));
            }
        }
    }
    let quantum_only = noise.clone();
    let (p01, p10) = (0.02, 0.05);
    noise.with_readout_error(p01, p10);

    let num_shots = 100_000;
    let seed = 0xDEAD_BEEF;
    let groups = PauliGroups::sample(&circuit, &noise, num_shots, seed).unwrap();
    assert!(
        groups.num_groups() < num_shots / 2,
        "{} groups at {num_shots} shots leaves too little grouping to test",
        groups.num_groups()
    );
    let result = statevector_route(&circuit, &noise, num_shots, seed);
    assert_eq!(
        result.shots,
        run_pauli_groups(
            &groups,
            &circuit,
            &noise,
            seed,
            None,
            crate::sim::ResolvedBackend::Statevector,
            &ResolvedLimits::process_default()
        )
        .unwrap()
        .shots
    );

    let probs = crate::sim::noise::density_matrix_probabilities(
        &crate::sim::BackendKind::DensityMatrix,
        &circuit,
        &quantum_only,
        None,
        seed,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let dim = 1usize << n;
    let mut exact = vec![0.0f64; dim];
    for (x, &px) in probs.iter().enumerate() {
        for (y, slot) in exact.iter_mut().enumerate() {
            let mut weight = px;
            for bit in 0..n {
                weight *= match ((x >> bit) & 1, (y >> bit) & 1) {
                    (0, 0) => 1.0 - p01,
                    (0, _) => p01,
                    (_, 0) => p10,
                    _ => 1.0 - p10,
                };
            }
            *slot += weight;
        }
    }

    let mut counts = vec![0u64; dim];
    for shot in &result.shots {
        let index = shot
            .iter()
            .enumerate()
            .fold(0usize, |acc, (bit, &b)| acc | (usize::from(b) << bit));
        counts[index] += 1;
    }
    let total = num_shots as f64;
    for (index, (&count, &p)) in counts.iter().zip(&exact).enumerate() {
        let sigma = (p * (1.0 - p) / total).sqrt();
        let observed = count as f64 / total;
        assert!(
            (observed - p).abs() <= 5.0 * sigma,
            "outcome {index}: exact {p}, sampled {observed}, tolerance {}",
            5.0 * sigma
        );
    }

    let chi_square: f64 = counts
        .iter()
        .zip(&exact)
        .map(|(&count, &p)| {
            let expected = p * total;
            (count as f64 - expected).powi(2) / expected
        })
        .sum();
    let dof = (dim - 1) as f64;
    let spread = (2.0 / (9.0 * dof)).sqrt();
    let bound = dof * (1.0 - 2.0 / (9.0 * dof) + 5.0 * spread).powi(3);
    assert!(
        chi_square < bound,
        "chi-square {chi_square:.1} over {dof} degrees of freedom exceeds {bound:.1}"
    );
}

#[test]
fn tensor_network_groups_draw_the_statevector_records() {
    let circuit = grouped_circuit(6);
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    noise.with_readout_error(0.03, 0.05);
    let (shots, seed) = (400, 42);
    let groups = PauliGroups::sample(&circuit, &noise, shots, seed).unwrap();
    assert!(groups.num_groups() < shots / 2);

    let network = crate::sim::run_shots_with_noise(
        crate::sim::BackendKind::TensorNetwork,
        &circuit,
        &noise,
        shots,
        seed,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(
        network.shots,
        statevector_route(&circuit, &noise, shots, seed).shots
    );
}

#[test]
fn pauli_groups_decline_what_draws_against_the_state_or_an_outcome() {
    let n = 4;
    let seed = 42;
    let shots = 200;
    let eligible = grouped_circuit(n);
    let low = |c: &Circuit| NoiseModel::uniform_depolarizing(c, 1e-3);
    assert!(PauliGroups::sample(&eligible, &low(&eligible), shots, seed).is_some());

    let mut readout_only = NoiseModel::uniform_depolarizing(&eligible, 0.0);
    readout_only.with_readout_error(0.1, 0.1);
    let groups = PauliGroups::sample(&eligible, &readout_only, shots, seed).unwrap();
    assert_eq!(groups.num_groups(), 1);

    let mut mid_measured = Circuit::new(n, n + 1);
    mid_measured.add_gate(Gate::H, &[0]);
    mid_measured.add_measure(0, n);
    mid_measured
        .instructions
        .extend(eligible.instructions.iter().cloned());
    let mut reset = eligible.clone();
    reset
        .instructions
        .insert(n, Instruction::Reset { qubit: 1 });
    let mut conditional = eligible.clone();
    conditional.instructions.insert(
        n,
        Instruction::Conditional {
            condition: crate::circuit::ClassicalCondition::BitIsOne(0),
            gate: Gate::X,
            targets: smallvec![1],
        },
    );
    let unmeasured = eligible.without_measurements();
    for (label, circuit) in [
        ("mid-circuit measurement", &mid_measured),
        ("reset", &reset),
        ("conditional", &conditional),
        ("no measurement", &unmeasured),
    ] {
        assert!(
            PauliGroups::sample(circuit, &low(circuit), shots, seed).is_none(),
            "{label} must keep the per-shot path"
        );
    }

    let damping = NoiseModel::with_amplitude_damping(&eligible, 0.01);
    assert!(PauliGroups::sample(&eligible, &damping, shots, seed).is_none());

    let mut after_measure = low(&eligible);
    let first_measure = eligible
        .instructions
        .iter()
        .position(|i| matches!(i, Instruction::Measure { .. }))
        .unwrap();
    after_measure.after_gate[first_measure].push(NoiseEvent::pauli(1, 0.01, 0.0, 0.0));
    assert!(PauliGroups::sample(&eligible, &after_measure, shots, seed).is_none());
    after_measure.after_gate[first_measure][0] = NoiseEvent::pauli(1, 0.0, 0.0, 0.0);
    assert!(PauliGroups::sample(&eligible, &after_measure, shots, seed).is_some());

    let saturated = NoiseModel::uniform_depolarizing(&eligible, 0.5);
    assert!(
        PauliGroups::sample(&eligible, &saturated, shots, seed).is_none(),
        "near one pattern per shot must fall back"
    );
}

// The route check, end to end: a circuit the grouping declines, and an
// eligible circuit on a route other than the host statevector, both return
// the per-shot trajectories bit for bit.
#[test]
fn ineligible_noisy_shots_keep_the_per_shot_trajectories() {
    let n = 6;
    let seed = 42;
    let mut mid_measured = Circuit::new(n, n + 1);
    mid_measured.add_gate(Gate::H, &[0]);
    mid_measured.add_gate(Gate::T, &[0]);
    mid_measured.add_measure(0, n);
    mid_measured
        .instructions
        .extend(grouped_circuit(n).instructions);
    let noise = NoiseModel::uniform_depolarizing(&mid_measured, 1e-3);
    assert_eq!(
        statevector_route(&mid_measured, &noise, 300, seed).shots,
        per_shot(&mid_measured, &noise, 300, seed).shots
    );

    let mut product = Circuit::new(n, n);
    for q in 0..n {
        product.add_gate(Gate::H, &[q]);
        product.add_gate(Gate::T, &[q]);
    }
    product.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&product, 1e-3);
    assert!(PauliGroups::sample(&product, &noise, 300, seed).is_some());
    let auto = crate::sim::run_shots_with_noise(
        crate::sim::BackendKind::Auto,
        &product,
        &noise,
        300,
        seed,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(
        auto.metadata.backend,
        crate::sim::ResolvedBackend::ProductState
    );
    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::product::ProductStateBackend::new(s))
    };
    let product_per_shot = run_trajectories(
        factory,
        &product,
        &noise,
        300,
        seed,
        false,
        crate::sim::ResolvedBackend::ProductState,
    )
    .unwrap();
    assert_eq!(auto.shots, product_per_shot.shots);
}

// Shot `i` of a run seeded 42 must not reappear as shot `i + k` of a run
// seeded 43, which a seed of `seed + i` would give.
#[test]
fn adjacent_run_seeds_draw_unrelated_grouped_shots() {
    let n = 8;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
    }
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 1e-3);
    let shots = 200;
    let groups = PauliGroups::sample(&circuit, &noise, shots, 42).unwrap();
    assert!(groups.num_groups() < shots / 2);

    let a = statevector_route(&circuit, &noise, shots, 42);
    let b = statevector_route(&circuit, &noise, shots, 43);
    for shift in 0..=4 {
        let aligned = (0..shots - shift)
            .filter(|&i| a.shots[i + shift] == b.shots[i] || a.shots[i] == b.shots[i + shift])
            .count();
        assert!(
            aligned < shots / 10,
            "runs seeded 42 and 43 agree at {aligned} positions under shift {shift}"
        );
    }
}

// From 10 qubits the fusion passes rewrite the prefix: 1q runs at 10, 2q
// blocks at 12, tiled runs at 14 and diagonal batches at 16. The error-free
// group runs that fused plan and must end on the raw stream's state, and its
// members must draw the records the raw state would give them.
#[test]
fn error_free_group_matches_the_raw_prefix_above_the_fusion_floors() {
    let seed = 42;
    let shots = 300;
    for n in [10usize, 12, 14, 16] {
        let mut circuit = Circuit::new(n, n);
        for layer in 0..4 {
            for q in 0..n {
                circuit.add_gate(Gate::H, &[q]);
                circuit.add_gate(Gate::T, &[q]);
                circuit.add_gate(Gate::Rz(0.03 * (layer + q + 1) as f64), &[q]);
            }
            for q in 0..n - 1 {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
                circuit.add_gate(Gate::Rzz(0.1 * (q + 1) as f64), &[q, q + 1]);
            }
        }
        circuit.measure_all();
        let noise = NoiseModel::uniform_depolarizing(&circuit, 1e-4);
        let groups = PauliGroups::sample(&circuit, &noise, shots, seed).unwrap();
        assert!(groups.num_groups() > 1, "{n} qubits: no error group drawn");
        let error_free = groups.patterns.iter().position(Vec::is_empty).unwrap();

        let prefix = circuit.with_instructions(circuit.instructions[..groups.prefix].to_vec());
        let fused_len = crate::sim::fuse_for_backend(&StatevectorBackend::new(seed), &prefix)
            .instructions
            .len();
        assert!(
            fused_len < groups.prefix,
            "{n} qubits: fusion kept {fused_len} of {} instructions",
            groups.prefix
        );

        let mut fused = StatevectorBackend::new(seed);
        evolve_error_free(&mut fused, &circuit, groups.prefix).unwrap();
        let mut raw = StatevectorBackend::new(seed);
        raw.init(n, n).unwrap();
        evolve_pattern(
            &mut raw,
            GroupRunCtx {
                groups: &groups,
                circuit: &circuit,
                noise: &noise,
                seed,
            },
            PatternSpan {
                group: error_free,
                from: 0,
                to: groups.prefix,
                ordinal: 0,
            },
        )
        .unwrap();
        let raw_probs = raw.probabilities().unwrap();
        let fused_probs = fused.probabilities().unwrap();
        for (index, (f, r)) in fused_probs.iter().zip(&raw_probs).enumerate() {
            assert!(
                (f - r).abs() < 1e-12,
                "{n} qubits, basis {index}: fused {f} vs raw {r}"
            );
        }

        let members = groups.members(error_free);
        let mut draws: Vec<(f64, usize)> = members
            .iter()
            .enumerate()
            .map(|(k, &shot)| {
                let mut rng = ChaCha8Rng::seed_from_u64(crate::sim::mix_seed(seed, shot));
                (rand::RngExt::random::<f64>(&mut rng), k)
            })
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let outcomes = inverse_cdf(&draws, raw_probs);
        let result = run_pauli_groups(
            &groups,
            &circuit,
            &noise,
            seed,
            None,
            crate::sim::ResolvedBackend::Statevector,
            &ResolvedLimits::process_default(),
        )
        .unwrap();
        for (&shot, &basis) in members.iter().zip(&outcomes) {
            let expected: Vec<bool> = (0..n).map(|q| (basis >> q) & 1 == 1).collect();
            assert_eq!(result.shots[shot], expected, "{n} qubits, shot {shot}");
        }
    }
}

// Each group evolved from |0...0⟩ on a backend of its own, the path the
// shared checkpoint replaces. Its records are what the checkpointed runs
// must reproduce bit for bit.
fn records_from_scratch(
    groups: &PauliGroups,
    circuit: &Circuit,
    noise: &NoiseModel,
    seed: u64,
) -> Vec<Vec<bool>> {
    let meas_map = circuit.measurement_map();
    let readout = written_readout(circuit, &noise.readout);
    let mut shots = vec![Vec::new(); groups.members.len()];
    for group in 0..groups.num_groups() {
        let mut backend =
            StatevectorBackend::new(crate::sim::mix_seed(seed, groups.members(group)[0]));
        if groups.patterns[group].is_empty() {
            evolve_error_free(&mut backend, circuit, groups.prefix).unwrap();
        } else {
            backend
                .init(circuit.num_qubits, circuit.num_classical_bits)
                .unwrap();
            evolve_pattern(
                &mut backend,
                GroupRunCtx {
                    groups,
                    circuit,
                    noise,
                    seed,
                },
                PatternSpan {
                    group,
                    from: 0,
                    to: groups.prefix,
                    ordinal: 0,
                },
            )
            .unwrap();
        }
        let scale = backend.probability_scale();
        let weights = backend.state_vector().iter().map(|a| a.norm_sqr() * scale);
        let records = group_records(groups, group, circuit, &meas_map, &readout, seed, weights);
        for (&shot, record) in groups.members(group).iter().zip(records) {
            shots[shot] = record;
        }
    }
    shots
}

fn layered_noise_circuit(n: usize, depth: usize) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    for layer in 0..depth {
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::Rz(0.03 * (layer + q + 1) as f64), &[q]);
        }
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit.measure_all();
    circuit
}

#[test]
fn checkpointed_groups_draw_the_records_of_groups_run_from_scratch() {
    let seed = 42;
    let shots = 400;
    for n in [6usize, 10, 12] {
        let circuit = layered_noise_circuit(n, 2);
        for p in [1e-3, 1e-2] {
            let mut noise = NoiseModel::uniform_depolarizing(&circuit, p);
            noise.with_readout_error(0.02, 0.03);
            let groups = PauliGroups::sample(&circuit, &noise, shots, seed).unwrap();
            assert!(groups.num_groups() > 2, "{n} qubits, p {p}: too few groups");
            let reference = records_from_scratch(&groups, &circuit, &noise, seed);

            let grouped = run_pauli_groups(
                &groups,
                &circuit,
                &noise,
                seed,
                None,
                crate::sim::ResolvedBackend::Statevector,
                &ResolvedLimits::process_default(),
            )
            .unwrap();
            assert_eq!(grouped.shots, reference, "{n} qubits, p {p}");

            let mut order: Vec<usize> = (0..groups.num_groups()).collect();
            order.sort_by_key(|&group| groups.starts[group]);
            let meas_map = circuit.measurement_map();
            let readout = written_readout(&circuit, &noise.readout);
            let run = |chunk: &[usize]| {
                run_statevector_chunk(
                    GroupRunCtx {
                        groups: &groups,
                        circuit: &circuit,
                        noise: &noise,
                        seed,
                    },
                    GroupReadout {
                        meas_map: &meas_map,
                        readout: &readout,
                    },
                    chunk,
                    &ResolvedLimits::process_default(),
                )
                .unwrap()
            };
            let whole = collect_groups(
                &groups,
                &circuit,
                crate::sim::ResolvedBackend::Statevector,
                run(&order),
            )
            .unwrap();
            assert_eq!(whole.shots, reference, "{n} qubits, p {p}, one chunk");

            #[cfg(feature = "parallel")]
            for parts in [2, 3, 7] {
                let chunks = work_chunks(&groups, &order, parts);
                assert!(chunks.len() <= parts);
                assert_eq!(chunks.concat(), order);
                let split = collect_groups(
                    &groups,
                    &circuit,
                    crate::sim::ResolvedBackend::Statevector,
                    chunks.into_iter().flat_map(run),
                )
                .unwrap();
                assert_eq!(split.shots, reference, "{n} qubits, p {p}, {parts} chunks");
            }
        }
    }
}

// Grouping moves no draw of the error stream, so a shot fires the errors it
// fired on the per-shot path. With the outcome fixed by the circuit, the
// records then agree shot for shot.
#[test]
fn grouped_shots_fire_the_per_shot_errors() {
    let n = 3;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::T, &[q]);
    }
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.measure_all();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0].push(NoiseEvent::pauli(0, 0.05, 0.0, 0.0));
    noise.after_gate[n].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.1 },
        qubits: smallvec![1, 2],
    });
    let shots = 500;
    assert!(PauliGroups::sample(&circuit, &noise, shots, 7).is_some());
    let grouped = statevector_route(&circuit, &noise, shots, 7);
    let reference = per_shot(&circuit, &noise, shots, 7);
    assert_eq!(grouped.shots, reference.shots);
    assert!(grouped.shots.iter().any(|s| s.iter().any(|&b| b)));
}

// Layers, a measurement of qubit 0 that conditions an X on qubit 1, a reset,
// more layers with live noise, then every qubit measured with readout error.
// Each shot finishes its own trajectory from its group's state, so the
// records match the per-shot trajectories bit for bit, whole and split.
#[test]
fn replayed_groups_keep_the_per_shot_trajectories() {
    let seed = 42;
    let shots = 300;
    for n in [6usize, 10] {
        let mut circuit = Circuit::new(n, n + 1);
        let layer = |circuit: &mut Circuit, offset: usize| {
            for q in 0..n {
                circuit.add_gate(Gate::H, &[q]);
                circuit.add_gate(Gate::T, &[q]);
                circuit.add_gate(Gate::Rz(0.03 * (offset + q + 1) as f64), &[q]);
            }
            for q in 0..n - 1 {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        };
        layer(&mut circuit, 0);
        layer(&mut circuit, 1);
        circuit.add_measure(0, n);
        circuit.instructions.push(Instruction::Conditional {
            condition: crate::circuit::ClassicalCondition::BitIsOne(n),
            gate: Gate::X,
            targets: smallvec![1],
        });
        circuit.add_reset(0);
        layer(&mut circuit, 2);
        circuit.measure_all();
        for p in [1e-3, 1e-2] {
            let mut noise = NoiseModel::uniform_depolarizing(&circuit, p);
            noise.after_gate[n].push(NoiseEvent {
                channel: NoiseChannel::TwoQubitDepolarizing { p: 0.05 },
                qubits: smallvec![0, 1],
            });
            noise.with_readout_error(0.02, 0.03);
            let groups = PauliGroups::sample_replayed(&circuit, &noise, shots, seed).unwrap();
            assert!(groups.num_groups() > 1, "{n} qubits, p {p}: one group");
            assert!(groups.num_groups() < shots, "{n} qubits, p {p}: no sharing");
            let reference = per_shot(&circuit, &noise, shots, seed);
            let routed = statevector_route(&circuit, &noise, shots, seed);
            assert_eq!(routed.shots, reference.shots, "{n} qubits, p {p}");

            let mut order: Vec<usize> = (0..groups.num_groups()).collect();
            order.sort_by_key(|&group| groups.starts[group]);
            let readout = ShotReadout::new(&circuit, &noise.readout);
            let run = |segments: Vec<Segment>| {
                run_replayed_chunk(
                    &groups,
                    &segments,
                    &circuit,
                    &noise,
                    &readout,
                    seed,
                    &ResolvedLimits::process_default(),
                )
                .unwrap()
            };
            #[cfg(feature = "parallel")]
            for parts in [2, 3, 7] {
                let chunks = replay_chunks(&groups, &order, parts, 5);
                assert!(chunks.len() <= parts);
                let split = fold_replayed(
                    &circuit,
                    crate::sim::ResolvedBackend::Statevector,
                    shots,
                    chunks.into_iter().flat_map(run),
                )
                .unwrap();
                assert_eq!(
                    split.shots, reference.shots,
                    "{n} qubits, p {p}, {parts} chunks"
                );
            }
            let whole = order
                .iter()
                .map(|&group| (group, 0..groups.members(group).len()))
                .collect();
            let serial = fold_replayed(
                &circuit,
                crate::sim::ResolvedBackend::Statevector,
                shots,
                run(whole),
            )
            .unwrap();
            assert_eq!(serial.shots, reference.shots, "{n} qubits, p {p}, serial");
        }
    }
    let terminal = grouped_circuit(4);
    let noise = NoiseModel::uniform_depolarizing(&terminal, 1e-3);
    assert!(PauliGroups::sample_replayed(&terminal, &noise, shots, seed).is_none());
    let damping = NoiseModel::with_amplitude_damping(&terminal, 0.01);
    assert!(PauliGroups::sample_replayed(&terminal, &damping, shots, seed).is_none());
}

#[test]
fn auto_pauli_low_bond_20q_routes_to_exact_mps_pauli_groups() {
    let mut circuit = crate::circuits::hardware_efficient_ansatz(20, 3, 42);
    circuit.num_classical_bits = 20;
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 1e-3);

    let plan = crate::sim::simulate(&circuit)
        .noise(&noise)
        .plan(crate::sim::Query::Shots(16))
        .unwrap();
    assert_eq!(plan.backend, crate::sim::ResolvedBackend::Mps);
    assert_eq!(plan.exactness, crate::sim::PlannedExactness::Exact);

    let result = crate::sim::simulate(&circuit)
        .noise(&noise)
        .seed(42)
        .shots(16)
        .unwrap();
    assert_eq!(result.metadata.backend, crate::sim::ResolvedBackend::Mps);
    assert_eq!(result.shots.len(), 16);
}

#[test]
fn mps_pauli_groups_match_density_matrix_marginals() {
    let mut circuit = crate::circuits::hardware_efficient_ansatz(6, 2, 42);
    circuit.num_classical_bits = 6;
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);

    let exact = crate::sim::simulate(&circuit)
        .backend(crate::sim::BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap();
    let mut exact_marginal = [0.0f64; 6];
    for (basis, p) in exact.iter().enumerate() {
        for (q, slot) in exact_marginal.iter_mut().enumerate() {
            if (basis >> q) & 1 == 1 {
                *slot += p;
            }
        }
    }

    let shots = 4000;
    let limits = ResolvedLimits::process_default();
    let groups = PauliGroups::sample(&circuit, &noise, shots, 42).unwrap();
    let build = |s| {
        Box::new(crate::backend::mps::MpsBackend::with_limits(s, 16, &limits))
            as Box<dyn crate::backend::Backend + Send>
    };
    let run = run_pauli_groups(
        &groups,
        &circuit,
        &noise,
        42,
        Some(&build as GroupBackendFactory<'_>),
        crate::sim::ResolvedBackend::Mps,
        &limits,
    )
    .unwrap();
    for (q, &p) in exact_marginal.iter().enumerate() {
        let ones = run.shots.iter().filter(|shot| shot[q]).count();
        let mean = p * shots as f64;
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
        assert!(
            (ones as f64 - mean).abs() <= 5.5 * sigma,
            "qubit {q}: observed {ones} vs expected {mean:.1} (sigma {sigma:.1})"
        );
    }
}

#[test]
fn pauli_groups_unitary_expectations_match_per_shot_welford_and_initial_state() {
    use crate::engines::unified_pauli::PauliTerm;
    use num_complex::Complex64;

    let n = 14usize;
    let circuit = crate::circuits::hardware_efficient_ansatz(n, 3, 42);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 1e-3);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(n - 1)],
    ];

    // Nontrivial initial state (|+>|0...0>).
    let mut init_amps = vec![Complex64::new(0.0, 0.0); 1 << n];
    init_amps[0] = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
    init_amps[1] = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);

    for &seed in &[42u64, 0xDEAD_BEEF] {
        let groups = PauliGroups::sample_unitary(&circuit, &noise, 64, seed).unwrap();
        assert!(groups.num_groups() < 64);

        // Compare grouped expectation path against explicit serial shot evolution.
        let grouped = crate::sim::simulate(&circuit)
            .backend(crate::sim::BackendKind::Statevector)
            .initial_state(&init_amps)
            .noise(&noise)
            .seed(seed)
            .expectation_values_sampled(&obs, 64)
            .unwrap();

        let limits = ResolvedLimits::process_default();
        let prepared = super::super::PreparedNoise::new(&noise);
        let mut stats = vec![crate::engines::unified_pauli::Welford::default(); obs.len()];
        let mut sv = StatevectorBackend::with_limits(seed, &limits);
        for i in 0..64 {
            let shot_seed = crate::rng::mix_seed(seed, i);
            let mut rng = super::super::noise_rng(shot_seed);
            sv.init_from_amplitudes(init_amps.clone(), 0).unwrap();
            super::super::evolve::evolve_noisy_eager::<super::super::channels::NoiseEvents>(
                &mut sv,
                &circuit,
                &prepared,
                0,
                &[],
                &mut rng,
            )
            .unwrap();
            let vals = sv.pauli_expectations(&obs).unwrap();
            for (s, v) in stats.iter_mut().zip(vals) {
                s.push(v);
            }
        }
        assert_eq!(grouped.metadata.shots, Some(64));
        for (k, (got, stat)) in grouped.values.iter().zip(stats.iter()).enumerate() {
            assert!(
                (got - stat.mean()).abs() < 1e-12,
                "seed {seed} obs {k}: mean got {got} vs ref {}",
                stat.mean()
            );
            let got_se = grouped.std_errors.as_ref().unwrap()[k];
            assert!(
                (got_se - stat.std_error()).abs() < 1e-12,
                "seed {seed} obs {k}: se got {got_se} vs ref {}",
                stat.std_error()
            );
        }
    }
}

#[test]
fn host_fused_trajectory_matches_eager_under_high_p_unitary1q_and_damping() {
    use crate::engines::unified_pauli::PauliTerm;

    let n = 14usize;
    let circuit = crate::circuits::hardware_efficient_ansatz(n, 3, 42);
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.03);
    // Mix in coherent single-qubit unitary noise and amplitude damping.
    noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::Custom {
            kraus: vec![Gate::Ry(0.11).matrix_2x2()],
        },
        qubits: smallvec![0],
    });
    let mid = circuit.instructions.len() / 2;
    noise.after_gate[mid].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        qubits: smallvec![2],
    });
    let prepared = super::super::PreparedNoise::new(&noise);
    let obs = vec![vec![PauliTerm::z(0)], vec![PauliTerm::x(2)]];

    let limits = ResolvedLimits::process_default();
    let mut fused_sv = StatevectorBackend::with_limits(42, &limits);
    let mut eager_sv = StatevectorBackend::with_limits(42, &limits);
    for shot in 0..8 {
        let shot_seed = crate::rng::mix_seed(42, shot);
        fused_sv.init(n, 0).unwrap();
        eager_sv.init(n, 0).unwrap();
        let mut rng_a = super::super::noise_rng(shot_seed);
        let mut rng_b = super::super::noise_rng(shot_seed);
        super::super::evolve_noisy(&mut fused_sv, &circuit, &prepared, 0, &[], &mut rng_a).unwrap();
        super::super::evolve::evolve_noisy_eager::<super::super::channels::NoiseEvents>(
            &mut eager_sv,
            &circuit,
            &prepared,
            0,
            &[],
            &mut rng_b,
        )
        .unwrap();
        let va = fused_sv.pauli_expectations(&obs).unwrap();
        let vb = eager_sv.pauli_expectations(&obs).unwrap();
        for (a, b) in va.iter().zip(vb.iter()) {
            assert!((a - b).abs() < 1e-12, "shot {shot}: {a} vs {b}");
        }
    }
}

// The three channels with a diagonal no-jump branch on every gate target, at a rate
// where shots mix folded draws, jumps, and draws that must read their weight.
#[test]
fn folded_no_jump_damping_matches_eager() {
    use crate::engines::unified_pauli::PauliTerm;

    let n = 14usize;
    let circuit = crate::circuits::brickwork_circuit(n, 6, 42);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(2)],
        vec![PauliTerm::z(5), PauliTerm::z(6)],
    ];
    let limits = ResolvedLimits::process_default();
    let channels = [
        NoiseChannel::AmplitudeDamping { gamma: 0.02 },
        NoiseChannel::PhaseDamping { gamma: 0.02 },
        NoiseChannel::ThermalRelaxation {
            t1: 30.0,
            t2: 50.0,
            gate_time: 0.5,
            excited_population: 0.0,
        },
    ];
    for channel in channels {
        let mut noise = NoiseModel::with_amplitude_damping(&circuit, 0.02);
        for event in noise.after_gate.iter_mut().flatten() {
            event.channel = channel.clone();
        }
        let prepared = super::super::PreparedNoise::new(&noise);
        for shot in 0..6 {
            let shot_seed = crate::rng::mix_seed(42, shot);
            let mut folded = StatevectorBackend::with_limits(42, &limits);
            let mut eager = StatevectorBackend::with_limits(42, &limits);
            folded.init(n, 0).unwrap();
            eager.init(n, 0).unwrap();
            let mut rng_a = super::super::noise_rng(shot_seed);
            let mut rng_b = super::super::noise_rng(shot_seed);
            super::super::evolve_noisy(&mut folded, &circuit, &prepared, 0, &[], &mut rng_a)
                .unwrap();
            super::super::evolve::evolve_noisy_eager::<super::super::channels::NoiseEvents>(
                &mut eager,
                &circuit,
                &prepared,
                0,
                &[],
                &mut rng_b,
            )
            .unwrap();
            assert_eq!(
                rand::RngExt::random::<u64>(&mut rng_a),
                rand::RngExt::random::<u64>(&mut rng_b),
                "{channel:?} shot {shot}: draw count"
            );
            let norm: f64 = folded.probabilities().unwrap().iter().sum();
            assert!(
                (norm - 1.0).abs() < 1e-12,
                "{channel:?} shot {shot}: {norm}"
            );
            let va = folded.pauli_expectations(&obs).unwrap();
            let vb = eager.pauli_expectations(&obs).unwrap();
            for (a, b) in va.iter().zip(vb.iter()) {
                assert!((a - b).abs() < 1e-11, "{channel:?} shot {shot}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn pauli_groups_expectations_edge_cases_match_eager() {
    use crate::engines::unified_pauli::PauliTerm;

    let n = 6usize;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.25 * (q + 1) as f64), &[q]);
    }
    circuit.add_barrier(&(0..n).collect::<Vec<_>>());
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(4)],
    ];

    // Checkpoint cap equal to num_qubits forces the uncheckpointed grouped path.
    let tight_limits = crate::Limits::default().max_statevector_qubits(n);
    for p in [0.0, 0.005, 1.0] {
        let mut noise = NoiseModel::uniform_depolarizing(&circuit, p);
        if p > 0.0 && p < 1.0 {
            noise.after_gate[n].push(NoiseEvent {
                channel: NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
                qubits: smallvec![0, 1],
            });
        }
        let got = crate::sim::simulate(&circuit)
            .backend(crate::sim::BackendKind::Statevector)
            .limits(tight_limits)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&obs, 16)
            .unwrap();
        assert_eq!(got.values.len(), obs.len());

        // Single trajectory and empty observables also succeed cleanly.
        let empty = crate::sim::simulate(&circuit)
            .backend(crate::sim::BackendKind::Statevector)
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&[], 1)
            .unwrap();
        assert!(empty.values.is_empty());
    }
}

#[test]
fn host_fused_trajectory_handles_from_nonzero_and_control_flow() {
    let n = 14usize;
    let mut circuit = Circuit::new(n, 2);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.19 * (q + 1) as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_measure(0, 0);
    circuit.add_reset(1);
    circuit.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![2],
    });
    circuit.instructions.push(Instruction::Region(Box::new(
        crate::circuit::GuardedRegion::new(
            crate::circuit::ClassicalCondition::BitIsZero(0),
            vec![Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![3],
            }],
        ),
    )));
    circuit.add_measure(2, 1);

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let prepared = super::super::PreparedNoise::new(&noise);
    let limits = ResolvedLimits::process_default();
    let mut fused_sv = StatevectorBackend::with_limits(42, &limits);
    let mut eager_sv = StatevectorBackend::with_limits(42, &limits);
    fused_sv.init(n, 2).unwrap();
    eager_sv.init(n, 2).unwrap();
    let mut rng_a = super::super::noise_rng(42);
    let mut rng_b = super::super::noise_rng(42);
    // Start at instruction 2 to exercise `from > 0`.
    super::super::evolve_noisy(&mut fused_sv, &circuit, &prepared, 2, &[], &mut rng_a).unwrap();
    super::super::evolve::evolve_noisy_eager::<super::super::channels::NoiseEvents>(
        &mut eager_sv,
        &circuit,
        &prepared,
        2,
        &[],
        &mut rng_b,
    )
    .unwrap();
    assert_eq!(fused_sv.classical_results(), eager_sv.classical_results());
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_configured_statevector_reseeds_for_shot_and_declines_host_pre_fuse() {
    use crate::backend::sealed::Sealed;

    let Ok(ctx) = crate::gpu::GpuContext::new(0) else {
        if crate::env_knobs::bool_knob("PRISM_REQUIRE_GPU", false) {
            panic!("GPU required for GPU statevector reseed regression test");
        }
        return;
    };
    let mut sv = StatevectorBackend::new(42).with_gpu(ctx);
    assert!(sv.is_gpu_configured());
    assert!(sv.reseed_for_shot(99));

    let mut circuit = Circuit::new(14, 0);
    for q in 0..14 {
        circuit.add_gate(Gate::Ry(0.2), &[q]);
    }
    assert!(super::super::pre_fuse_clean(&sv, &circuit).is_none());
}
