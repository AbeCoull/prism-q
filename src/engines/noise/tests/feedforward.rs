use super::*;

fn guarded_gate(
    condition: crate::circuit::ClassicalCondition,
    gate: Gate,
    target: usize,
) -> Instruction {
    Instruction::Conditional {
        condition,
        gate,
        targets: crate::circuit::smallvec![target],
    }
}

fn pauli_region(
    condition: crate::circuit::ClassicalCondition,
    body: &[(Gate, usize)],
) -> Instruction {
    let body = body
        .iter()
        .map(|(gate, target)| Instruction::Gate {
            gate: gate.clone(),
            targets: crate::circuit::smallvec![*target],
        })
        .collect();
    Instruction::Region(Box::new(crate::circuit::GuardedRegion::new(
        condition, body,
    )))
}

fn replay(circuit: &Circuit, noise: &NoiseModel, shots: usize) -> ShotsResult {
    run_shots_noisy_brute_with(
        |s| Box::new(StabilizerBackend::new(s)),
        circuit,
        noise,
        shots,
        42,
    )
    .unwrap()
}

// Every guard form the deferral folds, each with a known outcome: X on a bit, Z on a
// parity, Y on a zero bit, a region reading a bit of a reset qubit, a register
// comparison with one bit written, a one-bit register, and a guard on a bit nothing
// has written yet.
fn deterministic_feedforward() -> Circuit {
    use crate::circuit::ClassicalCondition as C;
    let mut circuit = Circuit::new(10, 10);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 1));
    circuit.add_measure(1, 1);
    circuit.add_gate(Gate::H, &[2]);
    circuit.instructions.push(guarded_gate(
        C::Parity {
            bits: vec![0, 1].into_boxed_slice(),
            expected: false,
        },
        Gate::Z,
        2,
    ));
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_measure(2, 2);
    circuit.add_measure(4, 4);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsZero(4), Gate::Y, 3));
    circuit.add_measure(3, 3);
    circuit.add_reset(0);
    circuit.add_measure(0, 8);
    circuit.instructions.push(pauli_region(
        C::BitIsOne(0),
        &[(Gate::X, 5), (Gate::Z, 5), (Gate::Id, 5)],
    ));
    circuit.add_measure(5, 5);
    circuit.add_gate(Gate::X, &[6]);
    circuit.add_measure(6, 6);
    circuit.instructions.push(guarded_gate(
        C::RegisterEquals {
            offset: 6,
            size: 2,
            value: 0b01,
        },
        Gate::X,
        7,
    ));
    circuit.add_measure(7, 7);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(9), Gate::X, 9));
    circuit.instructions.push(guarded_gate(
        C::RegisterEquals {
            offset: 8,
            size: 1,
            value: 0,
        },
        Gate::X,
        9,
    ));
    circuit.add_measure(9, 9);
    circuit
}

#[test]
fn guarded_paulis_compile_to_the_records_stabilizer_replay_reads() {
    let circuit = deterministic_feedforward();
    let want = [true, true, true, true, false, true, true, true, false, true];
    let replayed = replay(&circuit, &bare_model(&circuit), 16);
    let compiled = crate::sim::simulate(&circuit).seed(42).shots(64).unwrap();
    let inert = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let noisy = crate::sim::simulate(&circuit)
        .noise(&inert)
        .seed(42)
        .shots(64)
        .unwrap();

    assert_eq!(replayed.metadata.backend, ResolvedBackend::Stabilizer);
    assert_eq!(
        compiled.metadata.backend,
        ResolvedBackend::CompiledStabilizer
    );
    assert_eq!(noisy.metadata.backend, ResolvedBackend::CompiledStabilizer);
    for (label, shots) in [
        ("replay", &replayed.shots),
        ("compiled", &compiled.shots),
        ("noisy compiled", &noisy.shots),
    ] {
        assert!(
            shots.iter().all(|shot| shot == &want),
            "{label}: {:?}",
            shots.iter().find(|shot| *shot != &want)
        );
    }
}

// q0 reads a fair coin into c0, whose readout always inverts it. The guard on c0 copies
// the reported value onto q1, and onto q2 an X that a certain X in the guarded slot
// undoes, so c1 matches c0 and c2 is always 0: the guarded event lands only where the
// guard holds, and the guard reads the bit readout flipped. Asymmetric readout on the
// guarded bit lands after the compiled sample and keeps the same law.
#[test]
fn a_guarded_event_lands_where_its_guard_reads_the_flipped_bit() {
    use crate::circuit::ClassicalCondition as C;
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 1));
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 2));
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);
    let mut noise = NoiseModel {
        after_gate: vec![Vec::new(); circuit.noise_slot_count()],
        readout: vec![None; 3],
    };
    noise.after_gate[circuit.instructions.len() + 1] = vec![NoiseEvent::pauli(2, 1.0, 0.0, 0.0)];

    let shots = 4000;
    for (p01, p10, compiled) in [(1.0, 1.0, true), (1.0, 0.0, true)] {
        noise.set_bit_readout_error(0, p01, p10);
        let routed = crate::sim::simulate(&circuit)
            .noise(&noise)
            .seed(42)
            .shots(shots)
            .unwrap();
        assert_eq!(
            routed.metadata.engine == Some(Engine::NoisyCompiledSampler),
            compiled,
            "p01 {p01}, p10 {p10}"
        );
        for (label, result) in [
            ("routed", &routed),
            ("replay", &replay(&circuit, &noise, shots)),
        ] {
            assert!(
                result
                    .shots
                    .iter()
                    .all(|shot| shot[1] == shot[0] && !shot[2]),
                "{label}, p10 {p10}: {:?}",
                result
                    .shots
                    .iter()
                    .find(|shot| shot[1] != shot[0] || shot[2])
            );
            let ones = result.shots.iter().filter(|shot| shot[0]).count() as f64;
            let want = if p10 == 1.0 { 0.5 } else { 1.0 };
            assert!(
                (ones / shots as f64 - want).abs() < 0.05,
                "{label}, p10 {p10}: c0 read one on {ones} of {shots} shots"
            );
        }
    }
}

// One round of the distance-3 repetition code with a random first check: data q0 in
// |+>, checks onto ancillas 3 and 4 that are then reset, corrections through a bit, a
// region and a parity, then the data read out. Five bits, 32 outcomes.
fn noisy_feedforward_round() -> Circuit {
    use crate::circuit::ClassicalCondition as C;
    let mut circuit = Circuit::new(5, 5);
    circuit.add_gate(Gate::H, &[0]);
    for (data, ancilla) in [(0, 3), (1, 3), (1, 4), (2, 4)] {
        circuit.add_gate(Gate::Cx, &[data, ancilla]);
    }
    circuit.add_measure(3, 0);
    circuit.add_measure(4, 1);
    circuit.add_reset(3);
    circuit.add_reset(4);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 0));
    circuit
        .instructions
        .push(pauli_region(C::BitIsOne(1), &[(Gate::X, 1), (Gate::Z, 2)]));
    circuit.instructions.push(guarded_gate(
        C::Parity {
            bits: vec![0, 1].into_boxed_slice(),
            expected: true,
        },
        Gate::Y,
        2,
    ));
    circuit.add_gate(Gate::Cx, &[0, 3]);
    circuit.add_measure(0, 2);
    circuit.add_measure(1, 3);
    circuit.add_measure(2, 4);
    circuit
}

fn outcome_frequencies(shots: &[Vec<bool>]) -> Vec<f64> {
    let mut counts = vec![0.0; 1 << shots[0].len()];
    for shot in shots {
        let index = shot
            .iter()
            .enumerate()
            .fold(0, |acc, (bit, &set)| acc | (usize::from(set) << bit));
        counts[index] += 1.0;
    }
    counts
        .iter()
        .map(|count| count / shots.len() as f64)
        .collect()
}

// Depolarizing noise on every gate, guarded ones included, and symmetric readout error
// on the check bit the corrections read, which the deferral lands as an X on its alias. Each outcome's compiled and replayed frequencies
// agree within five two-sample binomial standard errors at the pooled rate, plus one
// count.
#[test]
fn noisy_feedforward_counts_follow_stabilizer_replay() {
    let circuit = noisy_feedforward_round();
    assert_counts_follow_replay(&circuit, &noisy_feedforward_model(&circuit));
}

#[track_caller]
fn assert_counts_follow_replay(circuit: &Circuit, noise: &NoiseModel) {
    let shots = 40_000;
    let compiled = crate::sim::simulate(circuit)
        .noise(noise)
        .seed(42)
        .shots(shots)
        .unwrap();
    assert_eq!(compiled.metadata.engine, Some(Engine::NoisyCompiledSampler));
    let replayed = replay(circuit, noise, shots);

    let sampled = outcome_frequencies(&compiled.shots);
    let reference = outcome_frequencies(&replayed.shots);
    for (outcome, (&f, &r)) in sampled.iter().zip(&reference).enumerate() {
        let pooled = (f + r) / 2.0;
        let sigma = (pooled * (1.0 - pooled) * 2.0 / shots as f64).sqrt();
        assert!(
            (f - r).abs() <= 5.0 * sigma + 1.0 / shots as f64,
            "outcome {outcome:#09b}: compiled {f}, replay {r}"
        );
    }
}

#[test]
fn a_noisy_dynamic_circuit_takes_the_compiled_route() {
    let circuit = noisy_feedforward_round();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let plan = crate::sim::simulate(&circuit)
        .noise(&noise)
        .plan(crate::sim::Query::Shots(1000))
        .unwrap();
    let result = crate::sim::simulate(&circuit)
        .noise(&noise)
        .seed(42)
        .shots(1000)
        .unwrap();
    for (backend, engine, rule) in [
        (plan.backend, plan.engine, plan.rule),
        (
            result.metadata.backend,
            result.metadata.engine,
            result.metadata.reason,
        ),
    ] {
        assert_eq!(backend, ResolvedBackend::CompiledStabilizer);
        assert_eq!(engine, Some(Engine::NoisyCompiledSampler));
        assert_eq!(rule, crate::sim::RouteRule::CompiledCliffordSampler);
    }

    // A comparison reading two measured bits is no parity: its X lands after the compiled
    // sample, on the noisy route and on the noiseless one.
    let mut nonlinear = Circuit::new(3, 3);
    nonlinear.add_gate(Gate::H, &[0]);
    nonlinear.add_gate(Gate::H, &[1]);
    nonlinear.add_measure(0, 0);
    nonlinear.add_measure(1, 1);
    nonlinear.instructions.push(guarded_gate(
        crate::circuit::ClassicalCondition::RegisterEquals {
            offset: 0,
            size: 2,
            value: 0b11,
        },
        Gate::X,
        2,
    ));
    nonlinear.add_measure(2, 2);
    let noise = NoiseModel::uniform_depolarizing(&nonlinear, 0.0);
    let noisy = crate::sim::simulate(&nonlinear)
        .noise(&noise)
        .seed(42)
        .shots(64)
        .unwrap();
    let noiseless = crate::sim::simulate(&nonlinear).seed(42).shots(64).unwrap();
    let noisy_plan = crate::sim::simulate(&nonlinear)
        .noise(&noise)
        .plan(crate::sim::Query::Shots(64))
        .unwrap();
    let noiseless_plan = crate::sim::simulate(&nonlinear)
        .plan(crate::sim::Query::Shots(64))
        .unwrap();
    for (backend, engine, rule) in [
        (noisy_plan.backend, noisy_plan.engine, noisy_plan.rule),
        (
            noiseless_plan.backend,
            noiseless_plan.engine,
            noiseless_plan.rule,
        ),
        (
            noisy.metadata.backend,
            noisy.metadata.engine,
            noisy.metadata.reason,
        ),
        (
            noiseless.metadata.backend,
            noiseless.metadata.engine,
            noiseless.metadata.reason,
        ),
    ] {
        assert_eq!(backend, ResolvedBackend::CompiledStabilizer);
        assert_eq!(engine, Some(Engine::NoisyCompiledSampler));
        assert_eq!(rule, crate::sim::RouteRule::CompiledCliffordSampler);
    }
    let counts = crate::sim::simulate(&nonlinear)
        .seed(42)
        .sample_counts(64)
        .unwrap();
    assert_eq!(counts.metadata.engine, Some(Engine::NoisyCompiledSampler));
    for result in [&noisy, &noiseless] {
        assert!(
            result
                .shots
                .iter()
                .all(|shot| shot[2] == (shot[0] && shot[1]))
        );
    }
}

fn noisy_feedforward_model(circuit: &Circuit) -> NoiseModel {
    let mut noise = NoiseModel::uniform_depolarizing(circuit, 0.05);
    noise.set_bit_readout_error(0, 0.08, 0.08);
    noise
}

// Seeded counts of a circuit the deferral compiles, so a change to the guarded pass that
// moves its draws shows here before it shows as a shifted bench row.
#[test]
fn seeded_feedforward_counts_hold_their_draws() {
    let circuit = noisy_feedforward_round();
    let run = || {
        crate::sim::simulate(&circuit)
            .noise(&noisy_feedforward_model(&circuit))
            .seed(42)
            .shots(4096)
            .unwrap()
    };
    // The noise passes draw in fixed 512-shot units identically with or without `parallel`;
    // the noiseless BTS stage still depends on pool width when `rank > 0`, so pin 1 thread.
    #[cfg(feature = "parallel")]
    let result = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(run);
    #[cfg(not(feature = "parallel"))]
    let result = run();
    let want = [
        1418, 81, 5, 48, 326, 17, 0, 9, 53, 5, 7, 91, 12, 0, 4, 33, 43, 1340, 52, 2, 14, 345, 10,
        0, 3, 40, 98, 9, 0, 12, 17, 2,
    ];
    assert_eq!(result.metadata.engine, Some(Engine::NoisyCompiledSampler));
    let counts: Vec<usize> = outcome_frequencies(&result.shots)
        .iter()
        .map(|f| (f * 4096.0).round() as usize)
        .collect();
    assert_eq!(counts, want);
}

// A measured qubit used again without a reset, each with a fixed outcome: active reset by
// a guarded X, a measurement read twice, and gates and a CX after the measurement.
fn deterministic_reuse() -> Circuit {
    use crate::circuit::ClassicalCondition as C;
    let mut circuit = Circuit::new(3, 6);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 0));
    circuit.add_measure(0, 1);
    circuit.add_measure(0, 2);
    circuit.add_gate(Gate::X, &[1]);
    circuit.add_measure(1, 3);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_measure(1, 4);
    circuit.add_measure(2, 5);
    circuit
}

#[test]
fn reused_measured_qubits_compile_to_the_records_replay_reads() {
    let circuit = deterministic_reuse();
    let want = [true, false, false, true, true, true];
    let replayed = replay(&circuit, &bare_model(&circuit), 16);
    let compiled = crate::sim::simulate(&circuit).seed(42).shots(64).unwrap();
    let inert = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let noisy = crate::sim::simulate(&circuit)
        .noise(&inert)
        .seed(42)
        .shots(64)
        .unwrap();

    assert_eq!(
        compiled.metadata.backend,
        ResolvedBackend::CompiledStabilizer
    );
    assert_eq!(noisy.metadata.backend, ResolvedBackend::CompiledStabilizer);
    for (label, shots) in [
        ("replay", &replayed.shots),
        ("compiled", &compiled.shots),
        ("noisy compiled", &noisy.shots),
    ] {
        assert!(
            shots.iter().all(|shot| shot == &want),
            "{label}: {:?}",
            shots.iter().find(|shot| *shot != &want)
        );
    }
}

// One round of the distance-3 repetition code whose ancillas return to zero through a
// guarded X, then a second check on a reused ancilla, and data qubit 0 measured, rotated
// and measured again. Six bits, 64 outcomes.
fn active_reset_round() -> Circuit {
    use crate::circuit::ClassicalCondition as C;
    let mut circuit = Circuit::new(5, 6);
    circuit.add_gate(Gate::H, &[0]);
    for (data, ancilla) in [(0, 3), (1, 3), (1, 4), (2, 4)] {
        circuit.add_gate(Gate::Cx, &[data, ancilla]);
    }
    circuit.add_measure(3, 0);
    circuit.add_measure(4, 1);
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 3));
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(1), Gate::X, 4));
    circuit
        .instructions
        .push(guarded_gate(C::BitIsOne(0), Gate::X, 0));
    circuit
        .instructions
        .push(pauli_region(C::BitIsOne(1), &[(Gate::X, 1), (Gate::Z, 2)]));
    circuit.add_gate(Gate::Cx, &[0, 3]);
    circuit.add_gate(Gate::Cx, &[1, 3]);
    circuit.add_measure(3, 2);
    circuit.add_measure(0, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 4);
    circuit.add_measure(1, 5);
    circuit
}

#[test]
fn active_reset_counts_follow_stabilizer_replay() {
    let circuit = active_reset_round();
    assert_counts_follow_replay(&circuit, &noisy_feedforward_model(&circuit));
}

// Register comparisons reading several measured bits, each with a fixed outcome: an equal
// that holds and one that does not, a not-equal guarding a region, a comparison reading a
// bit an earlier comparison's X wrote, and an X a later CX carries to another qubit.
fn deterministic_comparisons() -> Circuit {
    use crate::circuit::ClassicalCondition as C;
    let register = |offset: usize, size: usize, value: u64| C::RegisterEquals {
        offset,
        size,
        value,
    };
    let mut circuit = Circuit::new(8, 8);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit
        .instructions
        .push(guarded_gate(register(0, 2, 0b01), Gate::X, 2));
    circuit
        .instructions
        .push(guarded_gate(register(0, 2, 0b11), Gate::X, 3));
    circuit.instructions.push(pauli_region(
        C::RegisterNotEquals {
            offset: 0,
            size: 2,
            value: 0b11,
        },
        &[(Gate::X, 4), (Gate::Z, 4), (Gate::Id, 4)],
    ));
    circuit.add_measure(2, 2);
    circuit.add_measure(3, 3);
    circuit.add_measure(4, 4);
    circuit
        .instructions
        .push(guarded_gate(register(0, 3, 0b101), Gate::Y, 5));
    circuit.add_measure(5, 5);
    circuit
        .instructions
        .push(guarded_gate(register(1, 2, 0b10), Gate::X, 6));
    circuit.add_gate(Gate::Cx, &[6, 7]);
    circuit.add_measure(6, 6);
    circuit.add_measure(7, 7);
    circuit
}

#[test]
fn register_comparisons_compile_to_the_records_replay_reads() {
    let circuit = deterministic_comparisons();
    let want = [true, false, true, false, true, true, true, true];
    let replayed = replay(&circuit, &bare_model(&circuit), 16);
    let compiled = crate::sim::simulate(&circuit).seed(42).shots(64).unwrap();
    let inert = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let noisy = crate::sim::simulate(&circuit)
        .noise(&inert)
        .seed(42)
        .shots(64)
        .unwrap();

    for (label, result) in [("compiled", &compiled), ("noisy compiled", &noisy)] {
        assert_eq!(
            result.metadata.engine,
            Some(Engine::NoisyCompiledSampler),
            "{label}"
        );
    }
    for (label, shots) in [
        ("replay", &replayed.shots),
        ("compiled", &compiled.shots),
        ("noisy compiled", &noisy.shots),
    ] {
        assert!(
            shots.iter().all(|shot| shot == &want),
            "{label}: {:?}",
            shots.iter().find(|shot| *shot != &want)
        );
    }
}

// One round of the distance-3 repetition code decoded by lookup: both checks reset, one
// comparison of the two-bit syndrome per correction, and a not-equal region whose slots
// carry noise only on the shots it runs. Five bits, 32 outcomes.
fn lookup_round() -> Circuit {
    use crate::circuit::ClassicalCondition as C;
    let syndrome = |value: u64| C::RegisterEquals {
        offset: 0,
        size: 2,
        value,
    };
    let mut circuit = Circuit::new(5, 5);
    circuit.add_gate(Gate::H, &[0]);
    for (data, ancilla) in [(0, 3), (1, 3), (1, 4), (2, 4)] {
        circuit.add_gate(Gate::Cx, &[data, ancilla]);
    }
    circuit.add_measure(3, 0);
    circuit.add_measure(4, 1);
    circuit.add_reset(3);
    circuit.add_reset(4);
    circuit
        .instructions
        .push(guarded_gate(syndrome(0b01), Gate::X, 0));
    circuit
        .instructions
        .push(guarded_gate(syndrome(0b10), Gate::X, 2));
    circuit
        .instructions
        .push(guarded_gate(syndrome(0b11), Gate::X, 1));
    circuit.instructions.push(pauli_region(
        C::RegisterNotEquals {
            offset: 0,
            size: 2,
            value: 0,
        },
        &[(Gate::Z, 0), (Gate::Id, 2)],
    ));
    circuit.add_gate(Gate::Cx, &[0, 3]);
    circuit.add_measure(0, 2);
    circuit.add_measure(1, 3);
    circuit.add_measure(2, 4);
    circuit
}

#[test]
fn lookup_counts_follow_stabilizer_replay() {
    let circuit = lookup_round();
    assert_counts_follow_replay(&circuit, &noisy_feedforward_model(&circuit));
}

// Asymmetric readout on both check bits the corrections read, under parity guards alone,
// behind an active reset, and under register comparisons.
#[test]
fn asymmetric_guarded_readout_counts_follow_stabilizer_replay() {
    for circuit in [
        noisy_feedforward_round(),
        active_reset_round(),
        lookup_round(),
    ] {
        let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);
        noise.set_bit_readout_error(0, 0.02, 0.05);
        noise.set_bit_readout_error(1, 0.30, 0.05);
        assert_counts_follow_replay(&circuit, &noise);
    }
}

// The noisy sampler maps by measurement index, so two blocks measured into the
// same classical bits still compile apart.
#[test]
fn noisy_blocks_sharing_classical_bits_keep_the_filtered_compile() {
    let mut circuit = Circuit::new(4, 2);
    for base in [0, 2] {
        circuit.add_gate(Gate::H, &[base]);
        circuit.add_gate(Gate::Cx, &[base, base + 1]);
    }
    for qubit in 0..4 {
        circuit.add_measure(qubit, qubit % 2);
    }
    let blocks = vec![vec![0, 1], vec![2, 3]];
    assert_eq!(circuit.independent_subsystems(), blocks);

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);
    let whole = compile_validated_noisy(&circuit, &noise, 42)
        .unwrap()
        .sample_bulk(64);
    let filtered = compile_noisy_filtered(&circuit, &noise, &blocks, 42)
        .unwrap()
        .sample_bulk(64);
    assert_eq!(whole, filtered);
}

#[test]
fn empty_quasi_static_weights_are_memoryless_identity() {
    use crate::PauliTerm;

    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);

    let empty_qs = NoiseChannel::QuasiStatic {
        axis: PauliAxis::Z,
        weights: Vec::new(),
    };
    assert!(empty_qs.validate().is_ok());

    let id = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ];
    assert_eq!(kraus_1q(&empty_qs), vec![id]);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0].push(NoiseEvent {
        channel: empty_qs,
        qubits: smallvec![0],
    });
    assert!(noise.validate_for(&circuit).is_ok());
    assert!(!noise.has_quasi_static());
    assert_eq!(noise.quasi_static_sources(), 0);
    assert!(noise.ensure_memoryless("density_matrix").is_ok());

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
    ];
    let noisy_exp = density_matrix_expectation_values(&circuit, &obs, Some(&noise), 42).unwrap();
    let ideal_exp = density_matrix_expectation_values(&circuit, &obs, None, 42).unwrap();
    assert_eq!(noisy_exp, ideal_exp);

    let zero_noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let limits = ResolvedLimits::process_default();
    let noisy_probs = density_matrix_probabilities(
        &BackendKind::DensityMatrix,
        &circuit,
        &noise,
        None,
        42,
        &limits,
    )
    .unwrap();
    let ideal_probs = density_matrix_probabilities(
        &BackendKind::DensityMatrix,
        &circuit,
        &zero_noise,
        None,
        42,
        &limits,
    )
    .unwrap();
    assert_eq!(noisy_probs, ideal_probs);
}

#[test]
fn max_quasi_static_source_does_not_overflow_or_wrap() {
    let mut circuit = Circuit::new(1, 0);
    circuit.add_gate(Gate::H, &[0]);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::QuasiStatic {
            axis: PauliAxis::X,
            weights: vec![(usize::MAX, 0.1)],
        },
        qubits: smallvec![0],
    });

    assert!(noise.has_quasi_static());
    assert_eq!(noise.quasi_static_sources(), usize::MAX);
    assert!(matches!(
        noise.ensure_memoryless("density_matrix"),
        Err(crate::error::PrismError::IncompatibleBackend { .. })
    ));
}

#[test]
fn extreme_thermal_relaxation_preserves_trace_and_populations() {
    use crate::PauliTerm;

    for (t1, t2, gate_time, excited_population) in
        [(1e-200, 1.5e-200, 1e150, 0.3), (1e-200, 2e-200, 1e150, 0.0)]
    {
        let ch = NoiseChannel::ThermalRelaxation {
            t1,
            t2,
            gate_time,
            excited_population,
        };
        assert!(ch.validate().is_ok());

        let (gad, gpd) = thermal_relaxation_rates(t1, t2, gate_time);
        assert_eq!(gad, 1.0);
        if t2 < 2.0 * t1 {
            assert_eq!(gpd, 1.0);
        } else {
            assert_eq!(gpd, 0.0);
        }

        let mut circuit = Circuit::new(1, 0);
        circuit.add_gate(Gate::H, &[0]);

        let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
        noise.after_gate[0].push(NoiseEvent {
            channel: ch,
            qubits: smallvec![0],
        });

        let limits = ResolvedLimits::process_default();
        let dm_probs = density_matrix_probabilities(
            &BackendKind::DensityMatrix,
            &circuit,
            &noise,
            None,
            42,
            &limits,
        )
        .unwrap();
        let trace: f64 = dm_probs.iter().sum();
        assert!(
            (trace - 1.0).abs() < 1e-12,
            "trace={trace}, probs={dm_probs:?}"
        );
        assert!((dm_probs[0] - (1.0 - excited_population)).abs() < 1e-12);
        assert!((dm_probs[1] - excited_population).abs() < 1e-12);

        let pp = crate::sim::unified_pauli::run_pauli_path_observable(
            &circuit,
            &noise,
            &[PauliTerm::z(0)],
            0.0,
            0,
        )
        .unwrap();
        let expected_z = 1.0 - 2.0 * excited_population;
        assert!(
            (pp.mean - expected_z).abs() < 1e-12,
            "PauliPath <Z>={} != {expected_z}",
            pp.mean
        );
        let pp_x = crate::sim::unified_pauli::run_pauli_path_observable(
            &circuit,
            &noise,
            &[PauliTerm::x(0)],
            0.0,
            0,
        )
        .unwrap();
        assert!(pp_x.mean.abs() < 1e-12, "PauliPath <X>={} != 0", pp_x.mean);

        let mut measured = circuit.clone();
        measured.num_classical_bits = 1;
        measured.add_measure(0, 0);
        let mut measured_noise = NoiseModel::uniform_depolarizing(&measured, 0.0);
        measured_noise.after_gate[0].push(NoiseEvent {
            channel: NoiseChannel::ThermalRelaxation {
                t1,
                t2,
                gate_time,
                excited_population,
            },
            qubits: smallvec![0],
        });
        let sv_shots = crate::sim::simulate(&measured)
            .backend(BackendKind::Statevector)
            .noise(&measured_noise)
            .seed(42)
            .shots(200)
            .unwrap();
        let p1 = sv_shots.shots.iter().filter(|s| s[0]).count() as f64 / 200.0;
        assert!(
            (p1 - excited_population).abs() < 0.15,
            "Statevector P(1)={p1} vs expected {excited_population}"
        );
    }
}
