use super::*;

const BATCH: usize = FRAME_BATCH_SIZE;

fn noisy_ghz() -> (Circuit, NoiseModel) {
    with_noise(circuits::ghz_circuit(70))
}

fn noisy_layers() -> (Circuit, NoiseModel) {
    with_noise(circuits::clifford_heavy_circuit(12, 2, 42))
}

fn with_noise(mut circuit: Circuit) -> (Circuit, NoiseModel) {
    circuit.measure_all();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    noise.with_readout_error(0.02, 0.05);
    (circuit, noise)
}

/// One measured qubit reused after a reset and one flipped under a guard on it.
fn reset_and_guard() -> Circuit {
    let mut circuit = Circuit::new(2, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_reset(0);
    circuit.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    });
    circuit.add_measure(0, 1);
    circuit.add_measure(1, 2);
    circuit
}

fn record_hash(shots: &[Vec<bool>]) -> u64 {
    shots
        .iter()
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325, |hash, &bit| {
            (hash ^ u64::from(bit)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[cfg(feature = "parallel")]
#[test]
fn frame_records_do_not_depend_on_the_pool_width() {
    let on_threads = |threads: usize, run: &(dyn Fn() -> ShotsResult + Sync)| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(run)
            .shots
    };
    for (circuit, noise) in [noisy_ghz(), noisy_layers()] {
        for shots in [1, 255, 256, 257, BATCH - 1, BATCH, BATCH + 1, 50_001] {
            let run = || run_shots_noisy_frame(&circuit, &noise, shots, 42).unwrap();
            let one = on_threads(1, &run);
            assert_eq!(one.len(), shots);
            assert!(one == on_threads(8, &run), "{shots} shots");
        }
    }

    let circuit = reset_and_guard();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    // An event in a body slot would send the run to the guarded sampler.
    for slot in &mut noise.after_gate[circuit.instructions.len()..] {
        slot.clear();
    }
    let run = || run_shots_noisy(&circuit, &noise, 50_000, 42).unwrap();
    assert_eq!(run().metadata.engine, Some(Engine::FrameSampler));
    assert!(on_threads(1, &run) == on_threads(8, &run));
}

// The same constants hold with and without the `parallel` feature.
#[test]
fn frame_records_are_pinned() {
    let hashes = [noisy_ghz(), noisy_layers()].map(|(circuit, noise)| {
        record_hash(
            &run_shots_noisy_frame(&circuit, &noise, 50_000, 42)
                .unwrap()
                .shots,
        )
    });
    assert_eq!(
        hashes,
        [0x704e_c31e_ca40_7209, 0x4661_fc43_a5ac_5ee1],
        "{hashes:#x?}"
    );
}

#[test]
fn frame_batches_are_independent_of_the_shots_after_them() {
    for (circuit, noise) in [noisy_ghz(), noisy_layers()] {
        let run = |shots| {
            run_shots_noisy_frame(&circuit, &noise, shots, 42)
                .unwrap()
                .shots
        };
        let long = run(3 * BATCH + 1);
        for batches in 1..=3 {
            assert!(
                run(batches * BATCH) == long[..batches * BATCH],
                "{batches} batches"
            );
        }
        assert!(long[..BATCH] != long[BATCH..2 * BATCH]);
        assert!(long[BATCH..2 * BATCH] != long[2 * BATCH..3 * BATCH]);
    }
}

#[test]
fn frame_moments_match_the_compiled_sampler() {
    const SHOTS: usize = 100_000;
    for (label, (circuit, noise)) in [("ghz", noisy_ghz()), ("layers", noisy_layers())] {
        let frame = run_shots_noisy_frame(&circuit, &noise, SHOTS, 42).unwrap();
        let compiled = run_shots_noisy_compiled(&circuit, &noise, SHOTS, 43).unwrap();
        let bits = circuit.num_classical_bits;
        let rate = |shots: &[Vec<bool>], flip: &dyn Fn(&[bool]) -> bool| {
            shots.iter().filter(|shot| flip(shot)).count() as f64 / SHOTS as f64
        };
        let check = |what: String, flip: &dyn Fn(&[bool]) -> bool| {
            let (f, c) = (rate(&frame.shots, flip), rate(&compiled.shots, flip));
            let pooled = (f + c) / 2.0;
            let sigma = (2.0 * pooled * (1.0 - pooled) / SHOTS as f64).sqrt();
            assert!(
                (f - c).abs() <= 5.0 * sigma,
                "{label} {what}: frame {f}, compiled {c}, sigma {sigma}"
            );
        };
        for a in 0..bits {
            check(format!("bit {a}"), &|shot| shot[a]);
            let b = (a + 1) % bits;
            check(format!("parity {a} {b}"), &|shot| shot[a] ^ shot[b]);
        }
        check("parity".into(), &|shot| {
            shot.iter().fold(false, |acc, &bit| acc ^ bit)
        });
    }
}

#[test]
fn frame_zero_noise_is_coherent_in_every_batch() {
    let mut circuit = circuits::ghz_circuit(70);
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let frame = run_shots_noisy_frame(&circuit, &noise, 50_000, 42).unwrap();
    assert_eq!(frame.coherent_fraction(), 1.0);
    let ones = frame.shots.iter().filter(|shot| shot[0]).count();
    assert!((24_000..26_000).contains(&ones), "{ones} of 50000");

    let circuit = reset_and_guard();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let result = run_shots_noisy(&circuit, &noise, 50_000, 42).unwrap();
    assert_eq!(result.metadata.engine, Some(Engine::FrameSampler));
    assert!(result.shots.iter().all(|s| !s[1] && s[2] == s[0]));
}
