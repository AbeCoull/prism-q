use super::readout_pairs::bare_model;
use super::*;

const UNIT: usize = READOUT_SHOT_UNIT;

fn measured_layers() -> Circuit {
    let mut circuit = circuits::clifford_heavy_circuit(100, 10, 42);
    circuit.measure_all();
    circuit
}

/// A joint event at `p` on every two-qubit gate.
fn pair_model(circuit: &Circuit, p: f64) -> NoiseModel {
    let mut noise = bare_model(circuit);
    for (slot, inst) in noise.after_gate.iter_mut().zip(&circuit.instructions) {
        if let Instruction::Gate { targets, .. } = inst
            && targets.len() == 2
        {
            slot.push(NoiseEvent {
                channel: NoiseChannel::TwoQubitDepolarizing { p },
                qubits: targets.iter().copied().collect(),
            });
        }
    }
    noise
}

/// One model per noise pass: scalar, pair and grouped.
fn models(circuit: &Circuit) -> [NoiseModel; 3] {
    let models = [
        NoiseModel::uniform_depolarizing(circuit, 0.01),
        pair_model(circuit, 0.01),
        NoiseModel::uniform_depolarizing(circuit, 0.06),
    ];
    let grouped = models
        .each_ref()
        .map(|noise| compile_noisy(circuit, noise, 42).unwrap().z_lut.is_some());
    assert_eq!(grouped, [false, false, true]);
    models
}

fn record_words(circuit: &Circuit, noise: &NoiseModel, shots: usize) -> Vec<u64> {
    compile_noisy(circuit, noise, 42)
        .unwrap()
        .sample_bulk_packed(shots)
        .into_data()
}

fn record_hash(words: &[u64]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &word| {
        (hash ^ word).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

// Recorded before readout and the grouped pass left the calling thread, except the
// last entry, whose readout spans several units. The same constants hold with and
// without the `parallel` feature.
#[test]
fn noisy_compiled_records_are_pinned() {
    let circuit = measured_layers();
    let mut hashes = Vec::new();
    for mut noise in models(&circuit) {
        let bare = record_words(&circuit, &noise, 10_001);
        noise.with_readout_error(0.0, 0.0);
        assert!(bare == record_words(&circuit, &noise, 10_001));
        hashes.push(record_hash(&bare));
    }
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    noise.with_readout_error(0.02, 0.05);
    hashes.push(record_hash(&record_words(&circuit, &noise, UNIT)));
    hashes.push(record_hash(&record_words(&circuit, &noise, 10_001)));
    let want = [
        0xcc5f_3601_098b_97d7,
        0x5be5_9469_667e_1e36,
        0x3894_632c_e53b_9bd8,
        0x6e53_028b_d937_adc4,
        0x5f1c_3f5d_e3f5_3ccd,
    ];
    assert_eq!(hashes, want, "{hashes:#018x?}");
}

#[cfg(feature = "parallel")]
#[test]
fn noisy_compiled_records_do_not_depend_on_the_pool_width() {
    let on_threads = |threads: usize, run: &(dyn Fn() -> Vec<Vec<u64>> + Sync)| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(run)
    };
    let circuit = measured_layers();
    for (model, mut noise) in models(&circuit).into_iter().enumerate() {
        noise.with_readout_error(0.02, 0.05);
        let run = || {
            [1, UNIT - 1, UNIT, UNIT + 1, 2 * UNIT + 1, 10_001]
                .map(|shots| record_words(&circuit, &noise, shots))
                .to_vec()
        };
        let one = on_threads(1, &run);
        for threads in [3, 8] {
            assert!(
                one == on_threads(threads, &run),
                "model {model}, {threads} threads"
            );
        }
    }
}

fn assert_within_5_sigma(hits: impl Iterator<Item = bool>, want: f64, what: &str) {
    let (mut count, mut total) = (0usize, 0usize);
    for hit in hits {
        count += usize::from(hit);
        total += 1;
    }
    let got = count as f64 / total as f64;
    let sigma = (want * (1.0 - want) / total as f64).sqrt();
    assert!(
        (got - want).abs() <= 5.0 * sigma,
        "{what}: got {got}, want {want}, sigma {sigma}"
    );
}

// Odd bits measure 1 and even bits 0, with no gate noise, so every deviation is a
// readout flip. The rates cover symmetric and asymmetric thinning and the dense draw.
#[test]
fn readout_flips_are_independent_across_units() {
    const BITS: usize = 70;
    const SHOTS: usize = 40 * UNIT + 17;
    let mut circuit = Circuit::new(BITS, BITS);
    for q in (1..BITS).step_by(2) {
        circuit.add_gate(Gate::X, &[q]);
    }
    circuit.measure_all();

    for (p01, p10) in [(0.03, 0.03), (0.02, 0.07), (0.6, 0.1)] {
        let mut noise = bare_model(&circuit);
        noise.with_readout_error(p01, p10);
        let words = record_words(&circuit, &noise, SHOTS);
        let m_words = BITS.div_ceil(64);
        assert_eq!(words.len(), SHOTS * m_words);
        let flip = |shot: usize, bit: usize| {
            let set = (words[shot * m_words + bit / 64] >> (bit % 64)) & 1 == 1;
            set != (bit % 2 == 1)
        };
        let rate = |bit: usize| if bit % 2 == 1 { p10 } else { p01 };
        let label = |what: &str| format!("{p01}/{p10} {what}");

        for bit in 0..BITS {
            let (next, p) = ((bit + 1) % BITS, rate(bit));
            assert_within_5_sigma(
                (0..SHOTS).map(|s| flip(s, bit)),
                p,
                &label(&format!("bit {bit}")),
            );
            assert_within_5_sigma(
                (0..SHOTS).map(|s| flip(s, bit) && flip(s, next)),
                p * rate(next),
                &label(&format!("bits {bit} {next}")),
            );
        }
        for parity in 0..2 {
            let p = rate(parity);
            let pooled = |shots: std::ops::Range<usize>, step: usize| {
                let shots = move || shots.clone().step_by(step);
                (parity..BITS)
                    .step_by(2)
                    .flat_map(move |bit| shots().map(move |shot| (shot, bit)))
            };
            assert_within_5_sigma(
                pooled(UNIT..SHOTS, UNIT).map(|(s, b)| flip(s, b)),
                p,
                &label("first shot of a unit"),
            );
            assert_within_5_sigma(
                pooled(UNIT..SHOTS, UNIT).map(|(s, b)| flip(s - 1, b)),
                p,
                &label("last shot of a unit"),
            );
            assert_within_5_sigma(
                pooled(UNIT..SHOTS, UNIT).map(|(s, b)| flip(s - 1, b) && flip(s, b)),
                p * p,
                &label("pair across a unit boundary"),
            );
            assert_within_5_sigma(
                pooled(UNIT..SHOTS, 1).map(|(s, b)| flip(s - UNIT, b) && flip(s, b)),
                p * p,
                &label("same shot of adjacent units"),
            );
            assert_within_5_sigma(
                pooled(40 * UNIT..SHOTS, 1).map(|(s, b)| flip(s, b)),
                p,
                &label("partial last unit"),
            );
        }
    }
}
