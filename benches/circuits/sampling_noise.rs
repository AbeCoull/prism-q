use super::common::{
    SEED, bench_noisy_shots, configure_group, non_clifford_noise_circuit, run_shots_with_noise,
    with_terminal_measurements,
};
use super::density_matrix::correlated_zz_channel;
use criterion::{BenchmarkId, Criterion};
use prism_q::circuit::{Circuit, SmallVec};
use prism_q::gates::Gate;
use prism_q::{BackendKind, ClassicalCondition, Instruction, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

/// Uniform depolarizing at `p_single`, plus a two-qubit depolarizing event at
/// `p_pair` on every two-qubit gate, on top of the single-qubit events that
/// gate's targets already carry.
fn pair_depolarizing_noise(circuit: &Circuit, p_single: f64, p_pair: f64) -> prism_q::NoiseModel {
    let mut model = prism_q::NoiseModel::uniform_depolarizing(circuit, p_single);
    for (events, instruction) in model.after_gate.iter_mut().zip(&circuit.instructions) {
        if let Instruction::Gate { targets, .. } = instruction
            && targets.len() == 2
        {
            events.push(prism_q::NoiseEvent {
                channel: prism_q::NoiseChannel::TwoQubitDepolarizing { p: p_pair },
                qubits: targets.iter().copied().collect(),
            });
        }
    }
    model
}

/// [`non_clifford_noise_circuit`] with qubit 0 measured into an extra bit halfway
/// through, so the measurement is followed by more gates.
fn non_clifford_mid_measure_circuit(n_qubits: usize, depth: usize) -> Circuit {
    let full = non_clifford_noise_circuit(n_qubits, depth);
    let per_layer = 4 * n_qubits - 1;
    let mut circuit = Circuit::new(n_qubits, n_qubits + 1);
    for (index, instruction) in full.instructions.into_iter().enumerate() {
        if index == per_layer * (depth / 2) {
            circuit.add_measure(0, n_qubits);
        }
        circuit.instructions.push(instruction);
    }
    circuit
}

/// `circuit` with a witness qubit flipped under `if (c[mid_bit])` right after each
/// measurement into `mid_bit`, then measured into a new last bit. The witness bit
/// copies the value the guard read.
pub(super) fn with_readout_witness(circuit: Circuit, mid_bit: usize) -> Circuit {
    let witness = circuit.num_qubits;
    let witness_bit = circuit.num_classical_bits;
    let mut out = Circuit::new(witness + 1, witness_bit + 1);
    for instruction in circuit.instructions {
        let guards = matches!(
            instruction,
            Instruction::Measure { classical_bit, .. } if classical_bit == mid_bit
        );
        out.instructions.push(instruction);
        if guards {
            out.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(mid_bit),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[witness]),
            });
        }
    }
    out.add_measure(witness, witness_bit);
    out
}

/// Readout `(p01, p10)` on every bit but the witness of [`with_readout_witness`].
pub(super) fn witness_readout_noise(circuit: &Circuit, p01: f64, p10: f64) -> prism_q::NoiseModel {
    let mut noise = prism_q::NoiseModel::uniform_depolarizing(circuit, 1e-3);
    noise.with_readout_error(p01, p10);
    noise.set_bit_readout_error(circuit.num_classical_bits - 1, 0.0, 0.0);
    noise
}

/// Run once outside the timed loop and check the row's route, and that the guard read
/// the flipped bit: the witness disagrees with `mid_bit` only on gate noise, where a
/// flip of the finished record alone would split them at the readout rate.
pub(super) fn assert_guard_reads_flipped_bit(
    circuit: &Circuit,
    noise: &prism_q::NoiseModel,
    shots: usize,
    mid_bit: usize,
    route: prism_q::ResolvedBackend,
) {
    let result = run_shots_with_noise(BackendKind::Auto, circuit, noise, shots, SEED).unwrap();
    assert_eq!(result.metadata.backend, route);
    let witness_bit = circuit.num_classical_bits - 1;
    let split = result
        .shots
        .iter()
        .filter(|shot| shot[mid_bit] != shot[witness_bit])
        .count();
    assert!(split * 100 < shots, "{split} of {shots} shots split");
}

fn bench_compiled_sampler(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiled_sampler");
    configure_group(&mut group);

    for rank in [9, 63, 64, 65] {
        let mut circuit = Circuit::new(rank, rank);
        for q in 0..rank {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.measure_all();
        let mut sampler = prism_q::compile_measurements(&circuit, SEED).unwrap();
        assert_eq!(sampler.rank(), rank);
        group.bench_function(BenchmarkId::new("single_shot", rank), |b| {
            b.iter(|| black_box(sampler.sample()));
        });
    }

    // Rank 4096 over 4096 measurements, where a flip table would take 64 MiB.
    let mut hadamard_wide = Circuit::new(4096, 4096);
    for q in 0..4096 {
        hadamard_wide.add_gate(Gate::H, &[q]);
    }
    hadamard_wide.measure_all();
    group.bench_function(BenchmarkId::new("compile", "hadamard_4096q"), |b| {
        b.iter(|| prism_q::compile_measurements(&hadamard_wide, SEED).unwrap());
    });
    group.bench_function(BenchmarkId::new("single_shot", 4096), |b| {
        let mut sampler = prism_q::compile_measurements(&hadamard_wide, SEED).unwrap();
        b.iter(|| black_box(sampler.sample()));
    });

    for &n in &[100, 500, 1000] {
        let mut circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
        circuit.measure_all();

        let id = format!("noiseless_{}q_10k", n);
        group.bench_function(BenchmarkId::new("noiseless", &id), |b| {
            b.iter(|| {
                prism_q::run_shots_compiled(&circuit, 10_000, SEED).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("one_shot", format!("{n}q")), |b| {
            b.iter(|| sim::simulate(&circuit).seed(SEED).shots(1).unwrap());
        });

        let id_lut = format!("lut_only_{}q_10k", n);
        group.bench_function(BenchmarkId::new("lut_only", &id_lut), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk(10_000));
        });

        let id_packed = format!("packed_{}q_10k", n);
        group.bench_function(BenchmarkId::new("packed", &id_packed), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(10_000));
        });

        for layout in ["meas_major", "shot_major"] {
            let id = format!("{layout}_{n}q_10k");
            group.bench_function(BenchmarkId::new("packed_counts", id), |b| {
                let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
                let packed = sampler.sample_bulk_packed(10_000);
                let packed = if layout == "meas_major" {
                    packed.to_meas_major()
                } else {
                    packed.to_shot_major()
                };
                b.iter(|| black_box(packed.counts()));
            });
        }

        group.bench_function(
            BenchmarkId::new("packed_bytes", format!("meas_major_{n}q_10k")),
            |b| {
                let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
                let packed = sampler.sample_bulk_packed(10_000).to_meas_major();
                b.iter(|| black_box(packed.to_shot_major_bytes()));
            },
        );

        // Under 256 shots the bit-sliced sampler takes its scalar kernel on x86.
        let id_packed_small = format!("packed_{}q_200", n);
        group.bench_function(BenchmarkId::new("packed", &id_packed_small), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(200));
        });

        let compile_id = format!("clifford_{n}q");
        group.bench_function(BenchmarkId::new("compile_forward", &compile_id), |b| {
            b.iter(|| prism_q::compile_forward(&circuit, SEED).unwrap());
        });

        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        let id_noisy = format!("noisy_{}q_10k", n);
        group.bench_function(BenchmarkId::new("noisy", &id_noisy), |b| {
            b.iter(|| {
                prism_q::run_shots_noisy(&circuit, &noise, 10_000, SEED).unwrap();
            });
        });
    }

    // Few enough bits that the call's fixed costs show against the unpacking.
    for (n, shots) in [(4, 64), (10, 100), (30, 256)] {
        let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
        group.bench_function(
            BenchmarkId::new("few_shots", format!("{n}q_{shots}")),
            |b| {
                b.iter(|| sim::simulate(&circuit).seed(SEED).shots(shots).unwrap());
            },
        );
    }

    let mut sparse = Circuit::new(100, 0);
    for q in (0..100).step_by(10) {
        sparse.add_gate(Gate::H, &[q]);
        sparse.add_gate(Gate::Cz, &[q, q + 1]);
    }
    let sparse = with_terminal_measurements(sparse);
    group.bench_function(BenchmarkId::new("sparse_shots", "100q_10k"), |b| {
        b.iter(|| sim::simulate(&sparse).seed(SEED).shots(10_000).unwrap());
    });

    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut words = vec![0u64; 1000 * 1000usize.div_ceil(64)];
    for row in words.chunks_mut(1000usize.div_ceil(64)) {
        for bit in 0..1000 {
            row[bit / 64] |= u64::from(rng.random_ratio(1, 64)) << (bit % 64);
        }
    }
    for (layout, packed) in [
        (
            "shot_major",
            prism_q::PackedShots::from_shot_major(words.clone(), 1000, 1000),
        ),
        (
            "meas_major",
            prism_q::PackedShots::from_meas_major(words, 1000, 1000),
        ),
    ] {
        group.bench_function(
            BenchmarkId::new("to_shots", format!("{layout}_1000q_1k_1in64")),
            |b| b.iter(|| packed.to_shots()),
        );
    }

    // Rank one, so nearly every measurement is deterministic, and the CX chain
    // leaves each destabilizer dense: the shape that prices the deterministic
    // branch rather than the collapses the Clifford rows above spend on.
    for &n in &[1000, 5000] {
        let circuit = with_terminal_measurements(circuits::ghz_circuit(n));
        group.bench_function(BenchmarkId::new("compile", format!("ghz_{n}q")), |b| {
            b.iter(|| prism_q::compile_measurements(&circuit, SEED).unwrap());
        });
    }

    // Rank zero: X on alternate qubits then a CX chain, so every measurement is
    // deterministic and the histogram holds a single outcome.
    let mut deterministic = Circuit::new(100, 0);
    for q in (0..100).step_by(2) {
        deterministic.add_gate(Gate::X, &[q]);
    }
    for q in 0..99 {
        deterministic.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let deterministic = with_terminal_measurements(deterministic);
    for &shots in &[100_000, 1_000_000] {
        group.bench_function(
            BenchmarkId::new("deterministic_counts", format!("100q_{shots}")),
            |b| {
                let mut sampler = prism_q::compile_measurements(&deterministic, SEED).unwrap();
                b.iter(|| sampler.sample_counts(shots));
            },
        );
    }

    for (n, shots) in [(100, 10_000), (4, 64), (10, 100), (30, 256)] {
        let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        group.bench_function(
            BenchmarkId::new("noisy_counts", format!("{n}q_{shots}")),
            |b| {
                b.iter(|| {
                    sim::simulate(&circuit)
                        .noise(&noise)
                        .seed(SEED)
                        .sample_counts(shots)
                        .unwrap()
                });
            },
        );
    }

    // Mid-circuit Clifford with ancilla parity measurement, single-bit conditional X
    // feed-forward, and ancilla reset (matches the comparison matrix's
    // `midcircuit_clifford` workload).
    for &n in &[18usize, 60, 150] {
        let circuit = midcircuit_clifford_circuit(n, 3, SEED);
        group.bench_function(BenchmarkId::new("midcircuit_counts", n), |b| {
            b.iter(|| {
                black_box(
                    sim::simulate(&circuit)
                        .seed(SEED)
                        .sample_counts(10_000)
                        .unwrap(),
                )
            });
        });
    }

    // Same 3-round structure with a two-bit register guard so execution lands on
    // `ShotSource::Guarded`.
    for &n in &[18usize, 60, 150] {
        let circuit = midcircuit_guarded_clifford_circuit(n, 3, SEED);
        group.bench_function(BenchmarkId::new("midcircuit_guarded_counts", n), |b| {
            b.iter(|| {
                black_box(
                    sim::simulate(&circuit)
                        .seed(SEED)
                        .sample_counts(10_000)
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

fn midcircuit_clifford_circuit(n: usize, rounds: usize, seed: u64) -> Circuit {
    use prism_q::{ClassicalCondition, Instruction};
    use rand::RngExt;
    use rand::SeedableRng;
    let anc = n / 3;
    let data = 2 * anc;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, rounds * anc + data);
    for r in 0..rounds {
        for q in 0..data {
            match rng.random_range(0u8..4) {
                0 => c.add_gate(Gate::H, &[q]),
                1 => c.add_gate(Gate::S, &[q]),
                2 => {
                    c.add_gate(Gate::H, &[q]);
                    c.add_gate(Gate::S, &[q]);
                }
                _ => c.add_gate(Gate::X, &[q]),
            }
        }
        for i in (r % 2..data - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[i, i + 1]);
        }
        for j in 0..anc {
            let a = data + j;
            let bit = r * anc + j;
            c.add_gate(Gate::Cx, &[2 * j, a]);
            c.add_gate(Gate::Cx, &[2 * j + 1, a]);
            c.add_measure(a, bit);
            c.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(bit),
                gate: Gate::X,
                targets: smallvec::smallvec![2 * j],
            });
            c.add_reset(a);
        }
    }
    for i in 0..data {
        c.add_measure(i, rounds * anc + i);
    }
    c
}

fn midcircuit_guarded_clifford_circuit(n: usize, rounds: usize, seed: u64) -> Circuit {
    use prism_q::{ClassicalCondition, Instruction};
    use rand::RngExt;
    use rand::SeedableRng;
    let anc = n / 3;
    let data = 2 * anc;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, rounds * anc + data);
    for r in 0..rounds {
        for q in 0..data {
            match rng.random_range(0u8..4) {
                0 => c.add_gate(Gate::H, &[q]),
                1 => c.add_gate(Gate::S, &[q]),
                2 => {
                    c.add_gate(Gate::H, &[q]);
                    c.add_gate(Gate::S, &[q]);
                }
                _ => c.add_gate(Gate::X, &[q]),
            }
        }
        for i in (r % 2..data - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[i, i + 1]);
        }
        for j in 0..anc {
            let a = data + j;
            let bit = r * anc + j;
            c.add_gate(Gate::Cx, &[2 * j, a]);
            c.add_gate(Gate::Cx, &[2 * j + 1, a]);
            c.add_measure(a, bit);
            if j >= 1 {
                c.instructions.push(Instruction::Conditional {
                    condition: ClassicalCondition::RegisterEquals {
                        offset: bit - 1,
                        size: 2,
                        value: 3,
                    },
                    gate: Gate::X,
                    targets: smallvec::smallvec![2 * j],
                });
            }
            c.add_reset(a);
        }
    }
    for i in 0..data {
        c.add_measure(i, rounds * anc + i);
    }
    c
}

/// `steps` layers of `Rzz` over `edges` between `Rx` layers.
fn trotter_layers(n: usize, edges: &[(usize, usize)], steps: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for step in 0..=steps {
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.7 + 0.13 * step as f64 + 0.05 * q as f64), &[q]);
        }
        if step < steps {
            for (k, &(a, b)) in edges.iter().enumerate() {
                circuit.add_gate(
                    Gate::Rzz(0.6 + 0.2 * step as f64 + 0.03 * k as f64),
                    &[a, b],
                );
            }
        }
    }
    circuit
}

/// Joint depolarizing at `p` on two-qubit gates and a tenth of that on one-qubit gates.
fn joint_depolarizing(circuit: &Circuit, p: f64) -> prism_q::NoiseModel {
    let mut noise = prism_q::NoiseModel::uniform_depolarizing(circuit, p / 10.0);
    for slot in noise.after_gate.iter_mut().filter(|slot| slot.len() == 2) {
        let qubits = [slot[0].qubits[0], slot[1].qubits[0]];
        *slot = vec![prism_q::NoiseEvent {
            channel: prism_q::NoiseChannel::TwoQubitDepolarizing { p },
            qubits: qubits.into_iter().collect(),
        }];
    }
    noise
}

fn bench_noisy_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("noisy_sampling");
    configure_group(&mut group);

    let clifford = with_terminal_measurements(circuits::clifford_heavy_circuit(100, 10, SEED));
    let clifford_noise = prism_q::NoiseModel::uniform_depolarizing(&clifford, 0.001);
    group.bench_function(
        BenchmarkId::new("compiled_pauli", "clifford_100q_10k"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &clifford, &clifford_noise, 10_000, SEED)
                    .unwrap();
            });
        },
    );

    // Shallow enough that `use_frame_sampler` takes the frame sampler.
    for (label, circuit) in [
        ("ghz_100q", circuits::ghz_circuit(100)),
        ("ghz_1000q", circuits::ghz_circuit(1000)),
        (
            "layers_100q",
            circuits::clifford_heavy_circuit(100, 2, SEED),
        ),
    ] {
        let circuit = with_terminal_measurements(circuit);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("frame_pauli", format!("{label}_100k")),
            BackendKind::Auto,
            &circuit,
            &noise,
            100_000,
            SEED,
        );
    }

    // The same circuit and shot count as `compiled_pauli`, with a pair event on
    // every CX. Each firing shot draws one of the 15 non-identity products and
    // XORs the four propagated rows the pair contributes, a second pass over
    // the record on top of the single-qubit rows.
    let pair_noise = pair_depolarizing_noise(&clifford, 0.001, 0.01);
    group.bench_function(
        BenchmarkId::new("compiled_pair", "clifford_100q_10k"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &clifford, &pair_noise, 10_000, SEED)
                    .unwrap();
            });
        },
    );

    // Readout error on every record, applied to the packed record after the
    // reference outcomes are folded in. The rates are asymmetric and below
    // 0.5, which is the thinned geometric-skip path rather than the per-shot
    // draw a rate at or above 0.5 takes.
    let mut readout_noise = prism_q::NoiseModel::uniform_depolarizing(&clifford, 0.001);
    readout_noise.with_readout_error(0.02, 0.05);
    group.bench_function(
        BenchmarkId::new("compiled_readout", "clifford_100q_10k"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &clifford, &readout_noise, 10_000, SEED)
                    .unwrap();
            });
        },
    );
    bench_noisy_shots(
        &mut group,
        BenchmarkId::new("compiled_readout", "clifford_100q_100k"),
        BackendKind::Auto,
        &clifford,
        &readout_noise,
        100_000,
        SEED,
    );

    // An average event rate of 5% or more takes the grouped flip tables.
    let grouped_noise = prism_q::NoiseModel::uniform_depolarizing(&clifford, 0.06);
    bench_noisy_shots(
        &mut group,
        BenchmarkId::new("compiled_grouped", "clifford_100q_10k"),
        BackendKind::Auto,
        &clifford,
        &grouped_noise,
        10_000,
        SEED,
    );

    for n in [12usize, 16] {
        let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        group.bench_function(
            BenchmarkId::new("low_rank", format!("clifford_{n}q_10k")),
            |b| {
                b.iter(|| {
                    run_shots_with_noise(BackendKind::Auto, &circuit, &noise, 10_000, SEED)
                        .unwrap();
                });
            },
        );
    }

    // Low-bond circuits `Auto` runs as MPS trajectories.
    for n in [16usize, 18, 20] {
        let circuit = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("trajectory_pauli", format!("non_clifford_{n}q_512")),
            BackendKind::Auto,
            &circuit,
            &noise,
            512,
            SEED,
        );
    }

    let non_clifford = non_clifford_noise_circuit(12, 4);
    let non_clifford_noise = prism_q::NoiseModel::uniform_depolarizing(&non_clifford, 0.001);
    group.bench_function(
        BenchmarkId::new("trajectory_pauli", "non_clifford_12q_512"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(
                    BackendKind::Auto,
                    &non_clifford,
                    &non_clifford_noise,
                    512,
                    SEED,
                )
                .unwrap();
            });
        },
    );

    // Uniform depolarizing on every gate target, 1000 shots. At 1e-3 about four
    // shots in five draw no error at all; at 1e-2 one in seven to ten does.
    for n in [10usize, 12] {
        let circuit = non_clifford_noise_circuit(n, 4);
        for (tag, p) in [("p1e-3", 1e-3), ("p1e-2", 1e-2)] {
            let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, p);
            group.bench_function(
                BenchmarkId::new("trajectory_pauli", format!("non_clifford_{n}q_{tag}_1000")),
                |b| {
                    b.iter(|| {
                        run_shots_with_noise(BackendKind::Auto, &circuit, &noise, 1000, SEED)
                            .unwrap();
                    });
                },
            );
        }
    }

    // A mid-circuit measurement collapses each shot's state on its own outcome,
    // so this shape keeps one trajectory per shot whatever the error pattern.
    let mid_measured = non_clifford_mid_measure_circuit(10, 4);
    let mid_noise = prism_q::NoiseModel::uniform_depolarizing(&mid_measured, 1e-3);
    group.bench_function(
        BenchmarkId::new(
            "trajectory_pauli_mid_measure",
            "non_clifford_10q_p1e-3_1000",
        ),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &mid_measured, &mid_noise, 1000, SEED)
                    .unwrap();
            });
        },
    );

    // The same shape with a guard reading the mid-circuit bit under readout error, so
    // every measurement flips its bit as it writes it.
    let guarded = with_readout_witness(non_clifford_mid_measure_circuit(10, 4), 10);
    let guarded_noise = witness_readout_noise(&guarded, 0.02, 0.05);
    assert_guard_reads_flipped_bit(
        &guarded,
        &guarded_noise,
        1000,
        10,
        prism_q::ResolvedBackend::Statevector,
    );
    group.bench_function(
        BenchmarkId::new("trajectory_readout_guard", "non_clifford_11q_p1e-3_1000"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &guarded, &guarded_noise, 1000, SEED)
                    .unwrap();
            });
        },
    );

    // The correlated two-qubit branch, the only trajectory path that reads a
    // two-qubit reduced density matrix and applies the selected operator as a
    // `Fused2q`. One `2^n` reduction plus one `2^n` gate pass per event, plus a
    // boxed 4x4 per event, against the single gate pass a Pauli branch costs.
    // Same circuit shape and shot count as `trajectory_pauli`, so the pair is
    // comparable; the noise differs and nothing else does.
    let correlated_noise = prism_q::NoiseBuilder::new()
        .after_gates_joint(
            prism_q::GateFilter::all().named("cx"),
            correlated_zz_channel(0.001),
        )
        .build(&non_clifford)
        .unwrap();
    group.bench_function(
        BenchmarkId::new("trajectory_kraus_2q", "non_clifford_12q_512"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(
                    BackendKind::Statevector,
                    &non_clifford,
                    &correlated_noise,
                    512,
                    SEED,
                )
                .unwrap();
            });
        },
    );

    // Amplitude and phase damping on every gate target. Their branch weight reads
    // P(1), so no error pattern can be drawn ahead of the state: the shots walk their
    // shared no-jump state once, one pass per event, and each runs its own trajectory
    // from its first jump draw. The depolarizing arm on the same circuit draws its
    // patterns first and simulates each distinct one once, the floor the damping arms
    // are read against.
    let hea = with_terminal_measurements(circuits::hardware_efficient_ansatz(12, 3, SEED));
    let gamma = 1e-3;
    let amplitude_damping = prism_q::NoiseModel::with_amplitude_damping(&hea, gamma);
    let phase_damping = prism_q::NoiseBuilder::new()
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::PhaseDamping { gamma },
        )
        .build(&hea)
        .unwrap();
    let depolarizing = prism_q::NoiseModel::uniform_depolarizing(&hea, gamma);
    for (arm, tag, noise) in [
        (
            "trajectory_amplitude_damping",
            "hea_12q_g1e-3_1000",
            &amplitude_damping,
        ),
        (
            "trajectory_phase_damping",
            "hea_12q_g1e-3_1000",
            &phase_damping,
        ),
        ("trajectory_pauli", "hea_12q_p1e-3_1000", &depolarizing),
    ] {
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new(arm, tag),
            BackendKind::Auto,
            &hea,
            noise,
            1000,
            SEED,
        );
    }

    let hea16 = with_terminal_measurements(circuits::hardware_efficient_ansatz(16, 3, SEED));
    let damp16 = prism_q::NoiseModel::with_amplitude_damping(&hea16, gamma);
    bench_noisy_shots(
        &mut group,
        BenchmarkId::new("trajectory_amplitude_damping", "hea_16q_g1e-3_256"),
        BackendKind::Auto,
        &hea16,
        &damp16,
        256,
        SEED,
    );

    let hea20 = with_terminal_measurements(circuits::hardware_efficient_ansatz(20, 3, SEED));
    let depol20 = prism_q::NoiseModel::uniform_depolarizing(&hea20, gamma);
    bench_noisy_shots(
        &mut group,
        BenchmarkId::new("trajectory_pauli", "hea_20q_p1e-3_256"),
        BackendKind::Auto,
        &hea20,
        &depol20,
        256,
        SEED,
    );

    // Shallow Trotter layers, where a shot can measure and drop each qubit early. The
    // five step grid sits just past the point where that starts to pay.
    let regular = |n: usize| -> Vec<(usize, usize)> {
        let graph = prism_q::graphs::Graph::random_regular(n, 3, 1).unwrap();
        let edges = graph.edges().iter();
        edges.map(|&(a, b)| (a as usize, b as usize)).collect()
    };
    let grid: Vec<(usize, usize)> = (0..20)
        .flat_map(|q| {
            [
                (q % 5 < 4).then_some((q, q + 1)),
                (q < 15).then_some((q, q + 5)),
            ]
        })
        .flatten()
        .collect();
    for (tag, n, edges, steps, p) in [
        ("qaoa_3reg_20q_p2_p1e-2_1000", 20, &regular(20), 2, 1e-2),
        ("qaoa_3reg_16q_p2_p1e-2_1000", 16, &regular(16), 2, 1e-2),
        ("grid_4x5_s3_p1e-3_1000", 20, &grid, 3, 1e-3),
        ("grid_4x5_s5_p1e-3_1000", 20, &grid, 5, 1e-3),
    ] {
        let circuit = with_terminal_measurements(trotter_layers(n, edges, steps));
        let noise = joint_depolarizing(&circuit, p);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("trajectory_pauli", tag),
            BackendKind::Auto,
            &circuit,
            &noise,
            1000,
            SEED,
        );
    }

    // Around the floors of the low-bond MPS trajectory route: 16 qubits for Pauli
    // noise, 18 for damping whose summed event rate is high enough. The last arm sits
    // under that rate, where the shared no-jump walk keeps the statevector.
    let depol16 = prism_q::NoiseModel::uniform_depolarizing(&hea16, 1e-5);
    bench_noisy_shots(
        &mut group,
        BenchmarkId::new("trajectory_pauli", "hea_16q_p1e-5_1000"),
        BackendKind::Auto,
        &hea16,
        &depol16,
        1000,
        SEED,
    );
    let hea18 = with_terminal_measurements(circuits::hardware_efficient_ansatz(18, 3, SEED));
    for (tag, gamma) in [("g1e-3", 1e-3), ("g1e-5", 1e-5)] {
        let damping = prism_q::NoiseModel::with_amplitude_damping(&hea18, gamma);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new(
                "trajectory_amplitude_damping",
                format!("hea_18q_{tag}_1000"),
            ),
            BackendKind::Auto,
            &hea18,
            &damping,
            1000,
            SEED,
        );
    }

    // Entangled past the bond bound of the low-bond MPS route, so damping stays on the
    // statevector and every shot that jumps finishes on its own.
    for (n, shots) in [(16, 256), (20, 16)] {
        let brickwork = with_terminal_measurements(circuits::brickwork_circuit(n, 20, SEED));
        let damping = prism_q::NoiseModel::with_amplitude_damping(&brickwork, gamma);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new(
                "trajectory_amplitude_damping",
                format!("brickwork_{n}q_d20_g1e-3_{shots}"),
            ),
            BackendKind::Auto,
            &brickwork,
            &damping,
            shots,
            SEED,
        );
    }

    group.finish();
}

fn bench_compiled_sampler_scale(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiled_sampler_scale");
    configure_group(&mut group);

    let n = 100;
    let mut circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
    circuit.measure_all();

    for &shots in &[100_000, 1_000_000, 10_000_000] {
        let label = format!("packed_100q_{shots}");
        group.bench_function(BenchmarkId::new("packed", &label), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(shots));
        });
    }

    group.finish();
}

fn bench_compiled_sampler_filtered(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiled_sampler_filtered");
    configure_group(&mut group);

    for &n_pairs in &[50, 250, 500] {
        let circuit = with_terminal_measurements(circuits::independent_bell_pairs(n_pairs));
        let n = circuit.num_qubits;

        let compile_id = format!("bell_pairs_{n}q");
        group.bench_function(BenchmarkId::new("compile", &compile_id), |b| {
            b.iter(|| prism_q::compile_measurements(&circuit, SEED).unwrap());
        });

        let packed_id = format!("bell_pairs_{n}q_10k");
        group.bench_function(BenchmarkId::new("packed", &packed_id), |b| {
            let mut sampler = prism_q::compile_measurements(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(10_000));
        });

        let counts_id = format!("bell_pairs_{n}q_10k");
        group.bench_function(BenchmarkId::new("counts", &counts_id), |b| {
            let mut sampler = prism_q::compile_measurements(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_counts(10_000));
        });
    }

    group.finish();
}

/// Trajectories carrying per-shot memory: leak flags on the `exact_vs_trajectory`
/// circuit at 12 and 16 qubits, and quasi-static detuning plus amplitude drift at 12
/// qubits over 1000 shots. Leakage at `1e-3` per gate target with seepage back keeps a
/// few leaked qubits live per shot, so the blocked-gate and reset paths both run.
fn bench_noise_with_memory(c: &mut Criterion) {
    let mut group = c.benchmark_group("noise/memory_trajectory");
    configure_group(&mut group);

    for &n in &[12usize, 16] {
        let circuit = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseBuilder::new()
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::Depolarizing { p: 0.001 },
            )
            .after_gates_joint(
                prism_q::GateFilter::all().arity(2),
                prism_q::NoiseChannel::LeakageTransport { p: 0.1 },
            )
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::Leakage { p: 0.001 },
            )
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::Seepage { p: 0.05 },
            )
            .build(&circuit)
            .unwrap();
        group.bench_function(BenchmarkId::new("leakage", format!("{n}q_128")), |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 128, SEED)
                    .unwrap();
            });
        });
    }

    let n = 12;
    let circuit = non_clifford_noise_circuit(n, 4);
    let drift = prism_q::DriftDistribution::independent(vec![2.0e4; n])
        .with_neighbour_correlation((0..n - 1).map(|q| (q, q + 1)), 0.3);
    let noise = prism_q::NoiseBuilder::new()
        .schedule(prism_q::GateTimes::new(35e-9, 300e-9))
        .scheduled_idle(vec![(100e-6, 80e-6); n])
        .quasi_static_detuning(drift)
        .over_rotation_drift(prism_q::GateFilter::all().named("rz"), 0.01)
        .build(&circuit)
        .unwrap();
    bench_noisy_shots(
        &mut group,
        BenchmarkId::new("drift", format!("{n}q_1000")),
        BackendKind::Statevector,
        &circuit,
        &noise,
        1000,
        SEED,
    );

    group.finish();
}

fn bench_noisy_trajectory_and_spectral_dm(c: &mut Criterion) {
    let mut traj_group = c.benchmark_group("noisy_trajectory");
    configure_group(&mut traj_group);

    for &(n, shots) in &[(12usize, 256usize), (16, 256), (18, 256), (20, 64)] {
        let circuit = circuits::hardware_efficient_ansatz(n, 5, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 1e-3);
        let obs = vec![
            vec![prism_q::PauliTerm::z(0)],
            vec![prism_q::PauliTerm::z(0), prism_q::PauliTerm::z(1)],
            vec![prism_q::PauliTerm::x(0)],
        ];
        traj_group.bench_function(BenchmarkId::new("hea_expectation", n), |b| {
            b.iter(|| {
                black_box(
                    sim::simulate(&circuit)
                        .backend(BackendKind::Statevector)
                        .noise(&noise)
                        .seed(SEED)
                        .expectation_values_sampled(&obs, shots)
                        .unwrap(),
                )
            });
        });
    }

    for &n in &[16usize, 18] {
        let circuit = circuits::hardware_efficient_ansatz(n, 5, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 2e-2);
        let obs = vec![
            vec![prism_q::PauliTerm::z(0)],
            vec![prism_q::PauliTerm::z(0), prism_q::PauliTerm::z(1)],
        ];
        traj_group.bench_function(BenchmarkId::new("hea_expectation_highp", n), |b| {
            b.iter(|| {
                black_box(
                    sim::simulate(&circuit)
                        .backend(BackendKind::Statevector)
                        .noise(&noise)
                        .seed(SEED)
                        .expectation_values_sampled(&obs, 128)
                        .unwrap(),
                )
            });
        });

        let meas_circuit =
            with_terminal_measurements(circuits::hardware_efficient_ansatz(n, 3, SEED));
        let damp = prism_q::NoiseModel::with_amplitude_damping(&meas_circuit, 1e-3);
        traj_group.bench_function(BenchmarkId::new("hea_damping_shots", n), |b| {
            b.iter(|| {
                black_box(
                    run_shots_with_noise(BackendKind::Statevector, &meas_circuit, &damp, 128, SEED)
                        .unwrap(),
                )
            });
        });
    }
    traj_group.finish();

    let mut sdm_group = c.benchmark_group("spectral_dm");
    configure_group(&mut sdm_group);
    let opts = prism_q::engines::spectral_dm::SpectralDmOptions {
        max_rank: 16,
        eigen_cutoff: 1e-12,
        fuse_unitary_runs: true,
    };

    for &n in &[12usize, 14] {
        let circuit = circuits::hardware_efficient_ansatz(n, 3, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 5e-3);
        sdm_group.bench_function(BenchmarkId::new("hea_d3", n), |b| {
            b.iter(|| {
                let mut state =
                    prism_q::engines::spectral_dm::SpectralDmState::new(n, opts).unwrap();
                state.evolve(&circuit, Some(&noise)).unwrap();
                black_box(state.trace())
            });
        });
    }

    {
        let n = 16usize;
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 5e-3);
        sdm_group.bench_function(BenchmarkId::new("hea_d2_r16", n), |b| {
            b.iter(|| {
                let mut state =
                    prism_q::engines::spectral_dm::SpectralDmState::new(n, opts).unwrap();
                state.evolve(&circuit, Some(&noise)).unwrap();
                black_box(state.trace())
            });
        });
    }

    for &n in &[10usize, 12] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 5e-3);
        let params = prism_q::Parameters::all_rotations(&circuit);
        let ham = prism_q::PauliObservable::from_terms([
            (1.0, vec![prism_q::PauliTerm::z(0)]),
            (
                0.5,
                vec![prism_q::PauliTerm::z(0), prism_q::PauliTerm::z(1)],
            ),
        ])
        .unwrap();
        sdm_group.bench_function(BenchmarkId::new("gradient", n), |b| {
            b.iter(|| {
                black_box(
                    prism_q::engines::spectral_dm::run_spectral_dm_gradient(
                        &circuit,
                        Some(&noise),
                        &ham,
                        &params,
                        opts,
                    )
                    .unwrap(),
                )
            });
        });
    }
    sdm_group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_compiled_sampler(c);
    bench_noisy_sampling(c);
    bench_compiled_sampler_scale(c);
    bench_compiled_sampler_filtered(c);
    bench_noise_with_memory(c);
    bench_noisy_trajectory_and_spectral_dm(c);
}
