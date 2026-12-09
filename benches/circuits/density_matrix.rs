use super::common::{
    SEED, amplitude_damping_kraus, bench_noisy_shots, bench_run, bench_shots, configure_group,
    correlated_zz_kraus, h_conjugated_zz_kraus, non_clifford_noise_circuit, run_shots_with_noise,
    with_terminal_measurements,
};
use super::statevector::{HARDWARE_BASIS_REWRITES, hardware_basis_circuit};
use super::variational::binding_points;
use criterion::{BenchmarkId, Criterion};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::circuit::{Circuit, SmallVec};
use prism_q::gates::Gate;
use prism_q::{
    BackendKind, ClassicalCondition, Instruction, Parameters, PauliTerm, PreparedCircuit, circuits,
    sim,
};
use std::hint::black_box;

// The density-matrix half of the same question, at the width where its `2n`
// buffer clears the fusion floors.
fn bench_density_matrix_hardware_basis(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/hardware_basis");
    configure_group(&mut group);

    let base = circuits::random_circuit(12, 10, SEED);
    let run = |circ: &Circuit| {
        black_box(
            sim::simulate(circ)
                .backend(BackendKind::DensityMatrix)
                .seed(SEED)
                .run()
                .unwrap(),
        );
    };
    group.bench_with_input(BenchmarkId::new("cx", 12), &base, |b, circ| {
        b.iter(|| run(circ));
    });
    for (name, rewrite) in HARDWARE_BASIS_REWRITES {
        let circuit = hardware_basis_circuit(&base, name, rewrite);
        group.bench_with_input(BenchmarkId::new(name, 12), &circuit, |b, circ| {
            b.iter(|| run(circ));
        });
    }

    group.finish();
}

// ---- Density matrix (explicit backend, constructed directly) ----

fn run_dm_apply_only(circuit: &Circuit) {
    let mut backend = DensityMatrixBackend::new(42);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    black_box(backend.probabilities().unwrap());
}

fn bench_density_matrix_unitary_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/unitary_layers");
    configure_group(&mut group);

    for &n in &[4, 7, 8, 10, 12] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_dm_apply_only(circ);
            });
        });
    }

    group.finish();
}

/// The `Rzz` counterpart of `density_matrix/unitary_layers`: the denominator a
/// change to the `Rzz` sandwich has to move, against a circuit that also runs
/// `n` one-qubit rotations per layer.
///
/// Runs through `apply_instructions` like its sibling, so no fusion pass sees it
/// and the backend receives bare `Rzz`. `qaoa_circuit` emits `n - 1` `Rzz` and
/// `n` `Rx` per layer; depth 6 keeps the row's cost near `unitary_layers` at the
/// same width. Read this row by its absolute delta rather than its percentage:
/// the iteration builds a fresh backend, so a `4^n` allocation and first touch
/// sit in the denominator alongside the gates.
fn bench_density_matrix_rzz_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/rzz_layers");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let circuit = circuits::qaoa_circuit(n, 6, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_dm_apply_only(circ);
            });
        });
    }

    group.finish();
}

/// The same layers through the `Simulate` terminal, the entry point that runs
/// the fusion pipeline.
///
/// `density_matrix/rzz_layers` calls `apply_instructions` directly and receives
/// bare `Rzz` whatever the fusion floors say, so it cannot see a batching
/// change. This row is where a layer's commuting `Rzz` gates reach the backend
/// as one `BatchRzz`. The floors are gated on buffer width, which for this
/// backend is `2n`, so both widths here clear the diagonal batch floor.
fn bench_density_matrix_rzz_layers_fused(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/rzz_layers_fused");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let circuit = circuits::qaoa_circuit(n, 6, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .seed(SEED)
                        .run()
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

/// One bare `Rzz` sandwich in isolation, at target pairs either side of
/// `min(q0, q1) = 3`.
///
/// A full pass branches only on index bits, so it costs the same wherever the
/// targets sit. Half the sixteen entry classes carry a combined phase of 1, and
/// each class covers aligned runs of `2^min(q0, q1)` amplitudes, so a pass that
/// skips those classes saves memory traffic only where a skipped run spans whole
/// cache lines: from 3 at any 16-byte alignment, and at 2 only on a buffer that
/// starts on a line. The backend skips from 3. `adjacent` `(2, 3)` and
/// `q2_qtop` `(2, n - 1)` sit just below that floor and time the full pass,
/// `adjacent_q3` `(3, 4)` and `q3_qtop` `(3, n - 1)` are the same two shapes on
/// it, and `q0_qtop` `(0, n - 1)` is the far end, where no run fills a line.
fn bench_density_matrix_rzz_sandwich(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/rzz_sandwich");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let mut prepared = None;
        for &(q0, q1, label) in &[
            (2usize, 3usize, "adjacent"),
            (0, n - 1, "q0_qtop"),
            (2, n - 1, "q2_qtop"),
            (3, 4, "adjacent_q3"),
            (3, n - 1, "q3_qtop"),
        ] {
            let instruction = Instruction::Gate {
                gate: Gate::Rzz(0.7),
                targets: SmallVec::from_slice(&[q0, q1]),
            };
            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
                let backend = prepared.get_or_insert_with(|| dm_backend(n));
                b.iter(|| backend.apply(&instruction).unwrap());
            });
        }
    }

    group.finish();
}

/// The same layers through the `Simulate` terminal, the only density-matrix
/// entry point that runs `fuse_circuit`.
///
/// `density_matrix/unitary_layers` calls `apply_instructions` directly and so
/// never reaches the fusion pipeline whatever `supports_fused_gates` returns.
/// Widths bracket the fusion constants: 8 is below `MIN_QUBITS_FOR_FUSION` and
/// fuses nothing, which makes it the in-group control; 10 admits one-qubit
/// fusion only; 12 adds the two-qubit and tiled passes.
fn bench_density_matrix_fused_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/fused_layers");
    configure_group(&mut group);

    for &n in &[8, 10, 12] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .seed(SEED)
                        .run()
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

/// `run` on a held [`PreparedCircuit`] on the density matrix, alternating two
/// bindings so each iteration replays the fusion plan with new angles.
///
/// The sibling of `density_matrix/rzz_layers_fused`, which fuses the same
/// circuit through `simulate`. Widths 6 and 8 sit below the statevector fusion
/// floors at the circuit width but clear them at the `2n` buffer width.
fn bench_density_matrix_prepared(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/prepared");
    configure_group(&mut group);

    for &n in &[6, 8, 10, 12] {
        let template = circuits::qaoa_circuit(n, 6, SEED);
        let params = Parameters::all_rotations(&template);
        let points = binding_points(&params, 2);
        group.bench_function(BenchmarkId::new("qaoa", n), |b| {
            let mut prepared = PreparedCircuit::with_backend(
                template.clone(),
                params.clone(),
                BackendKind::DensityMatrix,
            )
            .unwrap();
            let mut k = 0;
            b.iter(|| {
                k ^= 1;
                black_box(prepared.run(&points[k], SEED).unwrap())
            });
        });
    }

    group.finish();
}

/// The two noisy-sampling routes over the same circuit and noise model, swept
/// over width and shot count.
///
/// One exact density-matrix evolution answers any shot count, so the exact
/// route is near flat in shots and grows as `4^n`; the trajectory route
/// re-simulates per shot, so it is linear in shots and grows as `2^n`. Two
/// shot counts per width give both the intercept and the slope, which is what
/// a routing rule keyed on width alone cannot have.
fn bench_density_matrix_exact_vs_trajectory(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/exact_vs_trajectory");
    configure_group(&mut group);

    for &n in &[8usize, 10, 12] {
        let circuit = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        for &shots in &[256usize, 4096] {
            for (label, kind) in [
                ("exact", BackendKind::DensityMatrix),
                ("trajectory", BackendKind::Statevector),
            ] {
                bench_noisy_shots(
                    &mut group,
                    BenchmarkId::new(label, format!("{n}q_{shots}")),
                    kind.clone(),
                    &circuit,
                    &noise,
                    shots,
                    SEED,
                );
            }
        }
    }

    group.finish();
}

/// Exact noisy evolution on circuit and noise shapes whose two-qubit gates
/// have cheap native kernels (CX chains, controlled phases) or whose noise
/// skips the two-qubit gates, from widths where the buffer sits in cache to
/// the first past an 8 MB last-level cache.
///
/// The `transmon` rows lower the transmon calibration preset: relaxation on
/// every target plus pair depolarizing after each CX. `transmon_scheduled`
/// adds the preset's scheduled idling, which puts relaxation on every qubit a
/// layer leaves idle; the CX chain serializes, so it runs one layer of the
/// circuit where `transmon` runs two to keep both rows near the same cost.
fn bench_density_matrix_exact_noise(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/exact_noise");
    configure_group(&mut group);

    let ghz_chain = |n: usize| {
        let mut circuit = Circuit::new(n, 0);
        for _ in 0..3 {
            circuit.add_gate(Gate::H, &[0]);
            for q in 0..n - 1 {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        with_terminal_measurements(circuit)
    };
    let gate_qft = |n: usize| {
        let mut circuit = Circuit::new(n, 0);
        for i in 0..n {
            circuit.add_gate(Gate::H, &[i]);
            for j in i + 1..n {
                let theta = std::f64::consts::PI / (1u64 << (j - i)) as f64;
                circuit.add_gate(Gate::cphase(theta), &[j, i]);
            }
        }
        with_terminal_measurements(circuit)
    };
    let one_qubit_noise = |circuit: &Circuit| {
        let mut noise = prism_q::NoiseModel::uniform_depolarizing(circuit, 0.001);
        for (inst, events) in circuit.instructions.iter().zip(&mut noise.after_gate) {
            if matches!(inst, Instruction::Gate { targets, .. } if targets.len() > 1) {
                events.clear();
            }
        }
        noise
    };

    let mut rows = Vec::new();
    for n in [6, 8, 9, 10] {
        let ghz = ghz_chain(n);
        let qft = gate_qft(n);
        let random = non_clifford_noise_circuit(n, 4);
        let ghz_noise = prism_q::NoiseModel::uniform_depolarizing(&ghz, 0.001);
        let qft_noise = prism_q::NoiseModel::uniform_depolarizing(&qft, 0.001);
        let random_noise = one_qubit_noise(&random);
        rows.push(("ghz_depolarizing", n, ghz, ghz_noise));
        rows.push(("qft_depolarizing", n, qft, qft_noise));
        rows.push(("random_1q_noise", n, random, random_noise));
    }
    for n in [4, 7] {
        let random = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&random, 0.001);
        rows.push(("random_depolarizing", n, random, noise));
    }
    for n in [9, 10] {
        let transmon = prism_q::sim::calibration::presets::superconducting_transmon(n);
        let circuit = non_clifford_noise_circuit(n, 2);
        let noise = transmon.to_noise_model(&circuit).unwrap();
        rows.push(("transmon", n, circuit, noise));
        let circuit = non_clifford_noise_circuit(n, 1);
        let noise = transmon.to_scheduled_noise_model(&circuit).unwrap();
        rows.push(("transmon_scheduled", n, circuit, noise));
    }

    for (label, n, circuit, noise) in &rows {
        group.bench_function(BenchmarkId::new(*label, n), |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::DensityMatrix, circuit, noise, 256, SEED)
                    .unwrap();
            });
        });
    }

    group.finish();
}

/// The noiseless exact-mixture free function, which evolves the density
/// matrix itself rather than through `Simulate`: one-qubit X and Y
/// expectations on the `density_matrix/fused_layers` circuit family at four
/// layers.
fn bench_density_matrix_exact_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/exact_expectation");
    configure_group(&mut group);

    for n in [8, 10] {
        let circuit = circuits::random_circuit(n, 4, SEED);
        let observables: Vec<Vec<PauliTerm>> = (0..n)
            .flat_map(|q| [vec![PauliTerm::x(q)], vec![PauliTerm::y(q)]])
            .collect();
        group.bench_function(BenchmarkId::new("noiseless", n), |b| {
            b.iter(|| {
                black_box(
                    prism_q::density_matrix_expectation_values(&circuit, &observables, None, SEED)
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

/// Kraus set for symmetric one-qubit depolarizing at rate `p`.
fn depolarizing_kraus(p: f64) -> Vec<[[Complex64; 2]; 2]> {
    let c = |re: f64| Complex64::new(re, 0.0);
    let zero = c(0.0);
    let w = c((p / 3.0).sqrt());
    let iw = Complex64::new(0.0, (p / 3.0).sqrt());
    vec![
        [[c((1.0 - p).sqrt()), zero], [zero, c((1.0 - p).sqrt())]],
        [[zero, w], [w, zero]],
        [[zero, -iw], [iw, zero]],
        [[w, zero], [zero, -w]],
    ]
}

pub(super) fn correlated_zz_channel(p: f64) -> prism_q::NoiseChannel {
    prism_q::NoiseChannel::Kraus2q {
        kraus: correlated_zz_kraus(p),
    }
}

fn dm_backend(n: usize) -> DensityMatrixBackend {
    let circuit = circuits::random_circuit(n, 2, SEED);
    let mut backend = DensityMatrixBackend::new(42);
    backend.init(n, 1).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    backend
}

/// Channel, measurement, and diagnostic sweeps over the `4^n` buffer.
///
/// The channel mix is amplitude damping and symmetric depolarizing through
/// `apply_1q_kraus`, plus symmetric two-qubit depolarizing. Measure and reset
/// run at qubit 0 and at the top qubit, the two ends of the `2^(qubit+n)` row
/// stride. Widths stop at 12: `4^14` is 4.3 GB per buffer, too large to iterate.
fn bench_density_matrix_noisy_channels(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/noisy_channels");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let amp_damp = amplitude_damping_kraus(0.05);
        group.bench_with_input(BenchmarkId::new("kraus_amp_damp", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_1q_kraus(0, &amp_damp));
        });

        let depol = depolarizing_kraus(0.02);
        group.bench_with_input(BenchmarkId::new("kraus_depolarizing", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_1q_kraus(n - 1, &depol));
        });

        group.bench_with_input(BenchmarkId::new("depolarizing_2q", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_depolarizing(0, n - 1, 0.02));
        });

        // The general two-qubit channel: every set compiles to one 16x16
        // superoperator, and at these widths the compile is under 0.01% of the
        // row, so each row reads its sweep and not the operator count. The zz
        // pair compiles to a diagonal superoperator and takes the contiguous
        // one-multiply pass; the three pairs pin its position independence.
        let zz = correlated_zz_kraus(0.02);
        group.bench_with_input(BenchmarkId::new("kraus_2q_q0_qtop", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(0, n - 1, &zz));
        });
        group.bench_with_input(BenchmarkId::new("kraus_2q_adjacent", n), &n, |b, &_n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(2, 3, &zz));
        });
        group.bench_with_input(BenchmarkId::new("kraus_2q_mid", n), &n, |b, &_n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(1, 2, &zz));
        });

        // The same channel with off-diagonal structure, which fills the
        // superoperator and holds the dense sweep: `(2, 3)` reads its
        // four-block step and `(0, n-1)` the one-block fallback, where a
        // two-block step once measured +0.2% and +1.9% against one and was
        // dropped. The sweep's cost is data-independent, so these compare
        // directly against the zz rows at the same pairs.
        let hzz = h_conjugated_zz_kraus(0.02);
        group.bench_with_input(BenchmarkId::new("kraus_2q_dense", n), &n, |b, &_n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(2, 3, &hzz));
        });
        group.bench_with_input(BenchmarkId::new("kraus_2q_dense_q0", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(0, n - 1, &hzz));
        });

        // A `Fused2q` that no `Multi2q` batch absorbs, which is what fusion
        // emits for an isolated two-qubit run. It takes the bra register
        // through `conjugate_gate`; without that arm it costs two extra
        // full-buffer conjugations, and no circuit row reaches it because the
        // brick layers in `random_circuit` batch every run.
        let mut prepared = None;
        group.bench_with_input(BenchmarkId::new("fused_2q_gate", n), &n, |b, &n| {
            let backend = prepared.get_or_insert_with(|| dm_backend(n));
            let fused = Instruction::Gate {
                gate: Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())),
                targets: SmallVec::from_slice(&[0, 1]),
            };
            b.iter(|| backend.apply(&fused).unwrap());
        });

        for &(qubit, label) in &[(0usize, "measure_q0"), (n - 1, "measure_qtop")] {
            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
                let mut backend = dm_backend(n);
                let measure = Instruction::Measure {
                    qubit,
                    classical_bit: 0,
                };
                b.iter(|| backend.apply(&measure).unwrap());
            });
        }

        for &(qubit, label) in &[(0usize, "reset_q0"), (n - 1, "reset_qtop")] {
            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
                let mut backend = dm_backend(n);
                b.iter(|| backend.reset(qubit).unwrap());
            });
        }

        let mut prepared = None;
        group.bench_with_input(BenchmarkId::new("purity", n), &n, |b, &n| {
            let backend = prepared.get_or_insert_with(|| dm_backend(n));
            b.iter(|| black_box(backend.purity()));
        });
    }

    let hea8 = circuits::hardware_efficient_ansatz(8, 3, SEED);
    let hea8_noise = prism_q::NoiseBuilder::new()
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::Depolarizing { p: 1e-3 },
        )
        .after_gates_joint(
            prism_q::GateFilter::all().named("cx"),
            prism_q::NoiseChannel::TwoQubitDepolarizing { p: 1e-2 },
        )
        .build(&hea8)
        .unwrap();
    group.bench_function(BenchmarkId::new("noisy_hea_depol", 8), |b| {
        b.iter(|| {
            black_box(
                prism_q::simulate(&hea8)
                    .backend(BackendKind::DensityMatrix)
                    .noise(&hea8_noise)
                    .seed(SEED)
                    .run()
                    .unwrap(),
            );
        });
    });

    group.finish();
}

/// The exact noisy route, reachable through `Simulate` since the noise model
/// reached this backend. One mixed-state evolution then a draw per shot, so the
/// row tracks the `4^n` sweep count and is nearly flat in the shot count.
fn bench_density_matrix_noisy_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/noisy_shots");
    configure_group(&mut group);

    for &n in &[8, 10] {
        let mut circuit = circuits::random_circuit(n, 4, SEED);
        circuit.measure_all();
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::DensityMatrix, &circuit, &noise, 1024, SEED)
                    .unwrap();
            });
        });
    }

    group.finish();
}

/// The per-shot density-matrix route: a mid-circuit measurement feeding a
/// conditional keeps the shot loop off the terminal-probabilities shortcut,
/// so every shot replays the circuit the shot path fused (or did not).
fn bench_density_matrix_shots_fused(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/shots_fused");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let mut circuit = circuits::random_circuit(n, 4, SEED);
        circuit.num_classical_bits = n;
        let middle = circuit.instructions.len() / 2;
        circuit.instructions.insert(
            middle,
            Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(0),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[1]),
            },
        );
        circuit.instructions.insert(
            middle,
            Instruction::Measure {
                qubit: 0,
                classical_bit: 0,
            },
        );
        circuit.measure_all();
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::DensityMatrix,
            &circuit,
            2,
            SEED,
        );
    }

    group.finish();
}

/// Neutrality row:an untouched statevector row re-run under a density-matrix
/// group name. The density-matrix backend shares no kernels with the
/// statevector path, so this must stay within the 5% regression gate.
fn bench_density_matrix_neutrality(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/neutrality");
    configure_group(&mut group);

    let circuit = circuits::qft_circuit(22);
    bench_run(
        &mut group,
        BenchmarkId::from_parameter(22),
        BackendKind::Statevector,
        &circuit,
        42,
    );

    group.finish();
}

fn bench_density_matrix_native_conjugate(c: &mut Criterion) {
    use prism_q::PauliAxis;

    let mut group = c.benchmark_group("density_matrix/native_conj");
    configure_group(&mut group);

    let n = 11usize;
    let mut pauli_circuit = Circuit::new(n, 0);
    for q in 0..n {
        pauli_circuit.add_gate(Gate::H, &[q]);
    }
    let patterns = [
        [PauliAxis::X, PauliAxis::X, PauliAxis::Z],
        [PauliAxis::Y, PauliAxis::Z, PauliAxis::Z],
        [PauliAxis::X, PauliAxis::Y, PauliAxis::X],
        [PauliAxis::Y, PauliAxis::Y, PauliAxis::Z],
    ];
    for step in 0..8 {
        let a = step % (n - 2);
        let axes = patterns[step % patterns.len()];
        let theta = 0.23 + 0.11 * step as f64;
        let factors = [
            PauliTerm::new(a, axes[0]),
            PauliTerm::new(a + 1, axes[1]),
            PauliTerm::new(a + 2, axes[2]),
        ];
        pauli_circuit.add_pauli_rotation(theta, &factors);
    }
    group.bench_with_input(
        BenchmarkId::new("pauli_rot", n),
        &pauli_circuit,
        |b, circ| {
            b.iter(|| run_dm_apply_only(circ));
        },
    );

    let mut qft_circuit = Circuit::new(n, 0);
    for q in 0..n {
        qft_circuit.add_gate(Gate::Ry(0.19 * (q + 1) as f64), &[q]);
    }
    let targets: Vec<usize> = (0..n).collect();
    qft_circuit.add_gate(
        Gate::QftBlock {
            start: 0,
            num: n as u8,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &targets,
    );
    group.bench_with_input(BenchmarkId::new("qft_block", n), &qft_circuit, |b, circ| {
        b.iter(|| run_dm_apply_only(circ));
    });

    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_density_matrix_hardware_basis(c);
    bench_density_matrix_unitary_layers(c);
    bench_density_matrix_rzz_layers(c);
    bench_density_matrix_rzz_layers_fused(c);
    bench_density_matrix_rzz_sandwich(c);
    bench_density_matrix_fused_layers(c);
    bench_density_matrix_prepared(c);
    bench_density_matrix_exact_vs_trajectory(c);
    bench_density_matrix_exact_noise(c);
    bench_density_matrix_exact_expectation(c);
    bench_density_matrix_noisy_channels(c);
    bench_density_matrix_noisy_shots(c);
    bench_density_matrix_shots_fused(c);
    bench_density_matrix_neutrality(c);
    bench_density_matrix_native_conjugate(c);
}
