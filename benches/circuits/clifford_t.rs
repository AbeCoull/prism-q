use super::common::fixtures::{
    clifford_t_expectation_observables, clifford_t_layers_mid_circuit, distinct_t_layers,
    guarded_s_mid_circuit, local_clifford_t_layers, random_clifford_t_layers,
    random_t_insertion_circuit, scrambled_clifford_t_circuit,
    stabilizer_rank_mid_circuit_shot_circuit,
};
use super::common::{
    PAULI_PATH_EPSILON, PAULI_PATH_MAX_TERMS, PAULI_PATH_NOISE, SEED, bench_run, bench_shots,
    configure_group, run_shots_with, run_shots_with_noise, trotter_heisenberg_16q,
    trotter_jordan_wigner_16q, with_terminal_measurements,
};
use super::high_qubit_sizes;
use criterion::{BenchmarkId, Criterion};
use prism_q::circuit::Circuit;
use prism_q::{BackendKind, Gate, PauliTerm, circuits, sim};
use std::collections::HashMap;
use std::hint::black_box;

// ---- Pauli path engine ----

/// Shot count the crossover group's trajectory arm draws. The construction below refuses a
/// width whose reported discarded mass exceeds this arm's own standard error, so the two
/// arms are compared at equal target error rather than at equal effort.
const PAULI_PATH_SHOTS: usize = 1000;

/// Mean of `(-1)^bit0` over noisy shots, the trajectory estimate of `Z` on qubit
/// 0.
fn trajectory_single_z(circuit: &Circuit, noise: &prism_q::NoiseModel, shots: usize) -> f64 {
    let result =
        run_shots_with_noise(BackendKind::Statevector, circuit, noise, shots, SEED).unwrap();
    let total: f64 = result
        .shots
        .iter()
        .map(|bits| if bits[0] { -1.0 } else { 1.0 })
        .sum();
    total / shots as f64
}

// The Pauli path engine against the route a caller takes today.
//
// Both arms answer the same number, `Z` on qubit 0 of a two-layer
// hardware-efficient ansatz under 1% depolarizing: the path arm propagates the
// observable back through the channels, the trajectory arm averages measured bits
// over 1000 noisy shots, and the density matrix evaluates the mixture exactly at
// the one width that fits it. The trajectory arm stops at 16 qubits because each
// sample runs 1000 full statevector evolutions and 20 costs about 140 seconds a
// sample; the path arm continues to 100, which is the crossover this group exists
// to locate.
fn bench_pauli_path_noisy_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("pauli_path/noisy_expectation");
    configure_group(&mut group);

    for &n in &[20usize, 30, 50, 100] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, PAULI_PATH_NOISE);
        let observables = vec![vec![PauliTerm::z(0)]];
        let probe = prism_q::engines::unified_pauli::run_pauli_path_observable(
            &circuit,
            &noise,
            &observables[0],
            PAULI_PATH_EPSILON,
            PAULI_PATH_MAX_TERMS,
        )
        .unwrap();
        let shot_error = 1.0 / (PAULI_PATH_SHOTS as f64).sqrt();
        assert!(
            probe.total_discarded <= shot_error,
            "at {n} qubits the path arm discarded {} against a {shot_error} shot error, so the \
             two arms are not at equal target error",
            probe.total_discarded
        );
        group.bench_with_input(BenchmarkId::new("path", n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    sim::simulate(&circuit)
                        .backend(BackendKind::PauliPath {
                            epsilon: PAULI_PATH_EPSILON,
                            max_terms: PAULI_PATH_MAX_TERMS,
                        })
                        .noise(&noise)
                        .seed(SEED)
                        .expectation_values(&observables)
                        .unwrap(),
                );
            });
        });
    }

    for &n in &[12usize, 16] {
        let circuit = with_terminal_measurements(circuits::hardware_efficient_ansatz(n, 2, SEED));
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, PAULI_PATH_NOISE);
        group.bench_with_input(BenchmarkId::new("trajectory", n), &n, |b, _| {
            b.iter(|| {
                black_box(trajectory_single_z(&circuit, &noise, PAULI_PATH_SHOTS));
            });
        });
    }

    let n = 12;
    let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
    let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, PAULI_PATH_NOISE);
    let observables = vec![vec![PauliTerm::z(0)]];
    group.bench_with_input(BenchmarkId::new("density_matrix", n), &n, |b, _| {
        b.iter(|| {
            black_box(
                sim::simulate(&circuit)
                    .backend(BackendKind::DensityMatrix)
                    .noise(&noise)
                    .seed(SEED)
                    .expectation_values(&observables)
                    .unwrap(),
            );
        });
    });

    group.finish();
}

fn stabilizer_rank_terminal_shot_circuit(n_qubits: usize, t_count: usize, seed: u64) -> Circuit {
    let mut circuit = random_t_insertion_circuit(n_qubits, t_count, seed);
    let measured = n_qubits.min(4);
    circuit.num_classical_bits = measured;
    for q in 0..measured {
        circuit.add_measure(q, q);
    }
    circuit
}

fn add_stabilizer_rank_shot_case(
    group: &mut criterion::BenchmarkGroup<criterion::measurement::WallTime>,
    n_qubits: usize,
    t_count: usize,
    shot_count: usize,
) {
    let branch_count = 1usize << t_count;
    let terminal = stabilizer_rank_terminal_shot_circuit(n_qubits, t_count, SEED);
    let id = format!("{n_qubits}q_chi{branch_count}_{shot_count}shots");
    group.bench_function(BenchmarkId::new("shots_terminal", &id), |b| {
        b.iter(|| {
            run_shots_with(
                BackendKind::StabilizerRank,
                black_box(&terminal),
                black_box(shot_count),
                SEED,
            )
            .unwrap();
        });
    });

    let mid = stabilizer_rank_mid_circuit_shot_circuit(n_qubits, t_count, SEED);
    group.bench_function(BenchmarkId::new("shots_mid_circuit", &id), |b| {
        b.iter(|| {
            run_shots_with(
                BackendKind::StabilizerRank,
                black_box(&mid),
                black_box(shot_count),
                SEED,
            )
            .unwrap();
        });
    });
}

fn bench_clifford_t(c: &mut Criterion) {
    let mut group = c.benchmark_group("clifford_t");
    configure_group(&mut group);

    let n = 10;
    for &t in &[1, 2, 4, 8, 12] {
        let circuit = random_t_insertion_circuit(n, t, SEED);

        group.bench_function(BenchmarkId::new("spd", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                prism_q::run_spd(&circuit, 0.0, 0).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("spp_10k", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                prism_q::run_spp(&circuit, 10_000, 42).unwrap();
            });
        });

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", format!("{n}q_{t}t")),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    for &n in &[5, 15, 20] {
        let circuit = random_t_insertion_circuit(n, 4, SEED);

        group.bench_function(BenchmarkId::new("spd", format!("{n}q_4t")), |b| {
            b.iter(|| {
                prism_q::run_spd(&circuit, 0.0, 0).unwrap();
            });
        });

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", format!("{n}q_4t")),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    group.finish();
}

fn bench_stabilizer_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer_rank");
    configure_group(&mut group);

    let n = 10;
    for &t in &[2, 4, 8, 12] {
        let circuit = random_t_insertion_circuit(n, t, SEED);
        group.bench_function(BenchmarkId::new("stab_rank", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                prism_q::run_stabilizer_rank(&circuit, 42).unwrap();
            });
        });
    }

    for &t in &[2, 4, 8, 12] {
        let circuit = scrambled_clifford_t_circuit(n, t, SEED);
        group.bench_function(
            BenchmarkId::new("stab_rank_scrambled", format!("{n}q_{t}t")),
            |b| {
                b.iter(|| {
                    prism_q::run_stabilizer_rank(&circuit, 42).unwrap();
                });
            },
        );
    }

    for &t in &[22, 24] {
        let circuit = scrambled_clifford_t_circuit(24, t, SEED);
        group.bench_function(
            BenchmarkId::new("stab_rank_scrambled", format!("24q_{t}t")),
            |b| {
                b.iter(|| {
                    prism_q::run_stabilizer_rank(&circuit, 42).unwrap();
                });
            },
        );
    }
    let circuit = scrambled_clifford_t_circuit(24, 24, SEED);
    bench_run(
        &mut group,
        BenchmarkId::new("statevector_probs", "24q_24t"),
        BackendKind::Statevector,
        &circuit,
        42,
    );

    // Approximate mode: higher T-counts with bounded terms
    for &t in &[16, 20] {
        let circuit = random_t_insertion_circuit(n, t, SEED);
        let id = format!("{n}q_{t}t");

        group.bench_function(BenchmarkId::new("approx_256", &id), |b| {
            b.iter(|| {
                prism_q::sim::stabilizer_rank::run_stabilizer_rank_approx(&circuit, 256, 42)
                    .unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("approx_1024", &id), |b| {
            b.iter(|| {
                prism_q::sim::stabilizer_rank::run_stabilizer_rank_approx(&circuit, 1024, 42)
                    .unwrap();
            });
        });
    }

    let shot_count = 64;
    for &n in &[32, 64, 128] {
        for &t in &[1, 2, 3, 4] {
            add_stabilizer_rank_shot_case(&mut group, n, t, shot_count);
        }
    }
    add_stabilizer_rank_shot_case(&mut group, 1000, 1, shot_count);

    let t = 4;
    for &n in &[32, 64] {
        let mut terminal = scrambled_clifford_t_circuit(n, t, SEED);
        terminal.num_classical_bits = 4;
        for q in 0..4 {
            terminal.add_measure(q, q);
        }
        let id = format!("{n}q_chi{}_{shot_count}shots", 1usize << t);
        group.bench_function(BenchmarkId::new("shots_terminal_scrambled", &id), |b| {
            b.iter(|| {
                run_shots_with(
                    BackendKind::StabilizerRank,
                    black_box(&terminal),
                    black_box(shot_count),
                    SEED,
                )
                .unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_clifford_t_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_t_shots");
    configure_group(&mut group);

    for &n in &[16, 20, 24] {
        let circuit = random_clifford_t_layers(n, 10, 10, SEED);
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(format!("{n}q_t10")),
            BackendKind::Auto,
            &circuit,
            1024,
            SEED,
        );
    }

    group.finish();
}

/// `Auto` expectation values and marginals on unitary Clifford+T circuits, the routes the
/// product-gauge register takes part by part. The 30, 32 and 64 qubit rows pass the
/// register's width cap of 20 and the statevector cap; `layers_24q_t24` fits both. Eight
/// two-local observables of mixed axes per expectation row. Routes pinned in
/// `tests/integration/bench_fixture_routing.rs`.
fn bench_auto_clifford_t_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_t_expectation");
    configure_group(&mut group);

    let rows: Vec<(&str, Circuit)> = vec![
        ("layers_30q_t40", random_clifford_t_layers(30, 10, 40, SEED)),
        ("layers_32q_t40", random_clifford_t_layers(32, 10, 40, SEED)),
        (
            "local_layers_64q_t40",
            local_clifford_t_layers(64, 10, 40, SEED),
        ),
        ("layers_24q_t24", random_clifford_t_layers(24, 10, 24, SEED)),
    ];
    for (name, circuit) in rows {
        let circuit = circuit.without_measurements();
        let observables = clifford_t_expectation_observables(circuit.num_qubits);
        group.bench_with_input(
            BenchmarkId::new("expectation", name),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(BackendKind::Auto)
                            .seed(42)
                            .expectation_values(&observables)
                            .unwrap(),
                    )
                });
            },
        );
    }
    let circuit = random_clifford_t_layers(24, 10, 24, SEED).without_measurements();
    group.bench_with_input(
        BenchmarkId::new("marginals", "layers_24q_t24"),
        &circuit,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Auto)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        },
    );
    group.finish();
}

/// Clifford+T shots priced on each engine that can take them: the Clifford register
/// (`register`), the dense statevector (`statevector`), what `Auto` picks (`auto`), and,
/// for circuits with a mid-circuit measurement, the stabilizer-rank branches (`rank_mid`)
/// against the statevector walk (`statevector_mid`) and what `Auto` picks (`auto_mid`).
/// Routes pinned in
/// `tests/integration/bench_fixture_routing.rs`.
fn bench_auto_clifford_t_price(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_t_price");
    configure_group(&mut group);

    let mut shots_row = |arm: &str, id: String, kind: BackendKind, circuit: Circuit, shots| {
        bench_shots(
            &mut group,
            BenchmarkId::new(arm, id),
            kind.clone(),
            &circuit,
            shots,
            SEED,
        );
    };
    let layers = |n, t| random_clifford_t_layers(n, 10, t, SEED);
    let scrambled = |n, t| {
        let mut circuit = scrambled_clifford_t_circuit(n, t, SEED);
        circuit.measure_all();
        circuit
    };
    let rank = BackendKind::StabilizerRank;
    let dense = BackendKind::Statevector;
    let high: Vec<usize> = high_qubit_sizes()
        .into_iter()
        .filter(|&n| n == 28)
        .collect();

    for (n, t) in [
        (26, 24),
        (28, 24),
        (30, 24),
        (32, 24),
        (26, 10),
        (26, 20),
        (20, 40),
    ] {
        shots_row(
            "register",
            format!("layers_{n}q_t{t}"),
            rank.clone(),
            layers(n, t),
            1024,
        );
    }
    for (n, t) in [
        (26, 16),
        (26, 18),
        (26, 20),
        (20, 20),
        (22, 20),
        (32, 20),
        (32, 24),
        (32, 28),
        (32, 30),
    ] {
        let id = format!("scrambled_{n}q_t{t}");
        shots_row("register", id, rank.clone(), scrambled(n, t), 1024);
    }
    let mut onelayer = random_t_insertion_circuit(20, 80, SEED);
    onelayer.measure_all();
    for (arm, kind) in [
        ("register", rank.clone()),
        ("factored", BackendKind::Factored),
        ("auto", BackendKind::Auto),
    ] {
        shots_row(arm, "onelayer_20q_t80".into(), kind, onelayer.clone(), 1024);
    }
    for (arm, kind) in [
        ("register", rank.clone()),
        ("statevector", dense.clone()),
        ("auto", BackendKind::Auto),
    ] {
        let circuit = distinct_t_layers(17, 10, 16, SEED);
        shots_row(arm, "distinct_17q_t16".into(), kind, circuit, 1024);
    }

    let layer_widths = [22, 24, 26].into_iter().chain(high.iter().copied());
    for n in layer_widths {
        for (arm, kind) in [("statevector", dense.clone()), ("auto", BackendKind::Auto)] {
            shots_row(arm, format!("layers_{n}q_t24"), kind, layers(n, 24), 1024);
        }
    }
    for (n, t) in [(20, 20), (22, 20), (24, 20), (28, 26)] {
        let id = format!("scrambled_{n}q_t{t}");
        shots_row("statevector", id, dense.clone(), scrambled(n, t), 1024);
    }
    for (n, t) in [(22, 20), (26, 30)] {
        let id = format!("scrambled_{n}q_t{t}");
        shots_row("auto", id, BackendKind::Auto, scrambled(n, t), 1024);
    }
    for (arm, kind) in [("statevector", dense.clone()), ("auto", BackendKind::Auto)] {
        shots_row(arm, "layers_20q_t40".into(), kind, layers(20, 40), 1024);
    }
    shots_row(
        "auto",
        "local_layers_72q_d20_t72".into(),
        BackendKind::Auto,
        local_clifford_t_layers(72, 20, 72, SEED),
        1024,
    );

    for (t, shots) in [(6, 16), (8, 4)] {
        for n in [26, 32] {
            let id = format!("mid_{n}q_t{t}_{shots}shots");
            let circuit = stabilizer_rank_mid_circuit_shot_circuit(n, t, SEED);
            shots_row("rank_mid", id, rank.clone(), circuit, shots);
        }
    }
    for n in [22, 24, 26] {
        let circuit = clifford_t_layers_mid_circuit(n, 10, 8, SEED);
        for (arm, kind) in [
            ("statevector_mid", dense.clone()),
            ("auto_mid", BackendKind::Auto),
        ] {
            shots_row(arm, format!("layers_{n}q_t8"), kind, circuit.clone(), 64);
        }
    }
    for n in [26, 32] {
        let id = format!("mid_{n}q_t6_16shots");
        let circuit = stabilizer_rank_mid_circuit_shot_circuit(n, 6, SEED);
        shots_row("auto_mid", id, BackendKind::Auto, circuit, 16);
    }
    for n in [24, 32] {
        for t in [6, 8] {
            let circuit = guarded_s_mid_circuit(n, t, SEED);
            let id = format!("guarded_s_{n}q_t{t}");
            shots_row("auto_mid", id, BackendKind::Auto, circuit, 4);
        }
    }

    group.finish();
}

fn bench_spp(c: &mut Criterion) {
    let mut group = c.benchmark_group("spp");
    configure_group(&mut group);

    let num_samples = 10_000;

    for &n in &[20, 50, 100] {
        let circuit = random_t_insertion_circuit(n, 8, SEED);
        let id = format!("{n}q_8t");

        group.bench_function(BenchmarkId::new("spp_10k", &id), |b| {
            b.iter(|| {
                prism_q::engines::unified_pauli::run_spp(&circuit, num_samples, 42).unwrap();
            });
        });
    }

    let circuit_100t = random_t_insertion_circuit(20, 100, SEED);
    group.bench_function(BenchmarkId::new("spp_10k", "20q_100t"), |b| {
        b.iter(|| {
            prism_q::engines::unified_pauli::run_spp(&circuit_100t, num_samples, 42).unwrap();
        });
    });

    let circuit_1000t = random_t_insertion_circuit(50, 1000, SEED);
    group.bench_function(BenchmarkId::new("spp_10k", "50q_1000t"), |b| {
        b.iter(|| {
            prism_q::engines::unified_pauli::run_spp(&circuit_1000t, num_samples, 42).unwrap();
        });
    });

    // `PauliRot` strings: weight 2 on the Heisenberg chain, 2 to 16 on the
    // Jordan-Wigner step.
    let heisenberg = trotter_heisenberg_16q();
    let jordan_wigner = trotter_jordan_wigner_16q();
    for (name, circuit) in [
        ("heisenberg_16q", &heisenberg),
        ("jw_trotter_16q", &jordan_wigner),
    ] {
        group.bench_function(BenchmarkId::new("spp_10k", name), |b| {
            b.iter(|| {
                prism_q::engines::unified_pauli::run_spp(circuit, num_samples, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_coalesce_baseline(c: &mut Criterion) {
    let mut group = c.benchmark_group("coalesce_baseline");
    configure_group(&mut group);

    let num_samples = 10_000;

    for &(n, depth, t_frac, label) in &[
        (10, 20, 0.05, "10q_d20_t5pct"),
        (10, 50, 0.05, "10q_d50_t5pct"),
        (20, 20, 0.05, "20q_d20_t5pct"),
        (50, 20, 0.05, "50q_d20_t5pct"),
        (100, 10, 0.05, "100q_d10_t5pct"),
    ] {
        let circuit = circuits::clifford_t_circuit(n, depth, t_frac, SEED);

        group.bench_function(BenchmarkId::new("spp_10k", label), |b| {
            b.iter(|| {
                prism_q::engines::unified_pauli::run_spp(&circuit, num_samples, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn fastnorm_irreducible_circuit(n: usize, k: usize, excess: usize) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    for q in 0..k {
        circuit.add_gate(prism_q::Gate::H, &[q]);
        circuit.add_gate(prism_q::Gate::T, &[q]);
        circuit.add_gate(prism_q::Gate::H, &[q]);
    }
    for q in 1..k {
        circuit.add_gate(prism_q::Gate::Cx, &[q, 0]);
    }
    for e in 0..excess {
        let target = e % k;
        circuit.add_gate(prism_q::Gate::T, &[target]);
        circuit.add_gate(prism_q::Gate::H, &[target]);
        circuit.add_gate(prism_q::Gate::Cx, &[target, (target + 1) % k]);
        circuit.add_gate(prism_q::Gate::H, &[(target + 1) % k]);
    }
    for q in k..n {
        circuit.add_gate(prism_q::Gate::H, &[q]);
        circuit.add_gate(prism_q::Gate::Cx, &[q - 1, q]);
    }
    circuit.measure_all();
    circuit
}

fn bench_fastnorm(c: &mut Criterion) {
    let mut group = c.benchmark_group("clifford_t/fastnorm");
    configure_group(&mut group);

    let circuit = fastnorm_irreducible_circuit(40, 28, 2);
    bench_shots(
        &mut group,
        BenchmarkId::from_parameter("40q_t30_k28_1shot"),
        BackendKind::StabilizerRank,
        &circuit,
        1,
        SEED,
    );

    group.finish();
}

fn add_ccx_ct(circuit: &mut Circuit, a: usize, b: usize, c: usize) {
    circuit.add_gate(Gate::H, &[c]);
    circuit.add_gate(Gate::Cx, &[b, c]);
    circuit.add_gate(Gate::Tdg, &[c]);
    circuit.add_gate(Gate::Cx, &[a, c]);
    circuit.add_gate(Gate::T, &[c]);
    circuit.add_gate(Gate::Cx, &[b, c]);
    circuit.add_gate(Gate::Tdg, &[c]);
    circuit.add_gate(Gate::Cx, &[a, c]);
    circuit.add_gate(Gate::T, &[b]);
    circuit.add_gate(Gate::T, &[c]);
    circuit.add_gate(Gate::H, &[c]);
    circuit.add_gate(Gate::Cx, &[a, b]);
    circuit.add_gate(Gate::T, &[a]);
    circuit.add_gate(Gate::Tdg, &[b]);
    circuit.add_gate(Gate::Cx, &[a, b]);
}

fn toffoli_v_ladder(n: usize) -> Circuit {
    let stages = (n - 2) / 2;
    let mut c = Circuit::new(n, n);
    for q in 0..n - 1 {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..stages {
        add_ccx_ct(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.add_gate(Gate::Cx, &[2 * stages, 2 * stages + 1]);
    for i in (0..stages).rev() {
        add_ccx_ct(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.measure_all();
    c
}

fn cuccaro_adder_ct(bits: usize) -> Circuit {
    let n = 2 * bits + 2;
    let mut c = Circuit::new(n, n);
    for i in 0..bits {
        c.add_gate(Gate::H, &[1 + 2 * i]);
        c.add_gate(Gate::H, &[2 + 2 * i]);
    }
    let maj = |c: &mut Circuit, x: usize, y: usize, z: usize| {
        c.add_gate(Gate::Cx, &[z, y]);
        c.add_gate(Gate::Cx, &[z, x]);
        add_ccx_ct(c, x, y, z);
    };
    let uma = |c: &mut Circuit, x: usize, y: usize, z: usize| {
        add_ccx_ct(c, x, y, z);
        c.add_gate(Gate::Cx, &[z, x]);
        c.add_gate(Gate::Cx, &[x, y]);
    };
    maj(&mut c, 0, 1, 2);
    for i in 1..bits {
        maj(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.add_gate(Gate::Cx, &[2 * bits, 2 * bits + 1]);
    for i in (1..bits).rev() {
        uma(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    uma(&mut c, 0, 1, 2);
    c.measure_all();
    c
}

fn qft_like_ct_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, n);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..n {
        c.add_gate(Gate::H, &[i]);
        for j in (i + 1)..(i + 7).min(n) {
            if (j - i) % 2 == 1 {
                c.add_gate(Gate::T, &[i]);
                c.add_gate(Gate::T, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
                c.add_gate(Gate::Tdg, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
            } else {
                c.add_gate(Gate::Tdg, &[i]);
                c.add_gate(Gate::Tdg, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
                c.add_gate(Gate::T, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
            }
        }
    }
    c.measure_all();
    c
}

fn color_code_t_circuit(distance: usize, rounds: usize) -> Circuit {
    let bound = (9 * distance as i64 + 1) / 2;
    let span = 3 * distance as i64;
    let mut vertices = Vec::new();
    for a in -span..=span {
        for b in -span..=span {
            let up = (
                (3 * a + 1, 3 * b + 1),
                [((a, b), 0), ((a + 1, b), 2), ((a, b + 1), 4)],
            );
            let down = (
                (3 * a + 2, 3 * b + 2),
                [((a + 1, b), 1), ((a + 1, b + 1), 3), ((a, b + 1), 5)],
            );
            for (sum, corners) in [up, down] {
                let (sa, sb) = sum;
                if sa >= sb && sa + 2 * sb >= 1 && 2 * sa + sb <= bound {
                    vertices.push((sum, corners));
                }
            }
        }
    }
    vertices.sort_by_key(|&((sa, sb), _)| (sb, sa));
    let mut faces: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (qubit, (_, corners)) in vertices.iter().enumerate() {
        for &(centre, _) in corners {
            faces.entry(centre).or_default().push(qubit);
        }
    }
    let mut faces: Vec<((i64, i64), Vec<usize>)> =
        faces.into_iter().filter(|(_, qs)| qs.len() >= 4).collect();
    faces.sort_by_key(|&((a, b), _)| (b, a));
    let num_data = vertices.len();
    let num_faces = faces.len();
    let n = num_data + 2 * num_faces;
    let mut c = Circuit::new(n, n);
    for q in 0..num_data {
        c.add_gate(Gate::H, &[q]);
    }
    for _ in 0..rounds {
        for (f, (_, data)) in faces.iter().enumerate() {
            let x_anc = num_data + f;
            c.add_gate(Gate::H, &[x_anc]);
            for &d in data {
                c.add_gate(Gate::Cx, &[x_anc, d]);
            }
            c.add_gate(Gate::H, &[x_anc]);
        }
        for (f, (_, data)) in faces.iter().enumerate() {
            let z_anc = num_data + num_faces + f;
            for &d in data {
                c.add_gate(Gate::Cx, &[d, z_anc]);
            }
        }
        for q in 0..num_data {
            c.add_gate(Gate::T, &[q]);
        }
    }
    c.measure_all();
    c
}

fn bench_pauli_folding(c: &mut Criterion) {
    let mut group = c.benchmark_group("clifford_t/pauli_folding");
    configure_group(&mut group);

    let rows: [(&str, Circuit); 5] = [
        ("toffoli_ladder_16q", toffoli_v_ladder(16)),
        ("cuccaro_adder_7b_16q", cuccaro_adder_ct(7)),
        ("qft_like_ct_16q", qft_like_ct_circuit(16)),
        ("ic_d3_t_13q", color_code_t_circuit(3, 5)),
        ("ic_d5_t_37q", color_code_t_circuit(5, 5)),
    ];
    for (name, circuit) in rows {
        bench_shots(
            &mut group,
            BenchmarkId::new("shots", name),
            BackendKind::StabilizerRank,
            &circuit,
            1024,
            SEED,
        );
    }

    group.finish();
}

fn bench_camps_clifford_t(c: &mut Criterion) {
    let mut group = c.benchmark_group("camps/clifford_t");
    configure_group(&mut group);

    for &(n, t) in &[(20usize, 20usize), (20, 25)] {
        let circuit = scrambled_clifford_t_circuit(n, t, SEED);
        let observables: Vec<Vec<PauliTerm>> = (0..n)
            .map(|q| vec![PauliTerm::z(q)])
            .chain((0..n - 1).map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
            .collect();
        let id = format!("{n}q_t{t}");
        group.bench_with_input(BenchmarkId::new("camps_256", &id), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Camps { max_bond_dim: 256 })
                        .seed(SEED)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

fn kicked_ising_2d_circuit(rows: usize, cols: usize, depth: usize) -> Circuit {
    let n = rows * cols;
    let mut c = Circuit::new(n, 0);
    for d in 0..depth {
        let rx = 0.31 + 0.05 * d as f64;
        for q in 0..n {
            c.add_gate(Gate::Rx(rx), &[q]);
        }
        for r in 0..rows {
            for col in 0..cols {
                let u = r * cols + col;
                if col + 1 < cols {
                    c.add_gate(Gate::Rzz(0.35), &[u, u + 1]);
                }
                if r + 1 < rows {
                    c.add_gate(Gate::Rzz(0.35), &[u, u + cols]);
                }
            }
        }
    }
    c
}

fn qaoa_3reg_circuit(n: usize, p: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for layer in 0..p {
        let gamma = 0.27 + 0.07 * layer as f64;
        let beta = 0.39 - 0.05 * layer as f64;
        for q in 0..n {
            c.add_gate(Gate::Rzz(gamma), &[q, (q + 1) % n]);
        }
        for q in 0..(n / 2) {
            c.add_gate(Gate::Rzz(gamma), &[q, q + n / 2]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(beta), &[q]);
        }
    }
    c
}

fn bench_spd_observable_pruning(c: &mut Criterion) {
    let mut group = c.benchmark_group("spd/observable");
    configure_group(&mut group);

    let ising2d = kicked_ising_2d_circuit(5, 5, 3);
    let ising_obs = [PauliTerm::z(12)];
    group.bench_function("ising2d_5x5_d3_exact", |b| {
        b.iter(|| {
            black_box(
                prism_q::engines::unified_pauli::run_spd_observable_light_cone(
                    &ising2d, &ising_obs, 0.0, 0,
                )
                .unwrap(),
            );
        });
    });

    let qaoa = qaoa_3reg_circuit(20, 2);
    let qaoa_obs = [PauliTerm::z(10), PauliTerm::z(11)];
    group.bench_function("qaoa_3reg_20q_p2_exact", |b| {
        b.iter(|| {
            black_box(
                prism_q::engines::unified_pauli::run_spd_observable_light_cone(
                    &qaoa, &qaoa_obs, 0.0, 0,
                )
                .unwrap(),
            );
        });
    });

    let hea = circuits::hardware_efficient_ansatz(20, 4, SEED);
    let hea_obs = [PauliTerm::z(10)];
    group.bench_function("hea_20q_l4_budget4k", |b| {
        b.iter(|| {
            black_box(
                prism_q::engines::unified_pauli::run_spd_observable_budgeted(&hea, &hea_obs, 4096)
                    .unwrap(),
            );
        });
    });

    let ising_noise = prism_q::NoiseModel::uniform_depolarizing(&ising2d, 0.01);
    group.bench_function("pauli_path_ising2d_5x5_d3_exact", |b| {
        b.iter(|| {
            black_box(
                prism_q::engines::unified_pauli::run_pauli_path_observable(
                    &ising2d,
                    &ising_noise,
                    &ising_obs,
                    0.0,
                    0,
                )
                .unwrap(),
            );
        });
    });

    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_pauli_path_noisy_expectation(c);
    bench_spd_observable_pruning(c);
    bench_clifford_t(c);
    bench_camps_clifford_t(c);
    bench_stabilizer_rank(c);
    bench_auto_clifford_t_shots(c);
    bench_auto_clifford_t_expectation(c);
    bench_auto_clifford_t_price(c);
    bench_fastnorm(c);
    bench_pauli_folding(c);
    bench_spp(c);
    bench_coalesce_baseline(c);
}
