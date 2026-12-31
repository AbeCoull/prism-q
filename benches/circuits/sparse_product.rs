use super::common::fixtures::{dense_entanglement_circuit, product_observables};
use super::common::{
    SEED, bench_run_sweep, configure_group, run_shots_with, run_shots_with_noise,
    with_terminal_measurements,
};
use super::{SAMPLING_QUBITS, SAMPLING_SHOTS};
use criterion::{BenchmarkId, Criterion};
use prism_q::backend::Backend;
use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, PauliTerm, SparseBackend, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

pub(super) fn random_single_qubit_circuit(n_qubits: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let gates = [Gate::H, Gate::X, Gate::Y, Gate::Z, Gate::S, Gate::T];

    for _ in 0..depth {
        for q in 0..n_qubits {
            let gate_idx = rng.random_range(0..gates.len());
            circuit.add_gate(gates[gate_idx].clone(), &[q]);
        }
    }
    circuit
}

// ---- Sparse backend ----

fn bench_sparse_scaling(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("sparse/random_d10"),
        &[4, 8, 12, 16, 20],
        BackendKind::Sparse,
        42,
        |n| circuits::random_circuit(n, 10, SEED),
    );
}

fn bench_sparse_walk(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/walk_k12");
    configure_group(&mut group);

    let observables = vec![vec![PauliTerm::z(0)]];
    for &n in &[32, 48, 64] {
        let circuit = circuits::sparse_walk_circuit(n, 12, 5, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Sparse)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// Map against dense on one workload as the H prefix widens: entries go
/// 2^8 to 2^20 on a 20-qubit register while the layer stream stays identical,
/// so the pair of arms traces the load-factor crossover.
fn bench_sparse_densify(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/densify");
    configure_group(&mut group);

    let observables = vec![vec![PauliTerm::z(0)]];
    for &k in &[8, 12, 14, 16, 18, 20] {
        let circuit = circuits::sparse_walk_circuit(20, k, 2, SEED);
        for (arm, kind) in [
            ("map", BackendKind::Sparse),
            ("dense", BackendKind::Statevector),
        ] {
            group.bench_with_input(BenchmarkId::new(arm, k), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(42)
                            .expectation_values(&observables)
                            .unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

/// Shot count for both sparse sampling groups: sized so the sampling loop is
/// roughly half of a populated row (measured against the bare run of the same
/// fixture), and high enough to lift the empty-map rows off the microsecond
/// scale this host cannot resolve.
const SPARSE_SAMPLING_SHOTS: usize = 20_000;

/// Two map entries, so the rows price shot conversion, not sampling over a
/// populated map; `sparse/sampling_k12` holds the populated case.
fn bench_sparse_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/sampling");
    configure_group(&mut group);

    for &n in &SAMPLING_QUBITS {
        let circuit = with_terminal_measurements(circuits::ghz_circuit(n));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(BackendKind::Sparse, circ, SPARSE_SAMPLING_SHOTS, SEED).unwrap(),
                )
            });
        });
    }
    group.finish();
}

fn bench_sparse_sampling_populated(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/sampling_k12");
    configure_group(&mut group);

    for &n in &[32, 64] {
        let circuit = with_terminal_measurements(circuits::sparse_walk_circuit(n, 12, 2, SEED));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(BackendKind::Sparse, circ, SPARSE_SAMPLING_SHOTS, SEED).unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// Trajectory noise on the map, over the `sparse/sampling_k12` fixture. The
/// damping jump is neither diagonal nor antidiagonal, so it takes the general
/// branch of the single-qubit kernel, and the no-jump branch is a sub-unit
/// diagonal that pays a prune pass; both send a basis state to at most one, so
/// the map stays at or under 4096 entries. The depolarizing arm runs the same
/// trajectory engine with X, Y and Z alone, none of which reach either path,
/// so it is the group's control.
fn bench_sparse_noisy_walk(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/noisy_walk_k12");
    configure_group(&mut group);

    for &n in &[32, 64] {
        let circuit = with_terminal_measurements(circuits::sparse_walk_circuit(n, 12, 2, SEED));
        let damping = prism_q::NoiseModel::with_amplitude_damping(&circuit, 0.01);
        let depolarizing = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        for (arm, noise) in [
            ("amplitude_damping", &damping),
            ("depolarizing", &depolarizing),
        ] {
            group.bench_with_input(BenchmarkId::new(arm, n), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        run_shots_with_noise(BackendKind::Sparse, circ, noise, 32, SEED).unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

/// Two states on the same 2^k basis states, so every lookup finds a partner entry.
/// Both are built once, outside the timed loop.
fn bench_sparse_overlap(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/overlap");
    configure_group(&mut group);

    for &k in &[12, 16] {
        let [left, right] = [0.5, 0.6].map(|angle| {
            let mut circuit = Circuit::new(20, 0);
            for q in 0..k {
                circuit.add_gate(Gate::Ry(angle + 0.1 * q as f64), &[q]);
            }
            let mut backend = SparseBackend::new(42);
            sim::run_on(&mut backend, &circuit).unwrap();
            backend
        });
        group.bench_function(BenchmarkId::from_parameter(k), |b| {
            b.iter(|| black_box(left.overlap_sq(&right).unwrap()));
        });
    }
    group.finish();
}

const NATIVE_COUNTS_SHOTS: usize = 100_000;

/// `sample_counts` on the native samplers, over the `mps/sampling` and sparse
/// sampling fixtures. The GHZ row has two outcomes and a near-empty map, so it
/// prices the histogram alone; the walk row holds up to 4096 outcomes.
fn bench_native_counts(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_counts");
    configure_group(&mut group);

    let rows = [
        (
            "mps/dense_d4_24",
            BackendKind::Mps { max_bond_dim: 32 },
            with_terminal_measurements(dense_entanglement_circuit(24, 4)),
        ),
        (
            "sparse/ghz_64",
            BackendKind::Sparse,
            with_terminal_measurements(circuits::ghz_circuit(64)),
        ),
        (
            "sparse/walk_k12_64",
            BackendKind::Sparse,
            with_terminal_measurements(circuits::sparse_walk_circuit(64, 12, 2, SEED)),
        ),
    ];
    for (label, kind, circuit) in rows {
        group.bench_with_input(
            BenchmarkId::new(label, NATIVE_COUNTS_SHOTS),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(SEED)
                            .sample_counts(NATIVE_COUNTS_SHOTS)
                            .unwrap(),
                    )
                });
            },
        );
    }
    group.finish();
}

// ---- Product state backend ----

fn bench_product_scaling(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("product/scaling_d10"),
        &[4, 8, 16, 32, 64, 128, 256],
        BackendKind::ProductState,
        42,
        |n| random_single_qubit_circuit(n, 10, SEED),
    );
}

/// Product sampling is `O(shots·n)` with no `2^n` term anywhere, so the widths
/// go past where the other samplers stop. The row exists to show the cost is
/// linear in `n`: each step doubles the width and should double the time.
const PRODUCT_SAMPLING_QUBITS: [usize; 4] = [64, 128, 256, 512];

fn bench_product_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/sampling");
    configure_group(&mut group);

    for &n in &PRODUCT_SAMPLING_QUBITS {
        let circuit = with_terminal_measurements(random_single_qubit_circuit(n, 10, SEED));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(BackendKind::ProductState, circ, SAMPLING_SHOTS, SEED).unwrap(),
                )
            });
        });
    }
    group.finish();
}

// The product backend's own Pauli evaluation, `O(1)` per factor: `pauli` asks for a `Z`
// on every qubit and an `XX` on every bond, `marginals` takes the per-qubit `Z` route
// that skips the dense probability vector.
fn bench_product_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/expectation");
    configure_group(&mut group);

    for &n in &PRODUCT_SAMPLING_QUBITS {
        let circuit = circuits::single_qubit_rotation_circuit(n, 10, SEED);
        let observables = product_observables(n);
        group.bench_with_input(BenchmarkId::new("pauli", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::ProductState)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("marginals", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::ProductState)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

const PRODUCT_NOISY_SHOTS: usize = 100;

// One product state per shot with a depolarizing draw after every gate, the trajectory
// loop with no `2^n` term to hide it.
fn bench_product_noisy_trajectory(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/noisy_trajectory");
    configure_group(&mut group);

    for &n in &PRODUCT_SAMPLING_QUBITS {
        let mut circuit = circuits::single_qubit_rotation_circuit(n, 10, SEED);
        circuit.measure_all();
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with_noise(
                        BackendKind::ProductState,
                        circ,
                        &noise,
                        PRODUCT_NOISY_SHOTS,
                        SEED,
                    )
                    .unwrap(),
                )
            });
        });
    }
    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_sparse_scaling(c);
    bench_sparse_walk(c);
    bench_sparse_densify(c);
    bench_sparse_sampling(c);
    bench_sparse_sampling_populated(c);
    bench_sparse_noisy_walk(c);
    bench_sparse_overlap(c);
    bench_native_counts(c);
    bench_product_scaling(c);
    bench_product_sampling(c);
    bench_product_expectation(c);
    bench_product_noisy_trajectory(c);
}
