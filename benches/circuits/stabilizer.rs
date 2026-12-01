use super::common::fixtures::random_clifford_circuit;
use super::common::{
    SEED, bench_run, bench_run_sweep, configure_group, with_terminal_measurements,
};
use criterion::{BenchmarkId, Criterion};
use prism_q::backend::Backend;
use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, circuits, sim};
use std::hint::black_box;

/// Linear cluster state on qubits `1..n` with qubit 0 as a re-attachable leaf.
/// Each round applies S to the first `sweep_qubits` qubits, re-entangles
/// qubit 0 via H plus CZ, then measures it. Z-measuring a leaf vertex removes
/// only that vertex, so the chain stays one entangled cluster and every
/// measurement pays the destabilizer rebuild. `sweep_qubits` sets the gate
/// load between measurements: 2 leaves the rebuild dominant, `n_qubits`
/// prices the shape under a full gate sweep.
fn interleaved_measure_chain_circuit(
    n_qubits: usize,
    rounds: usize,
    sweep_qubits: usize,
) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, rounds);

    for q in 1..n_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 1..n_qubits - 1 {
        circuit.add_gate(Gate::Cz, &[q, q + 1]);
    }

    for round in 0..rounds {
        for q in 0..sweep_qubits {
            circuit.add_gate(Gate::S, &[q]);
        }
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::Cz, &[0, 1]);
        circuit.add_measure(0, round);
    }

    circuit
}

// ---- Stabilizer backend ----

fn bench_stabilizer_scaling(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("stabilizer/scaling"),
        &[10, 50, 100, 500, 1000, 5000],
        BackendKind::Stabilizer,
        42,
        |n| random_clifford_circuit(n, 10, SEED),
    );
}

// Long-range Clifford pairs, where the two halves of a CX land in different
// tableau words. Every entangling gate in `stabilizer/scaling` is
// nearest-neighbour, so the batched cross-word kernel runs there only on the
// pairs that happen to straddle a word boundary. 5000 is left out: at depth 10
// the sparse gate index carries that width to the end of the circuit and the
// cross-word kernel never runs, and the depth that hands the run over costs a
// second per iteration.
fn bench_stabilizer_random_pairs(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("stabilizer/random_pairs"),
        &[500, 1000],
        BackendKind::Stabilizer,
        42,
        |n| circuits::clifford_random_pairs(n, 10, SEED),
    );
}

// `stabilizer/random_pairs` at depths 50 and 100; every other `stabilizer/*`
// gate row is depth 10.
fn bench_stabilizer_random_pairs_deep(c: &mut Criterion) {
    for depth in [50, 100] {
        let mut group = c.benchmark_group(format!("stabilizer/random_pairs_d{depth}"));
        configure_group(&mut group);

        for &n in &[500, 1000] {
            let circuit = circuits::clifford_random_pairs(n, depth, SEED);
            bench_run(
                &mut group,
                BenchmarkId::from_parameter(n),
                BackendKind::Stabilizer,
                &circuit,
                42,
            );
        }
        group.finish();
    }
}

fn bench_stabilizer_measurement(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer/measurement");
    configure_group(&mut group);

    for &n in &[10, 50, 100, 500, 1000, 5000] {
        let mut circuit = circuits::ghz_circuit(n);
        circuit.measure_all();

        bench_run(
            &mut group,
            BenchmarkId::new("ghz_measure_all", n),
            BackendKind::Stabilizer,
            &circuit,
            42,
        );
    }

    // Every qubit of a CNOT wall collapses at random, where the GHZ chain
    // collapses once and reads the rest off deterministically. That makes the
    // per-collapse index maintenance the cost, and nothing else in the corpus
    // drives a run of random collapses this long.
    for &n in &[1000, 2000, 4000] {
        let mut circuit = Circuit::new(n, n);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for d in 0..10 {
            let mut q = d % 2;
            while q + 1 < n {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
                q += 2;
            }
        }
        circuit.measure_all();

        bench_run(
            &mut group,
            BenchmarkId::new("wall_measure_all", n),
            BackendKind::Stabilizer,
            &circuit,
            42,
        );
    }

    // Three words per row keeps the run below the batched measurement path, so
    // each collapse goes through the per-instruction measurement on one dense
    // cluster where most outcomes are random.
    let n = 192;
    let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
    bench_run(
        &mut group,
        BenchmarkId::new("single_cluster_measure_all", n),
        BackendKind::Stabilizer,
        &circuit,
        42,
    );

    // Random pairs leave a dense tableau, so nearly every outcome is random and each
    // collapse rewrites most stabilizer rows, where the wall above keeps rows local.
    for &n in &[500, 1000] {
        let mut circuit = circuits::clifford_random_pairs(n, 20, SEED);
        circuit.measure_all();
        bench_run(
            &mut group,
            BenchmarkId::new("dense_measure_all", n),
            BackendKind::Stabilizer,
            &circuit,
            42,
        );
    }
    group.finish();
}

// The dense terminals alone, on a tableau prepared outside the timed loop. Every
// brick CX is placed, so the factored backend holds one cluster and both
// backends reduce the same width.
fn bench_stabilizer_dense_terminals(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer/dense_terminal");
    configure_group(&mut group);

    let n = 18;
    let circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
    let mut stab = prism_q::StabilizerBackend::new(42);
    sim::run_on(&mut stab, &circuit).unwrap();
    let mut fstab = prism_q::FactoredStabilizerBackend::new(42);
    sim::run_on(&mut fstab, &circuit).unwrap();

    let backends: [(&str, &dyn Backend); 2] =
        [("stabilizer", &stab), ("factored_stabilizer", &fstab)];
    for (name, backend) in backends {
        group.bench_function(BenchmarkId::new(format!("{name}_probabilities"), n), |b| {
            b.iter(|| black_box(backend.probabilities().unwrap()));
        });
        group.bench_function(BenchmarkId::new(format!("{name}_statevector"), n), |b| {
            b.iter(|| black_box(backend.export_statevector().unwrap()));
        });
    }
    group.finish();
}

// ---- Factored stabilizer backend ----

fn bench_factored_stabilizer_scaling(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("factored_stabilizer/scaling"),
        &[10, 50, 100, 500, 1000],
        BackendKind::FactoredStabilizer,
        42,
        |n| random_clifford_circuit(n, 10, SEED),
    );
}

// `random_clifford_circuit` places each brick CX with probability one half, so
// after ten layers roughly one bond in thirty stays open and the clusters
// settle near thirty qubits: below the word-batching floor, and small enough
// that a full sweep is cache-resident. This fixture places every CX, so the
// register collapses to one cluster and the rows price the regime where this
// backend degenerates to a single wide tableau.
//
// Two depths because the cost splits in two there. The cluster forms in the
// second layer whatever the depth, so `d10` is dominated by the merge chain
// that builds it and `d40` by the gate stream that follows.
fn bench_factored_stabilizer_single_cluster(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/single_cluster");
    configure_group(&mut group);

    for &depth in &[10usize, 40] {
        for &n in &[256usize, 500, 1000] {
            let circuit = circuits::clifford_heavy_circuit(n, depth, SEED);
            bench_run(
                &mut group,
                BenchmarkId::new(format!("d{depth}"), n),
                BackendKind::FactoredStabilizer,
                &circuit,
                42,
            );
        }
    }
    group.finish();
}

fn bench_factored_stabilizer_local(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/local_blocks");
    configure_group(&mut group);

    for &(blocks, block_size) in &[(5, 2), (5, 4), (10, 5), (20, 5), (50, 5)] {
        let n = blocks * block_size;
        let circuit = circuits::local_clifford_blocks(blocks, block_size, 10, SEED);
        bench_run(
            &mut group,
            BenchmarkId::new(format!("{}x{}", blocks, block_size), n),
            BackendKind::FactoredStabilizer,
            &circuit,
            42,
        );
    }
    group.finish();
}

fn bench_factored_stabilizer_measurement(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/measurement");
    configure_group(&mut group);

    for &n in &[10, 50, 100, 500] {
        let mut circuit = circuits::ghz_circuit(n);
        circuit.measure_all();

        bench_run(
            &mut group,
            BenchmarkId::new("ghz_measure_all", n),
            BackendKind::FactoredStabilizer,
            &circuit,
            42,
        );
    }

    for &n in &[50, 100, 500] {
        let circuit = interleaved_measure_chain_circuit(n, 10, n);
        bench_run(
            &mut group,
            BenchmarkId::new("interleaved_chain_r10", n),
            BackendKind::FactoredStabilizer,
            &circuit,
            42,
        );

        let lean = interleaved_measure_chain_circuit(n, 10, 2);
        bench_run(
            &mut group,
            BenchmarkId::new("interleaved_chain_lean_r10", n),
            BackendKind::FactoredStabilizer,
            &lean,
            42,
        );
    }

    // One cluster over the whole register, then every qubit measured in turn.
    // Most collapses are random and each lands on the cluster that is left, so
    // the per-measurement cost on a wide cluster is what these rows price.
    for &n in &[256, 512] {
        let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
        bench_run(
            &mut group,
            BenchmarkId::new("single_cluster_measure_all", n),
            BackendKind::FactoredStabilizer,
            &circuit,
            42,
        );
    }
    group.finish();
}

// Bell pairs cut between the two halves of the register: no pair straddles
// the cut, so no cluster reaches the rank kernel and the rows price the work
// of sorting the subsystem's qubits by cluster across thousands of clusters.
fn bench_factored_stabilizer_cut_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/cut_rank");
    configure_group(&mut group);

    for &n in &[2000usize, 8000] {
        let circuit = circuits::independent_bell_pairs(n / 2);
        let mut backend = prism_q::FactoredStabilizerBackend::new(42);
        sim::run_on(&mut backend, &circuit).unwrap();
        let subsystem: Vec<usize> = (0..n / 2).collect();
        group.bench_function(BenchmarkId::new("bell_pairs_half", n), |b| {
            b.iter(|| black_box(backend.entanglement_entropy(&subsystem).unwrap()));
        });
    }
    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_stabilizer_scaling(c);
    bench_stabilizer_random_pairs(c);
    bench_stabilizer_random_pairs_deep(c);
    bench_stabilizer_measurement(c);
    bench_stabilizer_dense_terminals(c);
    bench_factored_stabilizer_scaling(c);
    bench_factored_stabilizer_single_cluster(c);
    bench_factored_stabilizer_local(c);
    bench_factored_stabilizer_measurement(c);
    bench_factored_stabilizer_cut_rank(c);
}
