//! Instruction-count rows under callgrind: one kernel per row on a single thread, plus
//! wall-clock gate twins counted to corroborate timing regressions.
//!
//! Runs on Linux through `gungraun-runner`; elsewhere the target only builds.
//! `benches/README.md` describes the CI gate these rows feed.

use gungraun::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};
use prism_q::circuit::Circuit;
use prism_q::circuit::fusion::fuse_circuit;
use prism_q::sim::{self, run_expectation_values};
use prism_q::{BackendKind, NoiseModel, PauliTerm, circuits};
use std::hint::black_box;

mod common;
use common::fixtures::random_t_insertion_circuit;
use common::{
    PAULI_PATH_EPSILON, PAULI_PATH_MAX_TERMS, PAULI_PATH_NOISE, SEED, mid_measured_chain,
    non_clifford_noise_circuit, run_shots_with, run_shots_with_noise, run_with,
    two_local_z_observables, with_terminal_measurements, zz_chain_observables,
};

#[library_benchmark]
#[bench::q12(circuits::random_circuit(12, 10, SEED))]
fn statevector_random_d10(circuit: Circuit) {
    black_box(run_with(BackendKind::Statevector, &circuit, 42).unwrap());
}

#[library_benchmark]
#[bench::q14(circuits::qft_circuit(14))]
fn statevector_qft_textbook(circuit: Circuit) {
    black_box(run_with(BackendKind::Statevector, &circuit, 42).unwrap());
}

#[library_benchmark]
#[bench::q12(circuits::quantum_volume_circuit(12, 12, SEED))]
fn statevector_qv(circuit: Circuit) {
    black_box(run_with(BackendKind::Statevector, &circuit, 42).unwrap());
}

#[library_benchmark]
#[bench::q32_1k(with_terminal_measurements(circuits::clifford_heavy_circuit(32, 10, SEED)))]
fn stabilizer_clifford_shots(circuit: Circuit) {
    black_box(run_shots_with(BackendKind::Stabilizer, &circuit, 1_000, SEED).unwrap());
}

#[library_benchmark]
#[bench::q100_1k(with_terminal_measurements(circuits::clifford_heavy_circuit(100, 10, SEED)))]
fn compiled_sampler(circuit: Circuit) {
    black_box(prism_q::run_shots_compiled(&circuit, 1_000, SEED).unwrap());
}

#[library_benchmark]
#[bench::q8(circuits::random_circuit(8, 10, SEED))]
fn density_matrix_random_d10(circuit: Circuit) {
    black_box(run_with(BackendKind::DensityMatrix, &circuit, 42).unwrap());
}

#[library_benchmark]
#[bench::q12(circuits::random_circuit(12, 10, SEED))]
fn mps_random_d10(circuit: Circuit) {
    black_box(run_with(BackendKind::Mps { max_bond_dim: 64 }, &circuit, 42).unwrap());
}

#[library_benchmark]
#[bench::q10_t12(random_t_insertion_circuit(10, 12, SEED))]
fn clifford_t_spd(circuit: Circuit) {
    black_box(prism_q::run_spd(&circuit, 0.0, 0).unwrap());
}

#[library_benchmark]
#[bench::qaoa_q16(circuits::qaoa_circuit(16, 3, SEED))]
fn fuse_circuit_qaoa_l3(circuit: Circuit) {
    black_box(fuse_circuit(&circuit, true).into_owned());
}

fn measured_clifford(n: usize) -> Circuit {
    with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED))
}

fn depolarized(circuit: Circuit, p: f64) -> (Circuit, NoiseModel) {
    let noise = NoiseModel::uniform_depolarizing(&circuit, p);
    (circuit, noise)
}

fn zz_chain(n: usize) -> (Circuit, Vec<Vec<PauliTerm>>) {
    (
        circuits::hardware_efficient_ansatz(n, 2, SEED),
        zz_chain_observables(n),
    )
}

fn brickwork_pairs(n: usize) -> (Circuit, Vec<Vec<PauliTerm>>) {
    (
        circuits::brickwork_circuit(n, 4, SEED),
        two_local_z_observables(n),
    )
}

#[library_benchmark]
#[bench::q32_20k(with_terminal_measurements(circuits::ghz_circuit(32)))]
fn sparse_sampling(circuit: Circuit) {
    black_box(run_shots_with(BackendKind::Sparse, &circuit, 20_000, SEED).unwrap());
}

#[library_benchmark]
#[bench::q18(zz_chain(18))]
fn expectation_pauli_sum((circuit, observables): (Circuit, Vec<Vec<PauliTerm>>)) {
    black_box(run_expectation_values(&circuit, &observables, 42).unwrap());
}

#[library_benchmark]
#[bench::brickwork_d4_q20(brickwork_pairs(20))]
fn auto_expectation((circuit, observables): (Circuit, Vec<Vec<PauliTerm>>)) {
    black_box(
        sim::simulate(&circuit)
            .backend(BackendKind::Auto)
            .seed(42)
            .expectation_values(&observables)
            .unwrap(),
    );
}

#[library_benchmark]
#[bench::q20(mid_measured_chain(20, 4))]
fn tn_midmeasure_chain(circuit: Circuit) {
    black_box(run_with(BackendKind::TensorNetwork, &circuit, 42).unwrap());
}

#[library_benchmark]
#[bench::q500_10k(measured_clifford(500))]
fn compiled_sampler_noiseless(circuit: Circuit) {
    black_box(prism_q::run_shots_compiled(&circuit, 10_000, SEED).unwrap());
}

#[library_benchmark]
#[bench::q500_10k(depolarized(measured_clifford(500), 0.001))]
fn compiled_sampler_noisy((circuit, noise): (Circuit, NoiseModel)) {
    black_box(prism_q::run_shots_noisy(&circuit, &noise, 10_000, SEED).unwrap());
}

#[library_benchmark]
#[bench::non_clifford_q12_512(depolarized(non_clifford_noise_circuit(12, 4), 0.001))]
fn trajectory_pauli((circuit, noise): (Circuit, NoiseModel)) {
    black_box(run_shots_with_noise(BackendKind::Auto, &circuit, &noise, 512, SEED).unwrap());
}

#[library_benchmark]
#[bench::q50(depolarized(circuits::hardware_efficient_ansatz(50, 2, SEED), PAULI_PATH_NOISE))]
fn pauli_path_noisy_expectation((circuit, noise): (Circuit, NoiseModel)) {
    let backend = BackendKind::PauliPath {
        epsilon: PAULI_PATH_EPSILON,
        max_terms: PAULI_PATH_MAX_TERMS,
    };
    black_box(
        sim::simulate(&circuit)
            .backend(backend)
            .noise(&noise)
            .seed(SEED)
            .expectation_values(&[vec![PauliTerm::z(0)]])
            .unwrap(),
    );
}

library_benchmark_group!(
    name = kernels;
    benchmarks =
        statevector_random_d10,
        statevector_qft_textbook,
        statevector_qv,
        stabilizer_clifford_shots,
        compiled_sampler,
        density_matrix_random_d10,
        mps_random_d10,
        clifford_t_spd,
        fuse_circuit_qaoa_l3
);

library_benchmark_group!(
    name = twins;
    benchmarks =
        sparse_sampling,
        expectation_pauli_sum,
        auto_expectation,
        tn_midmeasure_chain,
        compiled_sampler_noiseless,
        compiled_sampler_noisy,
        trajectory_pauli,
        pauli_path_noisy_expectation
);

// One Rayon thread keeps the count a function of the code alone, and the tile
// budget is pinned to the development host's so fusion emits the same circuit on
// every runner.
main!(
    config = LibraryBenchmarkConfig::default()
        .env("RAYON_NUM_THREADS", "1")
        .env("PRISM_TILE_KB", "256");
    library_benchmark_groups = kernels, twins
);
