//! Macrobenchmarks: circuit family sweeps (qubit count and depth).
//!
//! Use `--features bench-fast` for a quick run that reduces warmup and
//! measurement time. Omit for the full suite with default Criterion timing.

use criterion::{criterion_group, criterion_main};

#[path = "../common/mod.rs"]
mod common;

mod amplitude;
mod analyzer;
mod clifford_t;
mod density_matrix;
mod dispatch_qasm;
mod dynamic;
mod factored;
mod fermionic_gaussian;
mod maxcut;
mod mps_mpo;
mod sampling_noise;
mod session_primitives;
mod sparse_product;
mod stabilizer;
mod statevector;
mod tensor_network;
mod variational;

const SAMPLING_QUBITS: [usize; 4] = [24, 32, 48, 64];
const SAMPLING_SHOTS: usize = 1_000;

/// Statevector rows above 26q, opted in via `PRISM_BENCH_HIGH_QUBITS=<max>`.
fn high_qubit_sizes() -> Vec<usize> {
    let cap: usize = std::env::var("PRISM_BENCH_HIGH_QUBITS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    [28, 30].into_iter().filter(|&n| n <= cap).collect()
}

criterion_group! {
    name = benches;
    config = common::criterion_config();
    targets =
        statevector::register,
        stabilizer::register,
        sparse_product::register,
        mps_mpo::register,
        tensor_network::register,
        dispatch_qasm::register,
        variational::register,
        factored::register,
        fermionic_gaussian::register,
        amplitude::register,
        maxcut::register,
        clifford_t::register,
        sampling_noise::register,
        density_matrix::register,
        dynamic::register,
        session_primitives::register,
        analyzer::register
}
criterion_main!(benches);
