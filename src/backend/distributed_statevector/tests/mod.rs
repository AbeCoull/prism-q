use super::DistributedStatevectorBackend;
pub(super) use crate::backend::Backend;
pub(super) use crate::backend::statevector::StatevectorBackend;
pub(super) use crate::circuit::Circuit;
pub(super) use crate::circuit::builder::CircuitBuilder;
pub(super) use crate::distributed::DistributedContext;
pub(super) use crate::distributed::loopback::{
    run_ranks, run_ranks_exchange_totals, run_ranks_max_exchange, run_ranks_max_gather,
};
pub(super) use crate::error::PrismError;
pub(super) use crate::gates::Gate;
pub(super) use crate::limits::ResolvedLimits;
pub(super) use crate::pauli::PauliTerm;
pub(super) use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
pub(super) use crate::sim::{ResolvedBackend, ShotsResult, run_on, run_on_state, simulate};
pub(super) use num_complex::Complex64;
pub(super) use std::sync::Arc;

const SEED: u64 = 42;
const TOL: f64 = 1e-10;

/// Run `circuit` across simulated ranks with the given backend configuration
/// and return rank 0's probabilities.
fn loopback_probs_with(circuit: &Circuit, size: usize, chunk: usize, relabel: bool) -> Vec<f64> {
    // Every rank holds the same gathered vector.
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_exchange_chunk(chunk);
        backend.set_relabel(relabel);
        run_on(&mut backend, circuit)
            .expect("distributed run")
            .probabilities
            .expect("probabilities")
            .to_vec()
    })
    .swap_remove(0)
}

fn assert_loopback_matches(circuit: &Circuit, sizes: &[usize]) {
    let expected = reference_probs(circuit);
    for &relabel in &[true, false] {
        for &size in sizes {
            let actual = loopback_probs_with(circuit, size, usize::MAX, relabel);
            assert_eq!(
                expected.len(),
                actual.len(),
                "length mismatch at size {size} relabel {relabel}"
            );
            for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!(
                    (e - a).abs() < TOL,
                    "size {size} relabel {relabel}: prob[{i}] expected {e}, got {a}"
                );
            }
        }
    }
}

/// Run `circuit` across simulated ranks and return rank 0's probabilities and
/// classical bits.
fn loopback_run_with(circuit: &Circuit, size: usize, relabel: bool) -> (Vec<f64>, Vec<bool>) {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(relabel);
        let out = run_on(&mut backend, circuit).expect("distributed run");
        let probs = out.probabilities.expect("probabilities").to_vec();
        (probs, out.classical_bits)
    })
    .swap_remove(0)
}

fn loopback_run(circuit: &Circuit, size: usize) -> (Vec<f64>, Vec<bool>) {
    loopback_run_with(circuit, size, true)
}

/// Assert that probabilities and classical bits are identical across all rank
/// counts.
fn assert_loopback_deterministic(circuit: &Circuit, sizes: &[usize]) {
    for &relabel in &[true, false] {
        let (ref_probs, ref_bits) = loopback_run_with(circuit, sizes[0], relabel);
        for &size in &sizes[1..] {
            let (probs, bits) = loopback_run_with(circuit, size, relabel);
            assert_eq!(
                ref_bits, bits,
                "classical bits differ at size {size} relabel {relabel}"
            );
            assert_eq!(
                ref_probs.len(),
                probs.len(),
                "length differs at size {size} relabel {relabel}"
            );
            for (i, (e, a)) in ref_probs.iter().zip(probs.iter()).enumerate() {
                assert!(
                    (e - a).abs() < TOL,
                    "size {size} relabel {relabel}: prob[{i}] {e} vs {a} differ across ranks"
                );
            }
        }
    }
}

fn reference_probs(circuit: &Circuit) -> Vec<f64> {
    let mut backend = StatevectorBackend::new(SEED);
    run_on(&mut backend, circuit)
        .expect("statevector run")
        .probabilities
        .expect("probabilities")
        .to_vec()
}

fn distributed_serial_probs(circuit: &Circuit) -> Vec<f64> {
    let ctx = DistributedContext::serial();
    let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
    run_on(&mut backend, circuit)
        .expect("distributed run")
        .probabilities
        .expect("probabilities")
        .to_vec()
}

fn assert_probs_match(circuit: &Circuit) {
    let expected = reference_probs(circuit);
    let actual = distributed_serial_probs(circuit);
    assert_eq!(expected.len(), actual.len(), "length mismatch");
    for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert!(
            (e - a).abs() < TOL,
            "prob[{i}] mismatch: expected {e}, got {a}"
        );
    }
}

mod exchange;
mod fused_agreement;
mod gates;
#[cfg(feature = "gpu")]
mod gpu_shards;
mod rdm_observables;
mod shots_noise;

use exchange::dense_2q;
use rdm_observables::{assert_amplitudes_match, injected_state_circuit, random_state};
use shots_noise::dense_reference_shots;

/// Relax the local qubit floor before constructing any distributed backend.
fn relax_min_local_qubits() {
    // SAFETY: set_var is unsafe because it can race concurrent getenv calls.
    // The supported runner (cargo nextest) executes each test in its own
    // process, so no other thread exists when this runs. Under plain
    // `cargo test` the call still precedes any distributed backend
    // construction in the same test, and the pre-existing getenv race with
    // unrelated tests is unchanged from the pre-edition-2024 code.
    unsafe { std::env::set_var("PRISM_DIST_MIN_LOCAL_QUBITS", "1") };
    assert_eq!(crate::distributed::min_local_qubits(), 1);
}
fn spread_4q() -> CircuitBuilder {
    let mut b = CircuitBuilder::new(4);
    b.h(0).h(1).h(2).h(3);
    b
}
