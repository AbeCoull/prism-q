use super::DistributedStatevectorBackend;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::circuit::builder::CircuitBuilder;
use crate::distributed::DistributedContext;
use crate::distributed::loopback::{run_ranks, run_ranks_max_exchange, run_ranks_max_gather};
use crate::error::PrismError;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
use crate::sim::unified_pauli::PauliTerm;
use crate::sim::{ResolvedBackend, ShotsResult, run_on, run_on_state, simulate};
use num_complex::Complex64;
use std::sync::Arc;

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

#[test]
fn serial_matches_statevector_bell() {
    let mut b = CircuitBuilder::new(2);
    b.h(0).cx(0, 1);
    assert_probs_match(&b.build());
}

#[test]
fn serial_matches_statevector_rotations_and_entanglers() {
    let mut b = CircuitBuilder::new(4);
    b.h(0)
        .rx(0.37, 1)
        .ry(1.1, 2)
        .rz(-0.6, 3)
        .cx(0, 1)
        .cz(1, 2)
        .swap(2, 3)
        .t(0)
        .s(1);
    assert_probs_match(&b.build());
}

#[test]
fn serial_matches_statevector_ghz() {
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    b.h(0);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    assert_probs_match(&b.build());
}

#[test]
fn serial_export_statevector_matches() {
    let mut b = CircuitBuilder::new(3);
    b.h(0).cx(0, 1).ry(0.9, 2).cz(0, 2);
    let circuit = b.build();

    let mut sv = StatevectorBackend::new(SEED);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let expected = sv.export_statevector().unwrap();

    let ctx = DistributedContext::serial();
    let mut dist = DistributedStatevectorBackend::new(ctx, SEED);
    dist.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    dist.apply_instructions(&circuit.instructions).unwrap();
    let actual = dist.export_statevector().unwrap();

    assert_eq!(expected.len(), actual.len());
    for (e, a) in expected.iter().zip(actual.iter()) {
        assert!((e - a).norm() < TOL);
    }
}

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

#[test]
fn loopback_global_hadamard_wall() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(4);
    for q in 0..4 {
        b.h(q);
    }
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_global_rotations_and_diagonals() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(4);
    b.h(0)
        .rx(0.7, 3)
        .ry(1.3, 2)
        .rz(-0.4, 3)
        .t(2)
        .s(3)
        .x(1)
        .h(2)
        .h(3);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_local_only_matches_across_ranks() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(5);
    b.h(0).cx(0, 1).cx(1, 2);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

// With 4 qubits across 4 ranks, qubits 0,1 are local and 2,3 are global, so a
// two qubit gate can place operands in every local and global combination.

fn spread_4q() -> CircuitBuilder {
    let mut b = CircuitBuilder::new(4);
    b.h(0).h(1).h(2).h(3);
    b
}

#[test]
fn loopback_cx_all_qubit_splits() {
    relax_min_local_qubits();
    for &(c, t) in &[(0usize, 1usize), (1, 2), (2, 0), (2, 3)] {
        let mut b = spread_4q();
        b.cx(c, t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_cz_all_qubit_splits() {
    relax_min_local_qubits();
    for &(a, t) in &[(0usize, 1usize), (1, 3), (3, 0), (2, 3)] {
        let mut b = spread_4q();
        b.cz(a, t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_swap_all_qubit_splits() {
    relax_min_local_qubits();
    for &(a, t) in &[(0usize, 1usize), (1, 2), (3, 0), (2, 3)] {
        let mut b = spread_4q();
        b.swap(a, t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_swap_asymmetric_state() {
    relax_min_local_qubits();
    // Distinct rotation per qubit, so every marginal differs and a wrong
    // readout permutation cannot hide behind symmetric probabilities. A
    // uniform H wall would mask map bugs.
    let mut b = CircuitBuilder::new(4);
    b.rx(0.3, 0).rx(0.7, 1).rx(1.1, 2).rx(1.5, 3);
    b.swap(0, 3).swap(1, 2).swap(0, 1);
    b.ry(0.4, 3).cx(3, 0);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_gates_after_relabel_use_moved_qubits() {
    relax_min_local_qubits();
    // Repeated non-diagonal gates on global qubits force relabels and
    // evictions; later gates must follow the moved qubits through the map.
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    b.rx(0.2, 0).rx(0.5, 1).rx(0.9, 2);
    b.h(3).h(4);
    b.cx(3, 0).cz(4, 1).rzz(0.6, 2, 3);
    b.h(0).h(1);
    b.swap(2, 4).ry(0.8, 4).cx(4, 2);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_export_statevector_after_swap() {
    relax_min_local_qubits();
    // Export must reorder the gathered amplitudes back to circuit qubit order
    // after SWAPs leave the map permuted.
    let n = 4;
    let mut b = CircuitBuilder::new(n);
    b.rx(0.3, 0).ry(0.8, 1).rx(1.2, 2).t(3).h(3);
    b.swap(0, 3).swap(1, 2);
    b.rz(0.5, 3).ry(0.2, 0);
    let circuit = b.build();

    let mut sv = StatevectorBackend::new(SEED);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let expected = sv.export_statevector().unwrap();

    let results = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
        backend.export_statevector().unwrap()
    });
    for actual in &results {
        assert_eq!(expected.len(), actual.len());
        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert!((e - a).norm() < TOL, "amp[{i}] expected {e}, got {a}");
        }
    }
}

#[test]
fn loopback_measure_after_swap_reads_moved_qubit() {
    relax_min_local_qubits();
    // |0001> swapped across the boundary becomes |1000>: the top qubit must
    // read 1 and the bottom 0 through the permuted map.
    let n = 4;
    let mut b = CircuitBuilder::new_with_classical(n, 2);
    b.x(0).swap(0, n - 1);
    b.measure(n - 1, 0).measure(0, 1);
    let circuit = b.build();
    for &size in &[1usize, 2, 4] {
        let (probs, bits) = loopback_run(&circuit, size);
        assert!(bits[0], "size {size}: moved excitation must read 1");
        assert!(!bits[1], "size {size}: vacated qubit must read 0");
        let expected = 1usize << (n - 1);
        assert!(
            (probs[expected] - 1.0).abs() < TOL,
            "size {size}: state must be |1000>, got p[{expected}]={}",
            probs[expected]
        );
    }
}

#[test]
fn loopback_reset_after_swap_clears_moved_qubit() {
    relax_min_local_qubits();
    let n = 4;
    let mut b = CircuitBuilder::new(n);
    b.rx(0.4, 0).rx(0.9, 1).h(3);
    b.swap(0, 3);
    let mut circuit = b.build();
    circuit.add_reset(3);
    assert_loopback_matches(&circuit, &[1, 2, 4]);
}

#[test]
fn loopback_relabel_victim_starvation_falls_back() {
    relax_min_local_qubits();
    // At 4 ranks of a 4 qubit register only two positions are local. An Mcu
    // referencing every qubit leaves no eviction victim, so the direct global
    // exchange path must apply the gate.
    let x = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    let mut b = spread_4q();
    b.mcu(x, &[0, 1, 2], 3);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_rzz_all_qubit_splits() {
    relax_min_local_qubits();
    for &(a, t) in &[(0usize, 1usize), (1, 2), (2, 0), (2, 3)] {
        let mut b = spread_4q();
        b.rzz(0.85, a, t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_cphase_all_qubit_splits() {
    relax_min_local_qubits();
    for &(c, t) in &[(0usize, 1usize), (1, 2), (2, 0), (2, 3)] {
        let mut b = spread_4q();
        b.cphase(0.6, c, t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_controlled_unitary_global_target() {
    relax_min_local_qubits();
    let ry = |theta: f64| {
        let (s, c) = (theta / 2.0).sin_cos();
        [
            [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
            [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
        ]
    };
    for &(c, t) in &[(1usize, 2usize), (2, 0), (2, 3)] {
        let mut b = spread_4q();
        b.cu(ry(0.9), c, t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_toffoli_mixed_splits() {
    relax_min_local_qubits();
    let x = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    for &(c0, c1, t) in &[(0usize, 1usize, 2usize), (0, 2, 3), (2, 3, 0), (1, 2, 3)] {
        let mut b = spread_4q();
        b.mcu(x, &[c0, c1], t);
        assert_loopback_matches(&b.build(), &[1, 2, 4]);
    }
}

#[test]
fn loopback_mixed_circuit_qft_like() {
    relax_min_local_qubits();
    // H walls interleaved with controlled phases spanning all splits, plus an
    // entangling tail.
    let mut b = CircuitBuilder::new(4);
    b.h(0).h(1).h(2).h(3);
    b.cphase(0.5, 0, 2)
        .cphase(0.25, 1, 3)
        .cx(2, 1)
        .rzz(0.4, 0, 3)
        .swap(1, 2)
        .cz(0, 3);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

// These circuits are large enough to trigger the fusion pipeline: they meet
// `MIN_QUBITS_FOR_FUSION` (1q), `MIN_QUBITS_FOR_2Q_FUSION`,
// `MIN_QUBITS_FOR_MULTI_FUSION` (multi 1q), and `MIN_QUBITS_FOR_DIAG_BATCH`
// in `circuit::fusion`. The reference statevector fuses identically, so a
// match confirms the distributed backend decomposes each fused or batched
// variant correctly.

// Eight ranks put three qubits in the rank id, so the four-rank group
// `apply_2q_two_global` gathers is a strict subset of the world for the first
// time, and a gate can name more rank bits than that group holds.

#[test]
fn loopback_eight_ranks_fused_2q_on_two_rank_bits() {
    relax_min_local_qubits();
    let n = 12;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.ry(0.6, n - 2)
        .rz(0.3, n - 1)
        .cx(n - 2, n - 1)
        .ry(-0.4, n - 1);
    assert_loopback_matches(&b.build(), &[8]);
}

#[test]
fn loopback_eight_ranks_mcu_spans_three_rank_bits() {
    relax_min_local_qubits();
    let x = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.rx(0.4, n - 1).mcu(x, &[n - 3, n - 2], n - 1);
    assert_loopback_matches(&b.build(), &[8]);
}

#[test]
fn serial_measured_circuit_matches_statevector_bit_for_bit() {
    // One rank shares the dense backend's measurement stream, so the outcomes
    // must agree exactly, not just in distribution.
    let n = 5;
    let mut b = CircuitBuilder::new_with_classical(n, n);
    b.h(0).ry(0.7, 1).h(2).rx(1.1, 3).h(4);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.measure(q, q);
    }
    let mut circuit = b.build();
    circuit.add_reset(2);

    let mut sv = StatevectorBackend::new(SEED);
    let expected = run_on(&mut sv, &circuit).expect("statevector run");

    let mut dist = DistributedStatevectorBackend::new(DistributedContext::serial(), SEED);
    let actual = run_on(&mut dist, &circuit).expect("distributed run");

    assert_eq!(
        expected.classical_bits, actual.classical_bits,
        "single rank must reproduce the dense measurement outcomes"
    );
    let expected = expected.probabilities.expect("probabilities").to_vec();
    let actual = actual.probabilities.expect("probabilities").to_vec();
    assert_eq!(expected.len(), actual.len());
    for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert!((e - a).abs() < 1e-12, "prob[{i}] expected {e}, got {a}");
    }
}

#[test]
fn loopback_fused_multifused_and_2q() {
    relax_min_local_qubits();
    // HEA pattern: rotation layers fuse into MultiFused, CX ladders into
    // Fused2q and Multi2q, reaching the global qubits at the top.
    let n = 14;
    let mut b = CircuitBuilder::new(n);
    for layer in 0..3 {
        for q in 0..n {
            b.ry(0.3 + 0.01 * (layer * n + q) as f64, q);
            b.rz(-0.2 + 0.02 * q as f64, q);
        }
        for q in 0..n - 1 {
            b.cx(q, q + 1);
        }
    }
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_fused_batchphase_qft() {
    relax_min_local_qubits();
    // Textbook QFT produces H walls plus controlled phase batches (BatchPhase)
    // and trailing swaps, spanning the full register including global qubits.
    let n = 12;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
        for (j, target) in (q + 1..n).enumerate() {
            let angle = std::f64::consts::PI / (1u64 << (j + 1)) as f64;
            b.cphase(angle, target, q);
        }
    }
    for q in 0..n / 2 {
        b.swap(q, n - 1 - q);
    }
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_fused_batchrzz_qaoa() {
    relax_min_local_qubits();
    // QAOA pattern: Rzz on every edge (fuse into BatchRzz at >= 16q) plus Rx
    // mixers (MultiFused), spanning global qubits.
    let n = 16;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    for round in 0..2 {
        for q in 0..n - 1 {
            b.rzz(0.7 + 0.01 * round as f64, q, q + 1);
        }
        for q in 0..n {
            b.rx(0.4, q);
        }
    }
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_fused_diagonal_batch() {
    relax_min_local_qubits();
    // Mixed diagonal run (cphase + rzz + diagonal 1q) at >= 16 qubits triggers
    // DiagonalBatch fusion; ensure the entries decompose across the boundary.
    let n = 16;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    for q in 0..n - 1 {
        b.cphase(0.3, q, q + 1);
        b.rzz(0.5, q, q + 1);
    }
    for q in 0..n {
        b.t(q);
        b.rz(0.15, q);
    }
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_fused_2q_both_global() {
    relax_min_local_qubits();
    // Adjacent 1q gates and a CX on the top pair fuse into a Fused2q spanning
    // both global qubits at 4 ranks, exercising the four rank gather path.
    let n = 12;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.ry(0.6, n - 2)
        .rz(0.3, n - 1)
        .cx(n - 2, n - 1)
        .ry(-0.4, n - 1);
    assert_loopback_matches(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_measure_deterministic_basis_state() {
    relax_min_local_qubits();
    // X on every qubit yields |1...1>, so every measurement must read 1.
    let n = 5;
    let mut b = CircuitBuilder::new_with_classical(n, n);
    for q in 0..n {
        b.x(q);
    }
    for q in 0..n {
        b.measure(q, q);
    }
    let circuit = b.build();
    for &size in &[1usize, 2, 4] {
        let (_probs, bits) = loopback_run(&circuit, size);
        assert_eq!(bits, vec![true; n], "size {size}: expected all one readout");
    }
}

#[test]
fn loopback_measure_determinism_across_ranks() {
    relax_min_local_qubits();
    // With a fixed seed the outcomes and post measurement probabilities must be
    // identical for every rank count (lockstep meas_rng plus a rank-order gather).
    let n = 6;
    let mut b = CircuitBuilder::new_with_classical(n, n);
    b.h(0).h(3).h(5);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    b.measure(0, 0).measure(3, 3).measure(5, 5);
    assert_loopback_deterministic(&b.build(), &[1, 2, 4]);
}

#[test]
fn loopback_ghz_measure_correlated() {
    relax_min_local_qubits();
    // A GHZ state collapses to all zeros or all ones, so the measured qubits
    // must agree at every rank count.
    let n = 5;
    let mut b = CircuitBuilder::new_with_classical(n, 2);
    b.h(0);
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    b.measure(0, 0).measure(n - 1, 1);
    let circuit = b.build();
    for &size in &[1usize, 2, 4] {
        let (_probs, bits) = loopback_run(&circuit, size);
        assert_eq!(bits[0], bits[1], "size {size}: GHZ qubits must correlate");
    }
}

#[test]
fn loopback_reset_clears_global_qubit() {
    relax_min_local_qubits();
    // Resetting every qubit of a full superposition must yield |0...0>.
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    let mut circuit = b.build();
    for q in 0..n {
        circuit.add_reset(q);
    }
    for &size in &[1usize, 2, 4] {
        let (probs, _bits) = loopback_run(&circuit, size);
        assert!(
            (probs[0] - 1.0).abs() < TOL,
            "size {size}: reset should yield |0...0>, got p[0]={}",
            probs[0]
        );
    }
}

#[test]
fn loopback_reset_of_entangled_partner_matches_statevector() {
    relax_min_local_qubits();
    // Reset samples a branch, so every rank has to draw the same outcome from
    // the replicated measurement stream. A disagreement leaves ranks holding
    // halves of different branches, which the statevector comparison catches.
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    b.h(0);
    for q in 1..n {
        b.cx(0, q);
    }
    let mut circuit = b.build();
    circuit.add_reset(n - 1);

    let expected = reference_probs(&circuit);
    assert!(
        (expected[0] + expected[(1 << (n - 1)) - 1] - 1.0).abs() < TOL,
        "reset of a GHZ partner must land wholly on one branch, got {expected:?}"
    );
    assert_loopback_matches(&circuit, &[1, 2, 4]);
}

#[test]
fn loopback_reset_empty_zero_branch_matches_statevector() {
    relax_min_local_qubits();
    // Resetting a qubit that holds |1> has no |0> branch to sample: the
    // outcome is forced to 1, so the reset collapses there and flips it,
    // leaving every other qubit untouched.
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    b.x(0).x(n - 1);
    let mut circuit = b.build();
    circuit.add_reset(n - 1);

    let expected = reference_probs(&circuit);
    assert!(
        (expected[1] - 1.0).abs() < TOL,
        "reset from |1> must clear only the reset qubit and leave qubit 0 set"
    );
    assert_loopback_matches(&circuit, &[1, 2, 4]);
}

#[test]
fn loopback_conditional_on_global_measurement() {
    relax_min_local_qubits();
    // Measure a |1> qubit into a bit, then conditionally X another qubit. The
    // conditional must fire identically on every rank.
    let n = 4;
    let mut b = CircuitBuilder::new_with_classical(n, 1);
    b.x(n - 1);
    b.measure(n - 1, 0);
    b.conditional(
        crate::circuit::ClassicalCondition::BitIsOne(0),
        crate::gates::Gate::X,
        &[0],
    );
    let circuit = b.build();
    for &size in &[1usize, 2, 4] {
        let (probs, bits) = loopback_run(&circuit, size);
        assert!(bits[0], "size {size}: measured bit should be 1");
        let expected = 1usize | (1usize << (n - 1));
        assert!(
            (probs[expected] - 1.0).abs() < TOL,
            "size {size}: conditional X should set qubit 0"
        );
    }
}

#[test]
fn loopback_guarded_region_takes_the_same_branch_on_every_rank() {
    relax_min_local_qubits();
    // The region body measures and entangles, so a rank that disagreed on the
    // branch would diverge in both the state and the classical bits.
    let n = 4;
    let mut b = CircuitBuilder::new_with_classical(n, 2);
    b.x(n - 1);
    b.measure(n - 1, 0);
    b.guarded(crate::circuit::ClassicalCondition::BitIsOne(0), |body| {
        body.x(0).cx(0, 1).measure(1, 1);
    });
    let circuit = b.build();
    for &size in &[1usize, 2, 4, 8] {
        let (probs, bits) = loopback_run(&circuit, size);
        assert!(bits[0] && bits[1], "size {size}: both bits should be 1");
        let expected = 0b11usize | (1usize << (n - 1));
        assert!(
            (probs[expected] - 1.0).abs() < TOL,
            "size {size}: the region body should have run"
        );
    }
}

#[test]
fn loopback_tiled_exchange_matches_full() {
    relax_min_local_qubits();
    // Every chunk size must match the statevector reference, so tiling the
    // exchange preserves correctness.
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.rx(0.5, n - 1).ry(0.8, n - 2).h(n - 1).h(n - 2);
    let circuit = b.build();
    let expected = reference_probs(&circuit);

    // The local slice at 4 ranks is 16 amplitudes; these chunks span the tiling
    // boundaries from one element up to a single whole slice message. Both the
    // direct exchange and the relabel exchange honor the chunk size.
    for &relabel in &[true, false] {
        for &size in &[1usize, 2, 4] {
            for &chunk in &[1usize, 3, 16, 1 << 20] {
                let actual = loopback_probs_with(&circuit, size, chunk, relabel);
                assert_eq!(expected.len(), actual.len());
                for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
                    assert!(
                        (e - a).abs() < TOL,
                        "size {size} chunk {chunk} relabel {relabel}: prob[{i}] expected {e}, got {a}"
                    );
                }
            }
        }
    }
}

#[test]
fn exchange_counters_track_communication() {
    relax_min_local_qubits();
    // A single rank keeps every qubit local, so no gate exchanges.
    let messages = run_ranks(1, |ctx| {
        let mut dist = DistributedStatevectorBackend::new(ctx, SEED);
        dist.init(4, 0).unwrap();
        dist.apply(&inst_h(3)).unwrap();
        dist.exchange_messages()
    });
    assert_eq!(messages[0], 0, "single rank never exchanges");

    // At 2 ranks qubit 3 is global and the local slice is 8 amplitudes. The
    // diagonal Z and Rz are free. Direct mode exchanges the full slice per H.
    // Relabel mode pays one half-slice exchange for the first H, after which
    // qubit 3 is local and the second H is free.
    let circuit = {
        let mut b = CircuitBuilder::new(4);
        b.z(3).rz(0.3, 3).h(3).h(3);
        b.build()
    };
    let direct = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    assert_eq!(
        direct,
        (2, 16),
        "two global H gates exchange the slice twice"
    );
    let relabeled = loopback_exchange_stats(&circuit, 2, usize::MAX, true);
    assert_eq!(relabeled, (1, 4), "one relabel moves half the slice once");
}

#[test]
fn relabel_makes_global_swap_free() {
    relax_min_local_qubits();
    let circuit = {
        let mut b = CircuitBuilder::new(5);
        b.x(0).swap(0, 4);
        b.build()
    };
    let direct = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    let relabeled = loopback_exchange_stats(&circuit, 2, usize::MAX, true);
    assert_eq!(direct.0, 1, "direct boundary swap exchanges once");
    assert_eq!(relabeled, (0, 0), "relabel swap is a map update");
}

#[test]
fn relabel_reduces_phased_exchange_volume() {
    relax_min_local_qubits();
    // Activity shifts from the bottom qubits to the top qubits, as after
    // fusion passes that concentrate work. Direct exchange pays for every
    // layer touching the global qubits; relabeling pays two half-slice moves
    // when the working set shifts and the remaining layers run locally.
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..4 {
        b.ry(0.3 + 0.01 * q as f64, q);
    }
    b.cx(0, 1).cx(2, 3);
    for layer in 0..3 {
        for q in 2..n {
            b.ry(0.2 + 0.01 * (layer * n + q) as f64, q);
        }
        b.cx(2, 3).cx(3, 4).cx(4, 5);
    }
    let circuit = b.build();
    let direct = loopback_exchange_stats(&circuit, 4, usize::MAX, false);
    let relabeled = loopback_exchange_stats(&circuit, 4, usize::MAX, true);
    assert_eq!(
        relabeled,
        (2, 16),
        "two half-slice relabels cover every layer"
    );
    assert!(
        relabeled.1 < direct.1 / 4,
        "relabel volume {} should be far below direct volume {}",
        relabeled.1,
        direct.1
    );
}

#[test]
fn tiled_exchange_splits_messages_not_volume() {
    relax_min_local_qubits();
    let circuit = {
        let mut b = CircuitBuilder::new(5);
        b.h(4);
        b.build()
    };
    let full = loopback_exchange_stats(&circuit, 2, 1 << 20, false);
    let tiled = loopback_exchange_stats(&circuit, 2, 4, false);
    assert_eq!(full.0, 1, "full slice is one message");
    assert_eq!(tiled.0, 4, "16 amplitudes in chunks of 4 is four messages");
    assert_eq!(full.1, tiled.1, "total amplitudes exchanged is unchanged");

    let relabel_full = loopback_exchange_stats(&circuit, 2, 1 << 20, true);
    let relabel_tiled = loopback_exchange_stats(&circuit, 2, 4, true);
    assert_eq!(
        relabel_full,
        (1, 8),
        "relabel moves the half slice in one message"
    );
    assert_eq!(
        relabel_tiled,
        (2, 8),
        "8 amplitudes in chunks of 4 is two messages"
    );
}

#[test]
fn boundary_swap_direct_exchanges_half_the_slice() {
    relax_min_local_qubits();
    let circuit = {
        let mut b = CircuitBuilder::new(5);
        b.x(0).swap(0, 4);
        b.build()
    };
    let full = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    assert_eq!(
        full,
        (1, 8),
        "only the moving half of the 16-amplitude slice crosses"
    );
    let tiled = loopback_exchange_stats(&circuit, 2, 4, false);
    assert_eq!(tiled, (2, 8), "8 moving amplitudes in chunks of 4");
    assert_loopback_matches(&circuit, &[2, 4]);
}

#[test]
fn local_controls_cut_the_controlled_exchange_volume() {
    relax_min_local_qubits();
    let x_mat = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    // One local control selects half the slice.
    let single = {
        let mut b = CircuitBuilder::new(5);
        b.h(0).cx(0, 4);
        b.build()
    };
    let stats = loopback_exchange_stats(&single, 2, usize::MAX, false);
    assert_eq!(stats, (1, 8), "one control selects len/2 of the slice");

    // Two local controls select a quarter.
    let double = {
        let mut b = CircuitBuilder::new(5);
        b.h(0).h(1).mcu(x_mat, &[0, 1], 4);
        b.build()
    };
    let stats = loopback_exchange_stats(&double, 2, usize::MAX, false);
    assert_eq!(stats, (1, 4), "two controls select len/4 of the slice");
    let tiled = loopback_exchange_stats(&double, 2, 2, false);
    assert_eq!(tiled, (2, 4), "4 sublattice amplitudes in chunks of 2");

    assert_loopback_matches(&single, &[2, 4]);
    assert_loopback_matches(&double, &[2, 4]);
}

#[test]
fn diagonal_cu_with_global_target_is_communication_free() {
    relax_min_local_qubits();
    let diag = [
        [Complex64::cis(0.3), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::cis(0.7)],
    ];
    // The prep pays for x(4); the trailing h(0) makes the phase visible in
    // probabilities. The diagonal cu itself must add no exchange, so the
    // prep-only circuit and the full circuit report identical counters.
    let prep_only = {
        let mut b = CircuitBuilder::new(5);
        b.x(4).h(0).h(0);
        b.build()
    };
    let with_cu = {
        let mut b = CircuitBuilder::new(5);
        b.x(4).h(0).cu(diag, 0, 4).h(0);
        b.build()
    };
    for relabel in [false, true] {
        let base = loopback_exchange_stats(&prep_only, 2, usize::MAX, relabel);
        let full = loopback_exchange_stats(&with_cu, 2, usize::MAX, relabel);
        assert_eq!(
            base, full,
            "diagonal cu on a global target adds no exchange (relabel {relabel})"
        );
    }
    assert_loopback_matches(&with_cu, &[2, 4]);
}

#[test]
fn multi2q_star_shares_one_exchange_per_run() {
    relax_min_local_qubits();
    // Fan-out onto one global qubit, the syndrome-extraction shape: three
    // same-partner entries share a single exchange.
    let c = |re: f64| Complex64::new(re, 0.0);
    let z = c(0.0);
    let cx_mat = [
        [c(1.0), z, z, z],
        [z, c(1.0), z, z],
        [z, z, z, c(1.0)],
        [z, z, c(1.0), z],
    ];
    let cry_mat = |theta: f64| {
        let (sin, cos) = (theta / 2.0).sin_cos();
        [
            [c(1.0), z, z, z],
            [z, c(1.0), z, z],
            [z, z, c(cos), c(-sin)],
            [z, z, c(sin), c(cos)],
        ]
    };
    let mut circuit = Circuit::new(5, 0);
    {
        let gates = vec![(0, 4, cx_mat), (1, 4, cry_mat(0.3)), (2, 4, cry_mat(0.8))];
        for q in 0..3 {
            circuit.add_gate(crate::gates::Gate::H, &[q]);
        }
        circuit.add_gate(
            crate::gates::Gate::Multi2q(Box::new(crate::gates::Multi2qData { gates })),
            &[0, 1, 2, 4],
        );
    }
    let stats = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    assert_eq!(
        stats,
        (1, 16),
        "the three-entry run exchanges the slice once, not per entry"
    );
    assert_loopback_matches(&circuit, &[2, 4]);
}

#[test]
fn two_global_fused_2q_exchanges_two_slices() {
    use crate::gates::Gate;
    relax_min_local_qubits();
    // Qubits 3 and 4 are the two rank bits at 4 ranks; the slice is 8
    // amplitudes. The butterfly exchanges one slice per rank bit instead of
    // gathering three, and every rank pays the same.
    let mut circuit = Circuit::new(5, 0);
    circuit.add_gate(Gate::Fused2q(Box::new(dense_2q())), &[3, 4]);
    for stats in loopback_exchange_stats_all(&circuit, 4, usize::MAX, false) {
        assert_eq!(stats, (2, 16), "one slice per rank bit");
    }
    let tiled = loopback_exchange_stats(&circuit, 4, 3, false);
    assert_eq!(
        tiled,
        (6, 16),
        "8 amplitudes in tiles of 3 is three messages per step"
    );

    // Against the dense reference at 4 ranks, and at 8 ranks where the group of
    // four shares a third rank bit; tiles of 1, 3, and 4 cover the boundaries.
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.ry(0.4, n - 2).rz(0.9, n - 1).cx(0, n - 1);
    let mut circuit = b.build();
    circuit.add_gate(Gate::Fused2q(Box::new(dense_2q())), &[n - 2, n - 1]);
    assert_loopback_matches(&circuit, &[4, 8]);
    let expected = reference_probs(&circuit);
    for chunk in [1usize, 3, 4] {
        let actual = loopback_probs_with(&circuit, 4, chunk, false);
        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert!(
                (e - a).abs() < TOL,
                "chunk {chunk}: prob[{i}] expected {e}, got {a}"
            );
        }
    }
}

#[test]
fn tiled_exchange_covers_two_qubit_and_swap_arms() {
    use crate::gates::{Gate, Multi2qData};
    relax_min_local_qubits();

    // Both-global SWAP at 4 ranks: rank 0 (bits 00) is a fixed point; rank 1
    // (bits 01) swaps its 8-amplitude slice with rank 2.
    let mut swap = Circuit::new(5, 0);
    swap.add_gate(Gate::X, &[0]);
    swap.add_gate(Gate::Swap, &[3, 4]);
    let full = loopback_exchange_stats_all(&swap, 4, usize::MAX, false);
    assert_eq!(full[0], (0, 0), "equal rank bits hold fixed points");
    assert_eq!(full[1], (1, 8), "differing rank bits swap the slice once");
    let tiled = loopback_exchange_stats_all(&swap, 4, 3, false);
    assert_eq!(
        tiled[1],
        (3, 8),
        "8 amplitudes in tiles of 3 is three messages"
    );
    assert_eq!(
        loopback_state_with(&swap, 4, usize::MAX, false),
        loopback_state_with(&swap, 4, 3, false),
        "tiling a swap is a pure copy"
    );

    // One global qubit at 2 ranks: the slice is 16 amplitudes and a tile holds
    // whole pair blocks of the local qubit, so the chunk rounds down to the
    // block and never below it.
    let one_global = |q0: usize, q1: usize| {
        let mut c = Circuit::new(5, 0);
        for q in 0..3 {
            c.add_gate(Gate::H, &[q]);
        }
        c.add_gate(Gate::Fused2q(Box::new(dense_2q())), &[q0, q1]);
        c
    };
    let low = one_global(0, 4);
    assert_eq!(loopback_exchange_stats(&low, 2, usize::MAX, false), (1, 16));
    assert_eq!(
        loopback_exchange_stats(&low, 2, 4, false),
        (4, 16),
        "blocks of 2 tile evenly into chunks of 4"
    );
    assert_eq!(
        loopback_exchange_stats(&low, 2, 3, false),
        (8, 16),
        "a chunk of 3 rounds down to one block of 2"
    );
    assert_eq!(
        loopback_exchange_stats(&low, 2, 1, false),
        (8, 16),
        "a chunk below the block is raised to one block"
    );
    let high = one_global(4, 2);
    assert_eq!(
        loopback_exchange_stats(&high, 2, 4, false),
        (2, 16),
        "blocks of 8 raise a chunk of 4 to one block"
    );

    // A same-partner run tiles by the widest entry's block.
    let mut run = Circuit::new(5, 0);
    for q in 0..3 {
        run.add_gate(Gate::H, &[q]);
    }
    let gates = vec![(0, 4, dense_2q()), (2, 4, dense_2q())];
    run.add_gate(Gate::Multi2q(Box::new(Multi2qData { gates })), &[0, 2, 4]);
    assert_eq!(loopback_exchange_stats(&run, 2, usize::MAX, false), (1, 16));
    assert_eq!(
        loopback_exchange_stats(&run, 2, 4, false),
        (2, 16),
        "the widest block of 8 sets the tile"
    );

    // Tiling changes the message shape only: the amplitudes are bit-identical
    // and match the dense reference.
    for circuit in [&low, &high, &run] {
        let whole = loopback_state_with(circuit, 2, usize::MAX, false);
        for chunk in [1usize, 3, 4] {
            assert_eq!(whole, loopback_state_with(circuit, 2, chunk, false));
        }
        assert_loopback_matches(circuit, &[2, 4]);
    }
}

/// Kronecker product of `Ry(0.3)` and `Rx(0.7)`: a unitary whose sixteen
/// entries are all nonzero, so every coefficient of a 2q path is exercised.
fn dense_2q() -> [[Complex64; 4]; 4] {
    let (s, c) = (0.15f64).sin_cos();
    let ry = [
        [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
        [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
    ];
    let (s, c) = (0.35f64).sin_cos();
    let rx = [
        [Complex64::new(c, 0.0), Complex64::new(0.0, -s)],
        [Complex64::new(0.0, -s), Complex64::new(c, 0.0)],
    ];
    let mut mat = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (r, row) in mat.iter_mut().enumerate() {
        for (col, entry) in row.iter_mut().enumerate() {
            *entry = ry[r >> 1][col >> 1] * rx[r & 1][col & 1];
        }
    }
    mat
}

fn inst_h(q: usize) -> crate::circuit::Instruction {
    crate::circuit::Instruction::Gate {
        gate: crate::gates::Gate::H,
        targets: crate::circuit::smallvec![q],
    }
}

/// Run `circuit` across `size` ranks with the given exchange chunk and relabel
/// setting; return rank 0's `(message_count, amplitude_count)`.
fn loopback_exchange_stats(
    circuit: &Circuit,
    size: usize,
    chunk: usize,
    relabel: bool,
) -> (u64, u64) {
    loopback_exchange_stats_all(circuit, size, chunk, relabel).swap_remove(0)
}

/// [`loopback_exchange_stats`] for every rank, in rank order.
fn loopback_exchange_stats_all(
    circuit: &Circuit,
    size: usize,
    chunk: usize,
    relabel: bool,
) -> Vec<(u64, u64)> {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_exchange_chunk(chunk);
        backend.set_relabel(relabel);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
        (backend.exchange_messages(), backend.exchange_amplitudes())
    })
}

/// Run `circuit` without fusion across `size` ranks and return rank 0's
/// gathered amplitudes, for bit-level comparisons between exchange shapes.
fn loopback_state_with(
    circuit: &Circuit,
    size: usize,
    chunk: usize,
    relabel: bool,
) -> Vec<Complex64> {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_exchange_chunk(chunk);
        backend.set_relabel(relabel);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
        backend.export_statevector().unwrap()
    })
    .swap_remove(0)
}

/// The `distributed/cyclic_wall` bench circuit: `layers` rounds of a seeded Rx
/// or Ry on every qubit followed by a nearest neighbour CX ring, so each layer
/// scans the whole register in index order.
fn cyclic_wall(n: usize, layers: usize, seed: u64) -> Circuit {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n {
            let theta = rng.random_range(0.0..std::f64::consts::TAU);
            let gate = if rng.random_bool(0.5) {
                crate::gates::Gate::Rx(theta)
            } else {
                crate::gates::Gate::Ry(theta)
            };
            circuit.add_gate(gate, &[q]);
        }
        for q in 0..n {
            circuit.add_gate(crate::gates::Gate::Cx, &[q, (q + 1) % n]);
        }
    }
    circuit
}

/// How the wall reaches the backend: `Direct` disables relabeling, `PerGate`
/// feeds one instruction at a time through `apply` (the least recently used
/// relabel path), `Planned` hands `apply_instructions` the whole slice.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WallMode {
    Direct,
    PerGate,
    Planned,
}

/// Run `circuit` across `size` ranks in the given mode and return every rank's
/// `(message_count, amplitude_count)` in rank order.
fn wall_exchange_stats_all(circuit: &Circuit, size: usize, mode: WallMode) -> Vec<(u64, u64)> {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(mode != WallMode::Direct);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        match mode {
            WallMode::PerGate => {
                for instruction in &circuit.instructions {
                    backend.apply(instruction).unwrap();
                }
            }
            WallMode::Direct | WallMode::Planned => {
                backend.apply_instructions(&circuit.instructions).unwrap();
            }
        }
        (backend.exchange_messages(), backend.exchange_amplitudes())
    })
}

/// Rank 0's `(message_count, amplitude_count)` for the three layer cyclic wall
/// at 16 qubits across 4 ranks: 14 local positions against a 16 qubit working
/// set, the adverse case for eviction by last use. Relabel exchanges are
/// symmetric, so every rank reports the same pair in the relabel modes.
fn cyclic_wall_exchange_stats(mode: WallMode) -> (u64, u64) {
    let circuit = cyclic_wall(16, 3, 0xDEAD_BEEF);
    let stats = wall_exchange_stats_all(&circuit, 4, mode);
    if mode != WallMode::Direct {
        assert!(
            stats.iter().all(|&s| s == stats[0]),
            "{mode:?}: relabel exchanges differ across ranks: {stats:?}"
        );
    }
    stats[0]
}

#[test]
fn cyclic_wall_pins_the_exchange_counters_per_mode() {
    relax_min_local_qubits();
    // Direct exchange on rank 0: per layer, a full slice for each of the two
    // rank bit rotations and the control half of the slice for the one CX
    // whose target is a rank bit and whose control is local. Per-gate relabel
    // evicts the qubit the ring reaches next, so it pays far more.
    assert_eq!(
        cyclic_wall_exchange_stats(WallMode::Direct),
        (9, 122880),
        "direct exchange"
    );
    assert_eq!(
        cyclic_wall_exchange_stats(WallMode::PerGate),
        (80, 655360),
        "per-gate relabel with least recently used eviction"
    );
    // Planned windows relabel at most the two rank bit positions per window
    // and evict by furthest next use.
    let planned = cyclic_wall_exchange_stats(WallMode::Planned);
    assert_eq!(planned, (12, 98304), "planned relabel");
}

#[test]
fn noisy_cyclic_wall_uses_lookahead_relabeling() {
    relax_min_local_qubits();
    let circuit = cyclic_wall(16, 3, 0xDEAD_BEEF);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let stats = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        crate::sim::trajectory::run_trajectories_held(
            &mut backend,
            DistributedStatevectorBackend::set_seed,
            &circuit,
            &noise,
            1,
            SEED,
            ResolvedBackend::Distributed,
        )
        .expect("distributed noisy shot");
        (backend.exchange_messages(), backend.exchange_amplitudes())
    });
    assert!(
        stats.iter().all(|&s| s == stats[0]),
        "relabel exchanges differ across ranks: {stats:?}"
    );
    // Matches WallMode::Planned (12 messages, 98,304 amplitudes) rather than
    // WallMode::PerGate (80 messages, 655,360 amplitudes).
    assert_eq!(stats[0], (12, 98304), "noisy lookahead relabel");
}

#[test]
fn rank_bit_kraus_1q_relabels_once_before_reading_rdm() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(6);
    b.rz(0.3, 5);
    let circuit = b.build();
    let gamma = 0.2_f64;
    let keep = (1.0 - gamma).sqrt();
    let r = |re: f64| Complex64::new(re, 0.0);
    let (diag, off, s) = (0.5 * (1.0 + keep), 0.5 * (1.0 - keep), 0.5 * gamma.sqrt());
    let channel = NoiseChannel::Custom {
        kraus: vec![
            [[r(diag), r(off)], [r(off), r(diag)]],
            [[r(s), r(-s)], [r(s), r(-s)]],
        ],
    };
    let noise = NoiseModel {
        after_gate: vec![vec![NoiseEvent {
            channel,
            qubits: smallvec::smallvec![5],
        }]],
        readout: Vec::new(),
    };
    let stats = run_ranks(2, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        crate::sim::trajectory::run_trajectories_held(
            &mut backend,
            DistributedStatevectorBackend::set_seed,
            &circuit,
            &noise,
            1,
            SEED,
            ResolvedBackend::Distributed,
        )
        .expect("rank-bit custom Kraus");
        (backend.exchange_messages(), backend.exchange_amplitudes())
    });
    // One half-slice relabel exchange (16 amplitudes on a 6q/2-rank shard of 32),
    // shared by both the 1q RDM read and the 1q Kraus branch apply.
    assert_eq!(
        stats[0],
        (1, 16),
        "single relabel exchange for rank-bit 1q Kraus"
    );
}

/// The `distributed/steady_state_batched` bench circuit: fused QAOA behind a
/// SWAP that parks circuit qubit 0 on the rank bit, so every fused Rx layer
/// spans one more qubit than there are local positions.
fn steady_state_circuits(n: usize) -> (Circuit, Circuit) {
    let fused =
        crate::circuit::fusion::fuse_circuit(&crate::circuits::qaoa_circuit(n, 3, SEED), true)
            .into_owned();
    let mut prefix = Circuit::new(n, 0);
    prefix.add_gate(crate::gates::Gate::Swap, &[0, n - 1]);
    (prefix, fused)
}

/// Rank 0's `(message_count, amplitude_count)` and amplitudes for the steady
/// state circuit at `n` qubits across 2 ranks in the given relabel mode.
fn steady_state_run(n: usize, mode: WallMode) -> ((u64, u64), Vec<Complex64>) {
    let (prefix, fused) = steady_state_circuits(n);
    run_ranks(2, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(mode != WallMode::Direct);
        backend
            .init(fused.num_qubits, fused.num_classical_bits)
            .unwrap();
        match mode {
            WallMode::PerGate => {
                for instruction in prefix.instructions.iter().chain(&fused.instructions) {
                    backend.apply(instruction).unwrap();
                }
            }
            WallMode::Direct | WallMode::Planned => {
                backend.apply_instructions(&prefix.instructions).unwrap();
                backend.apply_instructions(&fused.instructions).unwrap();
            }
        }
        let stats = (backend.exchange_messages(), backend.exchange_amplitudes());
        (stats, backend.export_statevector().unwrap())
    })
    .swap_remove(0)
}

#[test]
fn steady_state_overflowing_layers_do_not_relabel() {
    // At 20 qubits the Rx layers fuse into batches that need all 20 qubits
    // local against 19 local positions, so one target stays on the rank bit
    // whatever the map: each batch costs whole slice exchanges, and a relabel
    // would add a half slice on top. How many batches the layers form depends on
    // the fusion stage floor, which the host's last-level cache sets, so the
    // test pins the absence of a half slice rather than a count. Planned and
    // per-gate relabel must agree. (At 16 qubits the first two layers stay
    // single Rx gates and both modes relabel twice per layer instead.)
    let (per_gate, per_gate_state) = steady_state_run(20, WallMode::PerGate);
    let (planned, planned_state) = steady_state_run(20, WallMode::Planned);
    assert!(per_gate.1 > 0, "per-gate relabel: {per_gate:?}");
    assert_eq!(per_gate.1 % (1 << 19), 0, "per-gate relabel: {per_gate:?}");
    assert_eq!(planned, per_gate, "planned relabel");
    let (_, direct_state) = steady_state_run(20, WallMode::Direct);
    let (prefix, fused) = steady_state_circuits(20);
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(20, 0).unwrap();
    sv.apply_instructions(&prefix.instructions).unwrap();
    sv.apply_instructions(&fused.instructions).unwrap();
    let dense = sv.export_statevector().unwrap();
    for (label, state) in [
        ("planned", &planned_state),
        ("per-gate", &per_gate_state),
        ("direct", &direct_state),
    ] {
        assert_eq!(state.len(), dense.len(), "{label}");
        for (i, (a, b)) in state.iter().zip(&dense).enumerate() {
            assert!((a - b).norm() < 1e-12, "{label}: amplitude {i}: {a} vs {b}");
        }
    }
}

#[test]
fn cyclic_wall_planned_amplitudes_match_direct_and_dense() {
    relax_min_local_qubits();
    let circuit = cyclic_wall(16, 3, 0xDEAD_BEEF);
    let planned = loopback_state_with(&circuit, 4, usize::MAX, true);
    let direct = loopback_state_with(&circuit, 4, usize::MAX, false);
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(16, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let dense = sv.export_statevector().unwrap();
    assert_eq!(planned.len(), dense.len());
    assert_eq!(planned, direct, "planned vs direct exchange");
    assert_eq!(planned, dense, "planned vs single-rank statevector");
}

#[test]
fn reports_global_qubit_count_for_single_rank() {
    let ctx = DistributedContext::serial();
    let mut dist = DistributedStatevectorBackend::new(ctx, SEED);
    dist.init(5, 0).unwrap();
    assert_eq!(dist.num_qubits(), 5);
    assert!(dist.supports_fused_gates());
}

/// Run distributed multi-shot sampling across simulated ranks. Returns the
/// shots for every rank and the largest allgather block sent by any rank.
fn loopback_shots(
    circuit: &Circuit,
    size: usize,
    num_shots: usize,
) -> (Vec<Vec<Vec<bool>>>, usize) {
    run_ranks_max_gather(size, |ctx| {
        let kind = crate::sim::BackendKind::StatevectorDistributed { context: ctx };
        crate::sim::run_shots_with(
            kind,
            circuit,
            num_shots,
            SEED,
            &ResolvedLimits::process_default(),
        )
        .expect("distributed shots")
        .shots
    })
}

/// Sample shots through the production dense sampler, so the comparison
/// tests prove distributed sampling reproduces the real dense path.
fn dense_reference_shots(circuit: &Circuit, num_shots: usize) -> Vec<Vec<bool>> {
    let stripped = circuit.without_measurements();
    crate::sim::shots::sample_shots(
        &crate::sim::Probabilities::Dense(reference_probs(&stripped)),
        &circuit.measurement_map(),
        circuit.num_classical_bits,
        num_shots,
        SEED,
    )
}

#[test]
fn shots_terminal_uniform_match_dense_across_rank_counts() {
    relax_min_local_qubits();
    let mut circuit = Circuit::new(4, 4);
    for q in 0..4 {
        circuit.add_gate(crate::gates::Gate::H, &[q]);
    }
    for q in 0..4 {
        circuit.add_measure(q, q);
    }
    let expected = dense_reference_shots(&circuit, 64);
    for size in [1usize, 2, 4] {
        let (per_rank, _) = loopback_shots(&circuit, size, 64);
        for shots in &per_rank {
            assert_eq!(shots, &expected, "size {size}");
        }
    }
}

#[test]
fn shots_terminal_ghz_match_dense_across_rank_counts() {
    relax_min_local_qubits();
    let mut circuit = Circuit::new(4, 4);
    circuit.add_gate(crate::gates::Gate::H, &[0]);
    for q in 0..3 {
        circuit.add_gate(crate::gates::Gate::Cx, &[q, q + 1]);
    }
    for q in 0..4 {
        circuit.add_measure(q, q);
    }
    let expected = dense_reference_shots(&circuit, 100);
    let mut saw = [false, false];
    for shot in &expected {
        assert!(
            shot.iter().all(|&b| b == shot[0]),
            "GHZ shot must be uniform"
        );
        saw[shot[0] as usize] = true;
    }
    assert!(saw[0] && saw[1], "100 GHZ shots should hit both outcomes");
    for size in [1usize, 2, 4] {
        let (per_rank, _) = loopback_shots(&circuit, size, 100);
        for shots in &per_rank {
            assert_eq!(shots, &expected, "size {size}");
        }
    }
}

#[test]
fn shots_restore_relabeled_qubits_before_sampling() {
    relax_min_local_qubits();
    // The swap leaves q3 = 1. At 2 and 4 ranks, q3 is a rank bit, so relabeling
    // turns the swap into a map update and sampling must first restore the
    // relabeled qubits to their circuit positions.
    let mut circuit = Circuit::new(4, 4);
    circuit.add_gate(crate::gates::Gate::X, &[0]);
    circuit.add_gate(crate::gates::Gate::Swap, &[0, 3]);
    for q in 0..4 {
        circuit.add_measure(q, q);
    }
    for size in [1usize, 2, 4] {
        let (per_rank, _) = loopback_shots(&circuit, size, 8);
        for shots in &per_rank {
            for shot in shots {
                assert_eq!(shot, &vec![false, false, false, true], "size {size}");
            }
        }
    }
}

#[test]
fn shots_sample_without_dense_gather() {
    relax_min_local_qubits();
    let mut circuit = Circuit::new(6, 6);
    for q in 0..6 {
        circuit.add_gate(crate::gates::Gate::H, &[q]);
    }
    for q in 0..6 {
        circuit.add_measure(q, q);
    }
    let (per_rank, max_gather) = loopback_shots(&circuit, 4, 32);
    for shots in &per_rank {
        assert_eq!(shots, &per_rank[0], "shots must be identical on every rank");
    }
    assert_eq!(
        max_gather, 1,
        "terminal sampling must only gather one mass value per rank"
    );
}

#[test]
fn shots_indices_match_dense_draws_at_four_ranks() {
    relax_min_local_qubits();
    let n = 6;
    let shots = 200;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(crate::gates::Gate::H, &[q]);
    }
    circuit.add_gate(crate::gates::Gate::Cx, &[0, n - 1]);
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    let stripped = circuit.without_measurements();
    let expected: Vec<u64> = dense_reference_shots(&circuit, shots)
        .iter()
        .map(|bits| {
            bits.iter()
                .enumerate()
                .fold(0u64, |acc, (q, &b)| acc | ((b as u64) << q))
        })
        .collect();

    let (per_rank, max_gather) = run_ranks_max_gather(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend
            .init(stripped.num_qubits, stripped.num_classical_bits)
            .expect("init");
        backend
            .apply_instructions(&stripped.instructions)
            .expect("apply");
        backend
            .sample_state_indices(shots, SEED)
            .expect("sample indices")
    });
    for indices in &per_rank {
        assert_eq!(indices, &expected);
    }
    assert!(
        max_gather <= 1,
        "index transport must not gather a dense block"
    );
}

// A state above 53 qubits cannot be allocated in a test, so the transport is
// checked directly: indices with the top bit set round trip exactly through
// uneven blocks, which an f64 reduction could not carry.
#[test]
fn loopback_allgatherv_u64_round_trips_uneven_wide_blocks() {
    let size = 4;
    let counts: Vec<usize> = (1..=size).collect();
    let block = |rank: usize| -> Vec<u64> {
        (0..counts[rank])
            .map(|i| (1u64 << 63) | (1u64 << 53) | ((rank as u64) << 8) | i as u64)
            .collect()
    };
    let expected: Vec<u64> = (0..size).flat_map(block).collect();
    let per_rank = run_ranks(size, |ctx| {
        ctx.comm().allgatherv_u64(&block(ctx.rank()), &counts)
    });
    for gathered in &per_rank {
        assert_eq!(gathered, &expected);
    }
}

// A slice of 2^30 amplitudes is past the MPI `int` count but too large for a
// test, so the loopback transport is given a small count limit instead. Every
// collective and exchange must then split into calls under it and still move
// the same data, so results match an unlimited run bit for bit.
#[test]
fn loopback_transport_splits_calls_past_the_count_limit() {
    relax_min_local_qubits();
    let n = 8;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.ry(0.7, 6)
        .rx(1.1, 7)
        .cx(0, 7)
        .cz(2, 6)
        .ry(-0.4, 7)
        .cx(7, 1);
    let circuit = b.build();
    let observables = vec![
        vec![PauliTerm::x(n - 1)],
        vec![PauliTerm::y(n - 2), PauliTerm::x(3), PauliTerm::z(n - 1)],
    ];
    let shots = 100;

    let run = |ctx: std::sync::Arc<DistributedContext>, relabel: bool| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(relabel);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .expect("init");
        backend
            .apply_instructions(&circuit.instructions)
            .expect("apply");
        (
            backend.probabilities().expect("probabilities"),
            backend.export_statevector().expect("export"),
            backend
                .pauli_expectations(&observables)
                .expect("expectations"),
            backend.reduced_density_matrix_1q(n - 1).expect("rdm"),
            backend.sample_state_indices(shots, SEED).expect("samples"),
        )
    };

    let size = 4;
    let count_limit = 40;
    for relabel in [true, false] {
        let expected = run_ranks(size, |ctx| run(ctx, relabel));
        let (limited, _) = run_ranks_max_exchange(size, count_limit, |ctx| run(ctx, relabel));
        assert_eq!(limited, expected, "relabel {relabel}");
    }
}

#[test]
fn shots_mid_circuit_match_across_rank_counts() {
    relax_min_local_qubits();
    let mut circuit = Circuit::new(4, 2);
    circuit.add_gate(crate::gates::Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_gate(crate::gates::Gate::Cx, &[0, 1]);
    circuit.add_measure(1, 1);
    let (reference, _) = loopback_shots(&circuit, 1, 20);
    let expected = &reference[0];
    let mut saw = [false, false];
    for shot in expected {
        assert_eq!(shot[0], shot[1], "copied bit must match the measured bit");
        saw[shot[0] as usize] = true;
    }
    assert!(
        saw[0] && saw[1],
        "20 fair coin shots should hit both outcomes"
    );
    for size in [2usize, 4] {
        let (per_rank, _) = loopback_shots(&circuit, size, 20);
        for shots in &per_rank {
            assert_eq!(shots, expected, "size {size}");
        }
    }
}

/// Five qubits, so four ranks leave three local positions and the top two qubits
/// start on rank bits. A mid-circuit measurement guards a region, so shots apply
/// different gate streams and the noise model carries guarded slots.
fn noisy_circuit() -> Circuit {
    let mut b = CircuitBuilder::new_with_classical(5, 5);
    b.h(0).ry(0.7, 4).cx(0, 3).rx(1.1, 2).cx(4, 1).h(3);
    b.measure(3, 0);
    b.guarded(crate::circuit::ClassicalCondition::BitIsOne(0), |body| {
        body.x(4).ry(0.4, 1);
    });
    b.cx(2, 4).ry(1.3, 0).h(4).cx(1, 0);
    for q in 0..5 {
        b.measure(q, q);
    }
    b.build()
}

/// Two events per slot, cycling through `channels` and over every qubit, rank-bit
/// qubits included, with readout error on one bit.
fn cycled_noise(circuit: &Circuit, channels: &[NoiseChannel]) -> NoiseModel {
    let n = circuit.num_qubits;
    let mut after_gate = vec![Vec::new(); circuit.noise_slot_count()];
    for (slot, events) in after_gate.iter_mut().enumerate() {
        for k in 0..2 {
            let channel = channels[(2 * slot + k) % channels.len()].clone();
            let q = (3 * slot + k) % n;
            let qubits = if channel.num_qubits() == 2 {
                crate::circuit::smallvec![q, (q + 2) % n]
            } else {
                crate::circuit::smallvec![q]
            };
            events.push(NoiseEvent { channel, qubits });
        }
    }
    let mut readout = vec![None; circuit.num_classical_bits];
    readout[1] = Some(ReadoutError {
        p01: 0.05,
        p10: 0.08,
    });
    NoiseModel {
        after_gate,
        readout,
    }
}

fn real(re: f64) -> Complex64 {
    Complex64::new(re, 0.0)
}

/// Amplitude damping in the X basis: the branch weights read `<X>`, so they
/// depend on the qubit's coherence and not only on its populations.
fn x_basis_damping(gamma: f64) -> NoiseChannel {
    let keep = (1.0 - gamma).sqrt();
    let (a, b) = (0.5 * (1.0 + keep), 0.5 * (1.0 - keep));
    let s = 0.5 * gamma.sqrt();
    NoiseChannel::Custom {
        kraus: vec![
            [[real(a), real(b)], [real(b), real(a)]],
            [[real(s), real(-s)], [real(s), real(-s)]],
        ],
    }
}

/// Joint decay `|11> -> |00>` after a Hadamard on the high qubit, so the branch
/// weights read the pair's coherence.
fn pair_damping(gamma: f64) -> NoiseChannel {
    let mut keep = [[real(0.0); 4]; 4];
    let mut decay = [[real(0.0); 4]; 4];
    for (t, row) in keep.iter_mut().enumerate().take(3) {
        row[t] = real(1.0);
    }
    keep[3][3] = real((1.0 - gamma).sqrt());
    decay[0][3] = real(gamma.sqrt());
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let after_h = |a: [[Complex64; 4]; 4]| {
        let mut k = [[real(0.0); 4]; 4];
        for (t, row) in k.iter_mut().enumerate() {
            for (u, entry) in row.iter_mut().enumerate() {
                for m in (u & 1..4).step_by(2) {
                    let sign = if (m >> 1) & (u >> 1) == 1 { -h } else { h };
                    *entry += a[t][m] * sign;
                }
            }
        }
        k
    };
    NoiseChannel::Kraus2q {
        kraus: vec![after_h(keep), after_h(decay)],
    }
}

fn noisy_channel_sets() -> Vec<(&'static str, Vec<NoiseChannel>)> {
    let thermal = |t1, t2, gate_time, excited_population| NoiseChannel::ThermalRelaxation {
        t1,
        t2,
        gate_time,
        excited_population,
    };
    vec![
        (
            "depolarizing",
            vec![
                NoiseChannel::Depolarizing { p: 0.1 },
                NoiseChannel::Pauli {
                    px: 0.02,
                    py: 0.05,
                    pz: 0.03,
                },
                NoiseChannel::TwoQubitDepolarizing { p: 0.15 },
            ],
        ),
        (
            "amplitude damping",
            vec![
                NoiseChannel::AmplitudeDamping { gamma: 0.2 },
                NoiseChannel::PhaseDamping { gamma: 0.15 },
            ],
        ),
        (
            "thermal relaxation",
            vec![
                thermal(40.0, 55.0, 6.0, 0.0),
                thermal(30.0, 50.0, 4.0, 0.25),
            ],
        ),
        ("custom 1q kraus", vec![x_basis_damping(0.3)]),
        (
            "2q kraus",
            vec![pair_damping(0.35), NoiseChannel::Depolarizing { p: 0.05 }],
        ),
        (
            "leakage and quasi-static",
            vec![
                NoiseChannel::Leakage { p: 0.1 },
                NoiseChannel::Seepage { p: 0.3 },
                NoiseChannel::LeakageTransport { p: 0.4 },
                NoiseChannel::QuasiStatic {
                    axis: crate::sim::unified_pauli::PauliAxis::Z,
                    weights: vec![(0, 0.3), (1, 0.1)],
                },
                NoiseChannel::QuasiStatic {
                    axis: crate::sim::unified_pauli::PauliAxis::X,
                    weights: vec![(1, 0.2)],
                },
                NoiseChannel::AmplitudeDamping { gamma: 0.1 },
            ],
        ),
    ]
}

/// The host statevector's serial trajectory loop, one backend built per shot.
fn host_noisy_shots(circuit: &Circuit, noise: &NoiseModel, shots: usize) -> ShotsResult {
    crate::sim::trajectory::run_trajectories(
        |s| Box::new(StatevectorBackend::new(s)),
        circuit,
        noise,
        shots,
        SEED,
        true,
        ResolvedBackend::Statevector,
    )
    .expect("host trajectories")
}

// Records are compared bit for bit: every rank draws from the host's per-shot
// streams, and a branch weight differs from the host's only by summation order,
// which moves a draw only when it lands within a few ulps of a branch edge.
#[test]
fn noisy_shots_match_the_host_trajectories_across_rank_counts() {
    relax_min_local_qubits();
    let circuit = noisy_circuit();
    let shots = 64;
    for (name, channels) in noisy_channel_sets() {
        let noise = cycled_noise(&circuit, &channels);
        noise.validate_for(&circuit).expect("valid model");
        let expected = host_noisy_shots(&circuit, &noise, shots);
        assert!(
            expected.counts().len() > 1,
            "{name}: the reference must spread over several records"
        );
        for size in [1usize, 2, 4] {
            let per_rank = run_ranks(size, |ctx| {
                simulate(&circuit)
                    .distributed(ctx)
                    .noise(&noise)
                    .seed(SEED)
                    .shots(shots)
                    .expect("distributed noisy shots")
            });
            for result in &per_rank {
                assert_eq!(result.shots, expected.shots, "{name}, {size} ranks");
                assert_eq!(result.leaked, expected.leaked, "{name}, {size} ranks");
                assert_eq!(result.metadata.backend, ResolvedBackend::Distributed);
            }
        }
    }
}

// The direct exchange paths, for gates, one-qubit matrices and the partner read
// of a rank-bit qubit's coherence, on one backend reseeded per shot.
#[test]
fn noisy_shots_without_relabeling_match_the_host_trajectories() {
    relax_min_local_qubits();
    let circuit = noisy_circuit();
    let shots = 32;
    for (name, channels) in noisy_channel_sets() {
        let noise = cycled_noise(&circuit, &channels);
        let expected = host_noisy_shots(&circuit, &noise, shots);
        for size in [2usize, 4] {
            let per_rank = run_ranks(size, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(false);
                crate::sim::trajectory::run_trajectories_held(
                    &mut backend,
                    DistributedStatevectorBackend::set_seed,
                    &circuit,
                    &noise,
                    shots,
                    SEED,
                    ResolvedBackend::Distributed,
                )
                .expect("distributed noisy shots")
            });
            for result in &per_rank {
                assert_eq!(result.shots, expected.shots, "{name}, {size} ranks");
                assert_eq!(result.leaked, expected.leaked, "{name}, {size} ranks");
            }
        }
    }
}

// Ranks handed different models would issue different collectives part way
// through a shot; the run fails on every rank before the first one.
#[test]
fn noisy_shots_fail_on_every_rank_when_the_ranks_disagree() {
    relax_min_local_qubits();
    let circuit = noisy_circuit();
    for size in [2usize, 4] {
        let errors = run_ranks(size, |ctx| {
            let gamma = if ctx.rank() == 1 { 0.3 } else { 0.2 };
            let noise = cycled_noise(&circuit, &[NoiseChannel::AmplitudeDamping { gamma }]);
            simulate(&circuit)
                .distributed(ctx)
                .noise(&noise)
                .seed(SEED)
                .shots(8)
                .unwrap_err()
        });
        for err in errors {
            assert!(
                matches!(&err, PrismError::BackendUnsupported { operation, .. }
                    if operation.contains("differs")),
                "{size} ranks: {err}"
            );
        }
    }
}

// A cap each rank resolves for itself can reject a run on one rank alone: at
// `init`, or for a pair channel, at validation. Every rank fails with it.
#[test]
fn noisy_shots_fail_on_every_rank_when_one_rank_rejects() {
    relax_min_local_qubits();
    let circuit = noisy_circuit();
    let cases = [
        (
            "statevector cap",
            vec![NoiseChannel::AmplitudeDamping { gamma: 0.2 }],
            crate::Limits {
                max_statevector_qubits: Some(1),
                ..Default::default()
            },
        ),
        (
            "export cap",
            vec![pair_damping(0.35)],
            crate::Limits {
                max_export_qubits: Some(2),
                ..Default::default()
            },
        ),
    ];
    for (name, channels, tight) in &cases {
        let noise = cycled_noise(&circuit, channels);
        for size in [2usize, 4] {
            let errors = run_ranks(size, |ctx| {
                let rank = ctx.rank();
                let limits = if rank == 1 {
                    *tight
                } else {
                    crate::Limits::default()
                };
                let err = simulate(&circuit)
                    .distributed(ctx)
                    .limits(limits)
                    .noise(&noise)
                    .seed(SEED)
                    .shots(8)
                    .unwrap_err();
                (rank, err)
            });
            for (rank, err) in errors {
                if rank == 1 {
                    assert!(
                        matches!(err, PrismError::ResourceLimit(_)),
                        "{name}, {size} ranks: {err}"
                    );
                } else {
                    assert!(
                        matches!(&err, PrismError::BackendUnsupported { operation, .. }
                            if operation.contains("rank 1 rejected")),
                        "{name}, {size} ranks, rank {rank}: {err}"
                    );
                }
            }
        }
    }
}

// Seeds and shot counts enter the fingerprint as well as the model.
#[test]
fn noisy_shots_fail_on_every_rank_when_seed_or_shot_count_differs() {
    relax_min_local_qubits();
    let circuit = noisy_circuit();
    let noise = cycled_noise(&circuit, &[NoiseChannel::AmplitudeDamping { gamma: 0.2 }]);
    for differing in ["seed", "shots"] {
        let errors = run_ranks(2, |ctx| {
            let rank = ctx.rank();
            let (seed, shots) = match differing {
                "seed" => (SEED + rank as u64, 8),
                _ => (SEED, 8 + rank),
            };
            simulate(&circuit)
                .distributed(ctx)
                .noise(&noise)
                .seed(seed)
                .shots(shots)
                .unwrap_err()
        });
        for err in errors {
            assert!(
                matches!(&err, PrismError::BackendUnsupported { operation, .. }
                    if operation.contains("differs")),
                "{differing}: {err}"
            );
        }
    }
}

// Three qubits on four ranks leave one local position, so a pair's block cannot be
// made local and each two-qubit Kraus event reads the gathered state.
#[test]
fn noisy_shots_gather_the_state_when_a_pair_cannot_be_local() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new_with_classical(3, 3);
    b.h(0).ry(0.9, 1).cx(0, 2).h(2).cx(1, 0).ry(0.6, 2);
    for q in 0..3 {
        b.measure(q, q);
    }
    let circuit = b.build();
    let noise = cycled_noise(&circuit, &[pair_damping(0.35)]);
    let shots = 32;
    let expected = host_noisy_shots(&circuit, &noise, shots);
    assert!(expected.counts().len() > 1);
    let per_rank = run_ranks(4, |ctx| {
        simulate(&circuit)
            .distributed(ctx)
            .noise(&noise)
            .seed(SEED)
            .shots(shots)
            .expect("distributed noisy shots")
    });
    for result in &per_rank {
        assert_eq!(result.shots, expected.shots);
    }
}

// The plan applies the export cap the run checks before the first shot.
#[test]
fn noisy_shot_plan_reports_the_pair_export_cap() {
    relax_min_local_qubits();
    let circuit = noisy_circuit();
    let noise = cycled_noise(&circuit, &[pair_damping(0.35)]);
    let tight = crate::Limits {
        max_export_qubits: Some(2),
        ..Default::default()
    };
    let plans = run_ranks(2, |ctx| {
        let tight_plan = simulate(&circuit)
            .distributed(ctx.clone())
            .limits(tight)
            .noise(&noise)
            .seed(SEED)
            .plan(crate::Query::Shots(8))
            .expect("plan");
        let default_plan = simulate(&circuit)
            .distributed(ctx)
            .noise(&noise)
            .seed(SEED)
            .plan(crate::Query::Shots(8))
            .expect("plan");
        (tight_plan.would_fail, default_plan.would_fail)
    });
    for (tight, default) in plans {
        assert!(
            matches!(tight, Some(PrismError::ResourceLimit(_))),
            "{tight:?}"
        );
        assert!(default.is_none(), "{default:?}");
    }
}

/// Statevector reference for `circuit` with its instructions applied unfused.
fn reference_backend(circuit: &Circuit) -> StatevectorBackend {
    let mut backend = StatevectorBackend::new(SEED);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .expect("init");
    backend
        .apply_instructions(&circuit.instructions)
        .expect("apply");
    backend
}

fn assert_rdm_close(expected: &[Complex64], actual: &[Complex64], context: &str) {
    assert_eq!(expected.len(), actual.len(), "{context}: length");
    for (i, (e, a)) in expected.iter().zip(actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-12,
            "{context}: entry {i} expected {e}, got {a}"
        );
    }
}

/// Kept sets read off the qubit map the run left behind, so each names the
/// physical layout it covers: all local, all on rank bits, mixed, and wider
/// than the local positions. No set lists its qubits in ascending order.
fn rdm_cases(backend: &DistributedStatevectorBackend) -> Vec<(&'static str, Vec<usize>)> {
    let local = backend.local_qubits();
    let n = backend.num_qubits;
    let on_rank: Vec<usize> = (0..n)
        .rev()
        .filter(|&q| backend.qubit_map[q] >= local)
        .collect();
    let in_slice: Vec<usize> = (0..n)
        .rev()
        .filter(|&q| backend.qubit_map[q] < local)
        .collect();
    vec![
        ("all local", vec![in_slice[1], in_slice[2], in_slice[0]]),
        ("all on rank bits", on_rank.clone()),
        ("mixed", vec![in_slice[1], on_rank[0], in_slice[0]]),
        ("wider than the slice", (0..=local).rev().collect()),
    ]
}

// Kept qubits on rank bits are relabeled local before the rank-local fold;
// with relabeling off the map comes back to the identity afterwards.
#[test]
fn reduced_density_matrix_matches_the_statevector_across_rank_counts() {
    relax_min_local_qubits();
    let n = 6;
    let circuit = crate::circuits::random_circuit(n, 6, SEED);
    let mut reference = reference_backend(&circuit);

    for &relabel in &[true, false] {
        for size in [2usize, 4] {
            let per_rank = run_ranks(size, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(relabel);
                backend
                    .init(circuit.num_qubits, circuit.num_classical_bits)
                    .expect("init");
                backend
                    .apply_instructions(&circuit.instructions)
                    .expect("apply");
                let local = backend.local_qubits();
                let mut out = Vec::new();
                for (name, kept) in rdm_cases(&backend) {
                    let rho = backend
                        .reduced_density_matrix(&kept)
                        .expect("distributed reduced density matrix");
                    if relabel && kept.len() <= local {
                        assert!(
                            kept.iter().all(|&q| backend.qubit_map[q] < local),
                            "{name}: kept qubits must sit local after the call"
                        );
                    }
                    if !relabel {
                        assert!(backend.map_identity, "{name}: map must be the identity");
                    }
                    out.push((name, kept, rho));
                }
                out
            });
            for (name, kept, rho) in &per_rank[0] {
                let expected = reference.reduced_density_matrix(kept).expect("reference");
                assert_rdm_close(
                    &expected,
                    rho,
                    &format!("size {size} relabel {relabel} {name} {kept:?}"),
                );
            }
            for other in &per_rank[1..] {
                assert_eq!(other, &per_rank[0], "ranks must agree bit for bit");
            }
        }
    }

    let kept = [4usize, 1, 5];
    let expected = reference.reduced_density_matrix(&kept).expect("reference");
    for rho in run_ranks(4, |ctx| {
        crate::simulate(&circuit)
            .distributed(ctx)
            .seed(SEED)
            .reduced_density_matrix(&kept)
            .expect("distributed reduced density matrix")
            .data
    }) {
        assert_rdm_close(&expected, &rho, "simulate");
    }
}

// A qubit on a rank bit splits its coherence sum across the partner pair; a
// small exchange chunk covers the tiled exchange.
#[test]
fn reduced_density_matrix_1q_matches_the_statevector_across_rank_counts() {
    relax_min_local_qubits();
    let n = 6;
    let circuit = crate::circuits::random_circuit(n, 6, SEED);
    let reference = reference_backend(&circuit);
    let expected: Vec<_> = (0..n)
        .map(|q| reference.reduced_density_matrix_1q(q).expect("reference"))
        .collect();

    for &relabel in &[true, false] {
        for size in [2usize, 4] {
            for chunk in [usize::MAX, 3] {
                let per_rank = run_ranks(size, |ctx| {
                    let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                    backend.set_relabel(relabel);
                    backend.set_exchange_chunk(chunk);
                    backend
                        .init(circuit.num_qubits, circuit.num_classical_bits)
                        .expect("init");
                    backend
                        .apply_instructions(&circuit.instructions)
                        .expect("apply");
                    let map = backend.qubit_map.clone();
                    let rhos: Vec<_> = (0..n)
                        .map(|q| backend.reduced_density_matrix_1q(q).expect("distributed"))
                        .collect();
                    assert_eq!(backend.qubit_map, map, "a &self read must not relabel");
                    rhos
                });
                for rhos in &per_rank {
                    for (q, (e, a)) in expected.iter().zip(rhos).enumerate() {
                        assert_rdm_close(
                            e.as_flattened(),
                            a.as_flattened(),
                            &format!("size {size} relabel {relabel} chunk {chunk} qubit {q}"),
                        );
                    }
                }
            }
        }
    }
}

// The relabel a reduced density matrix makes must be visible to every later
// gate and measurement through the qubit map.
#[test]
fn gates_and_measurements_after_a_reduced_density_matrix_follow_the_statevector() {
    relax_min_local_qubits();
    let n = 6;
    let prefix = crate::circuits::random_circuit(n, 4, SEED);
    let mut b = CircuitBuilder::new_with_classical(n, 3);
    b.h(5).ry(0.7, 4).cx(5, 0).rx(1.3, 1).measure(5, 0);
    b.ry(0.4, 0).cx(4, 2).h(3).measure(0, 1).cx(1, 5).ry(0.9, 4);
    b.measure(4, 2).h(2).cx(3, 4);
    let suffix = b.build();

    let mut reference = StatevectorBackend::new(SEED);
    reference.init(n, suffix.num_classical_bits).expect("init");
    for circuit in [&prefix, &suffix] {
        reference
            .apply_instructions(&circuit.instructions)
            .expect("apply");
    }
    let expected_probs = reference.probabilities().expect("probabilities");
    let expected_bits = reference.classical_results().to_vec();

    for &relabel in &[true, false] {
        for size in [2usize, 4] {
            let per_rank = run_ranks(size, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(relabel);
                backend.init(n, suffix.num_classical_bits).expect("init");
                backend
                    .apply_instructions(&prefix.instructions)
                    .expect("prefix");
                let local = backend.local_qubits();
                let mut kept: Vec<usize> =
                    (0..n).filter(|&q| backend.qubit_map[q] >= local).collect();
                kept.push((0..n).find(|&q| backend.qubit_map[q] < local).unwrap());
                let before = backend.qubit_map.clone();
                backend.reduced_density_matrix(&kept).expect("rdm");
                if relabel {
                    assert_ne!(backend.qubit_map, before, "the call must relabel");
                } else {
                    assert!(backend.map_identity);
                }
                backend
                    .apply_instructions(&suffix.instructions)
                    .expect("suffix");
                (
                    backend.probabilities().expect("probabilities"),
                    backend.classical_results().to_vec(),
                )
            });
            for (probs, bits) in &per_rank {
                assert_eq!(bits, &expected_bits, "size {size} relabel {relabel}");
                for (i, (e, a)) in expected_probs.iter().zip(probs).enumerate() {
                    assert!(
                        (e - a).abs() < TOL,
                        "size {size} relabel {relabel}: prob[{i}] expected {e}, got {a}"
                    );
                }
            }
        }
    }
}

#[test]
fn shots_without_measurements_still_validate_configuration() {
    relax_min_local_qubits();
    // Three ranks is not a power of two; the error must surface even though a
    // circuit without measurements needs no execution to produce all false
    // shots. Every rank reaches the same rejection, so none blocks.
    let circuit = Circuit::new(4, 0);
    let failed = run_ranks(3, |ctx| {
        let kind = crate::sim::BackendKind::StatevectorDistributed { context: ctx };
        crate::sim::run_shots_with(kind, &circuit, 8, SEED, &ResolvedLimits::process_default())
            .is_err()
    });
    assert!(
        failed.iter().all(|&f| f),
        "non power of two rank count must error"
    );
}

// A caller holding a `dyn Backend` must reach the rank-local sampler rather
// than the dense probability vector.
#[test]
fn trait_sampling_draws_natively_across_rank_counts() {
    relax_min_local_qubits();
    let n = 4;
    let shots = 32;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(crate::gates::Gate::H, &[q]);
    }
    circuit.add_gate(crate::gates::Gate::Cx, &[0, n - 1]);
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    let stripped = circuit.without_measurements();
    let expected = dense_reference_shots(&circuit, shots);

    for size in [1usize, 2, 4] {
        let (per_rank, max_gather) = run_ranks_max_gather(size, |ctx| {
            let mut backend: Box<dyn Backend> =
                Box::new(DistributedStatevectorBackend::new(ctx, SEED));
            assert!(
                backend.supports_native_sampling(),
                "the trait must advertise the native sampler"
            );
            backend
                .init(stripped.num_qubits, stripped.num_classical_bits)
                .expect("init");
            backend
                .apply_instructions(&stripped.instructions)
                .expect("apply");
            let samples = backend
                .sample_basis_states(shots, SEED)
                .expect("native sampling");
            (0..shots)
                .map(|shot| (0..n).map(|q| samples.bit(shot, q)).collect::<Vec<bool>>())
                .collect::<Vec<Vec<bool>>>()
        });
        for shots in &per_rank {
            assert_eq!(shots, &expected, "size {size}");
        }
        assert!(
            max_gather <= 1,
            "size {size}: the trait sampler must not gather a dense block"
        );
    }
}

// Observables that put X or Y on a rank bit are the case needing an exchange;
// Z on a rank bit is a per-rank sign. The SWAP leaves the qubit map permuted,
// so the masks must be read through it.
#[test]
fn pauli_expectations_match_the_dense_route_across_rank_counts() {
    relax_min_local_qubits();
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    b.h(0).ry(0.7, 1).rx(1.1, 2).h(3).ry(-0.5, 4);
    b.cx(0, 4).cz(1, 3).swap(2, 4).cx(3, 2);
    b.rz(0.3, 4).ry(0.9, 0);
    let circuit = b.build();

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(n - 1)],
        vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
        vec![PauliTerm::x(n - 1)],
        vec![PauliTerm::y(n - 1)],
        vec![PauliTerm::x(n - 2), PauliTerm::y(n - 1)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(n - 1)],
        vec![PauliTerm::y(1), PauliTerm::x(n - 1)],
    ];
    let expected =
        crate::sim::run_expectation_values(&circuit, &observables, SEED).expect("dense reference");

    for &relabel in &[true, false] {
        for size in [1usize, 2, 4] {
            let (per_rank, max_gather) = run_ranks_max_gather(size, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(relabel);
                backend
                    .init(circuit.num_qubits, circuit.num_classical_bits)
                    .expect("init");
                backend
                    .apply_instructions(&circuit.instructions)
                    .expect("apply");
                backend
                    .pauli_expectations(&observables)
                    .expect("distributed expectations")
            });
            for values in &per_rank {
                assert_eq!(values.len(), expected.len());
                for (i, (e, a)) in expected.iter().zip(values.iter()).enumerate() {
                    assert!(
                        (e - a).abs() < 1e-12,
                        "size {size} relabel {relabel}: observable {i} expected {e}, got {a}"
                    );
                }
            }
            assert!(
                max_gather <= observables.len() + 1,
                "size {size} relabel {relabel}: expectations must gather at most one partial per observable plus norm, got {max_gather}"
            );
        }
    }

    for values in run_ranks(4, |ctx| {
        crate::simulate(&circuit)
            .distributed(ctx)
            .seed(SEED)
            .expectation_values(&observables)
            .expect("distributed expectation values")
    }) {
        for (i, (e, a)) in expected.iter().zip(values.iter()).enumerate() {
            assert!(
                (e - a).abs() < 1e-12,
                "observable {i} expected {e}, got {a}"
            );
        }
    }
}

// The X and Y exchange streams the partner slice in tiles of the exchange
// chunk, so the receive buffer stays one tile however wide the slice is. The
// state is built from gates whose exchanges are also chunk tiled, so the peak
// message size reflects the expectation path.
#[test]
fn pauli_expectations_exchange_stays_within_the_chunk() {
    relax_min_local_qubits();
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.3 + 0.2 * q as f64, q);
    }
    b.cz(0, 5)
        .cz(1, 4)
        .cx(5, 0)
        .rx(0.8, 4)
        .ry(-0.6, 5)
        .cz(2, 5)
        .cx(4, 3);
    let circuit = b.build();
    let all = |p: fn(usize) -> PauliTerm| (0..n).map(p).collect::<Vec<_>>();
    let observables = vec![
        vec![PauliTerm::x(n - 1)],
        vec![PauliTerm::y(n - 2), PauliTerm::x(n - 1)],
        vec![PauliTerm::x(0), PauliTerm::y(3), PauliTerm::x(n - 1)],
        vec![PauliTerm::x(2), PauliTerm::z(1), PauliTerm::y(n - 1)],
        vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
        all(PauliTerm::x),
        all(PauliTerm::y),
    ];
    let expected =
        crate::sim::run_expectation_values(&circuit, &observables, SEED).expect("dense reference");

    for size in [2usize, 4] {
        for chunk in [1usize, 3, 4, 8, usize::MAX] {
            let (per_rank, max_exchange) = run_ranks_max_exchange(size, usize::MAX, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(false);
                backend.set_exchange_chunk(chunk);
                backend
                    .init(circuit.num_qubits, circuit.num_classical_bits)
                    .expect("init");
                backend
                    .apply_instructions(&circuit.instructions)
                    .expect("apply");
                backend
                    .pauli_expectations(&observables)
                    .expect("distributed expectations")
            });
            for values in &per_rank {
                for (i, (e, a)) in expected.iter().zip(values.iter()).enumerate() {
                    assert!(
                        (e - a).abs() < 1e-12,
                        "size {size} chunk {chunk}: observable {i} expected {e}, got {a}"
                    );
                }
            }
            let slice = 1usize << (n - size.trailing_zeros() as usize);
            assert!(
                max_exchange <= chunk.min(slice),
                "size {size} chunk {chunk}: a message of {max_exchange} amplitudes exceeds the chunk"
            );
        }
    }
}

// Marginals come from per-qubit Z expectations, so no rank builds the 2^n
// vector the dense route allgathers.
#[test]
fn loopback_marginals_match_the_dense_route_without_gathering() {
    relax_min_local_qubits();
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    b.h(0).ry(0.4, 1).rx(0.9, 2).h(3).ry(1.3, 4);
    b.cx(0, 1).cz(2, 4).swap(1, 4).cx(3, 0);
    let circuit = b.build();

    let expected = crate::sim::Probabilities::Dense(reference_probs(&circuit)).marginals();

    for size in [1usize, 2, 4] {
        let (per_rank, max_gather) = run_ranks_max_gather(size, |ctx| {
            crate::simulate(&circuit)
                .distributed(ctx)
                .seed(SEED)
                .marginals()
                .expect("distributed marginals")
                .into_vec()
        });
        for actual in &per_rank {
            assert_eq!(actual.len(), expected.len());
            for (q, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!(
                    (e.0 - a.0).abs() < 1e-12 && (e.1 - a.1).abs() < 1e-12,
                    "size {size}: qubit {q} expected {e:?}, got {a:?}"
                );
            }
        }
        assert!(
            max_gather <= circuit.num_qubits + 1,
            "size {size}: marginals must gather at most one partial per qubit plus norm, got {max_gather}"
        );
    }
}

// A rank whose configuration differs from the others desynchronizes the
// collective sequence, which surfaces as a hang or as diverging measurement
// branches. `init` has to name the mismatch instead.
#[test]
fn mismatched_rank_configuration_is_rejected_at_init() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new_with_classical(4, 1);
    b.h(0).cx(0, 3).measure(3, 0);
    let circuit = b.build();

    let odd_seed = run_ranks(2, |ctx| {
        let seed = if ctx.rank() == 1 { SEED + 1 } else { SEED };
        let mut backend = DistributedStatevectorBackend::new(ctx, seed);
        run_on(&mut backend, &circuit).map(|_| ()).unwrap_err()
    });
    let odd_relabel = run_ranks(2, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx.clone(), SEED);
        backend.set_relabel(ctx.rank() != 1);
        run_on(&mut backend, &circuit).map(|_| ()).unwrap_err()
    });

    for err in odd_seed.iter().chain(odd_relabel.iter()) {
        match err {
            crate::error::PrismError::BackendUnsupported { operation, .. } => assert!(
                operation.contains("must be identical on every rank"),
                "expected a configuration mismatch, got {operation}"
            ),
            other => panic!("expected a configuration mismatch, got {other:?}"),
        }
    }
}

// Two ranks can agree on width, seed, and every knob and still be handed
// different gate streams, which the configuration check cannot see. Both
// circuits below are 4 qubits with one classical bit, so only the instruction
// fingerprint separates them.
#[test]
fn mismatched_rank_circuit_is_rejected() {
    relax_min_local_qubits();
    let mut a = CircuitBuilder::new_with_classical(4, 1);
    a.h(0).cx(0, 3).measure(3, 0);
    let first = a.build();
    let mut b = CircuitBuilder::new_with_classical(4, 1);
    b.h(1).cx(1, 3).measure(3, 0);
    let second = b.build();

    let errors = run_ranks(2, |ctx| {
        let circuit = if ctx.rank() == 1 { &second } else { &first };
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        run_on(&mut backend, circuit).map(|_| ()).unwrap_err()
    });

    for err in &errors {
        match err {
            crate::error::PrismError::BackendUnsupported { operation, .. } => assert!(
                operation.contains("must run the same circuit"),
                "expected a circuit mismatch, got {operation}"
            ),
            other => panic!("expected a circuit mismatch, got {other:?}"),
        }
    }
}

// The override has to reproduce the route `apply_gate` takes for a one-qubit gate
// at every position of the local/global split, including the diagonal shortcut.
// The third matrix is a non-unitary jump branch, which is what the trajectory
// engine actually hands this method.
#[test]
fn loopback_apply_1q_matrix_all_qubit_splits() {
    relax_min_local_qubits();
    let n = 4;

    let dense = [
        [Complex64::new(0.6, 0.0), Complex64::new(0.8, 0.0)],
        [Complex64::new(0.8, 0.0), Complex64::new(-0.6, 0.0)],
    ];
    let diagonal = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::from_polar(1.0, 0.7)],
    ];
    let jump = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.3, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
    ];

    let mut b = CircuitBuilder::new(n);
    b.rx(0.3, 0).ry(0.8, 1).rx(1.2, 2).t(3).h(3).cx(0, 2);
    let prep = b.build();

    for (label, matrix) in [("dense", dense), ("diagonal", diagonal), ("jump", jump)] {
        for target in 0..n {
            let mut sv = StatevectorBackend::new(SEED);
            sv.init(n, 0).unwrap();
            sv.apply_instructions(&prep.instructions).unwrap();
            sv.apply_1q_matrix(target, &matrix).unwrap();
            let expected = sv.export_statevector().unwrap();

            for &relabel in &[true, false] {
                for &size in &[1usize, 2, 4] {
                    let results = run_ranks(size, |ctx| {
                        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                        backend.set_relabel(relabel);
                        backend.init(n, 0).unwrap();
                        backend.apply_instructions(&prep.instructions).unwrap();
                        backend.apply_1q_matrix(target, &matrix).unwrap();
                        backend.export_statevector().unwrap()
                    });

                    for actual in results {
                        assert_eq!(expected.len(), actual.len());
                        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
                            assert!(
                                (e - a).norm() < TOL,
                                "{label} on q{target}, size {size}, relabel {relabel}: \
                                 amp[{i}] expected {e}, got {a}"
                            );
                        }
                    }
                }
            }
        }
    }
}

// Two ranks at 18 qubits hold 2^17 amplitudes per shard and four ranks hold
// 2^16, above both Rayon thresholds of the shard loops (gate combine at 2^14,
// norm reduction at 2^16), so every direct exchange path below runs its
// parallel arm. Instructions are applied unfused so each gate reaches the path
// its qubit split names. The measurement stream is shared with the dense
// backend, so outcomes must agree exactly.
#[test]
fn loopback_wide_shards_match_statevector_on_every_direct_path() {
    use crate::gates::{Gate, Multi2qData};
    let n = 18;
    let (s, t) = (n - 2, n - 1);
    let c64 = |re: f64| Complex64::new(re, 0.0);
    let z = c64(0.0);
    let cry = |theta: f64| {
        let (sin, cos) = (theta / 2.0).sin_cos();
        [
            [c64(1.0), z, z, z],
            [z, c64(1.0), z, z],
            [z, z, c64(cos), c64(-sin)],
            [z, z, c64(sin), c64(cos)],
        ]
    };
    let cx_mat = [
        [c64(1.0), z, z, z],
        [z, c64(1.0), z, z],
        [z, z, z, c64(1.0)],
        [z, z, c64(1.0), z],
    ];
    let diag = [[Complex64::cis(0.3), z], [z, Complex64::cis(0.7)]];

    let mut circuit = Circuit::new(n, 2);
    for q in [0, 1, 2, s, t] {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::Rx(0.3), &[t]);
    circuit.add_gate(Gate::Rz(0.5), &[t]);
    circuit.add_gate(Gate::Cx, &[0, t]);
    circuit.add_gate(Gate::cu(diag), &[1, t]);
    circuit.add_gate(Gate::Rzz(0.4), &[s, t]);
    circuit.add_gate(Gate::Cz, &[s, t]);
    circuit.add_gate(Gate::Swap, &[2, t]);
    circuit.add_gate(Gate::Fused2q(Box::new(cry(0.6))), &[1, t]);
    circuit.add_gate(Gate::Fused2q(Box::new(cry(0.8))), &[t, 2]);
    circuit.add_gate(Gate::Fused2q(Box::new(cry(0.7))), &[s, t]);
    let gates = vec![(0, t, cx_mat), (1, t, cry(0.3))];
    circuit.add_gate(Gate::Multi2q(Box::new(Multi2qData { gates })), &[0, 1, t]);
    circuit.add_measure(t, 0);
    circuit.add_measure(0, 1);

    let mut sv = StatevectorBackend::new(SEED);
    sv.init(n, 2).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let expected = sv.probabilities().unwrap();
    let expected_bits = sv.classical_results().to_vec();

    for size in [2usize, 4] {
        let (probs, bits) = run_ranks(size, |ctx| {
            let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
            backend.set_relabel(false);
            backend.init(n, 2).unwrap();
            backend.apply_instructions(&circuit.instructions).unwrap();
            let probs = backend.probabilities().unwrap();
            (probs, backend.classical_results().to_vec())
        })
        .swap_remove(0);
        assert_eq!(expected_bits, bits, "size {size}: measurement outcomes");
        assert_eq!(expected.len(), probs.len());
        for (i, (e, a)) in expected.iter().zip(probs.iter()).enumerate() {
            assert!(
                (e - a).abs() < TOL,
                "size {size}: prob[{i}] expected {e}, got {a}"
            );
        }
    }
}

/// Random normalized `n` qubit state, fixed by `seed`.
fn random_state(n: usize, seed: u64) -> Vec<Complex64> {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut state: Vec<Complex64> = (0..1usize << n)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let norm = crate::backend::state_norm_sqr(&state).sqrt();
    for amp in &mut state {
        *amp /= norm;
    }
    state
}

// Twelve qubits so the two top qubits are rank bits at four ranks and the
// default local qubit floor holds. Gates land on local qubits, on rank bits,
// and across the two, so the injected shard feeds every exchange path.
fn injected_state_circuit() -> Circuit {
    let n = 12;
    let (s, t) = (n - 2, n - 1);
    let mut b = CircuitBuilder::new(n);
    b.h(0).ry(0.4, 1).rz(0.9, 2);
    b.h(t).rx(0.3, s);
    b.cx(0, t).cz(s, 1).rzz(0.5, s, t);
    b.swap(1, t).ry(0.7, s).h(t);
    b.cx(t, 2).rx(1.1, t);
    b.build()
}

fn assert_amplitudes_match(expected: &[Complex64], actual: &[Complex64], label: &str) {
    assert_eq!(expected.len(), actual.len(), "{label}: length");
    for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert!(
            (e - a).norm() < 1e-12,
            "{label}: amp[{i}] expected {e}, got {a}"
        );
    }
}

fn injected_state_matches_statevector(relabel: bool) {
    let circuit = injected_state_circuit();
    let state = random_state(circuit.num_qubits, SEED);

    let mut sv = StatevectorBackend::new(SEED);
    run_on_state(&mut sv, &circuit, &state).unwrap();
    let expected = sv.export_statevector().unwrap();

    for size in [2usize, 4] {
        let results = run_ranks(size, |ctx| {
            let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
            backend.set_relabel(relabel);
            assert!(backend.supports_initial_state());
            run_on_state(&mut backend, &circuit, &state).unwrap();
            backend.export_statevector().unwrap()
        });
        for actual in &results {
            assert_amplitudes_match(&expected, actual, &format!("size {size} relabel {relabel}"));
        }
    }
}

#[test]
fn loopback_injected_state_matches_statevector_direct() {
    injected_state_matches_statevector(false);
}

#[test]
fn loopback_injected_state_matches_statevector_relabeled() {
    injected_state_matches_statevector(true);
}

// A relabeled run leaves the qubit map permuted. Injecting into that backend
// must rebuild the identity layout, not write the slice into the old one.
#[test]
fn loopback_injection_resets_a_relabeled_layout() {
    let circuit = injected_state_circuit();
    let state = random_state(circuit.num_qubits, SEED + 1);

    let mut sv = StatevectorBackend::new(SEED);
    run_on_state(&mut sv, &circuit, &state).unwrap();
    let expected = sv.export_statevector().unwrap();

    let results = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(true);
        run_on(&mut backend, &circuit).unwrap();
        run_on_state(&mut backend, &circuit, &state).unwrap();
        backend.export_statevector().unwrap()
    });
    for actual in &results {
        assert_amplitudes_match(&expected, actual, "reused backend");
    }
}

#[test]
fn loopback_injected_state_of_the_wrong_length_is_rejected() {
    let bad = vec![Complex64::new(0.5, 0.0); 6];
    let mut sv = StatevectorBackend::new(SEED);
    let expected = sv
        .init_from_amplitudes(bad.clone(), 0)
        .unwrap_err()
        .to_string();

    let errors = run_ranks(2, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        let err = backend.init_from_amplitudes(bad.clone(), 0).unwrap_err();
        (
            matches!(err, PrismError::InvalidParameter { .. }),
            err.to_string(),
        )
    });
    for (is_invalid_parameter, message) in errors {
        assert!(is_invalid_parameter, "{message}");
        assert_eq!(message, expected);
    }
}

#[test]
fn loopback_simulate_starts_the_distributed_backend_from_a_state() {
    let circuit = injected_state_circuit();
    let state = random_state(circuit.num_qubits, SEED + 2);

    let expected = simulate(&circuit)
        .initial_state(&state)
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();

    let results = run_ranks(2, |ctx| {
        let outcome = simulate(&circuit)
            .distributed(ctx)
            .initial_state(&state)
            .seed(SEED)
            .run()
            .unwrap();
        assert_eq!(outcome.metadata.backend, ResolvedBackend::Distributed);
        outcome.probabilities.unwrap().to_vec()
    });
    for probs in &results {
        assert_eq!(expected.len(), probs.len());
        for (i, (e, a)) in expected.iter().zip(probs.iter()).enumerate() {
            assert!((e - a).abs() < 1e-12, "prob[{i}] expected {e}, got {a}");
        }
    }
}

// Terminal shots from a start state take the rank-local sampler: the draws
// match the statevector route and no rank gathers the probability vector.
#[test]
fn start_state_terminal_shots_sample_natively_across_rank_counts() {
    let mut circuit = injected_state_circuit();
    let n = circuit.num_qubits;
    circuit.num_classical_bits = n;
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    let state = random_state(n, SEED + 3);
    let shots = 64;

    let expected = simulate(&circuit)
        .initial_state(&state)
        .seed(SEED)
        .shots(shots)
        .unwrap()
        .shots;

    for size in [2usize, 4] {
        let (per_rank, max_gather) = run_ranks_max_gather(size, |ctx| {
            simulate(&circuit)
                .distributed(ctx)
                .initial_state(&state)
                .seed(SEED)
                .shots(shots)
                .unwrap()
                .shots
        });
        for draws in &per_rank {
            assert_eq!(draws, &expected, "size {size}");
        }
        assert!(
            max_gather <= 1,
            "size {size}: start-state shots must not gather a dense block"
        );
    }
}

/// The `2^k`-point DFT as a dense gate: unitary, and dense enough that no
/// detector in the constructor lowers it into an existing variant.
fn dft_gate(k: usize) -> crate::gates::Gate {
    let dim = 1usize << k;
    let scale = 1.0 / (dim as f64).sqrt();
    let mut mat = Vec::with_capacity(dim * dim);
    for row in 0..dim {
        for column in 0..dim {
            let angle = std::f64::consts::TAU * (row * column % dim) as f64 / dim as f64;
            mat.push(Complex64::from_polar(scale, angle));
        }
    }
    let gate = crate::gates::Gate::unitary(mat, k).expect("the DFT is unitary");
    assert!(matches!(gate, crate::gates::Gate::Unitary(_)), "{gate:?}");
    gate
}

// Five qubits across four ranks leaves three local, exactly the gate's width,
// so every target has to be relabelled in before the local kernel runs.
fn dense_unitary_circuit() -> Circuit {
    let mut b = CircuitBuilder::new(5);
    b.rx(0.3, 0).rx(0.7, 1).rx(1.1, 2).rx(1.5, 3).rx(1.9, 4);
    b.gate(dft_gate(3), &[4, 0, 2]);
    b.ry(0.6, 4).cx(4, 1);
    b.build()
}

#[test]
fn loopback_dense_unitary_reaches_a_global_target() {
    relax_min_local_qubits();
    let circuit = dense_unitary_circuit();
    let expected = reference_probs(&circuit);
    for &size in &[1usize, 2, 4] {
        let actual = loopback_probs_with(&circuit, size, usize::MAX, true);
        assert_eq!(
            expected.len(),
            actual.len(),
            "length mismatch at size {size}"
        );
        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert!(
                (e - a).abs() < TOL,
                "size {size}: prob[{i}] expected {e}, got {a}"
            );
        }
    }
}

#[test]
fn a_dense_unitary_on_a_global_qubit_declines_by_name() {
    relax_min_local_qubits();
    let circuit = dense_unitary_circuit();
    let message = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(false);
        run_on(&mut backend, &circuit)
            .expect_err("expected a decline")
            .to_string()
    })
    .swap_remove(0);
    assert!(message.contains("unitary"), "{message}");
}

fn assert_circuit_state_matches(
    circuit: &Circuit,
    initial: &[Complex64],
    sizes: &[usize],
    relabels: &[bool],
    label: &str,
) {
    let mut sv = StatevectorBackend::new(SEED);
    sv.init_from_amplitudes(initial.to_vec(), 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let expected = sv.export_statevector().unwrap();

    for &relabel in relabels {
        for &size in sizes {
            let results = run_ranks(size, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(relabel);
                backend.init_from_amplitudes(initial.to_vec(), 0).unwrap();
                backend.apply_instructions(&circuit.instructions).unwrap();
                backend.export_statevector().unwrap()
            });
            for (rank, actual) in results.iter().enumerate() {
                assert_amplitudes_match(
                    &expected,
                    actual,
                    &format!("{label} (size={size}, relabel={relabel}, rank={rank})"),
                );
            }
        }
    }
}

#[test]
fn loopback_local_multi_2q_borrowed_and_owned_keep_non_monotonic_order() {
    use crate::gates::{Gate, Multi2qData};
    relax_min_local_qubits();

    let n = 19usize;
    let local_qubits = 18usize;
    let cx = Gate::Cx.matrix_4x4();
    let dense = dense_2q();
    let budget = crate::gates::multi_2q_high_budget_for(local_qubits);
    let low = crate::gates::multi_2q_low_bits();

    let mut local_gates = vec![(0usize, local_qubits - 1, cx)];
    let mut distinct = 0usize;
    let mut q = low;
    while distinct <= budget && q < local_qubits - 1 {
        if q != local_qubits - 1 {
            local_gates.push((q, q + 1, dense));
            distinct += 2;
        }
        q += 2;
    }
    local_gates.push((0, 1, dense));
    let mut local_targets: Vec<usize> = local_gates.iter().flat_map(|&(a, b, _)| [a, b]).collect();
    local_targets.sort_unstable();
    local_targets.dedup();

    let mut init_b = CircuitBuilder::new(n);
    for qubit in 0..n {
        init_b.ry(0.25 + 0.03 * qubit as f64, qubit);
    }
    let init_circuit = init_b.build();
    let mut sv_init = StatevectorBackend::new(SEED);
    sv_init.init(n, 0).unwrap();
    sv_init
        .apply_instructions(&init_circuit.instructions)
        .unwrap();
    let initial = sv_init.export_statevector().unwrap();

    // Cow::Borrowed path: map_identity == true, all qubits in 0..local_qubits.
    let mut borrowed = Circuit::new(n, 0);
    borrowed.add_gate(
        Gate::Multi2q(Box::new(Multi2qData::new(local_gates.clone()))),
        &local_targets,
    );
    assert_circuit_state_matches(&borrowed, &initial, &[2], &[true], "Multi2q Cow::Borrowed");

    // Cow::Owned path: leading Swap(0, 2) permutes local map entries so to_physical rewrites.
    let mut owned = Circuit::new(n, 0);
    owned.add_gate(Gate::Swap, &[0, 2]);
    owned.add_gate(
        Gate::Multi2q(Box::new(Multi2qData::new(local_gates))),
        &local_targets,
    );
    assert_circuit_state_matches(&owned, &initial, &[2], &[true], "Multi2q Cow::Owned");

    // Relabeled-from-global Multi2q: touches qubit 18 with <= local_qubits distinct qubits,
    // triggering make_local + Cow::Owned with non-monotonic physical tiers.
    let mut relabeled_gates = vec![(0usize, n - 1, cx)];
    let mut distinct = 0usize;
    let mut q = low;
    while distinct <= budget && q < local_qubits - 1 {
        relabeled_gates.push((q, q + 1, dense));
        distinct += 2;
        q += 2;
    }
    relabeled_gates.push((0, 1, dense));
    let mut relabeled_targets: Vec<usize> = relabeled_gates
        .iter()
        .flat_map(|&(a, b, _)| [a, b])
        .collect();
    relabeled_targets.sort_unstable();
    relabeled_targets.dedup();
    assert!(relabeled_targets.len() <= local_qubits);

    let mut relabeled = Circuit::new(n, 0);
    relabeled.add_gate(
        Gate::Multi2q(Box::new(Multi2qData::new(relabeled_gates))),
        &relabeled_targets,
    );
    assert_circuit_state_matches(
        &relabeled,
        &initial,
        &[2],
        &[true],
        "Multi2q relabeled from global",
    );
}

#[test]
fn loopback_global_multi_fused_all_splits_match_statevector() {
    use crate::gates::{Gate, MultiFusedData};
    relax_min_local_qubits();

    let n = 6usize;
    let initial = random_state(n, SEED + 10);
    let diag = |a: f64, b: f64| {
        let z = Complex64::new(0.0, 0.0);
        [[Complex64::cis(a), z], [z, Complex64::cis(b)]]
    };
    let rx = |theta: f64| Gate::Rx(theta).matrix_2x2();
    let ry = |theta: f64| Gate::Ry(theta).matrix_2x2();

    // 1. Mixed local (diag + non-diag) + global diag + global non-diag, touching all qubits
    // so relabel = true cannot evict all targets at 4 or 8 ranks.
    let mut mixed = Circuit::new(n, 0);
    let mixed_gates = vec![
        (0, diag(0.2, -0.3)),
        (1, rx(0.7)),
        (2, ry(0.4)),
        (3, diag(0.5, 0.9)),
        (4, rx(1.1)),
        (5, diag(-0.4, 0.8)),
    ];
    mixed.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(mixed_gates))),
        &[0, 1, 2, 3, 4, 5],
    );
    assert_circuit_state_matches(
        &mixed,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "MultiFused mixed local+global",
    );

    // 2. All-diagonal spanning local + global qubits (apply_multi_1q_diagonal + scalar).
    let mut all_diag = Circuit::new(n, 0);
    let diag_gates = vec![
        (0, diag(0.15, -0.25)),
        (2, diag(0.4, 0.6)),
        (3, diag(-0.7, 0.3)),
        (5, diag(0.9, -0.1)),
    ];
    all_diag.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(diag_gates))),
        &[0, 2, 3, 5],
    );
    assert_circuit_state_matches(
        &all_diag,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "MultiFused all-diagonal",
    );

    // 3. Global-only diagonal (non-identity and identity).
    let mut global_only = Circuit::new(n, 0);
    global_only.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![
            (3, diag(0.3, -0.5)),
            (5, diag(0.8, 0.2)),
        ]))),
        &[3, 5],
    );
    global_only.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![
            (3, diag(0.0, 0.0)),
            (4, diag(0.0, 0.0)),
        ]))),
        &[3, 4],
    );
    assert_circuit_state_matches(
        &global_only,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "MultiFused global-only diagonal",
    );
}

#[test]
fn loopback_global_batch_phase_all_splits_match_statevector() {
    use crate::gates::{BatchPhaseData, Gate};
    relax_min_local_qubits();

    // 6-qubit cases across 2, 4, 8 ranks.
    let n = 6usize;
    let initial = random_state(n, SEED + 20);
    let p = |a: f64| Complex64::cis(a);

    // Global control with global-only, 1 local + global, and multiple local + global targets.
    let mut global_ctrl = Circuit::new(n, 0);
    global_ctrl.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([(3, p(0.3)), (4, p(-0.5))]))),
        &[5, 3, 4],
    );
    global_ctrl.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([(0, p(0.4)), (4, p(0.8))]))),
        &[5, 0, 4],
    );
    global_ctrl.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([
            (0, p(0.2)),
            (1, p(0.6)),
            (2, p(-0.3)),
            (3, p(0.7)),
        ]))),
        &[5, 0, 1, 2, 3],
    );
    assert_circuit_state_matches(
        &global_ctrl,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "BatchPhase global control",
    );

    // Local control with global-only, 1 local + global, and <= 9 local + global targets.
    let mut local_ctrl = Circuit::new(n, 0);
    local_ctrl.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([(3, p(0.35)), (5, p(-0.45))]))),
        &[0, 3, 5],
    );
    local_ctrl.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([(1, p(0.55)), (5, p(0.25))]))),
        &[0, 1, 5],
    );
    local_ctrl.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new([
            (1, p(0.1)),
            (2, p(0.3)),
            (4, p(-0.7)),
            (5, p(0.9)),
        ]))),
        &[0, 1, 2, 4, 5],
    );
    assert_circuit_state_matches(
        &local_ctrl,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "BatchPhase local control small",
    );

    // >= MAX_QUBITS_PER_GROUP (10) local targets + global targets on 14 qubits.
    let n_wide = 14usize;
    let wide_init = random_state(n_wide, SEED + 21);
    let mut wide = Circuit::new(n_wide, 0);
    let mut phases: Vec<(usize, Complex64)> = (1..=10).map(|q| (q, p(0.07 * q as f64))).collect();
    phases.push((11, p(0.41)));
    phases.push((13, p(-0.53)));
    let mut targets = vec![0usize];
    targets.extend(phases.iter().map(|&(q, _)| q));
    wide.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData::new(phases))),
        &targets,
    );
    assert_circuit_state_matches(
        &wide,
        &wide_init,
        &[2, 4, 8],
        &[false, true],
        "BatchPhase local control >= 10 local targets",
    );
}

#[test]
fn loopback_global_batch_rzz_all_splits_match_statevector() {
    use crate::gates::{BatchRzzData, Gate};
    relax_min_local_qubits();

    let n = 6usize;
    let initial = random_state(n, SEED + 30);

    // Mixed (false, false), (true, false), (false, true) with repeated and canceling
    // global neighbors on the same local qubit, plus (true, true).
    let mut mixed = Circuit::new(n, 0);
    let edges = vec![
        (3, 5, 0.4),
        (4, 5, -0.2),
        (0, 5, 0.3),
        (4, 0, 0.6),
        (1, 3, 0.5),
        (3, 1, -0.5),
        (0, 1, 0.7),
        (1, 2, -0.3),
    ];
    mixed.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(edges))),
        &[0, 1, 2, 3, 4, 5],
    );
    // Global-only + single local edge (apply_parity2q with scalar != 1).
    mixed.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(vec![(4, 5, 0.8), (0, 1, 0.35)]))),
        &[0, 1, 4, 5],
    );
    // Global-only + multiple local edges (no mixed edges).
    mixed.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(vec![
            (4, 5, 0.25),
            (0, 1, 0.45),
            (1, 2, -0.15),
        ]))),
        &[0, 1, 2, 4, 5],
    );
    assert_circuit_state_matches(
        &mixed,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "BatchRzz mixed splits",
    );

    // > 10-local-qubit connected component (12 local qubits on 4 ranks) + mixed/global edges,
    // exercising diagonal_batch_fits == false fallback to BatchRzz + apply_multi_1q_diagonal.
    let n_wide = 14usize;
    let wide_init = random_state(n_wide, SEED + 31);
    let mut wide_edges: Vec<(usize, usize, f64)> =
        (0..11).map(|q| (q, q + 1, 0.1 + 0.03 * q as f64)).collect();
    wide_edges.push((0, 12, 0.33));
    wide_edges.push((1, 13, -0.27));
    wide_edges.push((12, 13, 0.51));
    let mut wide = Circuit::new(n_wide, 0);
    wide.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(wide_edges))),
        &(0..n_wide).collect::<Vec<_>>(),
    );
    assert_circuit_state_matches(
        &wide,
        &wide_init,
        &[2, 4],
        &[false, true],
        "BatchRzz > 10-qubit local component",
    );
}

#[test]
fn loopback_global_diagonal_batch_and_rzz_phases_match_statevector() {
    use crate::gates::{DiagEntry, DiagonalBatchData, Gate};
    relax_min_local_qubits();

    let n = 6usize;
    let initial = random_state(n, SEED + 40);
    let p = |a: f64| Complex64::cis(a);

    // 1. All DiagEntry variants across all (local, global) combinations.
    let mut all_kinds = Circuit::new(n, 0);
    all_kinds.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 0,
                d0: p(0.1),
                d1: p(-0.2),
            },
            DiagEntry::Phase1q {
                qubit: 5,
                d0: p(0.3),
                d1: p(0.7),
            },
            DiagEntry::Phase2q {
                q0: 0,
                q1: 1,
                phase: p(0.4),
            },
            DiagEntry::Phase2q {
                q0: 1,
                q1: 4,
                phase: p(-0.5),
            },
            DiagEntry::Phase2q {
                q0: 5,
                q1: 2,
                phase: p(0.6),
            },
            DiagEntry::Phase2q {
                q0: 3,
                q1: 5,
                phase: p(0.8),
            },
            DiagEntry::Parity2q {
                q0: 1,
                q1: 2,
                same: p(0.2),
                diff: p(-0.2),
            },
            DiagEntry::Parity2q {
                q0: 0,
                q1: 3,
                same: p(0.15),
                diff: p(0.45),
            },
            DiagEntry::Parity2q {
                q0: 4,
                q1: 5,
                same: p(-0.3),
                diff: p(0.5),
            },
        ]))),
        &[0, 1, 2, 3, 4, 5],
    );
    // Global-only DiagonalBatch.
    all_kinds.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 4,
                d0: p(0.12),
                d1: p(-0.34),
            },
            DiagEntry::Phase2q {
                q0: 3,
                q1: 5,
                phase: p(0.56),
            },
            DiagEntry::Parity2q {
                q0: 4,
                q1: 5,
                same: p(0.22),
                diff: p(-0.22),
            },
        ]))),
        &[3, 4, 5],
    );
    // Single-local-entry cases: Phase1q, Parity2q, Phase2q (with scalar == 1 and scalar != 1).
    all_kinds.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 5,
                d0: p(0.2),
                d1: p(0.4),
            },
            DiagEntry::Phase1q {
                qubit: 0,
                d0: p(-0.1),
                d1: p(0.3),
            },
        ]))),
        &[0, 5],
    );
    all_kinds.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 5,
                d0: p(0.3),
                d1: p(0.6),
            },
            DiagEntry::Parity2q {
                q0: 0,
                q1: 1,
                same: p(0.25),
                diff: p(-0.25),
            },
        ]))),
        &[0, 1, 5],
    );
    all_kinds.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 5,
                d0: p(0.35),
                d1: p(-0.15),
            },
            DiagEntry::Phase2q {
                q0: 0,
                q1: 1,
                phase: p(0.75),
            },
        ]))),
        &[0, 1, 5],
    );
    // Multi-entry local with no Phase1q + non-unit global scalar.
    all_kinds.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 5,
                d0: p(0.11),
                d1: p(0.29),
            },
            DiagEntry::Phase2q {
                q0: 0,
                q1: 1,
                phase: p(0.41),
            },
            DiagEntry::Parity2q {
                q0: 1,
                q1: 2,
                same: p(0.17),
                diff: p(-0.17),
            },
        ]))),
        &[0, 1, 2, 5],
    );
    assert_circuit_state_matches(
        &all_kinds,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "DiagonalBatch all splits",
    );

    // 2. Direct Gate::Rzz across all 4 (local, global) splits, plus leading boundary Swap.
    let mut rzz_direct = Circuit::new(n, 0);
    rzz_direct.add_gate(Gate::Rzz(0.43), &[0, 1]);
    rzz_direct.add_gate(Gate::Rzz(-0.61), &[1, 4]);
    rzz_direct.add_gate(Gate::Rzz(0.79), &[5, 2]);
    rzz_direct.add_gate(Gate::Rzz(0.53), &[3, 5]);
    assert_circuit_state_matches(
        &rzz_direct,
        &initial,
        &[2, 4, 8],
        &[false, true],
        "Gate::Rzz all splits",
    );

    let mut swapped = Circuit::new(n, 0);
    swapped.add_gate(Gate::Swap, &[0, 5]);
    swapped.instructions.extend(all_kinds.instructions);
    swapped.instructions.extend(rzz_direct.instructions);
    assert_circuit_state_matches(
        &swapped,
        &initial,
        &[2, 4, 8],
        &[true],
        "DiagonalBatch + Rzz after Swap relabel",
    );
}

#[test]
fn loopback_global_one_qubit_batched_gates_match_statevector() {
    use crate::gates::{
        BatchPhaseData, DiagEntry, DiagonalBatchData, Gate, MultiFusedData, PauliRotData,
    };
    use crate::sim::unified_pauli::PauliAxis;
    relax_min_local_qubits();

    let n = 5usize;
    let g = n - 1;
    let initial = random_state(n, SEED + 50);
    let p = |a: f64| Complex64::cis(a);

    // Each case isolates one 1-qubit batched gate on a global qubit with no prior
    // non-diagonal gate on that qubit, so under relabel = true diagonal/empty
    // variants stay on the rank bit rather than being moved local beforehand.
    let cases: Vec<(&str, Gate)> = vec![
        (
            "MultiFused 1q Rz",
            Gate::MultiFused(Box::new(MultiFusedData::new(vec![(
                g,
                Gate::Rz(0.73).matrix_2x2(),
            )]))),
        ),
        (
            "MultiFused 1q P",
            Gate::MultiFused(Box::new(MultiFusedData::new(vec![(
                g,
                Gate::P(-0.41).matrix_2x2(),
            )]))),
        ),
        (
            "MultiFused 1q Rx",
            Gate::MultiFused(Box::new(MultiFusedData::new(vec![(
                g,
                Gate::Rx(0.85).matrix_2x2(),
            )]))),
        ),
        (
            "MultiFused 1q H",
            Gate::MultiFused(Box::new(MultiFusedData::new(vec![(
                g,
                Gate::H.matrix_2x2(),
            )]))),
        ),
        (
            "DiagonalBatch 1q Phase1q",
            Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![DiagEntry::Phase1q {
                qubit: g,
                d0: p(0.29),
                d1: p(-0.63),
            }]))),
        ),
        (
            "DiagonalBatch 1q repeated Phase1q",
            Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
                DiagEntry::Phase1q {
                    qubit: g,
                    d0: p(0.17),
                    d1: p(-0.31),
                },
                DiagEntry::Phase1q {
                    qubit: g,
                    d0: p(-0.22),
                    d1: p(0.54),
                },
            ]))),
        ),
        (
            "BatchPhase empty phases",
            Gate::BatchPhase(Box::new(BatchPhaseData::new([]))),
        ),
        (
            "PauliRot 1q Z",
            Gate::PauliRot(Box::new(PauliRotData {
                theta: 0.67,
                axes: vec![PauliAxis::Z],
            })),
        ),
    ];

    for (label, gate) in &cases {
        assert_eq!(gate.num_qubits(), 1, "{label}");
        let mut circuit = Circuit::new(n, 0);
        circuit.add_gate(gate.clone(), &[g]);

        assert_circuit_state_matches(&circuit, &initial, &[2, 4], &[false, true], label);

        // Also cover per-gate `apply()` under relabel = false and relabel = true.
        let mut sv = StatevectorBackend::new(SEED);
        sv.init_from_amplitudes(initial.clone(), 0).unwrap();
        sv.apply(&circuit.instructions[0]).unwrap();
        let expected = sv.export_statevector().unwrap();

        for relabel in [false, true] {
            for size in [2usize, 4] {
                let results = run_ranks(size, |ctx| {
                    let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                    backend.set_relabel(relabel);
                    backend.init_from_amplitudes(initial.clone(), 0).unwrap();
                    backend.apply(&circuit.instructions[0]).unwrap();
                    backend.export_statevector().unwrap()
                });
                for (rank, actual) in results.iter().enumerate() {
                    assert_amplitudes_match(
                        &expected,
                        actual,
                        &format!("{label} per-gate (size={size}, relabel={relabel}, rank={rank})"),
                    );
                }
            }
        }
    }

    // Combined sequence and permuted physical map via Swap(0, g) under relabel = true.
    let mut combined = Circuit::new(n, 0);
    combined.add_gate(Gate::Swap, &[0, g]);
    combined.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![(
            0,
            Gate::Rz(0.73).matrix_2x2(),
        )]))),
        &[0],
    );
    combined.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![DiagEntry::Phase1q {
            qubit: 0,
            d0: p(0.29),
            d1: p(-0.63),
        }]))),
        &[0],
    );
    combined.add_gate(Gate::BatchPhase(Box::new(BatchPhaseData::new([]))), &[0]);
    combined.add_gate(
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![(
            0,
            Gate::Rx(0.85).matrix_2x2(),
        )]))),
        &[0],
    );
    assert_circuit_state_matches(
        &combined,
        &initial,
        &[2, 4],
        &[true],
        "1q global batched gates after Swap relabel",
    );

    // Global 1-qubit QftBlock is unsupported on multi-rank and must return
    // BackendUnsupported instead of panicking inside Gate::matrix_2x2().
    for inverse in [false, true] {
        let mut qft_circuit = Circuit::new(n, 0);
        qft_circuit.add_gate(
            Gate::QftBlock {
                start: g as u8,
                num: 1,
                inverse,
                swaps: false,
                big_endian: false,
            },
            &[g],
        );
        for relabel in [false, true] {
            let errs = run_ranks(2, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(relabel);
                backend.init(n, 0).unwrap();
                backend
                    .apply_instructions(&qft_circuit.instructions)
                    .unwrap_err()
            });
            for err in errs {
                assert!(
                    matches!(err, PrismError::BackendUnsupported { .. }),
                    "QftBlock(num=1, inverse={inverse}, relabel={relabel}): expected BackendUnsupported, got {err}"
                );
            }
        }
    }
}

#[derive(Debug)]
struct InstrumentedComm {
    inner: Arc<dyn crate::distributed::RankComm>,
    u64_gathers: std::sync::atomic::AtomicUsize,
    f64_gathers: std::sync::atomic::AtomicUsize,
    f64_reduces: std::sync::atomic::AtomicUsize,
    perturb_odd_reduce: bool,
}

impl crate::distributed::RankComm for InstrumentedComm {
    fn rank(&self) -> usize {
        self.inner.rank()
    }
    fn size(&self) -> usize {
        self.inner.size()
    }
    fn allgather_c64(&self, local: &[Complex64]) -> Vec<Complex64> {
        self.inner.allgather_c64(local)
    }
    fn allgather_f64(&self, local: &[f64]) -> Vec<f64> {
        self.f64_gathers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.allgather_f64(local)
    }
    fn allgatherv_u64(&self, local: &[u64], counts: &[usize]) -> Vec<u64> {
        self.u64_gathers
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.allgatherv_u64(local, counts)
    }
    fn allreduce_sum_f64(&self, value: f64) -> f64 {
        self.f64_reduces
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sum = self.inner.allreduce_sum_f64(value);
        if self.perturb_odd_reduce && self.rank() % 2 == 1 {
            f64::from_bits(sum.to_bits() + 1)
        } else {
            sum
        }
    }
    fn sendrecv_c64(&self, partner: usize, send: &[Complex64], recv: &mut [Complex64]) {
        self.inner.sendrecv_c64(partner, send, recv)
    }
    fn barrier(&self) {
        self.inner.barrier()
    }
}

fn run_ranks_with_watchdog<T: Send + 'static>(
    size: usize,
    timeout: std::time::Duration,
    f: impl Fn(Arc<DistributedContext>) -> T + Send + Sync + 'static,
) -> Vec<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = run_ranks(size, f);
        let _ = tx.send(out);
    });
    rx.recv_timeout(timeout)
        .expect("distributed loopback ranks deadlocked")
}

#[test]
fn loopback_fail_together_on_mismatched_rank_limits() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(8);
    b.h(0).cx(0, 7);
    let circuit = b.build();

    let results = run_ranks_with_watchdog(2, std::time::Duration::from_secs(10), move |ctx| {
        let limits = if ctx.rank() == 1 {
            crate::limits::ResolvedLimits::resolve(Some(
                &crate::Limits::new().max_statevector_qubits(4),
            ))
        } else {
            crate::limits::ResolvedLimits::resolve(Some(
                &crate::Limits::new().max_statevector_qubits(16),
            ))
        };
        let mut backend = DistributedStatevectorBackend::with_limits(ctx, SEED, &limits);
        backend.init(circuit.num_qubits, 0)
    });
    assert!(results[0].is_err(), "rank 0 must fail with rank 1");
    assert!(
        matches!(results[1], Err(PrismError::ResourceLimit(_))),
        "rank 1 keeps its own ResourceLimit: {:?}",
        results[1]
    );

    let mut b2 = CircuitBuilder::new(8);
    b2.h(0).cx(0, 7);
    let circuit2 = b2.build();
    let prob_results = run_ranks_with_watchdog(2, std::time::Duration::from_secs(10), move |ctx| {
        let limits = if ctx.rank() == 1 {
            crate::Limits::new().max_probability_qubits(4)
        } else {
            crate::Limits::new().max_probability_qubits(16)
        };
        simulate(&circuit2)
            .distributed(ctx)
            .limits(limits)
            .seed(SEED)
            .run()
    });
    assert!(prob_results[0].is_err(), "rank 0 must fail with rank 1");
    let rank1_err = prob_results[1].as_ref().unwrap_err().to_string();
    assert!(
        rank1_err.contains("max 4"),
        "rank 1 keeps its own probability cap error: {rank1_err}"
    );
}

#[test]
fn loopback_post_save_circuit_and_initial_state_mismatches_fail_agreement() {
    relax_min_local_qubits();
    let mut c0 = CircuitBuilder::new(6);
    c0.h(0).cx(0, 5);
    let mut circ0 = c0.build();
    circ0.add_save(crate::SaveSpec::Probabilities, "mid");
    circ0.add_gate(Gate::X, &[0]);

    let mut circ1 = circ0.clone();
    circ1.add_gate(Gate::Cx, &[0, 5]);

    let save_errs = run_ranks_with_watchdog(2, std::time::Duration::from_secs(10), move |ctx| {
        let c = if ctx.rank() == 0 { &circ0 } else { &circ1 };
        simulate(c).distributed(ctx).seed(SEED).run()
    });
    for (rank, res) in save_errs.iter().enumerate() {
        let err = res.as_ref().unwrap_err().to_string();
        assert!(
            err.contains("differs from rank"),
            "rank {rank}: expected circuit agreement error, got {err}"
        );
    }

    let c_init = injected_state_circuit();
    let state0 = random_state(c_init.num_qubits, SEED + 10);
    let mut state1 = state0.clone();
    state1[0] = -state1[0];
    let init_errs = run_ranks_with_watchdog(2, std::time::Duration::from_secs(10), move |ctx| {
        let s = if ctx.rank() == 0 { &state0 } else { &state1 };
        simulate(&c_init)
            .distributed(ctx)
            .initial_state(s)
            .seed(SEED)
            .run()
    });
    for (rank, res) in init_errs.iter().enumerate() {
        let err = res.as_ref().unwrap_err().to_string();
        assert!(
            err.contains("initial state"),
            "rank {rank}: expected initial state agreement error, got {err}"
        );
    }
}

#[test]
fn loopback_tile_geometry_mismatch_names_tile_geometry() {
    let errs = run_ranks_with_watchdog(2, std::time::Duration::from_secs(10), |ctx| {
        let rank = ctx.rank();
        let backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.check_agreement_words(0x1234, if rank == 0 { 7 } else { 8 }, 0xabcd)
    });
    for (rank, res) in errs.iter().enumerate() {
        let err = res.as_ref().unwrap_err().to_string();
        assert!(
            err.contains("tile geometry"),
            "rank {rank}: expected tile geometry message, got {err}"
        );
    }
}

#[test]
fn loopback_mid_circuit_shots_reuse_backend_and_bound_agreement_gathers() {
    relax_min_local_qubits();
    let mut circuit = Circuit::new(6, 6);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 5]);
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.measure_all();

    let count_gathers = |size: usize, num_shots: usize| -> (Vec<Vec<bool>>, usize) {
        let per_rank = run_ranks(size, |ctx| {
            let comm = Arc::new(InstrumentedComm {
                inner: ctx.comm().clone(),
                u64_gathers: std::sync::atomic::AtomicUsize::new(0),
                f64_gathers: std::sync::atomic::AtomicUsize::new(0),
                f64_reduces: std::sync::atomic::AtomicUsize::new(0),
                perturb_odd_reduce: false,
            });
            let wrapped = DistributedContext::from_comm(comm.clone());
            let res = simulate(&circuit)
                .distributed(wrapped)
                .seed(SEED)
                .shots(num_shots)
                .unwrap();
            let gathers = comm.u64_gathers.load(std::sync::atomic::Ordering::Relaxed);
            (res.shots, gathers)
        });
        for rank in 1..size {
            assert_eq!(per_rank[0].0, per_rank[rank].0);
            assert_eq!(per_rank[0].1, per_rank[rank].1);
        }
        per_rank.into_iter().next().unwrap()
    };

    let (expected_1rank, _) = count_gathers(1, 8);
    let (_, gathers_2) = count_gathers(2, 2);
    let (shots_8, gathers_8) = count_gathers(2, 8);
    assert_eq!(shots_8, expected_1rank);
    assert_eq!(
        gathers_2, gathers_8,
        "agreement gathers must not scale with mid-circuit shot count ({gathers_2} vs {gathers_8})"
    );
}

#[test]
fn loopback_pauli_expectations_batch_into_one_rank_order_allgather() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(6);
    for q in 0..6 {
        b.ry(0.2 + 0.15 * q as f64, q);
    }
    for q in 0..5 {
        b.cx(q, q + 1);
    }
    let circuit = b.build();

    let observables: Vec<Vec<crate::PauliTerm>> = vec![
        vec![crate::PauliTerm::z(0)],
        vec![crate::PauliTerm::z(5)],
        vec![crate::PauliTerm::x(0), crate::PauliTerm::z(5)],
        vec![crate::PauliTerm::y(1), crate::PauliTerm::y(5)],
        vec![crate::PauliTerm::x(5)],
        vec![crate::PauliTerm::z(2), crate::PauliTerm::z(4)],
    ];

    let expected = simulate(&circuit)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();

    let per_rank = run_ranks(2, |ctx| {
        let comm = Arc::new(InstrumentedComm {
            inner: ctx.comm().clone(),
            u64_gathers: std::sync::atomic::AtomicUsize::new(0),
            f64_gathers: std::sync::atomic::AtomicUsize::new(0),
            f64_reduces: std::sync::atomic::AtomicUsize::new(0),
            perturb_odd_reduce: true,
        });
        let wrapped = DistributedContext::from_comm(comm.clone());
        let mut backend = DistributedStatevectorBackend::new(wrapped, SEED);
        run_on(&mut backend, &circuit).unwrap();
        let before_gathers = comm.f64_gathers.load(std::sync::atomic::Ordering::Relaxed);
        let before_reduces = comm.f64_reduces.load(std::sync::atomic::Ordering::Relaxed);
        let vals = backend.pauli_expectations(&observables).unwrap();
        let gathers = comm.f64_gathers.load(std::sync::atomic::Ordering::Relaxed) - before_gathers;
        let reduces = comm.f64_reduces.load(std::sync::atomic::Ordering::Relaxed) - before_reduces;
        (vals, gathers, reduces)
    });

    assert_eq!(per_rank[0].1, 1, "expected 1 batched allgather_f64");
    assert_eq!(per_rank[0].2, 0, "expected 0 allreduce_sum_f64 calls");
    for (i, ((a, b), e)) in per_rank[0]
        .0
        .iter()
        .zip(&per_rank[1].0)
        .zip(&expected)
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "observable {i}: ranks must agree bit for bit"
        );
        assert!(
            (a - e).abs() < 1e-12,
            "observable {i}: expected {e}, got {a}"
        );
    }
}
