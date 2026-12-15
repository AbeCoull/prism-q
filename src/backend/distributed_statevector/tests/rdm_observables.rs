use super::super::DistributedStatevectorBackend;
use super::*;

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
pub(super) fn random_state(n: usize, seed: u64) -> Vec<Complex64> {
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
pub(super) fn injected_state_circuit() -> Circuit {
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

pub(super) fn assert_amplitudes_match(expected: &[Complex64], actual: &[Complex64], label: &str) {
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

#[test]
fn pauli_expectations_batches_exchanges_by_partner_bits() {
    relax_min_local_qubits();
    let n = 6;
    let state = random_state(n, SEED + 7);
    let mut sv = StatevectorBackend::new(SEED);
    sv.init_from_amplitudes(state.clone(), 0).unwrap();

    // 18 terms across 4 partner_bits groups on 4 ranks (0, 1, 2, 3), mixing
    // local X/Y/Z supports, global-only Y (xlocal == 0, num_y > 0), and high/low local X.
    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(4), PauliTerm::z(5)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(5)],
        vec![PauliTerm::y(1), PauliTerm::x(3)],
        // partner_bits = 1 (qubit 4)
        vec![PauliTerm::x(4)],
        vec![PauliTerm::y(4)],
        vec![PauliTerm::x(0), PauliTerm::x(4)],
        vec![PauliTerm::y(2), PauliTerm::z(3), PauliTerm::y(4)],
        vec![PauliTerm::x(3), PauliTerm::z(5), PauliTerm::x(4)],
        // partner_bits = 2 (qubit 5)
        vec![PauliTerm::x(5)],
        vec![PauliTerm::y(5)],
        vec![PauliTerm::x(1), PauliTerm::y(5)],
        vec![PauliTerm::y(3), PauliTerm::z(4), PauliTerm::x(5)],
        // partner_bits = 3 (qubits 4 and 5)
        vec![PauliTerm::x(4), PauliTerm::x(5)],
        vec![PauliTerm::y(4), PauliTerm::y(5)],
        vec![PauliTerm::x(0), PauliTerm::x(4), PauliTerm::y(5)],
        vec![PauliTerm::y(3), PauliTerm::y(4), PauliTerm::x(5)],
        vec![
            PauliTerm::z(1),
            PauliTerm::x(2),
            PauliTerm::x(4),
            PauliTerm::x(5),
        ],
    ];
    let expected = sv.pauli_expectations(&observables).unwrap();

    for size in [1usize, 2, 4] {
        let slice = 1usize << (n - size.trailing_zeros() as usize);
        let distinct_partners = if size == 1 { 0 } else { size - 1 };
        for chunk in [usize::MAX, 4, 1] {
            let (per_rank, total_calls, total_amps) = run_ranks_exchange_totals(size, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(false);
                backend.set_exchange_chunk(chunk);
                backend.init_from_amplitudes(state.clone(), 0).unwrap();
                backend.pauli_expectations(&observables).unwrap()
            });
            for values in &per_rank {
                assert_eq!(values.len(), expected.len());
                for (i, (e, a)) in expected.iter().zip(values.iter()).enumerate() {
                    assert!(
                        (e - a).abs() < 1e-12,
                        "size {size} chunk {chunk}: observable {i} expected {e}, got {a}"
                    );
                }
            }
            assert_eq!(
                total_amps,
                size * distinct_partners * slice,
                "size {size} chunk {chunk}: expected at most one slice exchange per distinct partner"
            );
            if chunk == usize::MAX {
                assert_eq!(
                    total_calls,
                    size * distinct_partners,
                    "size {size}: expected exactly one sendrecv per distinct partner rank"
                );
            }
        }
    }
}

#[test]
fn observable_variance_matches_statevector_and_runs_circuit_once() {
    relax_min_local_qubits();
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.3 + 0.17 * q as f64, q);
    }
    b.cx(0, 5)
        .cz(1, 4)
        .swap(2, 5)
        .cx(4, 3)
        .rx(0.7, 5)
        .ry(-0.4, 4);
    let circuit = b.build();

    let z_only = crate::PauliObservable::from_terms([
        (1.5, vec![PauliTerm::z(0)]),
        (-0.8, vec![PauliTerm::z(2), PauliTerm::z(5)]),
        (0.4, vec![PauliTerm::z(4), PauliTerm::z(5)]),
        (2.25, Vec::new()),
    ])
    .unwrap();
    let general = crate::PauliObservable::from_terms([
        (0.7, vec![PauliTerm::x(5)]),
        (-0.5, vec![PauliTerm::y(4), PauliTerm::x(5)]),
        (0.9, vec![PauliTerm::x(0), PauliTerm::z(4), PauliTerm::y(5)]),
        (-0.3, vec![PauliTerm::y(1), PauliTerm::y(3)]),
        (0.6, vec![PauliTerm::z(2), PauliTerm::z(5)]),
        (1.0e6, Vec::new()),
    ])
    .unwrap();

    for (name, obs) in [("z_only", &z_only), ("general", &general)] {
        let expected = simulate(&circuit)
            .backend(crate::BackendKind::Statevector)
            .seed(SEED)
            .observable_variance(obs)
            .unwrap();
        for size in [1usize, 2, 4] {
            let per_rank = run_ranks(size, |ctx| {
                let res = simulate(&circuit)
                    .distributed(ctx)
                    .seed(SEED)
                    .observable_variance(obs)
                    .unwrap();
                assert_eq!(res.metadata.backend, ResolvedBackend::Distributed);
                (res.mean, res.variance)
            });
            for (mean, var) in per_rank {
                assert!(
                    (mean - expected.mean).abs() < 1e-6,
                    "{name} size {size}: mean expected {}, got {mean}",
                    expected.mean
                );
                assert!(
                    (var - expected.variance).abs() < 1e-10,
                    "{name} size {size}: variance expected {}, got {var}",
                    expected.variance
                );
            }
        }
    }

    // With initial state.
    let init = random_state(n, SEED + 11);
    let expected_init = simulate(&circuit)
        .backend(crate::BackendKind::Statevector)
        .initial_state(&init)
        .seed(SEED)
        .observable_variance(&general)
        .unwrap();
    for (mean, var) in run_ranks(4, |ctx| {
        let res = simulate(&circuit)
            .distributed(ctx)
            .initial_state(&init)
            .seed(SEED)
            .observable_variance(&general)
            .unwrap();
        (res.mean, res.variance)
    }) {
        assert!((mean - expected_init.mean).abs() < 1e-6);
        assert!((var - expected_init.variance).abs() < 1e-10);
    }

    // Verify circuit runs once: for a Z-only observable on a circuit that does
    // gate exchanges, observable_variance issues the exact same sendrecv count
    // as a single circuit run (not 2x).
    let mut g = CircuitBuilder::new(n);
    g.h(5).rx(0.5, 4).cx(0, 5).ry(0.7, 5);
    let c_exch = g.build();
    let (_, run_calls, _) = run_ranks_exchange_totals(4, |ctx| {
        simulate(&c_exch).distributed(ctx).seed(SEED).run().unwrap();
    });
    let (_, var_calls, _) = run_ranks_exchange_totals(4, |ctx| {
        simulate(&c_exch)
            .distributed(ctx)
            .seed(SEED)
            .observable_variance(&z_only)
            .unwrap()
    });
    assert!(run_calls > 0, "circuit must perform at least one exchange");
    assert_eq!(
        var_calls, run_calls,
        "observable_variance must execute the circuit once (got {var_calls} vs {run_calls})"
    );
}

#[test]
fn grouped_observable_expectation_matches_statevector_across_group_sizes() {
    relax_min_local_qubits();
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.25 + 0.15 * q as f64, q);
    }
    b.cx(0, 5).cx(1, 4).swap(0, 4).rx(0.6, 5).ry(-0.8, 3);
    let circuit = b.build();

    // 8 commuting Z terms -> 28 pairs > MAX_PAIR_MASKS_PER_GROUP (deferred moments path),
    // plus a small X/Y commuting group (pair-mask path) and an identity offset.
    let mut terms = vec![(1.25, Vec::new())];
    for q in 0..n {
        terms.push((0.3 + 0.05 * q as f64, vec![PauliTerm::z(q)]));
    }
    terms.push((0.4, vec![PauliTerm::z(0), PauliTerm::z(5)]));
    terms.push((-0.2, vec![PauliTerm::z(1), PauliTerm::z(4)]));
    terms.push((0.5, vec![PauliTerm::x(0), PauliTerm::y(5)]));
    terms.push((-0.7, vec![PauliTerm::x(0), PauliTerm::x(4)]));
    terms.push((0.3, vec![PauliTerm::x(4), PauliTerm::y(5)]));
    let obs = crate::PauliObservable::from_terms(terms).unwrap();

    let expected = simulate(&circuit)
        .backend(crate::BackendKind::Statevector)
        .seed(SEED)
        .observable_expectation(&obs)
        .unwrap();

    for size in [1usize, 2, 4] {
        let per_rank = run_ranks(size, |ctx| {
            simulate(&circuit)
                .distributed(ctx)
                .seed(SEED)
                .observable_expectation(&obs)
                .unwrap()
        });
        for actual in per_rank {
            assert!((actual.mean - expected.mean).abs() < 1e-10);
            assert!(
                (actual.variance.unwrap() - expected.variance.unwrap()).abs() < 1e-10,
                "size {size}: grouped variance mismatch"
            );
            let exp_g = expected.group_variances.as_ref().unwrap();
            let act_g = actual.group_variances.as_ref().unwrap();
            assert_eq!(exp_g.len(), act_g.len());
            for (gi, (e, a)) in exp_g.iter().zip(act_g.iter()).enumerate() {
                assert!(
                    (e - a).abs() < 1e-10,
                    "size {size} group {gi}: expected {e}, got {a}"
                );
            }
        }
    }
}

#[test]
fn adjoint_gradient_matches_shift_and_statevector_across_rank_counts() {
    relax_min_local_qubits();
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    // Trainable Rx, Ry, Rz, Rzz, P, and multi-qubit PauliRot spanning local and global qubits.
    b.rx(0.31, 0)
        .ry(0.47, 1)
        .rz(0.23, 2)
        .rx(0.61, 4)
        .ry(-0.53, 5)
        .p(0.19, 5);
    b.cx(0, 5).cz(1, 4).rzz(0.37, 2, 5).swap(1, 4);
    b.pauli_rotation(0.29, &[PauliTerm::x(0), PauliTerm::y(4), PauliTerm::z(5)]);
    b.ry(0.41, 0).rx(-0.27, 4).rz(0.59, 5).cx(4, 3);
    let circuit = b.build();

    // Shared slot (instruction 0 and the last rotation share slot 0 with scale 1.0 and -0.5)
    // plus every other rotation on its own slot.
    let mut links = Vec::new();
    let mut next_slot = 0usize;
    let shared_slot = next_slot;
    next_slot += 1;
    links.push(crate::circuit::ParamLink::new(0, shared_slot));
    let mut shared_second = false;
    for (idx, inst) in circuit.instructions.iter().enumerate().skip(1) {
        if let crate::circuit::Instruction::Gate { gate, .. } = inst
            && gate.pauli_generator().is_some()
        {
            if !shared_second && idx >= 10 {
                links.push(crate::circuit::ParamLink {
                    instruction: idx,
                    slot: shared_slot,
                    scale: -0.5,
                    offset: 0.0,
                });
                shared_second = true;
            } else {
                let slot = next_slot;
                next_slot += 1;
                links.push(crate::circuit::ParamLink::new(idx, slot));
            }
        }
    }
    let params = crate::circuit::Parameters::from_links(links, next_slot);

    let ham = crate::PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(5)]),
        (-0.5, vec![PauliTerm::x(5)]),
        (0.4, vec![PauliTerm::y(4), PauliTerm::x(5)]),
        (-0.6, vec![PauliTerm::x(1), PauliTerm::y(4)]),
        (0.3, vec![PauliTerm::z(2)]),
        (1.25, Vec::new()),
    ])
    .unwrap();

    let ref_sv = simulate(&circuit)
        .backend(crate::BackendKind::Statevector)
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();
    let ref_shift = simulate(&circuit)
        .backend(crate::BackendKind::Statevector)
        .seed(SEED)
        .expectation_gradient_shift(&ham, &params)
        .unwrap();

    for size in [1usize, 2, 4] {
        let per_rank = run_ranks(size, |ctx| {
            let adj = simulate(&circuit)
                .distributed(ctx.clone())
                .seed(SEED)
                .expectation_gradient(&ham, &params)
                .unwrap();
            let shift = simulate(&circuit)
                .distributed(ctx)
                .seed(SEED)
                .expectation_gradient_shift(&ham, &params)
                .unwrap();
            (adj, shift)
        });
        for (adj, shift) in per_rank {
            assert!(
                (adj.value - ref_sv.value).abs() < 1e-10,
                "size {size}: value {} vs {}",
                adj.value,
                ref_sv.value
            );
            assert!((adj.value - shift.value).abs() < 1e-10);
            assert_eq!(adj.gradient.len(), ref_sv.gradient.len());
            for (k, ((&a, &s), (&rs, &rsh))) in adj
                .gradient
                .iter()
                .zip(shift.gradient.iter())
                .zip(ref_sv.gradient.iter().zip(ref_shift.gradient.iter()))
                .enumerate()
            {
                assert!(
                    (a - s).abs() < 1e-9,
                    "size {size} param {k}: dist adjoint {a} vs dist shift {s}"
                );
                assert!(
                    (a - rs).abs() < 1e-10,
                    "size {size} param {k}: dist adjoint {a} vs sv adjoint {rs}"
                );
                assert!(
                    (a - rsh).abs() < 1e-9,
                    "size {size} param {k}: dist adjoint {a} vs sv shift {rsh}"
                );
            }
        }
    }
}

#[test]
fn adjoint_gradient_edge_cases_and_tiled_sandwiches() {
    relax_min_local_qubits();
    let n = 5;
    let mut b = CircuitBuilder::new(n);
    b.rx(0.4, 0).ry(0.7, 4).cx(0, 4);
    let circuit = b.build();
    let params = crate::circuit::Parameters::all_rotations(&circuit);

    // Identity-only and empty Hamiltonians produce zero gradient across all ranks.
    let empty = crate::PauliObservable::new();
    let identity = crate::PauliObservable::from_terms([(2.5, Vec::new())]).unwrap();
    for (name, obs, exp_val) in [("empty", &empty, 0.0), ("identity", &identity, 2.5)] {
        for res in run_ranks(4, |ctx| {
            simulate(&circuit)
                .distributed(ctx)
                .seed(SEED)
                .expectation_gradient(obs, &params)
                .unwrap()
        }) {
            assert!((res.value - exp_val).abs() < 1e-12, "{name}");
            assert!(res.gradient.iter().all(|&g| g.abs() < 1e-12), "{name}");
        }
    }

    // Verify pauli_sandwiches_im matches dense complex sandwiches across chunk sizes.
    let phi_amps = random_state(n, SEED + 17);
    let lam_amps = random_state(n, SEED + 19);
    let masks = vec![
        (0usize, 1usize << 0, 0u32),
        (1usize << 4, 0, 0),
        (1usize << 4, 1usize << 4, 1),
        (
            (1usize << 0) | (1usize << 4),
            (1usize << 3) | (1usize << 4),
            1,
        ),
        (
            (1usize << 3) | (1usize << 4),
            (1usize << 2) | (1usize << 3),
            1,
        ),
        (
            (1usize << 1) | (1usize << 2) | (1usize << 4),
            (1usize << 1) | (1usize << 4),
            2,
        ),
    ];
    let expected: Vec<f64> =
        crate::backend::pauli_eval::pauli_sandwiches_from_masks(&lam_amps, &phi_amps, &masks)
            .into_iter()
            .map(|c| c.im)
            .collect();

    for size in [1usize, 2, 4] {
        for chunk in [usize::MAX, 4, 1] {
            let per_rank = run_ranks(size, |ctx| {
                let mut phi = DistributedStatevectorBackend::new(ctx.clone(), SEED);
                phi.set_relabel(false);
                phi.set_exchange_chunk(chunk);
                phi.init_from_amplitudes(phi_amps.clone(), 0).unwrap();
                let mut lam = DistributedStatevectorBackend::new(ctx, SEED);
                lam.set_relabel(false);
                lam.set_exchange_chunk(chunk);
                lam.init_from_amplitudes(lam_amps.clone(), 0).unwrap();
                DistributedStatevectorBackend::pauli_sandwiches_im(&lam, &phi, &masks).unwrap()
            });
            for actual in per_rank {
                for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
                    assert!(
                        (e - a).abs() < 1e-12,
                        "size {size} chunk {chunk} mask {i}: expected {e}, got {a}"
                    );
                }
            }
        }
    }
}
