use super::super::DistributedStatevectorBackend;
use super::*;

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
pub(super) fn dense_reference_shots(circuit: &Circuit, num_shots: usize) -> Vec<Vec<bool>> {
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
                    axis: crate::pauli::PauliAxis::Z,
                    weights: vec![(0, 0.3), (1, 0.1)],
                },
                NoiseChannel::QuasiStatic {
                    axis: crate::pauli::PauliAxis::X,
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

#[test]
fn repeated_measure_folds_pending_norm_without_overflow() {
    relax_min_local_qubits();
    let max_pending = super::super::apply::MAX_PENDING_NORM;
    let h0 = crate::circuit::Instruction::Gate {
        gate: Gate::H,
        targets: crate::circuit::smallvec![0],
    };
    let m0 = crate::circuit::Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    };
    let m_zero_local = crate::circuit::Instruction::Measure {
        qubit: 1,
        classical_bit: 1,
    };
    let m_zero_global = crate::circuit::Instruction::Measure {
        qubit: 2,
        classical_bit: 2,
    };

    for size in [1usize, 2, 4] {
        let per_rank = run_ranks(size, |ctx| {
            let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
            backend.init(3, 3).expect("init");
            let mut saw_zero = false;
            let mut saw_one = false;
            for _ in 0..1030 {
                backend.apply(&h0).expect("H(0)");
                backend.apply(&m0).expect("Measure(0)");
                if backend.classical_results()[0] {
                    saw_one = true;
                } else {
                    saw_zero = true;
                }
                assert!(
                    backend.inner.pending_norm.is_finite()
                        && backend.inner.pending_norm <= max_pending,
                    "size {size}: pending_norm must stay bounded, got {}",
                    backend.inner.pending_norm
                );
            }
            assert!(
                saw_zero && saw_one,
                "size {size}: expected both 0 and 1 outcomes"
            );

            // Qubits 1 (local) and 2 (global for size >= 2) are still in |0>.
            // Without folding pending_norm, norm_sq overflows to +inf after 1024
            // halvings and 0.0 * inf produces NaN / forces outcome = true.
            let p1_local = backend.qubit_probability(1).expect("p1 local");
            let p1_global = backend.qubit_probability(2).expect("p1 global");
            assert!(
                p1_local.is_finite() && p1_local.abs() < 1e-12,
                "size {size}: local |0> probability expected 0, got {p1_local}"
            );
            assert!(
                p1_global.is_finite() && p1_global.abs() < 1e-12,
                "size {size}: global |0> probability expected 0, got {p1_global}"
            );

            backend.apply(&m_zero_local).expect("Measure(1)");
            backend.apply(&m_zero_global).expect("Measure(2)");
            assert!(
                !backend.classical_results()[1],
                "size {size}: measuring local |0> must yield 0"
            );
            assert!(
                !backend.classical_results()[2],
                "size {size}: measuring global |0> must yield 0"
            );

            let probs = backend.probabilities().expect("probabilities");
            assert!(
                probs.iter().all(|p| p.is_finite() && *p >= 0.0),
                "size {size}: non-finite probabilities {probs:?}"
            );
            let total: f64 = probs.iter().sum();
            assert!(
                (total - 1.0).abs() < 1e-12,
                "size {size}: probs sum {total} != 1.0"
            );
            (backend.classical_results().to_vec(), probs)
        });

        for result in &per_rank[1..] {
            assert_eq!(result.0, per_rank[0].0, "size {size}: rank bits diverged");
            assert_eq!(result.1, per_rank[0].1, "size {size}: rank probs diverged");
        }
    }
}
