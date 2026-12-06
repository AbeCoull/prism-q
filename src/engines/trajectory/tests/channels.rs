use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::circuits;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::sim::ShotsResult;
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
use crate::sim::unified_pauli::PauliAxis;

use super::super::channels::{
    apply_damping_two_step, apply_diagonal_kraus_2op, apply_noise_event, apply_thermal_relaxation,
    draw_two_qubit_depolarizing, kraus_host_decided, thermal_host_decided,
};
use super::super::prepared::{
    Damping, PreparedChannel, PreparedEvent, TWO_QUBIT_PAULIS, apply_pauli_op,
};
use super::super::{
    Kraus1q, PauliGroups, PreparedNoise, ThermalBranches, evolve_noisy, noise_rng,
    run_pauli_groups, run_replayed_groups, run_trajectories,
};
use super::{
    assert_same_records, cycled_model, grouped_circuit, mixed_circuit, one_gate, per_shot,
    push_region, shared_prefix,
};

#[test]
fn thermal_trajectories_keep_the_seeded_records() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Ry(0.73), &[1]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Rx(0.41), &[0]);
    circuit.measure_all();
    let factory = |seed| -> Box<dyn Backend> { Box::new(StatevectorBackend::new(seed)) };
    let mut records = Vec::new();
    for excited in [0.0, 0.3] {
        let thermal = |qubit, gate_time| NoiseEvent {
            channel: NoiseChannel::ThermalRelaxation {
                t1: 40.0,
                t2: 55.0,
                gate_time,
                excited_population: excited,
            },
            qubits: smallvec![qubit],
        };
        let mut noise = NoiseModel {
            after_gate: vec![Vec::new(); circuit.instructions.len()],
            readout: vec![
                Some(ReadoutError {
                    p01: 0.04,
                    p10: 0.07,
                }),
                None,
            ],
        };
        noise.after_gate[0].push(thermal(0, 10.0));
        noise.after_gate[1] = vec![
            NoiseEvent {
                channel: NoiseChannel::Depolarizing { p: 0.17 },
                qubits: smallvec![1],
            },
            thermal(1, f64::MIN_POSITIVE),
        ];
        noise.after_gate[2] = vec![
            thermal(0, 0.0),
            NoiseEvent {
                channel: NoiseChannel::AmplitudeDamping { gamma: 0.11 },
                qubits: smallvec![1],
            },
            thermal(1, 4.0),
        ];
        let run = |force_serial| {
            run_trajectories(
                factory,
                &circuit,
                &noise,
                128,
                42,
                force_serial,
                crate::sim::ResolvedBackend::Statevector,
            )
            .unwrap()
        };
        let serial = run(true);
        assert_eq!(run(false).shots, serial.shots);
        let mut words = [0u64; 4];
        for (i, &bit) in serial.shots.iter().flatten().enumerate() {
            words[i / 64] |= u64::from(bit) << (i % 64);
        }
        records.push(words);
    }
    assert_eq!(
        records,
        [
            [
                9224519968870264836,
                13848632576476766240,
                3801337310814801361,
                13890320543975999040,
            ],
            [
                9224520175028698884,
                14064805371743890976,
                17637534460143341009,
                13891164969043494464,
            ],
        ]
    );
}

#[test]
fn thermal_identity_channels_keep_the_draw_count() {
    for (t1, t2, gate_time, draws) in [
        (0.0, 1.0, 1.0, 0),
        (1.0, 0.0, 1.0, 0),
        (1.0, 1.0, 0.0, 0),
        (1.0, 1.0, f64::MIN_POSITIVE, 1),
    ] {
        let mut backend = StatevectorBackend::new(42);
        backend.init(1, 0).unwrap();
        let mut rng = noise_rng(42);
        let noise = NoiseModel {
            after_gate: vec![vec![NoiseEvent {
                channel: NoiseChannel::ThermalRelaxation {
                    t1,
                    t2,
                    gate_time,
                    excited_population: 0.0,
                },
                qubits: smallvec![0],
            }]],
            readout: Vec::new(),
        };
        let prepared = PreparedNoise::new(&noise);
        apply_noise_event(&mut backend, &prepared.slot(0)[0], &mut rng).unwrap();
        let mut expected = noise_rng(42);
        for _ in 0..draws {
            let _: f64 = rand::RngExt::random(&mut expected);
        }
        assert_eq!(
            rand::RngExt::random::<u64>(&mut rng),
            rand::RngExt::random::<u64>(&mut expected)
        );
    }
}

#[test]
fn trajectory_pauli_matches_brute_force() {
    let n = 5;
    let mut circuit = circuits::ghz_circuit(n);
    circuit.measure_all();

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    let num_shots = 5000;

    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
    };
    let trajectory = run_trajectories(
        factory,
        &circuit,
        &noise,
        num_shots,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    let brute = crate::sim::noise::run_shots_noisy_brute_with(
        |s| Box::new(crate::backend::stabilizer::StabilizerBackend::new(s)),
        &circuit,
        &noise,
        num_shots,
        42,
    )
    .unwrap();

    let traj_coh = trajectory.coherent_fraction();
    let brute_coh = brute.coherent_fraction();
    // 5 sigma for a pairwise comparison at 5000 shots.
    assert!(
        (traj_coh - brute_coh).abs() < 0.05,
        "coherent fraction: trajectory={traj_coh:.3}, brute={brute_coh:.3}"
    );
    assert!(traj_coh < 1.0, "noise should produce non-GHZ outcomes");

    for bit in 0..n {
        let t = trajectory.marginal(bit);
        let b = brute.marginal(bit);
        assert!(
            (t - b).abs() < 0.05,
            "bit {bit}: trajectory marginal {t:.3} vs brute {b:.3}"
        );
    }
}

#[test]
fn amplitude_damping_decays_to_ground() {
    // |1⟩ with strong amplitude damping should mostly decay to |0⟩
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]); // prepare |1⟩
    circuit.add_measure(0, 0);

    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.9);
    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
    };

    let result = run_trajectories(
        factory,
        &circuit,
        &noise,
        1000,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    let num_zero = result.shots.iter().filter(|s| !s[0]).count();
    // With gamma=0.9 on |1⟩, P(decay) ≈ 0.9
    assert!(
        num_zero > 700,
        "strong AD should decay most to |0⟩, got {} zeros",
        num_zero
    );
}

#[test]
fn phase_damping_preserves_populations() {
    // Phase damping should not change |0⟩/|1⟩ populations
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]); // prepare |1⟩
    circuit.add_measure(0, 0);

    let mut pd_noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    for events in &mut pd_noise.after_gate {
        *events = events
            .iter()
            .map(|e| NoiseEvent {
                channel: NoiseChannel::PhaseDamping { gamma: 0.9 },
                qubits: e.qubits.clone(),
            })
            .collect();
    }

    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
    };

    let result = run_trajectories(
        factory,
        &circuit,
        &pd_noise,
        1000,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    let num_one = result.shots.iter().filter(|s| s[0]).count();
    // Phase damping on |1⟩ should keep it as |1⟩ (only dephases superpositions)
    assert_eq!(num_one, 1000, "PD should not change |1⟩ population");
}

#[test]
fn readout_error_flips_bits() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_measure(0, 0); // measure |0⟩

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.with_readout_error(0.3, 0.0); // 30% chance of 0→1

    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
    };

    let result = run_trajectories(
        factory,
        &circuit,
        &noise,
        1000,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    let num_one = result.shots.iter().filter(|s| s[0]).count();
    // Should see ~30% readout flips
    assert!(
        num_one > 200 && num_one < 400,
        "readout error p01=0.3 should flip ~30% of |0⟩ outcomes, got {}",
        num_one
    );
}

#[test]
fn two_qubit_depolarizing_produces_errors() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.5 },
        qubits: smallvec![0, 1],
    }];

    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
    };

    let result = run_trajectories(
        factory,
        &circuit,
        &noise,
        1000,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    // With 50% 2q depolarizing, varied outcomes should appear.
    let num_00 = result.shots.iter().filter(|s| !s[0] && !s[1]).count();
    assert!(
        num_00 < 900,
        "strong 2q depolarizing should produce errors, got {} |00⟩",
        num_00
    );
}

#[test]
fn zero_noise_trajectory_deterministic() {
    let n = 3;
    let mut circuit = circuits::ghz_circuit(n);
    circuit.measure_all();

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let factory = |s: u64| -> Box<dyn Backend> {
        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
    };

    let r1 = run_trajectories(
        factory,
        &circuit,
        &noise,
        100,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    let r2 = run_trajectories(
        factory,
        &circuit,
        &noise,
        100,
        42,
        false,
        crate::sim::ResolvedBackend::Statevector,
    )
    .unwrap();
    assert_eq!(r1.shots, r2.shots, "same seed must produce same results");
}

fn every_channel(memory: bool) -> Vec<NoiseChannel> {
    let r = |x: f64| Complex64::new(x, 0.0);
    let zero = r(0.0);
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let (c, s) = (0.7f64.sqrt(), 0.3f64.sqrt());
    let thermal = |t1, t2, gate_time, excited_population| NoiseChannel::ThermalRelaxation {
        t1,
        t2,
        gate_time,
        excited_population,
    };
    // Damping in a Hadamard-rotated frame: effects with off-diagonal terms,
    // so branch weights read the coherence.
    let custom = vec![
        [[r(half), r(half)], [r(c * half), r(-c * half)]],
        [[r(s * half), r(-s * half)], [zero, zero]],
    ];
    let mut a0 = [[zero; 4]; 4];
    for (t, row) in a0.iter_mut().enumerate().take(3) {
        row[t] = r(1.0);
    }
    a0[3][3] = r(c);
    let mut a1 = [[zero; 4]; 4];
    a1[0][3] = r(s);
    let times_h_on_high = |a: [[Complex64; 4]; 4]| {
        let h = [[half, half], [half, -half]];
        let mut k = [[zero; 4]; 4];
        for (t, row) in k.iter_mut().enumerate() {
            for (u, entry) in row.iter_mut().enumerate() {
                for m in (u & 1..4).step_by(2) {
                    *entry += a[t][m] * h[m >> 1][u >> 1];
                }
            }
        }
        k
    };
    let mut channels = vec![
        NoiseChannel::Pauli {
            px: 0.02,
            py: 0.05,
            pz: 0.03,
        },
        NoiseChannel::Depolarizing { p: 0.12 },
        NoiseChannel::AmplitudeDamping { gamma: 0.2 },
        NoiseChannel::PhaseDamping { gamma: 0.15 },
        thermal(40.0, 55.0, 6.0, 0.0),
        thermal(30.0, 50.0, 4.0, 0.25),
        thermal(30.0, 50.0, 0.0, 0.25),
        NoiseChannel::TwoQubitDepolarizing { p: 0.2 },
        NoiseChannel::Custom { kraus: custom },
        NoiseChannel::Kraus2q {
            kraus: vec![times_h_on_high(a0), times_h_on_high(a1)],
        },
    ];
    if memory {
        channels.extend([
            NoiseChannel::Leakage { p: 0.1 },
            NoiseChannel::Seepage { p: 0.3 },
            NoiseChannel::LeakageTransport { p: 0.4 },
            NoiseChannel::QuasiStatic {
                axis: PauliAxis::Z,
                weights: vec![(0, 0.3), (1, 0.1)],
            },
            NoiseChannel::QuasiStatic {
                axis: PauliAxis::X,
                weights: vec![(1, 0.2)],
            },
        ]);
    }
    channels
}

fn pauli_channels(scale: f64) -> Vec<NoiseChannel> {
    vec![
        NoiseChannel::Pauli {
            px: 0.02 * scale,
            py: 0.05 * scale,
            pz: 0.03 * scale,
        },
        NoiseChannel::Depolarizing { p: 0.12 * scale },
        NoiseChannel::TwoQubitDepolarizing { p: 0.2 * scale },
    ]
}

fn clifford_circuit(regions: bool) -> Circuit {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::S, &[2]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::H, &[1]);
    if regions {
        push_region(
            &mut circuit,
            vec![one_gate(Gate::X, 2), one_gate(Gate::H, 1)],
        );
    }
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);
    circuit
}

fn fingerprint(result: &ShotsResult) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for bits in result.shots.iter().chain(result.leaked.iter().flatten()) {
        for &bit in bits {
            hash = (hash ^ u64::from(bit)).wrapping_mul(0x0100_0000_01b3);
        }
        hash = (hash ^ 2).wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

// Golden records from the per-event channel match, on every trajectory loop:
// flat and guarded slot layouts, with and without per-shot memory, on each
// backend that runs dense Kraus channels, then the Pauli frame replay and
// both grouped Pauli routes.
#[test]
fn every_channel_keeps_its_seeded_records() {
    use crate::backend::factored::FactoredBackend;
    use crate::backend::mps::MpsBackend;
    use crate::backend::sparse::SparseBackend;
    use crate::sim::ResolvedBackend;

    type Factory = fn(u64) -> Box<dyn Backend>;
    let backends: [(Factory, ResolvedBackend); 4] = [
        (
            |s| Box::new(StatevectorBackend::new(s)),
            ResolvedBackend::Statevector,
        ),
        (|s| Box::new(MpsBackend::new(s, 16)), ResolvedBackend::Mps),
        (
            |s| Box::new(FactoredBackend::new(s)),
            ResolvedBackend::Factored,
        ),
        (|s| Box::new(SparseBackend::new(s)), ResolvedBackend::Sparse),
    ];
    let shots = 96;
    let seed = 0xDEAD_BEEF;
    let slots = |circuit: &Circuit, regions: bool| {
        if regions {
            circuit.noise_slot_count()
        } else {
            circuit.instructions.len()
        }
    };
    let mut prints = Vec::new();
    for regions in [false, true] {
        let circuit = mixed_circuit(regions);
        for memory in [false, true] {
            let noise = cycled_model(&circuit, slots(&circuit, regions), &every_channel(memory));
            noise.validate_for(&circuit).unwrap();
            for (factory, route) in backends {
                let run = |force_serial| {
                    run_trajectories(factory, &circuit, &noise, shots, seed, force_serial, route)
                        .unwrap()
                };
                let serial = run(true);
                assert_eq!(run(false).shots, serial.shots);
                prints.push(fingerprint(&serial));
            }
        }
    }

    for regions in [false, true] {
        let circuit = clifford_circuit(regions);
        let noise = cycled_model(&circuit, slots(&circuit, regions), &pauli_channels(1.0));
        noise.validate_for(&circuit).unwrap();
        let brute = crate::sim::noise::run_shots_noisy_brute_with(
            |s| Box::new(crate::backend::stabilizer::StabilizerBackend::new(s)),
            &circuit,
            &noise,
            shots,
            seed,
        )
        .unwrap();
        prints.push(fingerprint(&brute));
    }

    let limits = ResolvedLimits::process_default();
    let terminal = grouped_circuit(4);
    let mut noise = cycled_model(&terminal, terminal.instructions.len(), &pauli_channels(0.1));
    let first_measure = terminal.num_qubits * 4 + terminal.num_qubits - 1;
    for events in &mut noise.after_gate[first_measure..] {
        events.clear();
    }
    let groups = PauliGroups::sample(&terminal, &noise, shots, seed).unwrap();
    let grouped = run_pauli_groups(
        &groups,
        &terminal,
        &noise,
        seed,
        None,
        ResolvedBackend::Statevector,
        &limits,
    )
    .unwrap();
    prints.push(fingerprint(&grouped));

    let mid = clifford_circuit(false);
    let noise = cycled_model(&mid, mid.instructions.len(), &pauli_channels(0.1));
    let groups = PauliGroups::sample_replayed(&mid, &noise, shots, seed).unwrap();
    let replayed = run_replayed_groups(
        &groups,
        &mid,
        &noise,
        seed,
        ResolvedBackend::Statevector,
        &limits,
    )
    .unwrap();
    prints.push(fingerprint(&replayed));

    let [flat, flat_memory, guarded, guarded_memory] = [
        2165866839194561914,
        2435124084252643758,
        2039674417054972793,
        16645300680079721348,
    ];
    let mut expected = Vec::new();
    for print in [flat, flat_memory, guarded, guarded_memory] {
        expected.extend([print; 4]);
    }
    expected.extend([
        11151965011361772201,
        448741705247321696,
        4716965702601468798,
        3930197763577050471,
    ]);
    assert_eq!(prints, expected);
}

fn copy_of(backend: &StatevectorBackend) -> StatevectorBackend {
    let mut copy = StatevectorBackend::new(7);
    copy.copy_state_from(backend);
    copy
}

#[track_caller]
fn assert_states_close(got: &StatevectorBackend, want: &StatevectorBackend, label: &str) {
    let (got, want) = (
        got.export_statevector().unwrap(),
        want.export_statevector().unwrap(),
    );
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() < 1e-12, "{label}: amplitude {i} {g} vs {w}");
    }
}

/// A seeded five-qubit state, and the same state after measuring qubit 4, which
/// leaves a deferred norm and a qubit whose `p1` is zero or one.
fn damping_states() -> [StatevectorBackend; 2] {
    use rand::RngExt;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let amplitudes: Vec<Complex64> = (0..32)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect();
    let norm = amplitudes.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    let mut fresh = StatevectorBackend::new(42);
    fresh
        .init_from_state(amplitudes.iter().map(|a| a / norm).collect(), 1)
        .unwrap();
    let mut measured = copy_of(&fresh);
    measured
        .apply(&crate::circuit::Instruction::Measure {
            qubit: 4,
            classical_bit: 0,
        })
        .unwrap();
    assert_ne!(measured.pending_norm, 1.0);
    [fresh, measured]
}

#[test]
fn damping_uses_the_normalized_weight_of_the_target_site() {
    use crate::backend::mps::MpsBackend;

    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Swap, &[0, 2]);
    let mut base = MpsBackend::new(42, 1);
    base.init(3, 0).unwrap();
    base.apply_instructions(&circuit.instructions).unwrap();
    assert!(base.truncation_discarded() > 0.1);
    let before = base.export_statevector().unwrap();
    let gamma = 0.5_f64;
    for moves in [false, true] {
        for (draw, jump) in [(0.2, true), (0.3, false), (0.9, false)] {
            let mut actual = base.clone();
            apply_diagonal_kraus_2op(&mut actual, 2, Damping::new(gamma), moves, draw).unwrap();
            let after = actual.export_statevector().unwrap();
            for (index, amp) in after.into_iter().enumerate() {
                let expected = match (jump, moves, index & 4 != 0) {
                    (true, true, false) => before[index | 4] * 2.0_f64.sqrt(),
                    (true, false, true) => before[index] * 2.0_f64.sqrt(),
                    (true, _, _) => Complex64::default(),
                    (false, _, true) => before[index] * (0.5_f64 / 0.75).sqrt(),
                    (false, _, false) => before[index] / 0.75_f64.sqrt(),
                };
                assert!(
                    (amp - expected).norm() < 1e-10,
                    "amplitude {index} at draw {draw}"
                );
            }
        }
    }
}

#[test]
fn one_pass_damping_matches_the_two_step_branch() {
    use crate::backend::sealed::Sealed;
    for (index, state) in damping_states().iter().enumerate() {
        for gamma in [1e-3, 0.3] {
            let damping = Damping::new(gamma);
            for qubit in 0..5 {
                let read = copy_of(state)
                    .damp_no_jump(qubit, gamma, damping.keep)
                    .unwrap();
                assert_eq!(read, state.qubit_probability(qubit).unwrap());
                for moves in [true, false] {
                    for r in [0.0, 0.5 * gamma, gamma, 0.5, 1.0 - f64::EPSILON] {
                        let (mut fused, mut two_step) = (copy_of(state), copy_of(state));
                        apply_diagonal_kraus_2op(&mut fused, qubit, damping, moves, r).unwrap();
                        apply_damping_two_step(&mut two_step, qubit, damping, moves, r).unwrap();
                        let label = format!("state {index} gamma {gamma} q{qubit} {moves} r {r}");
                        assert_states_close(&fused, &two_step, &label);
                    }
                }
            }
        }
    }
}

// `|1>` under a deferred norm a few ulps above one reads `p1 > 1`, so `r = gamma`
// lies under `gamma * p1` and the jump wins after the pass has applied the no-jump
// branch. At `gamma` just under one the branch norm `1 - gamma` sits at the floor,
// which leaves the state alone.
#[test]
fn one_pass_damping_keeps_the_rule_at_its_edges() {
    let mut excited = StatevectorBackend::new(42);
    excited.init(1, 0).unwrap();
    excited.apply(&one_gate(Gate::X, 0)).unwrap();
    let mut rounded = copy_of(&excited);
    rounded.pending_norm = 1.0 + 4.0 * f64::EPSILON;
    assert!(0.5 < 0.5 * rounded.qubit_probability(0).unwrap());

    let floor = 1.0 - 1e-13;
    for (state, gamma, r, label) in [
        (&rounded, 0.5, 0.5, "rounded jump"),
        (&excited, floor, 1.0 - 1e-14, "norm at the floor"),
    ] {
        for moves in [true, false] {
            let damping = Damping::new(gamma);
            let (mut fused, mut two_step) = (copy_of(state), copy_of(state));
            apply_diagonal_kraus_2op(&mut fused, 0, damping, moves, r).unwrap();
            apply_damping_two_step(&mut two_step, 0, damping, moves, r).unwrap();
            assert_states_close(&fused, &two_step, &format!("{label} {moves}"));
        }
    }
    let mut decayed = copy_of(&rounded);
    apply_diagonal_kraus_2op(&mut decayed, 0, Damping::new(0.5), true, 0.5).unwrap();
    assert!((decayed.qubit_probability(0).unwrap()).abs() < 1e-12);
}

#[test]
fn a_no_jump_damping_event_is_one_pass() {
    use crate::backend::statevector::sweeps::take_ticks;
    let [state, _] = damping_states();
    let damping = Damping::new(1e-3);
    let (mut fused, mut two_step) = (copy_of(&state), copy_of(&state));
    take_ticks();
    apply_diagonal_kraus_2op(&mut fused, 2, damping, true, 0.5).unwrap();
    assert_eq!(take_ticks(), 1);
    apply_damping_two_step(&mut two_step, 2, damping, true, 0.5).unwrap();
    assert_eq!(take_ticks(), 2);
}

// A qubit held at `|1>`: nine no-jump branches, then a jump that renormalizes and an
// `X` that re-excites. Each no-jump branch halves the raw `|1>` weight and doubles
// the squared deferred norm, so the 1800 here would carry both past the range of an
// `f64` without the fold.
#[test]
fn a_long_trajectory_keeps_its_deferred_norm_in_range() {
    let mut backend = StatevectorBackend::new(42);
    backend.init(1, 0).unwrap();
    backend.apply(&one_gate(Gate::X, 0)).unwrap();
    let damping = Damping::new(0.5);
    for step in 0..2000 {
        let jump = step % 10 == 9;
        let r = if jump { 0.0 } else { 0.9 };
        apply_diagonal_kraus_2op(&mut backend, 0, damping, true, r).unwrap();
        if jump {
            backend.apply(&one_gate(Gate::X, 0)).unwrap();
        }
    }
    assert!((backend.qubit_probability(0).unwrap() - 1.0).abs() < 1e-9);
    let norm: f64 = backend
        .export_statevector()
        .unwrap()
        .iter()
        .map(|a| a.norm_sqr())
        .sum();
    assert!((norm - 1.0).abs() < 1e-9, "norm {norm}");
}

#[test]
fn thermal_uses_the_normalized_weight_of_the_target_site() {
    use crate::backend::mps::MpsBackend;

    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Swap, &[0, 2]);
    let mut base = MpsBackend::new(42, 1);
    base.init(3, 0).unwrap();
    base.apply_instructions(&circuit.instructions).unwrap();
    assert!(base.truncation_discarded() > 0.1);
    let before = base.export_statevector().unwrap();
    let w0: f64 = before
        .iter()
        .enumerate()
        .filter(|(i, _)| i & 4 == 0)
        .map(|(_, a)| a.norm_sqr())
        .sum();
    let w1: f64 = before
        .iter()
        .enumerate()
        .filter(|(i, _)| i & 4 != 0)
        .map(|(_, a)| a.norm_sqr())
        .sum();
    let p1 = w1 / (w0 + w1);
    let p0 = w0 / (w0 + w1);

    for excited in [0.0, 0.25] {
        let branches = ThermalBranches::new(0.4, 0.2, excited);
        let p_relax = branches.relax * p1;
        let p_dephase = branches.dephase * p1;
        let p_excite = branches.excite * p0;
        let p_hold_hot = branches.excited * (branches.decay_keep * p0 + branches.dephase_keep * p1);
        let denom = 1.0 - p_relax - p_dephase - p_excite - p_hold_hot;

        let mut draws = vec![0.5 * p_relax, p_relax + 0.5 * p_dephase, 0.99];
        if excited > 0.0 {
            draws.push(p_relax + p_dephase + 0.5 * p_excite);
            draws.push(p_relax + p_dephase + p_excite + 0.5 * p_hold_hot);
        }

        for r in draws {
            let mut actual = base.clone();
            thermal_host_decided(&mut actual, 2, &branches, r).unwrap();
            let after = actual.export_statevector().unwrap();
            for (index, amp) in after.into_iter().enumerate() {
                let bit1 = index & 4 != 0;
                let expected = if r < p_relax {
                    if bit1 {
                        Complex64::default()
                    } else {
                        before[index | 4] / p1.sqrt()
                    }
                } else if r < p_relax + p_dephase {
                    if bit1 {
                        before[index] / p1.sqrt()
                    } else {
                        Complex64::default()
                    }
                } else if r < p_relax + p_dephase + p_excite {
                    if bit1 {
                        before[index & !4] / p0.sqrt()
                    } else {
                        Complex64::default()
                    }
                } else if r < p_relax + p_dephase + p_excite + p_hold_hot {
                    let inv = (branches.excited / p_hold_hot).sqrt();
                    let factor = if bit1 {
                        branches.hot[1] * inv
                    } else {
                        branches.hot[0] * inv
                    };
                    before[index] * factor
                } else {
                    let inv = branches.cold_scale / denom.sqrt();
                    let factor = if bit1 { branches.cold_keep * inv } else { inv };
                    before[index] * factor
                };
                assert!(
                    (amp - expected).norm() < 1e-10,
                    "excited {excited} draw {r} amplitude {index}"
                );
            }
        }
    }
}

#[test]
fn one_pass_cold_thermal_matches_host_decided_and_uses_one_sweep() {
    use crate::backend::statevector::sweeps::take_ticks;

    let branches = ThermalBranches::new(0.2, 0.15, 0.0);
    let gamma = branches.relax + branches.dephase;
    for (index, state) in damping_states().iter().enumerate() {
        for qubit in 0..5 {
            for seed in 0..16 {
                let mut rng_fast = noise_rng(seed);
                let mut rng_ref = rng_fast.clone();
                let r: f64 = rand::RngExt::random(&mut rng_ref);

                let (mut fast, mut host) = (copy_of(state), copy_of(state));
                take_ticks();
                apply_thermal_relaxation(&mut fast, qubit, &branches, &mut rng_fast).unwrap();
                let fast_ticks = take_ticks();
                thermal_host_decided(&mut host, qubit, &branches, r).unwrap();
                let host_ticks = take_ticks();

                if r >= gamma {
                    assert_eq!(fast_ticks, 1, "state {index} q{qubit} seed {seed}");
                    assert_eq!(host_ticks, 2, "state {index} q{qubit} seed {seed}");
                }
                assert_states_close(&fast, &host, &format!("state {index} q{qubit} seed {seed}"));
            }
        }
    }

    // Exercise p1 > 1.0 deferred-norm jump recovery and cold_keep == 0.0 fallback.
    let mut excited = StatevectorBackend::new(42);
    excited.init(1, 0).unwrap();
    excited.apply(&one_gate(Gate::X, 0)).unwrap();
    let mut rounded = copy_of(&excited);
    rounded.pending_norm = 1.0 + 4.0 * f64::EPSILON;

    let mut rng = noise_rng(1);
    for (state, br, label) in [
        (&rounded, ThermalBranches::new(0.3, 0.2, 0.0), "rounded"),
        (
            &excited,
            ThermalBranches::new(1.0, 0.0, 0.0),
            "cold_keep_zero",
        ),
    ] {
        for _ in 0..12 {
            let mut rng_ref = rng.clone();
            let r: f64 = rand::RngExt::random(&mut rng_ref);
            let (mut fast, mut host) = (copy_of(state), copy_of(state));
            apply_thermal_relaxation(&mut fast, 0, &br, &mut rng).unwrap();
            thermal_host_decided(&mut host, 0, &br, r).unwrap();
            assert_states_close(&fast, &host, label);
        }
    }
}

#[test]
fn thermal_host_decided_zero_population_edges_avoid_nan() {
    let mut ground = StatevectorBackend::new(42);
    ground.init(1, 0).unwrap();

    let mut tiny_excited = StatevectorBackend::new(42);
    tiny_excited
        .init_from_state(
            vec![
                Complex64::new((1.0 - 1e-16_f64).sqrt(), 0.0),
                Complex64::new(1e-8, 0.0),
            ],
            0,
        )
        .unwrap();

    let mut excited = StatevectorBackend::new(42);
    excited.init(1, 0).unwrap();
    excited.apply(&one_gate(Gate::X, 0)).unwrap();

    let mut rounded = copy_of(&excited);
    rounded.pending_norm = 1.0 + 4.0 * f64::EPSILON;

    for (state, label) in [
        (&ground, "p1=0"),
        (&tiny_excited, "p1=1e-16"),
        (&excited, "p1=1"),
        (&rounded, "p1>1"),
    ] {
        for br in [
            ThermalBranches::new(0.2, 0.1, 0.0),
            ThermalBranches::new(0.2, 0.1, 0.35),
            ThermalBranches::new(0.2, 0.1, 1e-15),
        ] {
            for r in [0.0, 1.0 - f64::EPSILON] {
                let mut backend = copy_of(state);
                thermal_host_decided(&mut backend, 0, &br, r).unwrap();
                let amps = backend.export_statevector().unwrap();
                assert!(
                    amps.iter().all(|a| a.re.is_finite() && a.im.is_finite()),
                    "{label} r={r} produced non-finite amplitude"
                );
                let norm: f64 = amps.iter().map(|a| a.norm_sqr()).sum();
                assert!((norm - 1.0).abs() < 1e-10, "{label} r={r} norm={norm}");
            }
        }
    }
}

#[test]
fn one_op_cptp_custom_lowers_to_unitary1q_without_rdm_or_rng() {
    use crate::backend::statevector::sweeps::take_ticks;
    use crate::sim::noise::{GateFilter, NoiseBuilder};

    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::Rx(0.7), &[0]);
    circuit.add_gate(Gate::Ry(0.4), &[1]);
    let built = NoiseBuilder::new()
        .over_rotation(GateFilter::all(), 0.1)
        .build(&circuit)
        .unwrap();

    for slot in &built.after_gate {
        for ev in slot {
            assert!(matches!(
                PreparedChannel::new(&ev.channel),
                PreparedChannel::Unitary1q(_)
            ));
        }
    }

    // Non-CPTP 1-op and 2-op Custom remain on PreparedChannel::Custom.
    let scaled_id = [
        [Complex64::new(0.5, 0.0), Complex64::default()],
        [Complex64::default(), Complex64::new(0.5, 0.0)],
    ];
    assert!(matches!(
        PreparedChannel::new(&NoiseChannel::Custom {
            kraus: vec![scaled_id],
        }),
        PreparedChannel::Custom(_)
    ));
    let half = Complex64::new(0.5_f64.sqrt(), 0.0);
    let zero = Complex64::default();
    let k0 = [[half, zero], [zero, half]];
    let k1 = [[zero, half], [half, zero]];
    assert!(matches!(
        PreparedChannel::new(&NoiseChannel::Custom {
            kraus: vec![k0, k1],
        }),
        PreparedChannel::Custom(_)
    ));

    let event = PreparedEvent::with_sources(&built.after_gate[0][0], &[]);
    let [state, _] = damping_states();
    let mut fast = copy_of(&state);
    let mut host = copy_of(&state);
    let mut rng_fast = noise_rng(42);
    let rng_expected = rng_fast.clone();
    let mut rng_host = noise_rng(42);

    take_ticks();
    apply_noise_event(&mut fast, &event, &mut rng_fast).unwrap();
    assert_eq!(take_ticks(), 1);
    assert_eq!(rng_fast, rng_expected);

    let NoiseChannel::Custom { kraus } = &built.after_gate[0][0].channel else {
        unreachable!();
    };
    let prepared_kraus = [Kraus1q::new(&kraus[0])];
    kraus_host_decided(&mut host, 0, &prepared_kraus, &mut rng_host).unwrap();
    assert_states_close(&fast, &host, "Unitary1q vs kraus_host_decided");
}

#[test]
fn empty_quasi_static_weights_lower_to_identity_and_skip_memory() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.measure_all();

    let empty_qs = NoiseChannel::QuasiStatic {
        axis: PauliAxis::Z,
        weights: Vec::new(),
    };
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: empty_qs.clone(),
        qubits: smallvec![0],
    }];

    let (prepared, memory) = PreparedNoise::with_memory(&noise);
    assert!(memory.is_none());
    assert!(matches!(
        prepared.slot(0)[0].channel,
        PreparedChannel::Identity
    ));

    let mut sv = StatevectorBackend::new(42);
    sv.init(2, 0).unwrap();
    let mut rng = noise_rng(42);
    apply_noise_event(
        &mut sv,
        &PreparedEvent {
            channel: PreparedChannel::QuasiStatic {
                axis: PauliAxis::Z,
                weights: Box::new([]),
            },
            qubits: [0, 0],
        },
        &mut rng,
    )
    .unwrap();

    let mut baseline = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    baseline.after_gate[0].clear();
    let got = per_shot(&circuit, &noise, 32, 42);
    let want = per_shot(&circuit, &baseline, 32, 42);
    assert_same_records(&got, &want, "empty quasi-static matches baseline");

    let damped_base = NoiseModel::with_amplitude_damping(&circuit, 0.05);
    let mut damped = damped_base.clone();
    damped.after_gate[0].push(NoiseEvent {
        channel: empty_qs,
        qubits: smallvec![0],
    });
    let shared = shared_prefix(&circuit, &damped, 32, 42)
        .expect("empty quasi-static does not block shared prefix");
    let shared_base =
        shared_prefix(&circuit, &damped_base, 32, 42).expect("baseline damping shares prefix");
    assert_same_records(&shared, &shared_base, "empty quasi-static shared prefix");
}

#[test]
fn large_quasi_static_source_ids_compact_and_preserve_correlations() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.measure_all();

    let model_with_sources = |s0: usize, s1: usize| {
        let mut model = NoiseModel::uniform_depolarizing(&circuit, 0.0);
        model.after_gate[0].push(NoiseEvent {
            channel: NoiseChannel::QuasiStatic {
                axis: PauliAxis::X,
                weights: vec![(s0, 0.3), (s1, -0.2)],
            },
            qubits: smallvec![0],
        });
        model.after_gate[1].push(NoiseEvent {
            channel: NoiseChannel::QuasiStatic {
                axis: PauliAxis::Y,
                weights: vec![(s0, -0.15)],
            },
            qubits: smallvec![1],
        });
        model
    };

    let dense = model_with_sources(0, 1);
    let huge = model_with_sources(1_000_000_000_000, usize::MAX);

    let (_, memory) = PreparedNoise::with_memory(&huge);
    let memory = memory.expect("active quasi-static sources need memory");
    assert_eq!(memory.sources, 2);

    let factory = |s| -> Box<dyn Backend> { Box::new(StatevectorBackend::new(s)) };
    for force_serial in [true, false] {
        let got = run_trajectories(
            factory,
            &circuit,
            &huge,
            64,
            42,
            force_serial,
            crate::sim::ResolvedBackend::Statevector,
        )
        .unwrap();
        let want = run_trajectories(
            factory,
            &circuit,
            &dense,
            64,
            42,
            force_serial,
            crate::sim::ResolvedBackend::Statevector,
        )
        .unwrap();
        assert_same_records(&got, &want, &format!("force_serial={force_serial}"));
    }
}

#[test]
fn mps_projective_depolarizing_cuts_truncation_discard_vs_unitary_pauli() {
    use crate::backend::mps::MpsBackend;
    use crate::sim::noise::{GateFilter, NoiseBuilder};

    let n = 12;
    let depth = 8;
    let cap = 32;
    let circuit = crate::circuits::hardware_efficient_ansatz(n, depth, 42);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        )
        .build(&circuit)
        .unwrap();
    let prepared = PreparedNoise::new(&noise);

    let trajectories = 16usize;
    let mut proj_discard = 0.0_f64;
    let mut proj_bond = 0usize;
    let mut unitary_discard = 0.0_f64;
    let mut unitary_bond = 0usize;

    for i in 0..trajectories {
        let shot_seed = crate::sim::mix_seed(42, i);

        let mut proj = MpsBackend::new(shot_seed, cap);
        proj.init(n, 0).unwrap();
        let mut rng_p = noise_rng(shot_seed);
        evolve_noisy(&mut proj, &circuit, &prepared, 0, &[], &mut rng_p).unwrap();
        proj_discard += proj.truncation_discarded();
        proj_bond += proj.current_max_bond_dim();

        // Unitary-Pauli baseline on the same circuit, noise model, and bond cap.
        let mut base = MpsBackend::new(shot_seed, cap);
        base.init(n, 0).unwrap();
        let mut rng_u = noise_rng(shot_seed);
        for (instr, events) in circuit.instructions.iter().zip(prepared.slots_from(0)) {
            base.apply(instr).unwrap();
            for event in events {
                match &event.channel {
                    PreparedChannel::Pauli(thresholds) => {
                        if let Some(op) = thresholds.draw(&mut rng_u) {
                            apply_pauli_op(&mut base, event.qubits[0], op).unwrap();
                        }
                    }
                    PreparedChannel::PauliPair { p, branch_width } => {
                        if let Some(idx) =
                            draw_two_qubit_depolarizing(*p, *branch_width, &mut rng_u)
                        {
                            let (p0, p1) = TWO_QUBIT_PAULIS[idx];
                            apply_pauli_op(&mut base, event.qubits[0], p0).unwrap();
                            apply_pauli_op(&mut base, event.qubits[1], p1).unwrap();
                        }
                    }
                    _ => {}
                }
            }
        }
        unitary_discard += base.truncation_discarded();
        unitary_bond += base.current_max_bond_dim();
    }

    let mean_proj_discard = proj_discard / trajectories as f64;
    let mean_unitary_discard = unitary_discard / trajectories as f64;
    let mean_proj_bond = proj_bond as f64 / trajectories as f64;
    let mean_unitary_bond = unitary_bond as f64 / trajectories as f64;

    assert!(
        mean_proj_discard * 5.0 < mean_unitary_discard,
        "expected >=5x discard reduction: projective {mean_proj_discard:.3e} vs unitary {mean_unitary_discard:.3e}"
    );
    assert!(
        mean_proj_bond < mean_unitary_bond,
        "expected lower realized bond dim: projective {mean_proj_bond:.2} vs unitary {mean_unitary_bond:.2}"
    );
}
