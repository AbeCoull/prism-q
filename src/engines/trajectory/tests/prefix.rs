use num_complex::Complex64;
use smallvec::smallvec;

#[cfg(feature = "parallel")]
use crate::backend::{Backend, parallel::serial_shot_entries};
use crate::circuit::{Circuit, Instruction};
use crate::circuits;
#[cfg(feature = "parallel")]
use crate::engines::shadow::ShadowEnsemble;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
#[cfg(feature = "parallel")]
use crate::metadata::RunMetadata;
#[cfg(feature = "parallel")]
use crate::pauli::PauliTerm;
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};

#[cfg(feature = "parallel")]
use super::super::shadow::run_noisy_shadow_trajectories;
#[cfg(feature = "parallel")]
use super::super::{run_trajectories, run_trajectory_expectations, trajectories_split};
use super::{
    assert_same_records, cycled_model, mixed_circuit, per_shot, shared_prefix, statevector_route,
};

// The replica cap is only a memory bound if it stays at or below the cap
// governing a single state. Splitting statevector trajectories past the
// statevector cap would let the parallel path allocate one oversize state
// per thread, which is the failure `run_trajectories` avoids by falling
// back to serial execution.
#[cfg(feature = "parallel")]
#[test]
fn parallel_trajectory_replicas_stay_within_a_single_state_cap() {
    let cap = ResolvedLimits::process_default().statevector_qubits.value;
    let statevector = crate::sim::ResolvedBackend::Statevector;
    let replica_cap = (1..)
        .find(|&n| !crate::backend::state_splits_across_workers(statevector, n))
        .unwrap();
    assert!(
        replica_cap <= cap,
        "parallel replica cap {replica_cap} exceeds the statevector cap {cap}"
    );
}

fn damping_ansatz(n: usize, layers: usize) -> Circuit {
    let mut circuit = circuits::hardware_efficient_ansatz(n, layers, 42);
    circuit.measure_all();
    circuit
}

/// Amplitude damping on every gate target, phase damping when `dephasing`.
fn damping_model(circuit: &Circuit, gamma: f64, dephasing: bool) -> NoiseModel {
    let mut noise = NoiseModel::with_amplitude_damping(circuit, gamma);
    if dephasing {
        for event in noise.after_gate.iter_mut().flatten() {
            event.channel = NoiseChannel::PhaseDamping { gamma };
        }
    }
    noise
}

fn thermal(gate_time: f64) -> NoiseChannel {
    NoiseChannel::ThermalRelaxation {
        t1: 30.0,
        t2: 50.0,
        gate_time,
        excited_population: 0.1,
    }
}

// Rates from one where most shots never jump to one where every shot leaves the
// shared state on its first event, and shot counts from none up past the split.
// Terminal shots without jumps sample in one inverse CDF pass off the walked state,
// matching the exact density matrix distribution; suffixes with gates keep the
// per shot records verbatim.
#[test]
fn shared_prefix_matches_density_matrix_and_keeps_midcircuit_records() {
    let circuit = damping_ansatz(5, 2);
    for gamma in [1e-3, 0.05, 0.6] {
        for dephasing in [false, true] {
            let noise = damping_model(&circuit, gamma, dephasing);
            let dm = crate::sim::noise::density_matrix_probabilities(
                &crate::sim::BackendKind::DensityMatrix,
                &circuit,
                &noise,
                None,
                42,
                &ResolvedLimits::process_default(),
            )
            .unwrap();
            let shots = 6_000;
            let shared = shared_prefix(&circuit, &noise, shots, 42)
                .unwrap_or_else(|| panic!("shared prefix gamma {gamma} dephasing {dephasing}"));
            assert_eq!(shared.shots.len(), shots);
            let mut counts = vec![0usize; 1 << circuit.num_qubits];
            for row in &shared.shots {
                let mut idx = 0usize;
                for (q, &b) in row.iter().enumerate() {
                    if b {
                        idx |= 1 << q;
                    }
                }
                counts[idx] += 1;
            }
            for (idx, (&count, &p)) in counts.iter().zip(&dm).enumerate() {
                let expected = p * shots as f64;
                let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
                assert!(
                    (count as f64 - expected).abs() <= 5.5 * sigma,
                    "gamma {gamma} dephasing {dephasing} state {idx}: count {count} vs expected {expected:.1}"
                );
            }
        }
    }

    // Edge shot counts (0, 1, 3, 4) all succeed cleanly.
    let noise = damping_model(&circuit, 0.05, false);
    for shots in [0, 1, 3, 4] {
        let shared = shared_prefix(&circuit, &noise, shots, 42).unwrap();
        assert_eq!(shared.shots.len(), shots);
    }

    // A mid-circuit measurement followed by a gate is not terminal, so
    // shared_prefix still resumes per shot and preserves exact records.
    let mut mid = damping_ansatz(4, 1);
    mid.add_gate(Gate::Ry(0.4), &[0]);
    mid.add_measure(0, 0);
    let mid_noise = damping_model(&mid, 0.05, false);
    let shared = shared_prefix(&mid, &mid_noise, 64, 42).unwrap();
    let reference = per_shot(&mid, &mid_noise, 64, 42);
    assert_same_records(&shared, &reference, "mid-circuit suffix");
}

#[cfg(feature = "parallel")]
#[test]
fn shared_prefix_records_do_not_depend_on_the_pool() {
    let circuit = damping_ansatz(10, 2);
    for (gamma, dephasing) in [(2e-3, false), (0.02, true)] {
        let noise = damping_model(&circuit, gamma, dephasing);
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let one = pool1
            .install(|| shared_prefix(&circuit, &noise, 300, 42))
            .unwrap();
        let four = pool4
            .install(|| shared_prefix(&circuit, &noise, 300, 42))
            .unwrap();
        let label = format!("gamma {gamma} dephasing {dephasing}, 1 vs 4 threads");
        assert_same_records(&four, &one, &label);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn a_wide_shared_prefix_is_deterministic_across_thread_counts() {
    let circuit = damping_ansatz(16, 1);
    let noise = damping_model(&circuit, 0.01, false);
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let one = pool1
        .install(|| shared_prefix(&circuit, &noise, 24, 42))
        .unwrap();
    let four = pool4
        .install(|| shared_prefix(&circuit, &noise, 24, 42))
        .unwrap();
    assert_same_records(&four, &one, "16 qubits shared prefix 1 vs 4 threads");
}

// Damping, Pauli and pair channels and a thermal event over no time all share the
// gates. A thermal event that draws against the state ends the prefix, as does the
// first measurement, and the region, condition and reset past it run per shot. The
// statevector route takes the shared prefix and keeps the same records.
#[test]
fn shared_prefix_stops_at_the_first_unshared_instruction() {
    let shareable = [
        NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        NoiseChannel::Depolarizing { p: 0.05 },
        NoiseChannel::PhaseDamping { gamma: 0.1 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.06 },
        thermal(0.0),
    ];
    let mut ending = shareable.to_vec();
    ending.insert(3, thermal(4.0));

    let mut conditioned = Circuit::new(4, 5);
    conditioned
        .instructions
        .extend(circuits::hardware_efficient_ansatz(4, 1, 7).instructions);
    conditioned.add_measure(0, 4);
    conditioned.instructions.push(Instruction::Conditional {
        condition: crate::circuit::ClassicalCondition::BitIsOne(4),
        gate: Gate::X,
        targets: smallvec![1],
    });
    conditioned.add_reset(0);
    conditioned
        .instructions
        .extend(circuits::hardware_efficient_ansatz(4, 1, 8).instructions);
    conditioned.measure_all();

    let (shots, seed) = (200, 0xDEAD_BEEF);
    let circuits = [
        (mixed_circuit(false), false),
        (mixed_circuit(true), true),
        (conditioned, false),
    ];
    for (index, (circuit, regions)) in circuits.iter().enumerate() {
        let slots = if *regions {
            circuit.noise_slot_count()
        } else {
            circuit.instructions.len()
        };
        for channels in [&shareable[..], &ending[..]] {
            let noise = cycled_model(circuit, slots, channels);
            noise.validate_for(circuit).unwrap();
            let label = format!("circuit {index}, {} channels", channels.len());
            let reference = per_shot(circuit, &noise, shots, seed);
            let shared = shared_prefix(circuit, &noise, shots, seed).expect(&label);
            assert_same_records(&shared, &reference, &label);
            let routed = statevector_route(circuit, &noise, shots, seed);
            assert_eq!(routed.shots, reference.shots, "{label}");
        }
    }
}

// Per-shot memory, a model with no damping, damping only past an event that draws
// against the state or past the first measurement, and a state whose P(1) reads past
// the headroom all leave the per-shot path in charge.
#[test]
fn shared_prefix_declines_what_it_cannot_share() {
    let circuit = damping_ansatz(5, 2);
    let (shots, seed) = (60, 42);
    let event = |channel, qubit| NoiseEvent {
        channel,
        qubits: smallvec![qubit],
    };

    let mut leaky = damping_model(&circuit, 0.01, false);
    leaky.after_gate[0].push(event(NoiseChannel::Leakage { p: 0.05 }, 0));
    // The idle thermal event keeps the model off the grouped Pauli routes.
    let mut undamped = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    undamped.after_gate[0].push(event(thermal(0.0), 0));
    let mut drawing_first = damping_model(&circuit, 0.01, false);
    drawing_first.after_gate[0] = vec![event(thermal(4.0), 0)];
    let mut measured_first = Circuit::new(5, 6);
    measured_first.add_measure(0, 5);
    measured_first
        .instructions
        .extend(circuit.instructions.iter().cloned());

    // `diag(1, 1.01)` on `|1>` lifts P(1) to 1.0201 ahead of the second event.
    let mut gain = Circuit::new(2, 2);
    gain.add_gate(Gate::X, &[0]);
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    gain.add_gate(
        Gate::Fused(Box::new([[one, zero], [zero, Complex64::new(1.01, 0.0)]])),
        &[0],
    );
    gain.add_gate(Gate::H, &[1]);
    gain.measure_all();

    let cases = [
        (&circuit, leaky, "per-shot memory"),
        (&circuit, undamped, "no damping"),
        (&circuit, drawing_first, "a drawing thermal event first"),
        (
            &measured_first,
            damping_model(&measured_first, 0.01, false),
            "a measurement first",
        ),
        (&gain, damping_model(&gain, 1e-3, false), "P(1) past one"),
    ];
    for (circuit, noise, label) in cases {
        assert!(
            shared_prefix(circuit, &noise, shots, seed).is_none(),
            "{label}"
        );
        assert_eq!(
            statevector_route(circuit, &noise, shots, seed).shots,
            per_shot(circuit, &noise, shots, seed).shots,
            "{label}"
        );
    }
}

#[test]
fn cold_thermal_shared_prefix_matches_density_matrix() {
    let circuit = damping_ansatz(5, 2);
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    for (slot_idx, slot) in noise.after_gate.iter_mut().enumerate() {
        let target = slot_idx % 5;
        slot.push(NoiseEvent {
            channel: NoiseChannel::ThermalRelaxation {
                t1: 40.0,
                t2: 50.0,
                gate_time: 5.0,
                excited_population: 0.0,
            },
            qubits: smallvec![target],
        });
    }
    let dm = crate::sim::noise::density_matrix_probabilities(
        &crate::sim::BackendKind::DensityMatrix,
        &circuit,
        &noise,
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let shots = 6_000;
    let shared = shared_prefix(&circuit, &noise, shots, 42)
        .expect("cold thermal relaxation shares its no-jump prefix");
    let mut counts = vec![0usize; 1 << circuit.num_qubits];
    for row in &shared.shots {
        let mut idx = 0usize;
        for (q, &b) in row.iter().enumerate() {
            if b {
                idx |= 1 << q;
            }
        }
        counts[idx] += 1;
    }
    for (idx, (&count, &p)) in counts.iter().zip(&dm).enumerate() {
        let expected = p * shots as f64;
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
        assert!(
            (count as f64 - expected).abs() <= 5.5 * sigma,
            "cold thermal state {idx}: count {count} vs expected {expected:.1}"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn split_statevector_trajectories_stay_within_a_single_state_cap() {
    let cap = ResolvedLimits::process_default().statevector_qubits.value;
    let statevector = crate::sim::ResolvedBackend::Statevector;
    let replica_cap = (1..)
        .find(|&n| !trajectories_split(statevector, n))
        .unwrap();
    assert!(
        replica_cap <= cap,
        "split trajectory cap {replica_cap} exceeds the statevector cap {cap}"
    );
}

#[cfg(feature = "parallel")]
#[test]
fn serial_kernels_hold_only_inside_their_scope() {
    use crate::backend::{PARALLEL_THRESHOLD_QUBITS, kernel_parallel_qubits, with_serial_kernels};
    assert_eq!(kernel_parallel_qubits(), PARALLEL_THRESHOLD_QUBITS);
    with_serial_kernels(|| {
        assert!(kernel_parallel_qubits() >= usize::BITS as usize - 1);
        with_serial_kernels(|| {});
        assert!(kernel_parallel_qubits() >= usize::BITS as usize - 1);
    });
    assert_eq!(kernel_parallel_qubits(), PARALLEL_THRESHOLD_QUBITS);
}

#[cfg(feature = "parallel")]
fn statevector_factory(seed: u64) -> Box<dyn Backend> {
    Box::new(crate::backend::statevector::StatevectorBackend::new(seed))
}

#[cfg(feature = "parallel")]
#[test]
fn split_shots_run_inside_a_serial_shot() {
    let circuit = damping_ansatz(4, 1);
    let noise = damping_model(&circuit, 0.3, false);
    assert_eq!(
        serial_shot_entries(|| drop(per_shot(&circuit, &noise, 8, 42))),
        8
    );

    // Every shot reaches the end of the prefix on one walk, or every shot leaves inside it.
    let stays = damping_model(&circuit, 1e-9, false);
    let leaves = damping_model(&circuit, 0.99, false);
    let walk = |noise| serial_shot_entries(|| drop(shared_prefix(&circuit, noise, 8, 42).unwrap()));
    assert_eq!(walk(&stays), 1);
    assert_eq!(walk(&leaves), 4);
}

#[cfg(feature = "parallel")]
#[test]
fn split_shadow_snapshots_stay_outside_a_serial_shot() {
    let circuit = circuits::hardware_efficient_ansatz(4, 1, 42);
    let noise = damping_model(&circuit, 0.3, false);
    let route = crate::sim::ResolvedBackend::Statevector;
    assert!(trajectories_split(route, circuit.num_qubits));
    let entries = serial_shot_entries(|| {
        run_noisy_shadow_trajectories(
            statevector_factory,
            &circuit,
            Some(&noise),
            None,
            &ShadowEnsemble::LocalPauli,
            8,
            42,
            false,
            route,
            RunMetadata::approximate(route),
        )
        .unwrap();
    });
    assert_eq!(entries, 0);
}

#[cfg(feature = "parallel")]
#[test]
fn split_expectation_trajectories_stay_outside_a_serial_shot() {
    let circuit = circuits::hardware_efficient_ansatz(4, 1, 42);
    let noise = damping_model(&circuit, 0.3, false);
    let route = crate::sim::ResolvedBackend::Statevector;
    assert!(trajectories_split(route, circuit.num_qubits));
    let entries = serial_shot_entries(|| {
        run_trajectory_expectations(
            statevector_factory,
            &circuit,
            &noise,
            None,
            &[vec![PauliTerm::z(0)]],
            8,
            42,
            false,
            route,
        )
        .unwrap();
    });
    assert_eq!(entries, 0);
}

// Split shots at the kernels' own parallel width run their kernels serially, so the
// records match whatever the pool width.
#[cfg(feature = "parallel")]
#[test]
fn split_statevector_trajectories_match_on_one_and_many_threads() {
    let n = crate::backend::PARALLEL_THRESHOLD_QUBITS;
    let statevector = crate::sim::ResolvedBackend::Statevector;
    assert!(trajectories_split(statevector, n));
    let circuit = damping_ansatz(n, 1);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                run_trajectories(
                    |s: u64| -> Box<dyn Backend> {
                        Box::new(crate::backend::statevector::StatevectorBackend::new(s))
                    },
                    &circuit,
                    &noise,
                    16,
                    42,
                    false,
                    statevector,
                )
                .unwrap()
            })
    };
    assert_same_records(&run(1), &run(4), "one against four threads");
}
