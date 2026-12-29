use smallvec::smallvec;

use super::super::early::{EarlySchedule, MAX_EARLY_WIDTH, run_early_shots};
use super::super::grouped::PauliGroups;
use crate::backend::Backend;
use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
use crate::circuit::{Circuit, Instruction};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::metadata::ResolvedBackend;

fn grid_edges(rows: usize, cols: usize) -> Vec<(usize, usize)> {
    let at = |r: usize, c: usize| r * cols + c;
    (0..rows)
        .flat_map(|r| (1..cols).map(move |c| (at(r, c - 1), at(r, c))))
        .chain((1..rows).flat_map(|r| (0..cols).map(move |c| (at(r - 1, c), at(r, c)))))
        .collect()
}

fn trotter(num_qubits: usize, edges: &[(usize, usize)], steps: usize) -> Circuit {
    let mut circuit = Circuit::new(num_qubits, num_qubits);
    for step in 0..=steps {
        for q in 0..num_qubits {
            circuit.add_gate(Gate::Rx(0.7 + 0.13 * step as f64 + 0.05 * q as f64), &[q]);
        }
        if step < steps {
            for (k, &(a, b)) in edges.iter().enumerate() {
                circuit.add_gate(
                    Gate::Rzz(0.6 + 0.2 * step as f64 + 0.03 * k as f64),
                    &[a, b],
                );
            }
        }
    }
    circuit
}

/// Depolarizing noise at `p`, joint on two-qubit gates.
fn depolarizing(circuit: &Circuit, p: f64) -> NoiseModel {
    let mut noise = NoiseModel::uniform_depolarizing(circuit, p);
    for slot in noise.after_gate.iter_mut().filter(|slot| slot.len() == 2) {
        let qubits = [slot[0].qubits[0], slot[1].qubits[0]];
        *slot = vec![NoiseEvent {
            channel: NoiseChannel::TwoQubitDepolarizing { p },
            qubits: qubits.into_iter().collect(),
        }];
    }
    noise
}

#[test]
fn schedule_keeps_the_order_on_every_qubit_and_retires_each_once() {
    let mut circuit = trotter(20, &grid_edges(4, 5), 3);
    (0..20).for_each(|q| circuit.add_measure(q, q));
    let noise = depolarizing(&circuit, 1e-2);
    let limits = ResolvedLimits::process_default();
    let schedule = EarlySchedule::plan(&circuit, &noise, 1000, &limits).unwrap();
    assert!(schedule.peak <= MAX_EARLY_WIDTH, "{}", schedule.peak);

    let touches = |index: usize, q: usize| matches!(&circuit.instructions[index], Instruction::Gate { targets, .. } if targets.contains(&q));
    let mut seen: Vec<usize> = schedule.steps.iter().map(|step| step.instruction).collect();
    for q in 0..20 {
        let on_qubit: Vec<usize> = seen.iter().copied().filter(|&i| touches(i, q)).collect();
        assert!(on_qubit.is_sorted(), "qubit {q}");
        let retired: Vec<usize> = schedule
            .steps
            .iter()
            .filter(|step| step.retired.contains(&q))
            .map(|step| step.instruction)
            .collect();
        assert_eq!(retired, [*on_qubit.last().unwrap()], "qubit {q}");
    }
    seen.sort_unstable();
    assert!(seen.into_iter().eq(0..schedule.prefix));
}

#[test]
fn plan_declines_deep_narrow_and_unsupported_circuits() {
    let limits = ResolvedLimits::process_default();
    let plan = |circuit: &Circuit, noise: &NoiseModel| {
        EarlySchedule::plan(circuit, noise, 1000, &limits).is_some()
    };
    let measured = |mut circuit: Circuit| {
        (0..circuit.num_qubits).for_each(|q| circuit.add_measure(q, q));
        circuit
    };
    let shallow = measured(trotter(20, &grid_edges(4, 5), 3));
    assert!(plan(&shallow, &depolarizing(&shallow, 1e-3)));
    assert!(EarlySchedule::plan(&shallow, &depolarizing(&shallow, 1e-3), 8, &limits).is_none());
    assert!(!plan(
        &shallow,
        &NoiseModel::with_amplitude_damping(&shallow, 1e-3)
    ));
    let deep = measured(trotter(20, &grid_edges(4, 5), 5));
    assert!(!plan(&deep, &depolarizing(&deep, 1e-3)));
    let narrow = measured(trotter(12, &grid_edges(2, 6), 1));
    assert!(!plan(&narrow, &depolarizing(&narrow, 1e-3)));
}

// The device golden tests compare seeded records with the host on these two shapes, which
// holds only while the host groups their shots.
#[test]
fn plan_leaves_the_device_parity_circuits_to_grouped_runs() {
    let limits = ResolvedLimits::process_default();
    for (mut circuit, p, shots) in [
        (crate::circuits::random_circuit(14, 48, 42), 0.001, 24),
        (
            crate::circuits::hardware_efficient_ansatz(14, 16, 42),
            0.0015,
            512,
        ),
    ] {
        circuit.measure_all();
        let noise = NoiseModel::uniform_depolarizing(&circuit, p);
        assert!(EarlySchedule::plan(&circuit, &noise, shots, &limits).is_none());
        assert!(PauliGroups::sample(&circuit, &noise, shots, 42).is_some());
    }
}

/// Nine qubits on a grid with noise on a barrier, readout error, crossed classical bits
/// and one qubit left unmeasured, against the density matrix. `cost` 0 runs every shot
/// early, and the default splits the shots between early and dense runs.
#[test]
fn early_shots_follow_the_density_matrix() {
    let n = 9usize;
    let edges = grid_edges(3, 3);
    let mut unitary = trotter(n, &edges, 2);
    unitary.instructions.insert(
        12,
        Instruction::Barrier {
            qubits: smallvec![3],
        },
    );
    let model = |circuit: &Circuit| {
        let mut noise = depolarizing(circuit, 0.03);
        noise.after_gate[12] = vec![NoiseEvent::pauli(3, 0.2, 0.0, 0.0)];
        noise
    };
    let bit_of = |q: usize| (q + 2) % n;
    let mut circuit = unitary.clone();
    (1..n).for_each(|q| circuit.add_measure(q, bit_of(q)));
    let mut noise = model(&circuit);
    let flip = 0.1;
    noise.readout[bit_of(4)] = Some(ReadoutError {
        p01: flip,
        p10: flip,
    });

    let limits = ResolvedLimits::process_default();
    let exact = crate::sim::noise::evolve_density_matrix(
        &crate::sim::BackendKind::Auto,
        &unitary,
        Some(&model(&unitary)),
        None,
        42,
        &limits,
    )
    .unwrap()
    .probabilities()
    .unwrap();
    let mean = |mask: usize| -> f64 {
        exact
            .iter()
            .enumerate()
            .map(|(basis, p)| {
                if (basis & mask).count_ones() % 2 == 1 {
                    -p
                } else {
                    *p
                }
            })
            .sum()
    };
    let attenuation = |q: usize| if q == 4 { 1.0 - 2.0 * flip } else { 1.0 };

    let num_shots = 100_000;
    for cost in [0.0, 0.05] {
        let schedule = EarlySchedule::with_cost(cost, &circuit, &noise, &limits).unwrap();
        let groups = PauliGroups::sample_every(schedule.prefix, &noise, num_shots, 42);
        let early = (0..groups.num_groups())
            .filter(|&group| schedule.beats_dense(&groups, group, n))
            .count();
        assert_eq!(early == groups.num_groups(), cost == 0.0, "{early}");
        assert!(early > 0);

        let result = run_early_shots(
            &schedule,
            &circuit,
            &noise,
            num_shots,
            42,
            ResolvedBackend::Statevector,
            &limits,
        )
        .unwrap();
        assert!(result.shots.iter().all(|shot| !shot[bit_of(0)]));
        let pairs = edges.iter().filter(|&&(a, _)| a != 0);
        let observables = (1..n)
            .map(|q| vec![q])
            .chain(pairs.map(|&(a, b)| vec![a, b]));
        for qubits in observables {
            let want = mean(qubits.iter().map(|q| 1 << q).sum())
                * qubits.iter().map(|&q| attenuation(q)).product::<f64>();
            let odd = result
                .shots
                .iter()
                .filter(|shot| qubits.iter().filter(|&&q| shot[bit_of(q)]).count() % 2 == 1)
                .count();
            let got = 1.0 - 2.0 * odd as f64 / num_shots as f64;
            let sigma = ((1.0 - want * want) / num_shots as f64).sqrt();
            assert!(
                (got - want).abs() < 4.5 * sigma,
                "cost {cost} qubits {qubits:?}: {got} against {want}, sigma {sigma}"
            );
        }
    }
}
