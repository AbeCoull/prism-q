use super::terminal_candidate_matrix_tests::rx_cx_chain;
use super::unified_pauli::{PauliAxis, PauliTerm};
use super::*;
use crate::gates::Gate;
use crate::gpu::GpuContext;

fn chain_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    rx_cx_chain(&mut c, 0..n);
    c
}

fn measured_chain_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, n);
    rx_cx_chain(&mut c, 0..n);
    for q in 0..n {
        c.add_measure(q, q);
    }
    c
}

fn auto_gpu_stub() -> BackendKind {
    BackendKind::AutoGpu {
        context: GpuContext::stub_for_tests(),
    }
}

fn statevector_gpu_stub() -> BackendKind {
    BackendKind::StatevectorGpu {
        context: GpuContext::stub_for_tests(),
    }
}

fn observables() -> Vec<Vec<PauliTerm>> {
    vec![
        vec![PauliTerm::new(0, PauliAxis::Z)],
        vec![
            PauliTerm::new(1, PauliAxis::X),
            PauliTerm::new(2, PauliAxis::Y),
        ],
    ]
}

/// The two routes run the same CPU kernels but as separate invocations, so
/// a parallel reduction can pair its partial sums differently and land a
/// ulp apart. Agreement is what the test is about, not bit equality.
fn assert_expectations_close(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (slot, (a, b)) in left.iter().zip(right).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "observable {slot}: {a:.17} vs {b:.17}"
        );
    }
}

#[test]
fn wide_blocks_match_auto_on_stub() {
    let mut circuit = Circuit::new(70, 70);
    rx_cx_chain(&mut circuit, 0..5);
    for pair in (10..60).step_by(2) {
        circuit.add_gate(Gate::H, &[pair]);
        circuit.add_gate(Gate::Cx, &[pair, pair + 1]);
    }
    for q in 0..70 {
        circuit.add_measure(q, 69 - q);
    }
    let limits = ResolvedLimits::process_default();
    // Enough shots that one Clifford draw of them all would go to a device.
    let shots = crate::gpu::bts_min_shots();
    let host = run_shots_with(BackendKind::Auto, &circuit, shots, 42, &limits).unwrap();
    let device = run_shots_with(auto_gpu_stub(), &circuit, shots, 42, &limits).unwrap();
    assert_eq!(host.shots, device.shots);
}

#[test]
fn device_blocks_past_the_probability_cap_replay() {
    let accel = || dispatch::Accel::Gpu {
        context: GpuContext::stub_for_tests(),
        soft: true,
    };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(18)));
    let replays = |plan: &BackendPlan, width| {
        decomposed::replays_block(plan, &Circuit::new(width, 0), 1000, &limits)
    };
    for plan in [
        BackendPlan::Statevector { accel: accel() },
        BackendPlan::RealStatevector { accel: accel() },
    ] {
        assert!(replays(&plan, 19));
        assert!(!replays(&plan, 18));
    }
    for plan in [
        BackendPlan::Statevector {
            accel: dispatch::Accel::Cpu,
        },
        BackendPlan::RealStatevector {
            accel: dispatch::Accel::Cpu,
        },
    ] {
        assert!(!replays(&plan, 19));
    }
}

// The terminal fast path resolves the accel through the capability table.
// On the stub the VRAM gate fails closed, so `AutoGpu` must take the
// identical host path as `Auto`: same sampler, same RNG stream, byte-equal
// counts.
#[test]
fn auto_gpu_terminal_counts_match_auto_on_stub() {
    let circuit = measured_chain_circuit(16);
    let auto_counts = run_counts_with(
        BackendKind::Auto,
        &circuit,
        500,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let gpu_counts = run_counts_with(
        auto_gpu_stub(),
        &circuit,
        500,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(auto_counts, gpu_counts);
}

#[test]
fn auto_gpu_terminal_shots_match_auto_on_stub() {
    let circuit = measured_chain_circuit(16);
    let auto_shots = run_shots_with(
        BackendKind::Auto,
        &circuit,
        64,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu_shots = run_shots_with(
        auto_gpu_stub(),
        &circuit,
        64,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(auto_shots.shots, gpu_shots.shots);
}

// Explicit `StatevectorGpu` is a terminal-fast-path candidate. Above the
// crossover it resolves hard, so the stub's failed allocation surfaces
// instead of falling back, proving the device path was reached.
#[test]
fn statevector_gpu_terminal_counts_hard_above_crossover_on_stub() {
    let circuit = measured_chain_circuit(16);
    let err = run_counts_with(
        statevector_gpu_stub(),
        &circuit,
        100,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        crate::error::PrismError::BackendUnsupported { .. }
    ));
}

// Below the crossover the explicit GPU kind resolves to the host and must
// match explicit `Statevector` byte-exact through the terminal path.
#[test]
fn statevector_gpu_terminal_counts_below_crossover_match_statevector() {
    let circuit = measured_chain_circuit(6);
    let sv = run_counts_with(
        BackendKind::Statevector,
        &circuit,
        200,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let gpu = run_counts_with(
        statevector_gpu_stub(),
        &circuit,
        200,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    assert_eq!(sv, gpu);
}

#[test]
fn auto_gpu_expectation_matches_auto_on_stub() {
    let circuit = chain_circuit(16);
    let auto_vals = run_expectation_values_with(
        BackendKind::Auto,
        &circuit,
        &observables(),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu_vals = run_expectation_values_with(
        auto_gpu_stub(),
        &circuit,
        &observables(),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_expectations_close(&auto_vals, &gpu_vals);
}

// Explicit `StatevectorGpu` expectation values resolve hard above the
// crossover, so the stub's failed allocation surfaces.
#[test]
fn statevector_gpu_expectation_hard_above_crossover_on_stub() {
    let circuit = chain_circuit(16);
    let err = run_expectation_values_with(
        statevector_gpu_stub(),
        &circuit,
        &observables(),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        crate::error::PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn statevector_gpu_expectation_below_crossover_matches_statevector() {
    let circuit = chain_circuit(6);
    let sv = run_expectation_values_with(
        BackendKind::Statevector,
        &circuit,
        &observables(),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu = run_expectation_values_with(
        statevector_gpu_stub(),
        &circuit,
        &observables(),
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_expectations_close(&sv, &gpu);
}

// AutoGpu + non-Pauli noise resolves the trajectory plan through the
// capability table. On the stub the VRAM gate fails closed, so the run
// must be byte-identical to `Auto`.
#[test]
fn auto_gpu_general_noise_matches_auto_on_stub() {
    let circuit = measured_chain_circuit(14);
    let noise = noise::NoiseModel::with_amplitude_damping(&circuit, 0.05);
    let auto_shots = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &noise,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu_shots = run_shots_with_noise(
        auto_gpu_stub(),
        &circuit,
        &noise,
        16,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(auto_shots.shots, gpu_shots.shots);
}

// A non-entangling circuit resolves to the product-state family for
// general noise under AutoGpu, per the capability table (no GPU row).
#[test]
fn auto_gpu_general_noise_product_circuit_matches_auto() {
    let mut circuit = Circuit::new(6, 6);
    for q in 0..6 {
        circuit.add_gate(Gate::Rx(0.4), &[q]);
    }
    for q in 0..6 {
        circuit.add_measure(q, q);
    }
    let noise = noise::NoiseModel::with_amplitude_damping(&circuit, 0.05);
    let auto_shots = run_shots_with_noise(
        BackendKind::Auto,
        &circuit,
        &noise,
        64,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let gpu_shots = run_shots_with_noise(
        auto_gpu_stub(),
        &circuit,
        &noise,
        64,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(auto_shots.shots, gpu_shots.shots);
}

fn correlated_bit_flip_after_pairs(circuit: &Circuit, p: f64) -> noise::NoiseModel {
    let zero = Complex64::new(0.0, 0.0);
    let mut keep = [[zero; 4]; 4];
    let mut flip = [[zero; 4]; 4];
    for t in 0..4 {
        keep[t][t] = Complex64::new((1.0 - p).sqrt(), 0.0);
        flip[t][3 - t] = Complex64::new(p.sqrt(), 0.0);
    }
    noise::NoiseBuilder::new()
        .after_gates_joint(
            noise::GateFilter::all().arity(2),
            noise::NoiseChannel::Kraus2q {
                kraus: vec![keep, flip],
            },
        )
        .build(circuit)
        .unwrap()
}

// Above the crossover the explicit device kind resolves hard, and the device reads the
// pair's reduced density matrix itself, so routing must keep the plan there.
#[test]
fn statevector_gpu_two_qubit_kraus_routes_to_the_device() {
    let circuit = measured_chain_circuit(16);
    let noise = correlated_bit_flip_after_pairs(&circuit, 0.1);
    let route = decide_noisy(
        &statevector_gpu_stub(),
        &circuit,
        &noise,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let NoisyRoute::Trajectory(plan) = route else {
        panic!("a two-qubit Kraus channel must run as trajectories");
    };
    assert!(plan.is_gpu());
}

// Below the crossover the explicit device kind resolves to the host, which
// runs the channel, so it must match explicit `Statevector` shot for shot.
#[test]
fn statevector_gpu_two_qubit_kraus_below_crossover_runs_on_the_host() {
    let circuit = measured_chain_circuit(8);
    let noise = correlated_bit_flip_after_pairs(&circuit, 0.1);
    let limits = ResolvedLimits::process_default();
    let host =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 64, 42, &limits).unwrap();
    let gpu =
        run_shots_with_noise(statevector_gpu_stub(), &circuit, &noise, 64, 42, &limits).unwrap();
    assert_eq!(host.shots, gpu.shots);
}

#[cfg(feature = "parallel")]
mod split_tests {
    use super::*;
    use crate::circuit::Parameters;
    use crate::circuits::hardware_efficient_ansatz;
    use crate::gpu::{bts_min_shots, min_qubits, real_min_qubits, stabilizer_min_qubits};
    use crate::{PauliObservable, PreparedCircuit};

    fn lowest_crossover() -> usize {
        min_qubits()
            .min(real_min_qubits())
            .min(stabilizer_min_qubits())
    }

    fn bits(probabilities: &Option<Probabilities>) -> Vec<u64> {
        let dense = probabilities.as_ref().expect("probabilities").to_vec();
        dense.into_iter().map(f64::to_bits).collect()
    }

    fn sweep(params: &Parameters) -> Vec<Vec<f64>> {
        (0..12)
            .map(|k| {
                (0..params.num_slots())
                    .map(|slot| 0.31 + 0.17 * k as f64 + 0.05 * slot as f64)
                    .collect()
            })
            .collect()
    }

    fn energy(n: usize) -> PauliObservable {
        PauliObservable::from_terms(
            (0..n - 1).map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z(q + 1)])),
        )
        .unwrap()
    }

    fn worker_splits(run: impl FnOnce()) -> usize {
        let count = || super::super::batch::WORKER_SPLITS.with(std::cell::Cell::get);
        let before = count();
        run();
        count() - before
    }

    fn measured_mid_circuit_blocks(block: usize) -> Circuit {
        let mut c = Circuit::new(2 * block, 2 * block);
        for start in [0, block] {
            rx_cx_chain(&mut c, start..start + block);
            c.add_measure(start, start);
            rx_cx_chain(&mut c, start..start + block);
        }
        for q in 0..2 * block {
            c.add_measure(q, q);
        }
        c
    }

    #[test]
    fn auto_gpu_drivers_hand_work_to_workers_only_below_the_crossover() {
        let floor = lowest_crossover();
        if floor > 4 {
            let circuits = vec![chain_circuit(4); 3];
            assert_eq!(
                worker_splits(|| drop(run_batch(&circuits, auto_gpu_stub(), 42).unwrap())),
                1
            );
        }
        let mixed = [chain_circuit(4), chain_circuit(floor.max(2))];
        assert_eq!(
            worker_splits(|| drop(run_batch(&mixed, auto_gpu_stub(), 42).unwrap())),
            0
        );

        let sweep_at = |n: usize, shots: usize| {
            let mut template = crate::circuits::ghz_circuit(n);
            template.measure_all();
            let mut prepared =
                PreparedCircuit::with_backend(template, Parameters::default(), auto_gpu_stub())
                    .unwrap();
            let points = vec![Vec::<f64>::new(); 3];
            [
                worker_splits(|| drop(prepared.run_many(&points, 42).unwrap())),
                worker_splits(|| drop(prepared.shots_many(&points, shots, 42).unwrap())),
                worker_splits(|| drop(prepared.sample_counts_many(&points, shots, 42).unwrap())),
            ]
        };
        if floor > 4 && bts_min_shots() > 16 {
            assert_eq!(sweep_at(4, 16), [1, 1, 1]);
        }
        if floor > 4 {
            assert_eq!(sweep_at(4, bts_min_shots().max(1)), [1, 0, 0]);
        }
        assert_eq!(sweep_at(floor.max(1), 16), [0, 0, 0]);
    }

    #[test]
    fn auto_gpu_shot_loops_split_below_the_crossover_and_match_auto() {
        let shots = |kind: BackendKind, circuit: &Circuit, n: usize| {
            simulate(circuit).backend(kind).seed(42).shots(n).unwrap()
        };
        let floor = lowest_crossover();
        if floor > 4 {
            let circuit = measured_mid_circuit_blocks(4);
            let host = shots(BackendKind::Auto, &circuit, 64);
            let mut records = Vec::new();
            let split = worker_splits(|| {
                records = shots(auto_gpu_stub(), &circuit, 64).shots;
            });
            assert_eq!(split, 1);
            assert_eq!(host.shots, records);
        }
        let wide = measured_mid_circuit_blocks(floor.max(4));
        assert_eq!(worker_splits(|| drop(shots(auto_gpu_stub(), &wide, 3))), 0);
    }

    #[test]
    fn auto_gpu_independent_blocks_split_only_below_the_crossover() {
        let splits = |block: usize| {
            let mut c = Circuit::new(3 * block, 0);
            for start in [0, block, 2 * block] {
                rx_cx_chain(&mut c, start..start + block);
            }
            let request = simulate(&c).backend(auto_gpu_stub()).seed(42);
            worker_splits(|| drop(request.run().unwrap()))
        };
        let floor = lowest_crossover();
        if floor > 4 {
            assert_eq!(splits(4), 1);
        }
        assert_eq!(splits(floor.max(2)), 0);
    }

    #[test]
    fn auto_gpu_runs_split_like_auto_only_below_every_crossover() {
        let kind = auto_gpu_stub();
        for n in 0..lowest_crossover() {
            assert_eq!(
                runs_split_across_workers(&kind, n),
                runs_split_across_workers(&BackendKind::Auto, n),
                "{n} qubits"
            );
        }
        for floor in [
            lowest_crossover(),
            min_qubits(),
            real_min_qubits(),
            stabilizer_min_qubits(),
        ] {
            assert!(!runs_split_across_workers(&kind, floor), "{floor} qubits");
        }
    }

    #[test]
    fn auto_gpu_shots_split_only_when_every_state_is_below_the_crossover() {
        let kind = auto_gpu_stub();
        let floor = lowest_crossover();
        let sv = ResolvedBackend::Statevector;
        let below = [(sv, floor.saturating_sub(1)), (sv, 2)];
        assert_eq!(
            shots_split_across_workers(&kind, &below),
            floor > 2 && shots_split_across_workers(&BackendKind::Auto, &below)
        );
        assert!(!shots_split_across_workers(&kind, &[(sv, 2), (sv, floor)]));
        // The family names the whole circuit, whose blocks may resolve to another one.
        assert!(!shots_split_across_workers(
            &kind,
            &[(ResolvedBackend::Mps, floor)]
        ));
    }

    #[test]
    fn explicit_gpu_kinds_never_split() {
        let context = GpuContext::stub_for_tests();
        for kind in [
            statevector_gpu_stub(),
            BackendKind::StabilizerGpu {
                context: context.clone(),
            },
            BackendKind::DensityMatrixGpu { context },
        ] {
            assert!(!runs_split_across_workers(&kind, 2), "{kind:?}");
            assert!(
                !shots_split_across_workers(&kind, &[(ResolvedBackend::Statevector, 2)]),
                "{kind:?}"
            );
        }
    }

    // Splitting below the crossover counts on `AutoGpu` never evolving a mixture,
    // which would run on the device at any width.
    #[test]
    fn auto_gpu_declines_every_mixture_a_split_run_could_ask_for() {
        let circuit = chain_circuit(3);
        let noise = noise::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        let params = Parameters::all_rotations(&circuit);
        let zero = Complex64::new(0.0, 0.0);
        let mut mixture = vec![zero; 64];
        mixture[0] = Complex64::new(1.0, 0.0);
        let request = || simulate(&circuit).backend(auto_gpu_stub()).seed(42);
        let mut reset = circuit.clone();
        reset.add_reset(0);

        let declined = [
            request().noise(&noise).run().err(),
            request()
                .noise(&noise)
                .expectation_values(&observables())
                .err(),
            request()
                .noise(&noise)
                .expectation_gradient_shift(&energy(3), &params)
                .err(),
            request().initial_density_matrix(&mixture).run().err(),
            request()
                .initial_density_matrix(&mixture)
                .expectation_gradient_shift(&energy(3), &params)
                .err(),
            simulate(&reset)
                .backend(auto_gpu_stub())
                .seed(42)
                .expectation_values(&observables())
                .err(),
        ];
        for (slot, err) in declined.into_iter().enumerate() {
            assert!(
                matches!(
                    err,
                    Some(crate::error::PrismError::IncompatibleBackend { .. })
                ),
                "request {slot}: {err:?}"
            );
        }
    }

    #[test]
    fn auto_gpu_batch_matches_auto_bit_for_bit() {
        for n in [4, 10, 12] {
            let mut circuits: Vec<Circuit> = (0..12)
                .map(|seed| hardware_efficient_ansatz(n, 2, seed))
                .collect();
            circuits.push(measured_chain_circuit(n));
            circuits.push(crate::circuits::independent_bell_pairs(n / 2));
            let host = run_batch(&circuits, BackendKind::Auto, 42).unwrap();
            let auto_gpu = run_batch(&circuits, auto_gpu_stub(), 42).unwrap();
            for (k, (a, b)) in host.iter().zip(&auto_gpu).enumerate() {
                assert_eq!(a.classical_bits, b.classical_bits, "{n}q circuit {k}");
                assert_eq!(
                    bits(&a.probabilities),
                    bits(&b.probabilities),
                    "{n}q circuit {k}"
                );
            }
        }
    }

    #[test]
    fn auto_gpu_prepared_sweep_matches_auto_bit_for_bit() {
        let n = 6;
        let template = hardware_efficient_ansatz(n, 2, 7);
        let params = Parameters::all_rotations(&template);
        let points = sweep(&params);
        let observable = energy(n);
        let evaluate = |kind: BackendKind| {
            let direct = simulate(&template)
                .backend(kind.clone())
                .seed(42)
                .expectation_gradient_shift(&observable, &params)
                .unwrap();
            let mut prepared =
                PreparedCircuit::with_backend(template.clone(), params.clone(), kind).unwrap();
            let runs: Vec<Vec<u64>> = prepared
                .run_many(&points, 42)
                .unwrap()
                .iter()
                .map(|run| bits(&run.probabilities))
                .collect();
            let gradients: Vec<Vec<u64>> = prepared
                .expectation_gradient_shift_many(&points, &observable, 42)
                .unwrap()
                .iter()
                .chain([&prepared
                    .expectation_gradient_shift(&points[0], &observable, 42)
                    .unwrap()])
                .chain([&direct])
                .map(|g| {
                    let values = std::iter::once(&g.value).chain(&g.gradient);
                    values.map(|v| v.to_bits()).collect()
                })
                .collect();
            (runs, gradients)
        };
        assert_eq!(evaluate(BackendKind::Auto), evaluate(auto_gpu_stub()));
    }

    // A Clifford template samples through the compiled sampler, whose device path
    // opens on the shot count at any width.
    #[test]
    fn auto_gpu_shot_sweeps_split_below_the_device_sampler_floor() {
        let template = {
            let mut c = Circuit::new(6, 6);
            c.add_gate(Gate::H, &[0]);
            for q in 0..5 {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
            c.measure_all();
            c
        };
        let prepare = |kind| {
            PreparedCircuit::with_backend(template.clone(), Parameters::default(), kind).unwrap()
        };
        let mut auto_gpu = prepare(auto_gpu_stub());
        assert_eq!(
            auto_gpu.splits_shots(bts_min_shots().saturating_sub(1)),
            bts_min_shots() > 0 && auto_gpu.splits_runs()
        );
        assert!(!auto_gpu.splits_shots(bts_min_shots()));
        let mut auto = prepare(BackendKind::Auto);
        assert!(auto.splits_shots(bts_min_shots()));

        let points = vec![Vec::<f64>::new(); 8];
        let host = auto.shots_many(&points, 256, 42).unwrap();
        let split = auto_gpu.shots_many(&points, 256, 42).unwrap();
        for (a, b) in host.iter().zip(&split) {
            assert_eq!(a.shots, b.shots);
        }
    }
}
