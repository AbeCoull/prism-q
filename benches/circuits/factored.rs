use super::common::{
    SEED, bench_noisy_shots, bench_run, bench_shots, configure_group, with_terminal_measurements,
};
use criterion::{BenchmarkId, Criterion};
use prism_q::backend::Backend;
use prism_q::circuit::Circuit;
use prism_q::circuit::fusion::fuse_circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, Instruction, circuits};

/// Thermal relaxation on every gate target. `t2 < 2 * t1` keeps the dephasing
/// rate above zero, so the event samples three branches rather than two.
fn thermal_noise_model(circuit: &Circuit) -> prism_q::NoiseModel {
    let mut model = prism_q::NoiseModel::uniform_depolarizing(circuit, 0.0);
    for (index, instruction) in circuit.instructions.iter().enumerate() {
        if let prism_q::Instruction::Gate { targets, .. } = instruction {
            model.after_gate[index] = targets
                .iter()
                .map(|&q| prism_q::NoiseEvent {
                    channel: prism_q::NoiseChannel::ThermalRelaxation {
                        t1: 100.0,
                        t2: 80.0,
                        gate_time: 1.0,
                        excited_population: 0.0,
                    },
                    qubits: prism_q::circuit::SmallVec::from_slice(&[q]),
                })
                .collect();
        }
    }
    model
}

// ---- Factored backend benchmarks ----

fn bench_factored_random(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/random_d10");
    configure_group(&mut group);

    for &n in &[16, 20, 24] {
        let circuit = circuits::random_circuit(n, 10, SEED);

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored", n),
            BackendKind::Factored,
            &circuit,
            42,
        );
    }

    group.finish();
}

fn bench_factored_independent(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/independent");
    configure_group(&mut group);

    for &total_q in &[16, 20, 24] {
        let circuit = circuits::independent_random_blocks(total_q / 4, 4, 5, SEED);

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", total_q),
            BackendKind::Statevector,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored", total_q),
            BackendKind::Factored,
            &circuit,
            42,
        );
    }

    group.finish();
}

fn bench_factored_dynamic(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/dynamic_advantage");
    configure_group(&mut group);

    // Independent blocks with ONE bridging CX at the end. The bridge merges the
    // first and last block only, so static analysis still finds several
    // components and the run takes the decomposed route rather than the
    // factored backend's own multi-block terminal.
    for &total_q in &[16, 20, 24] {
        let block_size = 4;
        let num_blocks = total_q / block_size;
        let mut circuit = circuits::independent_random_blocks(num_blocks, block_size, 5, SEED);
        circuit.add_gate(Gate::Cx, &[0, total_q - 1]);

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", total_q),
            BackendKind::Statevector,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored", total_q),
            BackendKind::Factored,
            &circuit,
            42,
        );
    }

    group.finish();
}

/// The factored backend's multi-block probability terminal, which
/// `dynamic_advantage` does not reach: that group decomposes at the sim layer,
/// which returns per-block probabilities without merging. Here the largest
/// component is `n - 2`, so `should_decompose` declines and the whole circuit
/// runs on one backend while the factored state stays in two sub-states. The
/// statevector row is the reference for the same terminal cost.
fn bench_factored_partial_independence(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/partial_independence");
    configure_group(&mut group);

    for &n in &[16, 20] {
        let circuit = circuits::partially_independent_circuit(n, 5, SEED);
        bench_run(
            &mut group,
            BenchmarkId::new("statevector", n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored", n),
            BackendKind::Factored,
            &circuit,
            42,
        );
    }

    group.finish();
}

/// The factored backend's native shot sampler on the `partial_independence`
/// fixture, so the run ends on two sub-states (the `n - 2` chain and the pair)
/// and `sample_basis_states` draws one index per block per shot. The decomposed
/// route never reaches this terminal. The 1k row is mostly the run and the CDF
/// build over the wide block, which the 20k row shares, so the gap between the
/// two is the draw loop.
fn bench_factored_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/sampling");
    configure_group(&mut group);

    for &n in &[16, 20, 24] {
        let circuit =
            with_terminal_measurements(circuits::partially_independent_circuit(n, 5, SEED));
        for &shots in &[1_000, 20_000] {
            bench_shots(
                &mut group,
                BenchmarkId::new(format!("{n}q"), shots),
                BackendKind::Factored,
                &circuit,
                shots,
                SEED,
            );
        }
    }

    group.finish();
}

/// A mid-circuit collapse of half a merged chain, followed by layers on the
/// surviving half. The collapsed qubits are product with the rest exactly, so
/// the rows price whatever the factored state still carries for them.
///
/// `factored_no_collapse` runs the same stream with every measure and reset
/// dropped, so its group stays `n - 2` wide throughout and a change to the
/// collapse path cannot reach it. The statevector row is context: it pays the
/// full register on every layer either way.
fn bench_factored_measure_split(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/measure_split");
    configure_group(&mut group);

    for &n in &[16, 20] {
        let circuit = circuits::measure_split_circuit(n, 24, SEED);
        let mut control = circuit.clone();
        control.instructions.retain(|inst| {
            !matches!(
                inst,
                Instruction::Measure { .. } | Instruction::Reset { .. }
            )
        });

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored", n),
            BackendKind::Factored,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored_no_collapse", n),
            BackendKind::Factored,
            &control,
            42,
        );
    }

    group.finish();
}

/// Non-Pauli trajectory noise on the factored backend, the only path that reaches
/// `Backend::apply_1q_matrix`. Pauli noise routes to gate application instead, so
/// `noisy_sampling` does not cover this at all.
///
/// Four-qubit blocks keep each sub-state at 16 amplitudes, so per-call cost in
/// that method is a visible fraction of the kernel. Deep and shot-light because a
/// shot allocates a fresh backend per block: at depth 5 with 256 shots that
/// construction read a 36% spread on identical code.
///
/// The thermal rows measure the same method with a three-branch sampler instead
/// of two, since thermal relaxation is amplitude damping composed with pure
/// dephasing and the composition folds to one probability read and one matrix
/// pass. The group has no in-group control; gate a change here against its own
/// control column.
fn bench_factored_noise_kraus(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/noise_kraus");
    configure_group(&mut group);

    for &total_q in &[16, 24] {
        let circuit = with_terminal_measurements(circuits::independent_random_blocks(
            total_q / 4,
            4,
            60,
            SEED,
        ));

        let damping = prism_q::NoiseModel::with_amplitude_damping(&circuit, 0.01);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("amplitude_damping", total_q),
            BackendKind::Factored,
            &circuit,
            &damping,
            32,
            SEED,
        );

        let thermal = thermal_noise_model(&circuit);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("thermal", total_q),
            BackendKind::Factored,
            &circuit,
            &thermal,
            32,
            SEED,
        );
    }

    group.finish();
}

/// Disjoint blocks under a batched diagonal fusion, the shape whose
/// factorization the batch passes can collapse.
///
/// Blocks are `n / 2` qubits wide rather than pairs. Pairs leave a post-split
/// state of four amplitudes and an 11 us row, inside the band this host reads
/// at -45.5% to +49.7%; halves leave 2^10 and 2^12 and a row that can be timed.
/// The batch still spans the whole register either way, which is what makes the
/// collapse fire.
///
/// Both arms time `init` plus `apply_instructions` over a stream fused once
/// outside the loop, rather than a full `run_on`. `run_on` asks for
/// probabilities, and the two backends answer that terminal with wildly
/// different work: the factored arm returns a lazy per-block form while the
/// statevector arm materializes `2^n` f64, which is 134 MB at 24 qubits and
/// would dominate the row it is meant to control. That also makes this group
/// incomparable to the sibling `factored/*` groups, which time a full run.
///
/// Dispatch is bypassed for a second reason: this fixture's interaction graph
/// is `n / 2` components, so a routed run would decompose and measure the sim
/// layer instead of either backend. Driving the backend directly also fixes
/// the engine per row by construction, which is what
/// `tests/integration/bench_fixture_routing.rs` pins for the dispatched rows.
///
/// The statevector arm controls for confinement, not for lane noise: the diff
/// cannot reach it, so a move there is layout or host drift rather than an
/// effect. It is also the expensive half of the group, so drive an A/B with the
/// factored rows filtered and the statevector rows as reduced-sample controls.
fn bench_factored_disjoint_blocks(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/disjoint_blocks");
    configure_group(&mut group);

    for &n in &[20, 24] {
        let circuit = circuits::disjoint_block_layers_circuit(n, n / 2, 4, SEED);
        let fused = fuse_circuit(&circuit, true).into_owned();

        group.bench_with_input(BenchmarkId::new("statevector", n), &fused, |b, circ| {
            b.iter(|| {
                let mut sv = prism_q::StatevectorBackend::new(42);
                sv.init(circ.num_qubits, circ.num_classical_bits).unwrap();
                sv.apply_instructions(&circ.instructions).unwrap();
            });
        });
        group.bench_with_input(BenchmarkId::new("factored", n), &fused, |b, circ| {
            b.iter(|| {
                let mut factored = prism_q::FactoredBackend::new(42);
                factored
                    .init(circ.num_qubits, circ.num_classical_bits)
                    .unwrap();
                factored.apply_instructions(&circ.instructions).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_factored_dense(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/dense");
    configure_group(&mut group);

    for &n in &[12, 16, 20] {
        let circuit = circuits::hardware_efficient_ansatz(n, 3, SEED);

        bench_run(
            &mut group,
            BenchmarkId::new("statevector", n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("factored", n),
            BackendKind::Factored,
            &circuit,
            42,
        );
    }

    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_factored_random(c);
    bench_factored_independent(c);
    bench_factored_dynamic(c);
    bench_factored_partial_independence(c);
    bench_factored_sampling(c);
    bench_factored_measure_split(c);
    bench_factored_noise_kraus(c);
    bench_factored_disjoint_blocks(c);
    bench_factored_dense(c);
}
