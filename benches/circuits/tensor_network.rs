use super::common::fixtures::dense_entanglement_circuit;
use super::common::{
    SEED, bench_noisy_shots, bench_run_sweep, bench_shots, configure_group, mid_measured_chain,
};
use criterion::{BenchmarkId, Criterion};
#[cfg(feature = "bench-internal")]
use prism_q::__bench::{scalar_expectation, scalar_expectation_capped};
use prism_q::backend::Backend;
use prism_q::backend::tensornetwork::TensorNetworkBackend;
use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, Limits, PauliTerm, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

/// `rows` x `n / rows` grid: each cycle puts `Rx(pi/2)`, `Ry(pi/2)` or `T` on every
/// qubit, then `CZ` on one of the four edge sets (even and odd horizontal, even and odd
/// vertical) in turn.
fn grid_cycles_circuit(n_qubits: usize, rows: usize, cycles: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let cols = n_qubits / rows;
    let half_pi = std::f64::consts::FRAC_PI_2;

    for cycle in 0..cycles {
        for q in 0..n_qubits {
            let gate = match rng.random_range(0..3) {
                0 => Gate::Rx(half_pi),
                1 => Gate::Ry(half_pi),
                _ => Gate::T,
            };
            circuit.add_gate(gate, &[q]);
        }
        let kind = cycle % 4;
        for r in 0..rows {
            for c in 0..cols {
                let q = r * cols + c;
                if kind < 2 && c % 2 == kind && c + 1 < cols {
                    circuit.add_gate(Gate::Cz, &[q, q + 1]);
                }
                if kind >= 2 && r % 2 == kind - 2 && r + 1 < rows {
                    circuit.add_gate(Gate::Cz, &[q, q + cols]);
                }
            }
        }
    }
    circuit
}

// ---- Tensor Network backend ----

fn bench_tn_scaling(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("tn/random_d10"),
        &[4, 8, 12],
        BackendKind::TensorNetwork,
        42,
        |n| circuits::random_circuit(n, 10, SEED),
    );
}

fn bench_tn_linear_chain(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("tn/linear_chain"),
        &[4, 8, 12],
        BackendKind::TensorNetwork,
        42,
        |n| dense_entanglement_circuit(n, 5),
    );
}

#[cfg(not(feature = "bench-internal"))]
fn bench_tn_scalar_expectation(_c: &mut Criterion) {}

/// Wide low-treewidth rows. The other two `tn/` groups run the dense terminal,
/// whose intermediates are `2^n` whatever the circuit structure; here the
/// largest holds 128 to 256 elements, flat across 20 to 50 qubits.
#[cfg(feature = "bench-internal")]
fn bench_tn_scalar_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/scalar_hea_l2");
    configure_group(&mut group);

    for &n in &[20, 30, 40, 50] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observable = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(scalar_expectation(circ, &observable).unwrap());
            });
        });
    }
    group.finish();
}

#[cfg(not(feature = "bench-internal"))]
fn bench_tn_scalar_depth(_c: &mut Criterion) {}

/// Rising-treewidth rows: 20 qubits, layer count swept, so the intermediates
/// grow instead of staying flat as they do in `tn/scalar_hea_l2`. 4 layers is
/// where the largest first clears `MIN_PAR_ELEMS`, below which the parallel arms
/// of `contract` and `transpose` never run.
#[cfg(feature = "bench-internal")]
fn bench_tn_scalar_depth(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/scalar_depth_20q");
    configure_group(&mut group);

    let observable = [PauliTerm::z(0), PauliTerm::z(10)];
    for &layers in &[4, 5, 6, 7] {
        let circuit = circuits::hardware_efficient_ansatz(20, layers, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(layers), &circuit, |b, circ| {
            b.iter(|| {
                black_box(scalar_expectation(circ, &observable).unwrap());
            });
        });
    }
    group.finish();
}

#[cfg(not(feature = "bench-internal"))]
fn bench_tn_scalar_wide_deep(_c: &mut Criterion) {}

/// Wide and deep together, the only rows where width drives the faer arm.
///
/// `tn/scalar_hea_l2` sweeps the same widths two layers deep, where the largest
/// intermediate holds 256 elements and no contraction reaches
/// `MIN_FAER_GEMM_WORK`; `tn/scalar_depth_20q` reaches it but only at 20 qubits.
/// Six layers puts 12 contractions over the threshold at 20 qubits and 37 at 50,
/// so a change to the crossover shows up here as a function of width. Seven
/// layers lives in `tn/scalar_hea_l7`, where tree quality is the variable.
#[cfg(feature = "bench-internal")]
fn bench_tn_scalar_wide_deep(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/scalar_hea_l6");
    configure_group(&mut group);

    for &n in &[20, 30, 40, 50] {
        let circuit = circuits::hardware_efficient_ansatz(n, 6, SEED);
        let observable = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(scalar_expectation(circ, &observable).unwrap());
            });
        });
    }
    group.finish();
}

#[cfg(not(feature = "bench-internal"))]
fn bench_tn_scalar_tree_quality(_c: &mut Criterion) {}

/// The rows where contraction tree quality is the variable.
///
/// At seven layers the plain greedy tree peaks at 4.2M elements at every width, and
/// the refined plan brings the tree these rows contract to 524k or less. A planner change moves these
/// rows through the tree it picks, not through kernel arithmetic, which the
/// depth and width sweeps above already cover.
#[cfg(feature = "bench-internal")]
fn bench_tn_scalar_tree_quality(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/scalar_hea_l7");
    configure_group(&mut group);

    for &n in &[30, 40, 50] {
        let circuit = circuits::hardware_efficient_ansatz(n, 7, SEED);
        let observable = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(scalar_expectation(circ, &observable).unwrap());
            });
        });
    }
    group.finish();
}

/// Deep 16-qubit circuits contracted to full probabilities, where greedy
/// ordering by result size peaks at `2^18` while ordering by net size change
/// stays at `2^16`.
fn bench_tn_deep_probs(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/deep_probs");
    configure_group(&mut group);

    let cases = [
        ("brick_16q_d8", circuits::brickwork_circuit(16, 8, SEED)),
        (
            "hea_16q_l8",
            circuits::hardware_efficient_ansatz(16, 8, SEED),
        ),
    ];
    for (label, circuit) in &cases {
        let mut tn = TensorNetworkBackend::new(SEED);
        tn.init(circuit.num_qubits, 0).unwrap();
        for inst in &circuit.instructions {
            tn.apply(inst).unwrap();
        }
        group.bench_with_input(BenchmarkId::from_parameter(label), &tn, |b, backend| {
            b.iter(|| {
                black_box(backend.probabilities().unwrap());
            });
        });
    }
    group.finish();
}

#[cfg(not(feature = "bench-internal"))]
fn bench_tn_sliced_contraction(_c: &mut Criterion) {}

/// The same contraction with the peak cap set below its largest intermediate,
/// so index slicing runs instead of the cap rejecting.
///
/// `tn/scalar_hea_l7` at 50 qubits peaks at 2097152 elements, 32 MB in one
/// intermediate. A cap of `2^20` halves that, which the search meets with four
/// slices at 2.3x the whole contraction's planned multiply-adds, so the row
/// prices the slice loop against the whole contraction the tree-quality group
/// runs. Each slice peaks at the cap, so the slices run one at a time. Deeper
/// caps multiply the work: `2^19` takes 16 slices at 5.6x and `2^18` takes 128
/// at 23x. The cap and budget are arguments rather than
/// environment variables so the rest of the process keeps the real ceiling.
///
/// `40_cap18` runs 40 qubits at a `2^18` cap, a quarter of that tree's
/// 1048576-element peak. It takes 16 slices, and which legs they fix sets the
/// work: the legs a search ranked on intermediate size picks cost 3.3x the
/// whole contraction's planned multiply-adds, while another set of 16 slices
/// costs 2.7x. A change to the slice chooser moves this row through the legs
/// it lands on.
/// `40_cap16` caps 40 qubits at `2^16` elements (half the planned peak) and
/// `30_l9_cap16` caps a 30 qubit, 9 layer circuit at `2^16` elements (a 32x
/// reduction from its planned peak), exercising active slicing and interleaved
/// subtree reconfiguration.
#[cfg(feature = "bench-internal")]
fn bench_tn_sliced_contraction(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/sliced_hea_l7");
    configure_group(&mut group);

    for (label, n, layers, cap) in [
        ("50", 50, 7, 1 << 20),
        ("40_cap18", 40, 7, 1 << 18),
        ("40_cap16", 40, 7, 1 << 16),
        ("30_l9_cap16", 30, 9, 1 << 16),
    ] {
        let circuit = circuits::hardware_efficient_ansatz(n, layers, SEED);
        let observable = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        group.bench_with_input(BenchmarkId::from_parameter(label), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    scalar_expectation_capped(circ, &observable, cap, 1 << 10, None).unwrap(),
                );
            });
        });
    }
    group.finish();
}

#[cfg(not(feature = "bench-internal"))]
fn bench_tn_bounded_contraction(_c: &mut Criterion) {}

/// The same lowered cap with a truncation tolerance set, so bond truncation
/// runs ahead of slicing.
///
/// Pairs with `tn/sliced_hea_l7`: same circuit, same cap, same budget, and
/// the tolerance is the only difference, so the row prices what truncation
/// costs and how much of the slice loop it removes. At `2^20` it discards a
/// weight near `1e-30` and leaves eight slices against the sliced row's four.
#[cfg(feature = "bench-internal")]
fn bench_tn_bounded_contraction(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/bounded_hea_l7");
    configure_group(&mut group);

    let n = 50;
    let circuit = circuits::hardware_efficient_ansatz(n, 7, SEED);
    let observable = [PauliTerm::z(0), PauliTerm::z(n / 2)];
    group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
        b.iter(|| {
            black_box(
                scalar_expectation_capped(circ, &observable, 1 << 20, 1 << 10, Some(1e-3)).unwrap(),
            );
        });
    });
    group.finish();
}

/// `Z` observables on a 4-row grid through explicit `TensorNetwork`, 8 cycles deep.
///
/// The backward light cone of the middle qubit holds 87 gates on 16 qubits at every
/// width, so the `local_z` rows separate cost that follows the cone from cost that
/// follows the whole circuit. At 16 qubits that cone spans every qubit but holds half
/// the gates. The `all_z` rows put a `Z` on every qubit, whose cone is the circuit.
fn bench_tn_grid_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/grid_expectation");
    configure_group(&mut group);

    let rows = [
        ("local_z", 16),
        ("local_z", 20),
        ("local_z", 24),
        ("all_z", 16),
        ("all_z", 20),
    ];
    for (name, n) in rows {
        let circuit = grid_cycles_circuit(n, 4, 8, SEED);
        let observable = if name == "local_z" {
            vec![PauliTerm::z(n / 2)]
        } else {
            (0..n).map(PauliTerm::z).collect()
        };
        let observables = [observable];
        group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::TensorNetwork)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// Many observables in one request through explicit `TensorNetwork`.
///
/// `local` asks for `Z` on every qubit and `ZZ` on every neighbouring pair, `pairs` for
/// `ZZ` half the register apart. Every plan of the `hea_l3_local`, `brick_d8_local` and
/// `brick_d8_pairs` rows peaks under 2^18 elements, so those rows weigh planning and small
/// contractions. `brick_d14_local` mixes in plans past that peak, and `grid_d8_local` also
/// has plans that go through refinement. `few_2` and `few_4` plan two and four small
/// observables in turn, and `few_2_d8` is just past the size from which planning runs across
/// workers.
fn bench_tn_observable_set(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/observable_set");
    configure_group(&mut group);

    let local = |n: usize| -> Vec<Vec<PauliTerm>> {
        let singles = (0..n).map(|q| vec![PauliTerm::z(q)]);
        let pairs = (0..n - 1).map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)]);
        singles.chain(pairs).collect()
    };
    let pairs = |n: usize| -> Vec<Vec<PauliTerm>> {
        (0..n / 2)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + n / 2)])
            .collect()
    };
    let rows = [
        (
            "hea_l3_local",
            128,
            circuits::hardware_efficient_ansatz(128, 3, SEED),
            local(128),
        ),
        (
            "brick_d8_local",
            128,
            circuits::brickwork_circuit(128, 8, SEED),
            local(128),
        ),
        (
            "brick_d8_pairs",
            256,
            circuits::brickwork_circuit(256, 8, SEED),
            pairs(256),
        ),
        (
            "brick_d14_local",
            100,
            circuits::brickwork_circuit(100, 14, SEED),
            local(100),
        ),
        (
            "grid_d8_local",
            128,
            grid_cycles_circuit(128, 4, 8, SEED),
            local(128),
        ),
        (
            "few_2",
            64,
            circuits::brickwork_circuit(64, 4, SEED),
            vec![vec![PauliTerm::z(10)], vec![PauliTerm::z(32)]],
        ),
        (
            "few_4",
            64,
            circuits::brickwork_circuit(64, 2, SEED),
            (0..4).map(|q| vec![PauliTerm::z(q * 8)]).collect(),
        ),
        (
            "few_2_d8",
            128,
            circuits::brickwork_circuit(128, 8, SEED),
            vec![vec![PauliTerm::z(32)], vec![PauliTerm::z(96)]],
        ),
    ];
    for (name, n, circuit, observables) in rows {
        group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::TensorNetwork)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// Reduced density matrix on a long chain, past the dense query ceiling.
///
/// The query doubles the network against its conjugate and contracts with one
/// ket and one bra leg open, so the rows exercise tree choice on a doubled
/// low-treewidth network at widths where `probabilities()` cannot answer.
/// Depth 4 peaks at 64 elements whatever the width, so those rows weigh
/// per-contraction overhead; depth 8 at 60 qubits peaks at 1M elements and
/// weighs the arithmetic. The `40_d4_k*` rows open two or three qubits on the
/// same backend: a neighbouring pair and a pair half the chain apart both peak
/// at 256 elements, and the triple at 1024.
fn bench_tn_rdm_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/rdm_chain");
    configure_group(&mut group);

    for &(n, depth) in &[(40usize, 4usize), (60, 4), (60, 8)] {
        let circuit = circuits::cz_chain_circuit(n, depth, SEED);
        let mut tn = TensorNetworkBackend::new(SEED);
        tn.init(n, 0).unwrap();
        for inst in &circuit.instructions {
            tn.apply(inst).unwrap();
        }
        let label = format!("{n}_d{depth}");
        group.bench_with_input(BenchmarkId::from_parameter(&label), &tn, |b, backend| {
            b.iter(|| {
                black_box(backend.reduced_density_matrix_1q(n / 2).unwrap());
            });
        });
        if (n, depth) != (40, 4) {
            continue;
        }
        for (suffix, subsystem) in [
            ("k2", vec![n / 2, n / 2 + 1]),
            ("k2_far", vec![n / 4, 3 * n / 4]),
            ("k3", vec![n / 4, n / 2, 3 * n / 4]),
        ] {
            let id = BenchmarkId::from_parameter(format!("{label}_{suffix}"));
            group.bench_function(id, |b| {
                b.iter(|| {
                    black_box(tn.reduced_density_matrix(&subsystem).unwrap());
                });
            });
        }
    }
    group.finish();
}

/// Reduced density matrix on deep 14-qubit brickwork circuits, where fusing
/// single-qubit rotations into adjacent diagonal two-qubit gates keeps the
/// contraction under the HyperCut threshold.
fn bench_tn_rdm_high_depth(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/rdm_high_depth");
    configure_group(&mut group);

    for &depth in &[28usize, 40] {
        let circuit = circuits::brickwork_circuit(14, depth, SEED);
        let mut tn = TensorNetworkBackend::new(SEED);
        tn.init(14, 0).unwrap();
        for inst in &circuit.instructions {
            tn.apply(inst).unwrap();
        }
        let label = format!("brick_14q_d{depth}");
        group.bench_with_input(BenchmarkId::from_parameter(&label), &tn, |b, backend| {
            b.iter(|| {
                black_box(backend.reduced_density_matrix_1q(7).unwrap());
            });
        });
    }
    group.finish();
}

/// Mid-circuit measurement on a chain, where the measurement path's cost
/// lands mid-run rather than at the terminal readout.
fn bench_tn_midmeasure_chain(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("tn/midmeasure_chain"),
        &[16, 20],
        BackendKind::TensorNetwork,
        42,
        |n| mid_measured_chain(n, 4),
    );
}

/// Depolarizing trajectories on the chain shape, the priced noisy row.
///
/// Terminal measurements dominate the per-shot cost, so this row moves with
/// the measurement path as much as with the noise machinery.
fn bench_tn_noisy_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/noisy_chain");
    configure_group(&mut group);

    let n = 16;
    let mut circuit = circuits::cz_chain_circuit(n, 4, SEED);
    circuit.measure_all();
    let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
    bench_noisy_shots(
        &mut group,
        BenchmarkId::from_parameter(n),
        BackendKind::TensorNetwork,
        &circuit,
        &noise,
        100,
        42,
    );
    group.finish();
}

/// Terminal shot sampling on the measured chain.
///
/// At 16 qubits the sampler answers from the dense distribution, so the row
/// guards that arm against the routed dense funnel it replaces. At 40 qubits
/// the conditional sweep is the route, priced against per-shot projector
/// trajectories.
fn bench_tn_sample_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/sample_chain");
    configure_group(&mut group);

    for &n in &[16usize, 40] {
        let mut circuit = circuits::cz_chain_circuit(n, 4, SEED);
        circuit.measure_all();
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::TensorNetwork,
            &circuit,
            32,
            42,
        );
    }
    group.finish();
}

/// Terminal shot sampling with the tensor-network peak cap below the largest
/// intermediate of the doubled marginals, so the sweep slices them.
///
/// The probability ceiling is lowered to 8 qubits so the 16-qubit circuit takes
/// the conditional sweep rather than the dense arm. Every shot contracts one
/// marginal per qubit, so a slice search that reruns on each contraction is
/// paid qubits times shots over. `bounded` sets a `1e-3` tolerance, so a
/// marginal over the cap is truncated before whatever remains is sliced.
fn bench_tn_sample_capped(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/sample_capped_hea_l4");
    configure_group(&mut group);

    let mut circuit = circuits::hardware_efficient_ansatz(16, 4, SEED);
    circuit.measure_all();
    let rows = [
        ("16_cap12", BackendKind::TensorNetwork, 12),
        (
            "16_cap12_bounded",
            BackendKind::TensorNetworkBounded { tolerance: 1e-3 },
            12,
        ),
    ];
    for (label, kind, cap) in rows {
        let limits = Limits::new()
            .max_probability_qubits(8)
            .max_tn_peak_qubits(cap);
        group.bench_with_input(BenchmarkId::from_parameter(label), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(kind.clone())
                        .limits(limits)
                        .seed(42)
                        .shots(8)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// High-shot terminal sampling on shallow 2D brick-wall grids via TCI (PRRLU)
/// MPS surrogate sampling past the dense probability ceiling.
fn bench_tn_sample_tci(c: &mut Criterion) {
    use prism_q::gates::Gate;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn brick_grid(rows: usize, cols: usize, depth: usize, seed: u64) -> Circuit {
        let n = rows * cols;
        let mut circ = Circuit::new(n, 0);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for d in 0..depth {
            for q in 0..n {
                circ.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::PI), &[q]);
                circ.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            }
            let parity = d % 2;
            for r in 0..rows {
                for col in (parity..cols - 1).step_by(2) {
                    circ.add_gate(Gate::Cz, &[r * cols + col, r * cols + col + 1]);
                }
            }
            for r in (parity..rows - 1).step_by(2) {
                for col in 0..cols {
                    circ.add_gate(Gate::Cz, &[r * cols + col, (r + 1) * cols + col]);
                }
            }
        }
        for q in 0..n {
            circ.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::PI), &[q]);
        }
        circ.measure_all();
        circ
    }

    let mut group = c.benchmark_group("tn/sample_tci");
    group.sampling_mode(criterion::SamplingMode::Flat);
    group.sample_size(10);
    group.measurement_time(std::time::Duration::from_secs(3));

    let grid16 = brick_grid(4, 4, 2, SEED);
    let cap12 = Limits::new().max_probability_qubits(12);
    group.bench_with_input(BenchmarkId::new("grid_4x4_d2", 1000), &grid16, |b, circ| {
        b.iter(|| {
            black_box(
                sim::simulate(circ)
                    .backend(BackendKind::TensorNetworkTci {
                        max_bond_dim: 48,
                        tolerance: 1e-4,
                    })
                    .limits(cap12)
                    .seed(42)
                    .shots(1000)
                    .unwrap(),
            )
        });
    });

    if !crate::common::is_fast() {
        let grid20 = brick_grid(4, 5, 2, SEED);
        let cap14 = Limits::new().max_probability_qubits(14);
        group.bench_with_input(BenchmarkId::new("grid_4x5_d2", 1000), &grid20, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::TensorNetworkTci {
                            max_bond_dim: 48,
                            tolerance: 1e-4,
                        })
                        .limits(cap14)
                        .seed(42)
                        .shots(1000)
                        .unwrap(),
                )
            });
        });

        let grid30 = brick_grid(5, 6, 2, SEED);
        let cap16 = Limits::new().max_probability_qubits(16);
        group.bench_with_input(BenchmarkId::new("grid_5x6_d2", 1000), &grid30, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::TensorNetworkTci {
                            max_bond_dim: 64,
                            tolerance: 1e-4,
                        })
                        .limits(cap16)
                        .seed(42)
                        .shots(1000)
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

/// Graph-native TN-BP kicked Ising expectations on 21-qubit and 127-qubit heavy-hex
/// topologies and a 5x5 square grid.
fn bench_tn_bp_heavy_hex(c: &mut Criterion) {
    use std::collections::{BTreeMap, VecDeque};
    use std::f64::consts::{FRAC_PI_4, FRAC_PI_8};

    fn heavy_hex_edges(hex_rows: usize, hex_cols: usize, cap: usize) -> Vec<(usize, usize)> {
        let mut coord_to_id: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut corner_edges = Vec::new();
        let mut get_id = |coord: (usize, usize)| -> usize {
            let next = coord_to_id.len();
            *coord_to_id.entry(coord).or_insert(next)
        };
        for r in 0..=hex_rows {
            for c in 0..=(2 * hex_cols + 1) {
                let u = get_id((r, c));
                if c < 2 * hex_cols + 1 {
                    let v = get_id((r, c + 1));
                    corner_edges.push((u, v));
                }
                if r < hex_rows && (r + c) % 2 == 0 {
                    let v = get_id((r + 1, c));
                    corner_edges.push((u, v));
                }
            }
        }
        let mut n = coord_to_id.len();
        let mut full_edges = Vec::with_capacity(corner_edges.len() * 2);
        for (u, v) in corner_edges {
            let mid = n;
            n += 1;
            full_edges.push((u, mid));
            full_edges.push((mid, v));
        }
        let mut adj = vec![Vec::new(); n];
        for &(u, v) in &full_edges {
            adj[u].push(v);
            adj[v].push(u);
        }
        let mut remap = vec![usize::MAX; n];
        let mut queue = VecDeque::new();
        let mut count = 0usize;
        remap[0] = 0;
        count += 1;
        queue.push_back(0);
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if remap[v] == usize::MAX && count < cap {
                    remap[v] = count;
                    count += 1;
                    queue.push_back(v);
                }
            }
        }
        full_edges
            .into_iter()
            .filter(|&(u, v)| remap[u] != usize::MAX && remap[v] != usize::MAX)
            .map(|(u, v)| (remap[u].min(remap[v]), remap[u].max(remap[v])))
            .collect()
    }

    fn kicked_ising(n: usize, edges: &[(usize, usize)], depth: usize) -> Circuit {
        let mut circuit = Circuit::new(n, 0);
        for _ in 0..depth {
            for q in 0..n {
                circuit.add_gate(Gate::Rx(2.0 * FRAC_PI_8), &[q]);
            }
            for &(u, v) in edges {
                circuit.add_gate(Gate::Rzz(-2.0 * FRAC_PI_4), &[u, v]);
            }
        }
        circuit
    }

    let mut group = c.benchmark_group("tn_bp/heavy_hex");
    configure_group(&mut group);

    for &(label, rows, cols, n, depth, chi) in &[
        ("21q_d5_c16", 1usize, 2usize, 21usize, 5usize, 16usize),
        ("127q_d5_c16", 5, 5, 127, 5, 16),
    ] {
        let edges = heavy_hex_edges(rows, cols, n);
        let circuit = kicked_ising(n, &edges, depth);
        let observables: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
        group.bench_with_input(BenchmarkId::from_parameter(label), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::TensorNetworkBp { max_bond_dim: chi })
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();

    fn edge_colored_order(n: usize, edges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut used = vec![0u64; n];
        let mut colors: Vec<Vec<(usize, usize)>> = Vec::new();
        for &(u, v) in edges {
            let busy = used[u] | used[v];
            let c = (!busy).trailing_zeros() as usize;
            used[u] |= 1u64 << c;
            used[v] |= 1u64 << c;
            if c >= colors.len() {
                colors.resize_with(c + 1, Vec::new);
            }
            colors[c].push((u, v));
        }
        colors.into_iter().flatten().collect()
    }

    let mut noisy_group = c.benchmark_group("tn_bp/heavy_hex_noisy");
    configure_group(&mut noisy_group);
    for &(label, rows, cols, n, depth, chi) in &[
        ("21q_d5_c16", 1usize, 2usize, 21usize, 5usize, 16usize),
        ("127q_d10_c16", 5, 5, 127, 10, 16),
    ] {
        let edges = edge_colored_order(n, &heavy_hex_edges(rows, cols, n));
        let circuit = kicked_ising(n, &edges, depth);
        let noise = prism_q::NoiseBuilder::new()
            .after_gates(
                prism_q::GateFilter::all().arity(1),
                prism_q::NoiseChannel::Depolarizing { p: 0.005 },
            )
            .after_gates_joint(
                prism_q::GateFilter::all().arity(2),
                prism_q::NoiseChannel::TwoQubitDepolarizing { p: 0.01 },
            )
            .build(&circuit)
            .unwrap();
        let mut observables: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
        for &(u, v) in &edges {
            observables.push(vec![PauliTerm::z(u), PauliTerm::z(v)]);
        }
        noisy_group.bench_with_input(BenchmarkId::from_parameter(label), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::TensorNetworkBp { max_bond_dim: chi })
                        .noise(&noise)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    noisy_group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_tn_scaling(c);
    bench_tn_linear_chain(c);
    bench_tn_scalar_expectation(c);
    bench_tn_scalar_depth(c);
    bench_tn_scalar_wide_deep(c);
    bench_tn_scalar_tree_quality(c);
    bench_tn_deep_probs(c);
    bench_tn_sliced_contraction(c);
    bench_tn_bounded_contraction(c);
    bench_tn_grid_expectation(c);
    bench_tn_observable_set(c);
    bench_tn_rdm_chain(c);
    bench_tn_rdm_high_depth(c);
    bench_tn_midmeasure_chain(c);
    bench_tn_noisy_chain(c);
    bench_tn_sample_chain(c);
    bench_tn_sample_capped(c);
    bench_tn_sample_tci(c);
    bench_tn_bp_heavy_hex(c);
}
