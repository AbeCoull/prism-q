//! GPU benchmarks for the statevector, stabilizer, and density-matrix GPU paths.
//!
//! Skipped (group prints a message and returns) when no usable GPU is
//! available, so CI on CPU-only runners stays green. Runs with
//! `cargo bench --bench bench_gpu --features "parallel gpu"`.

#![cfg(feature = "gpu")]

use std::borrow::Cow;
use std::hint::black_box;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main,
    measurement::WallTime,
};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::backend::real_statevector::RealStatevectorBackend;
use prism_q::circuit::fusion::fuse_circuit_for_profile;
use prism_q::circuit::{
    Circuit, ClassicalCondition, Instruction, expand_pauli_rotations, expand_qft_blocks,
    recognize_qft_blocks, smallvec,
};
use prism_q::circuits;
use prism_q::gates::Gate;
use prism_q::gpu::GpuContext;
use prism_q::{
    BackendKind, CompiledSampler, NoiseChannel, NoiseEvent, NoiseModel, Parameters,
    PauliObservable, PauliTerm, PreparedCircuit, StabilizerBackend, StatevectorBackend, sim,
};

mod common;
use common::{
    SEED, amplitude_damping_kraus, bench_expectation, bench_marginals, bench_noisy_shots,
    bench_run, bench_run_sweep, bench_shots, binding_points, configure_group, correlated_zz_kraus,
    h_conjugated_zz_kraus, heisenberg_hamiltonian, is_fast, ising_hamiltonian, mid_measure_circuit,
    run_with, with_terminal_measurements, z_chain_hamiltonian,
};

fn shared_ctx() -> Option<Arc<GpuContext>> {
    static CTX: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();
    CTX.get_or_init(|| match GpuContext::new(0) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("SKIP: no usable GPU ({e})");
            None
        }
    })
    .clone()
}

fn gpu_kind(ctx: &Arc<GpuContext>) -> BackendKind {
    BackendKind::StatevectorGpu {
        context: ctx.clone(),
    }
}

fn sweep_sizes() -> &'static [usize] {
    if is_fast() {
        &[10, 16]
    } else {
        &[10, 14, 16, 18, 20, 22]
    }
}

fn bench_gpu_sv_sweeps(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let kind = gpu_kind(&ctx);
    let sizes = sweep_sizes();

    bench_run_sweep(
        c.benchmark_group("gpu/random_d10"),
        sizes,
        kind.clone(),
        42,
        |n| circuits::random_circuit(n, 10, SEED),
    );
    bench_run_sweep(
        c.benchmark_group("gpu/qft_textbook"),
        sizes,
        kind.clone(),
        42,
        circuits::qft_circuit,
    );
    bench_run_sweep(
        c.benchmark_group("gpu/hea_l5"),
        sizes,
        kind.clone(),
        42,
        |n| circuits::hardware_efficient_ansatz(n, 5, SEED),
    );
    bench_run_sweep(
        c.benchmark_group("gpu/qaoa_l3"),
        sizes,
        kind.clone(),
        42,
        |n| circuits::qaoa_circuit(n, 3, SEED),
    );
    bench_run_sweep(
        c.benchmark_group("gpu/bell_pairs"),
        &[8, 16, 32],
        kind.clone(),
        42,
        |n| circuits::independent_bell_pairs(n / 2),
    );
    bench_run_sweep(c.benchmark_group("gpu/mid_measure"), sizes, kind, 42, |n| {
        mid_measure_circuit(n, 4)
    });
}

fn bench_gpu_direct_kernel(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/direct/random_d10");
    configure_group(&mut group);

    for &n in sweep_sizes() {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
                    backend
                        .init(circ.num_qubits, circ.num_classical_bits)
                        .unwrap();
                    let _ = backend.probabilities().unwrap();
                    let start = Instant::now();
                    backend.apply_instructions(&circ.instructions).unwrap();
                    let _ = backend.probabilities().unwrap();
                    total += start.elapsed();
                }
                total
            });
        });
    }

    group.finish();
}

// ---- Device throughput ----

fn throughput_sizes() -> &'static [usize] {
    if is_fast() {
        &[20]
    } else {
        &[20, 22, 24, 26, 28]
    }
}

const THROUGHPUT_CIRCUITS: [&str; 5] = ["qft", "hea_l5", "qv", "random_d10", "diag_mixed_l6"];

fn throughput_circuit(name: &str, n: usize) -> Circuit {
    match name {
        "qft" => circuits::qft_circuit(n),
        "hea_l5" => circuits::hardware_efficient_ansatz(n, 5, SEED),
        "qv" => circuits::quantum_volume_circuit(n, n, SEED),
        "random_d10" => circuits::random_circuit(n, 10, SEED),
        "diag_mixed_l6" => circuits::diagonal_mixed_circuit(n, 6, SEED),
        _ => unreachable!("unknown throughput circuit {name}"),
    }
}

fn fuse_for(backend: &StatevectorBackend, circuit: &Circuit) -> Circuit {
    let blocks = if backend.supports_qft_block() {
        recognize_qft_blocks(circuit)
    } else {
        expand_qft_blocks(circuit)
    };
    let rotations = if backend.supports_pauli_rotation() {
        Cow::Borrowed(&*blocks)
    } else {
        expand_pauli_rotations(&blocks)
    };
    fuse_circuit_for_profile(
        &rotations,
        backend.supports_fused_gates(),
        backend.fusion_state_qubits(circuit.num_qubits),
        backend.fusion_profile(circuit.num_qubits),
    )
    .into_owned()
}

fn configure_width(group: &mut BenchmarkGroup<'_, WallTime>, n: usize) {
    if n >= 26 {
        group.sample_size(10);
        group.sampling_mode(SamplingMode::Flat);
    } else {
        configure_group(group);
        group.sampling_mode(SamplingMode::Auto);
    }
}

fn resident_backend(ctx: &Arc<GpuContext>, n: usize) -> Option<StatevectorBackend> {
    if !ctx.fits_statevector_with_scratch(n).unwrap_or(false) {
        eprintln!("SKIP: {n} qubits do not fit free VRAM");
        return None;
    }
    let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
    backend.init(n, 0).unwrap();
    Some(backend)
}

fn bench_gpu_throughput(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/throughput");

    for name in THROUGHPUT_CIRCUITS {
        let sizes: &[usize] = if name == "diag_mixed_l6" && !is_fast() {
            &[20, 24]
        } else {
            throughput_sizes()
        };
        for &n in sizes {
            let Some(mut backend) = resident_backend(&ctx, n) else {
                continue;
            };
            let circuit = throughput_circuit(name, n);
            let fused = fuse_for(&backend, &circuit);
            configure_width(&mut group, n);
            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    backend.apply_instructions(&fused.instructions).unwrap();
                    ctx.synchronize().unwrap();
                });
            });
        }
    }

    group.finish();
}

fn bench_gpu_floor(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/floor");
    let h = Gate::H.matrix_2x2();
    let ry = Gate::Ry(0.7).matrix_2x2();
    let mut dense_2q = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (r, row) in dense_2q.iter_mut().enumerate() {
        for (col, entry) in row.iter_mut().enumerate() {
            *entry = h[r >> 1][col >> 1] * ry[r & 1][col & 1];
        }
    }

    for &n in throughput_sizes() {
        let top = n - 1;
        let rows = [
            ("diag_top", Gate::Rz(0.3), smallvec![top]),
            ("gate1q_top", Gate::Ry(0.7), smallvec![top]),
            (
                "fused2q_top",
                Gate::Fused2q(Box::new(dense_2q)),
                smallvec![top - 1, top],
            ),
            ("cx_top", Gate::Cx, smallvec![top - 1, top]),
        ];
        for (name, gate, targets) in rows {
            let Some(mut backend) = resident_backend(&ctx, n) else {
                continue;
            };
            let launch = [Instruction::Gate { gate, targets }];
            configure_width(&mut group, n);
            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    backend.apply_instructions(&launch).unwrap();
                    ctx.synchronize().unwrap();
                });
            });
        }
    }

    group.finish();
}

fn bench_gpu_readout(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/readout");
    let fast = is_fast();
    let probability_sizes: &[usize] = if fast { &[24] } else { &[18, 19, 24, 26, 28] };
    let e2e_sizes: &[usize] = if fast { &[26] } else { &[26, 28] };
    let export_sizes: &[usize] = if fast { &[24] } else { &[17, 18, 24, 26] };
    let h = [Instruction::Gate {
        gate: Gate::H,
        targets: smallvec![0],
    }];

    for &n in probability_sizes {
        let Some(mut backend) = resident_backend(&ctx, n) else {
            continue;
        };
        backend.apply_instructions(&h).unwrap();
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("probabilities", n), |b| {
            b.iter(|| backend.probabilities().unwrap());
        });
    }

    let kind = gpu_kind(&ctx);
    for &n in e2e_sizes {
        if !ctx.fits_statevector_with_scratch(n).unwrap_or(false) {
            eprintln!("SKIP: {n} qubits do not fit free VRAM");
            continue;
        }
        let circuit = circuits::qft_circuit(n);
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("e2e_qft", n), |b| {
            b.iter(|| run_with(kind.clone(), &circuit, 42).unwrap());
        });
    }

    for &n in export_sizes {
        let Some(mut backend) = resident_backend(&ctx, n) else {
            continue;
        };
        backend.apply_instructions(&h).unwrap();
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("export", n), |b| {
            b.iter(|| backend.export_statevector().unwrap());
        });
    }

    group.finish();
}

fn sampled_hea(n: usize, measured: &[usize]) -> Circuit {
    let mut circuit = Circuit::new(n, measured.len());
    circuit
        .instructions
        .extend(circuits::hardware_efficient_ansatz(n, 1, SEED).instructions);
    for (cbit, &q) in measured.iter().enumerate() {
        circuit.add_measure(q, cbit);
    }
    circuit
}

fn bench_gpu_sample(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/sample");
    let fast = is_fast();
    let counts_sizes: &[usize] = if fast { &[24] } else { &[17, 18, 24, 26, 28] };
    let shots_sizes: &[usize] = if fast { &[24] } else { &[24, 26] };
    let partial_sizes: &[usize] = if fast { &[26] } else { &[26, 28] };
    let kind = gpu_kind(&ctx);
    let fits = |n: usize| {
        let fits = ctx.fits_statevector_with_scratch(n).unwrap_or(false);
        if !fits {
            eprintln!("SKIP: {n} qubits do not fit free VRAM");
        }
        fits
    };
    let counts = |kind: &BackendKind, circuit: &Circuit, shots: usize| {
        sim::simulate(circuit)
            .backend(kind.clone())
            .seed(42)
            .sample_counts(shots)
            .unwrap()
    };

    if !fast && fits(14) {
        let all: Vec<usize> = (0..14).collect();
        let circuit = sampled_hea(14, &all);
        configure_width(&mut group, 14);
        group.bench_function(BenchmarkId::new("counts", "14_1m"), |b| {
            b.iter(|| counts(&kind, &circuit, 1_000_000));
        });
    }

    for &n in counts_sizes {
        if !fits(n) {
            continue;
        }
        let all: Vec<usize> = (0..n).collect();
        let circuit = sampled_hea(n, &all);
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("counts", n), |b| {
            b.iter(|| counts(&kind, &circuit, 100_000));
        });
        if n == 28 && !fast {
            group.bench_function(BenchmarkId::new("counts", "28_1m"), |b| {
                b.iter(|| counts(&kind, &circuit, 1_000_000));
            });
        }
    }

    for &n in shots_sizes {
        if !fits(n) {
            continue;
        }
        let all: Vec<usize> = (0..n).collect();
        let circuit = sampled_hea(n, &all);
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("shots", n), |b| {
            b.iter(|| {
                sim::simulate(&circuit)
                    .backend(kind.clone())
                    .seed(42)
                    .shots(10_000)
                    .unwrap()
            });
        });
    }

    for &n in partial_sizes {
        if !fits(n) {
            continue;
        }
        let spread: Vec<usize> = (0..10).map(|i| i * n / 10).collect();
        let circuit = sampled_hea(n, &spread);
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("counts_partial", n), |b| {
            b.iter(|| counts(&kind, &circuit, 100_000));
        });
    }

    group.finish();
}

// ============================================================================
// Noisy trajectory (general noise on the GPU statevector)
// ============================================================================

fn custom_kraus_noise(circuit: &Circuit) -> NoiseModel {
    let kraus = amplitude_damping_kraus(0.05);
    let after_gate = circuit
        .instructions
        .iter()
        .map(|instr| match instr {
            Instruction::Gate { targets, .. } => vec![NoiseEvent {
                channel: NoiseChannel::Custom {
                    kraus: kraus.clone(),
                },
                qubits: std::iter::once(targets[0]).collect(),
            }],
            _ => Vec::new(),
        })
        .collect();
    NoiseModel {
        after_gate,
        readout: vec![None; circuit.num_classical_bits],
    }
}

fn noisy_sweep_sizes() -> &'static [usize] {
    if is_fast() { &[16] } else { &[14, 16, 20] }
}

fn mid_measured_random_circuit(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 2 * n);
    for round in 0..4 {
        let block = circuits::random_circuit(n, 3, SEED + round as u64);
        circuit.instructions.extend(block.instructions);
        let first = round % 2;
        for q in (first..n).step_by(2) {
            circuit.add_measure(q, n + q);
        }
        circuit.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(n + first),
            gate: Gate::X,
            targets: smallvec![first + 1],
        });
    }
    circuit.measure_all();
    circuit
}

const NOISY_SHOTS: usize = 2;

fn bench_noisy_kraus_sweep(mut group: BenchmarkGroup<'_, WallTime>, kind: BackendKind) {
    configure_group(&mut group);
    for &n in noisy_sweep_sizes() {
        let circuit = with_terminal_measurements(circuits::random_circuit(n, 10, SEED));
        let noise = custom_kraus_noise(&circuit);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::from_parameter(n),
            kind.clone(),
            &circuit,
            &noise,
            NOISY_SHOTS,
            42,
        );
    }
    group.finish();
}

fn bench_noisy_kraus_groups(c: &mut Criterion) {
    bench_noisy_kraus_sweep(
        c.benchmark_group("gpu_noisy_cpu/kraus_d10"),
        BackendKind::Statevector,
    );
    let Some(ctx) = shared_ctx() else { return };
    let kind = gpu_kind(&ctx);
    bench_noisy_kraus_sweep(c.benchmark_group("gpu/noisy_kraus_d10"), kind.clone());

    let mut group = c.benchmark_group("gpu/noisy_kraus_mid_measure");
    configure_group(&mut group);
    let n = if is_fast() { 16 } else { 20 };
    let circuit = mid_measured_random_circuit(n);
    let noise = custom_kraus_noise(&circuit);
    bench_noisy_shots(
        &mut group,
        BenchmarkId::from_parameter(n),
        kind.clone(),
        &circuit,
        &noise,
        NOISY_SHOTS,
        42,
    );
    group.finish();

    let mut group = c.benchmark_group("gpu/noisy_shots");
    configure_group(&mut group);
    let shot_sizes: &[usize] = if is_fast() { &[18] } else { &[18, 20] };
    for &n in shot_sizes {
        let circuit = with_terminal_measurements(circuits::random_circuit(n, 10, SEED));
        let noise = NoiseModel::uniform_depolarizing(&circuit, 0.002);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("depolarizing", n),
            kind.clone(),
            &circuit,
            &noise,
            32,
            42,
        );

        let hea = with_terminal_measurements(circuits::hardware_efficient_ansatz(n, 5, SEED));
        let after_gate = hea
            .instructions
            .iter()
            .map(|instr| match instr {
                Instruction::Gate { targets, .. } if targets.len() >= 2 => vec![NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.01 },
                    qubits: std::iter::once(targets[1]).collect(),
                }],
                _ => Vec::new(),
            })
            .collect();
        let damp_noise = NoiseModel {
            after_gate,
            readout: vec![None; hea.num_classical_bits],
        };
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new("damping", n),
            kind.clone(),
            &hea,
            &damp_noise,
            4,
            42,
        );
    }
    group.finish();
}

// ============================================================================
// Stabilizer GPU
// ============================================================================

fn stab_sweep_sizes() -> &'static [usize] {
    if is_fast() {
        &[256, 1024]
    } else if std::env::var("PRISM_STAB_HIGH_N").is_ok() {
        &[10000, 20000, 30000, 50000]
    } else {
        &[100, 500, 1000, 2000, 5000]
    }
}

fn ghz_measure_sizes() -> &'static [usize] {
    if is_fast() {
        &[512]
    } else {
        &[200, 1000, 2000, 10000]
    }
}

fn scrambled_measure_sizes() -> &'static [usize] {
    if is_fast() { &[2000] } else { &[2000, 4000] }
}

fn stabilizer_dispatch_enabled(group: &str, max_qubits: usize) -> bool {
    let threshold = prism_q::gpu::stabilizer_min_qubits();
    if threshold <= max_qubits {
        return true;
    }
    eprintln!(
        "SKIP: {group} needs PRISM_STABILIZER_GPU_MIN_QUBITS<={max_qubits} to reach the device, \
         got {threshold}; set it to 0 to run these rows"
    );
    false
}

const BTS_FLOOR_SHOTS: usize = 131_072;

fn bts_gpu_shot_sizes() -> Vec<usize> {
    if is_fast() {
        vec![BTS_FLOOR_SHOTS]
    } else {
        vec![BTS_FLOOR_SHOTS, 1_000_000]
    }
}

fn bench_stab_direct_clifford(
    mut group: BenchmarkGroup<'_, WallTime>,
    ctx: Option<&Arc<GpuContext>>,
) {
    configure_group(&mut group);
    for &n in stab_sweep_sizes() {
        let circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut backend = match ctx {
                        Some(ctx) => StabilizerBackend::new(42).with_gpu(ctx.clone()),
                        None => StabilizerBackend::new(42),
                    };
                    backend
                        .init(circ.num_qubits, circ.num_classical_bits)
                        .unwrap();
                    backend.apply_instructions(&circ.instructions).unwrap();
                    backend
                        .init(circ.num_qubits, circ.num_classical_bits)
                        .unwrap();
                    if let Some(ctx) = ctx {
                        ctx.synchronize().unwrap();
                    }
                    let start = Instant::now();
                    backend.apply_instructions(&circ.instructions).unwrap();
                    if let Some(ctx) = ctx {
                        ctx.synchronize().unwrap();
                    }
                    total += start.elapsed();
                }
                total
            });
        });
    }
    group.finish();
}

fn scrambled_measure_all(n: usize) -> (Vec<Instruction>, Vec<Instruction>) {
    let prep = circuits::clifford_random_pairs(n, 20, SEED).instructions;
    let measures = (0..n)
        .map(|q| Instruction::Measure {
            qubit: q,
            classical_bit: q,
        })
        .collect();
    (prep, measures)
}

fn bench_stab_direct_scrambled(
    mut group: BenchmarkGroup<'_, WallTime>,
    ctx: Option<&Arc<GpuContext>>,
) {
    configure_group(&mut group);
    for &n in scrambled_measure_sizes() {
        let (prep, measures) = scrambled_measure_all(n);
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut backend = match ctx {
                        Some(ctx) => StabilizerBackend::new(42).with_gpu(ctx.clone()),
                        None => StabilizerBackend::new(42),
                    };
                    backend.init(n, n).unwrap();
                    backend.apply_instructions(&prep).unwrap();
                    if let Some(ctx) = ctx {
                        ctx.synchronize().unwrap();
                    }
                    let start = Instant::now();
                    backend.apply_instructions(&measures).unwrap();
                    if let Some(ctx) = ctx {
                        ctx.synchronize().unwrap();
                    }
                    total += start.elapsed();
                }
                total
            });
        });
    }
    group.finish();
}

fn bench_stab_groups(c: &mut Criterion) {
    let stab_sizes = stab_sweep_sizes();
    let ghz_sizes = ghz_measure_sizes();

    bench_run_sweep(
        c.benchmark_group("gpu_stab_cpu/clifford_d10"),
        stab_sizes,
        BackendKind::Stabilizer,
        42,
        |n| circuits::clifford_heavy_circuit(n, 10, SEED),
    );
    bench_stab_direct_clifford(c.benchmark_group("gpu_stab_direct_cpu/clifford_d10"), None);
    bench_run_sweep(
        c.benchmark_group("gpu_stab_cpu/ghz_measure"),
        ghz_sizes,
        BackendKind::Stabilizer,
        42,
        |n| with_terminal_measurements(circuits::ghz_circuit(n)),
    );
    bench_stab_direct_scrambled(
        c.benchmark_group("gpu_stab_direct_cpu/scrambled_measure_all"),
        None,
    );

    let Some(ctx) = shared_ctx() else { return };
    let stab_gpu = BackendKind::StabilizerGpu {
        context: ctx.clone(),
    };
    if stabilizer_dispatch_enabled(
        "gpu_stab/clifford_d10",
        stab_sizes.iter().copied().max().unwrap_or(0),
    ) {
        bench_run_sweep(
            c.benchmark_group("gpu_stab/clifford_d10"),
            stab_sizes,
            stab_gpu.clone(),
            42,
            |n| circuits::clifford_heavy_circuit(n, 10, SEED),
        );
    }
    bench_stab_direct_clifford(
        c.benchmark_group("gpu_stab_direct/clifford_d10"),
        Some(&ctx),
    );
    if stabilizer_dispatch_enabled(
        "gpu_stab/ghz_measure",
        ghz_sizes.iter().copied().max().unwrap_or(0),
    ) {
        bench_run_sweep(
            c.benchmark_group("gpu_stab/ghz_measure"),
            ghz_sizes,
            stab_gpu.clone(),
            42,
            |n| with_terminal_measurements(circuits::ghz_circuit(n)),
        );
    }
    bench_stab_direct_scrambled(
        c.benchmark_group("gpu_stab_direct/scrambled_measure_all"),
        Some(&ctx),
    );

    let h_sizes: &[usize] = if is_fast() { &[512] } else { &[512, 1024] };
    let mut group = c.benchmark_group("gpu_stab_direct/h_wall_measure");
    configure_group(&mut group);
    for &n in h_sizes {
        let mut circuit = Circuit::new(n, n);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.measure_all();
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                let mut backend = StabilizerBackend::new(42).with_gpu(ctx.clone());
                backend
                    .init(circ.num_qubits, circ.num_classical_bits)
                    .unwrap();
                backend.apply_instructions(&circ.instructions).unwrap();
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("gpu_stab_route");
    configure_group(&mut group);
    let mut rows: Vec<(String, Circuit)> = Vec::new();
    for &n in &[500, 1000, 2000] {
        rows.push((
            format!("clifford_d10/{n}"),
            circuits::clifford_heavy_circuit(n, 10, SEED),
        ));
    }
    for &n in &[1000, 2000] {
        rows.push((
            format!("ghz_measure/{n}"),
            with_terminal_measurements(circuits::ghz_circuit(n)),
        ));
    }
    let n = 1000;
    let mut isolated = circuits::clifford_heavy_circuit(n, 10, SEED);
    isolated.num_classical_bits = n;
    for i in 0..200 {
        let q = (i * 7) % n;
        isolated.add_measure(q, q);
        isolated.add_gate(Gate::H, &[q]);
    }
    rows.push((format!("isolated_measure/{n}"), isolated));
    for (id, circuit) in &rows {
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(id),
            stab_gpu.clone(),
            circuit,
            42,
        );
    }
    group.finish();
}

fn bts_device_measured(n: usize) -> Circuit {
    let rank = n / 2;
    let mut circuit = Circuit::new(n, n);
    for q in 0..rank {
        circuit.add_gate(Gate::H, &[q]);
    }
    for t in rank..n {
        for k in 0..3 {
            circuit.add_gate(Gate::Cx, &[(t + k) % rank, t]);
        }
    }
    circuit.measure_all();
    circuit
}

fn bts_low_rank_wide_circuit(num_qubits: usize, rank: usize) -> Circuit {
    let mut circuit = Circuit::new(num_qubits, num_qubits);
    for q in 0..rank {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();
    circuit
}

fn bench_bts_compiled_pair<R>(
    c: &mut Criterion,
    cpu_group_name: String,
    gpu_group_name: String,
    circuit: &Circuit,
    shot_sizes: &[usize],
    mut run_cpu: impl FnMut(&mut CompiledSampler, usize) -> R,
    mut run_gpu: impl FnMut(&mut CompiledSampler, usize) -> R,
) {
    let mut cpu_group = c.benchmark_group(cpu_group_name);
    configure_group(&mut cpu_group);
    for &shots in shot_sizes {
        cpu_group.bench_with_input(BenchmarkId::from_parameter(shots), circuit, |b, circ| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut sampler = prism_q::compile_measurements(circ, SEED).unwrap();
                    let start = Instant::now();
                    black_box(run_cpu(&mut sampler, shots));
                    total += start.elapsed();
                }
                total
            });
        });
    }
    cpu_group.finish();

    let Some(ctx) = shared_ctx() else { return };
    let mut gpu_group = c.benchmark_group(gpu_group_name);
    configure_group(&mut gpu_group);
    for &shots in shot_sizes {
        let ctx_clone = ctx.clone();
        gpu_group.bench_with_input(BenchmarkId::from_parameter(shots), circuit, |b, circ| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut sampler = prism_q::compile_measurements(circ, SEED)
                        .unwrap()
                        .with_gpu(ctx_clone.clone());
                    let start = Instant::now();
                    black_box(run_gpu(&mut sampler, shots));
                    total += start.elapsed();
                }
                total
            });
        });
    }
    gpu_group.finish();
}

fn bench_stab_bts_groups(c: &mut Criterion) {
    use prism_q::{run_shots_compiled, run_shots_compiled_with_gpu};
    let qubit_sizes: &[usize] = if is_fast() { &[512] } else { &[512, 2048] };
    let shot_sizes = bts_gpu_shot_sizes();

    for &n in qubit_sizes {
        let circuit = bts_device_measured(n);

        let mut cpu_group = c.benchmark_group(format!("gpu_bts_cpu/n{n}"));
        configure_group(&mut cpu_group);
        for &shots in &shot_sizes {
            cpu_group.bench_with_input(BenchmarkId::from_parameter(shots), &circuit, |b, circ| {
                b.iter(|| run_shots_compiled(circ, shots, SEED).unwrap());
            });
        }
        cpu_group.finish();

        if let Some(ctx) = shared_ctx() {
            let mut gpu_group = c.benchmark_group(format!("gpu_bts/n{n}"));
            configure_group(&mut gpu_group);
            for &shots in &shot_sizes {
                let ctx_clone = ctx.clone();
                gpu_group.bench_with_input(
                    BenchmarkId::from_parameter(shots),
                    &circuit,
                    |b, circ| {
                        b.iter(|| {
                            run_shots_compiled_with_gpu(circ, shots, SEED, ctx_clone.clone())
                                .unwrap()
                        });
                    },
                );
            }
            gpu_group.finish();
        }

        bench_bts_compiled_pair(
            c,
            format!("gpu_bts_packed_cpu/n{n}"),
            format!("gpu_bts_packed/n{n}"),
            &circuit,
            &shot_sizes,
            |s, shots| s.sample_bulk_packed(shots),
            |s, shots| s.sample_bulk_packed(shots),
        );
        bench_bts_compiled_pair(
            c,
            format!("gpu_bts_marginals_cpu/n{n}"),
            format!("gpu_bts_marginals/n{n}"),
            &circuit,
            &shot_sizes,
            |s, shots| s.sample_marginals(shots),
            |s, shots| s.sample_marginals(shots),
        );
    }

    let low_rank_sizes: &[(usize, usize)] = if is_fast() {
        &[(128, 12), (512, 12)]
    } else {
        &[(128, 12), (512, 12), (1024, 12)]
    };
    for &(n, rank) in low_rank_sizes {
        let circuit = bts_low_rank_wide_circuit(n, rank);
        bench_bts_compiled_pair(
            c,
            format!("gpu_bts_device_counts_cpu/n{n}_r{rank}"),
            format!("gpu_bts_device_counts/n{n}_r{rank}"),
            &circuit,
            &shot_sizes,
            |s, shots| s.sample_bulk_packed(shots).counts(),
            |s, shots| {
                s.sample_bulk_packed_device(shots)
                    .unwrap()
                    .counts()
                    .unwrap()
            },
        );
    }

    let Some(ctx) = shared_ctx() else { return };
    let kind = BackendKind::StabilizerGpu {
        context: ctx.clone(),
    };
    for &n in qubit_sizes {
        let circuit = bts_device_measured(n);
        let mut group = c.benchmark_group(format!("gpu_stab_shots/n{n}"));
        configure_group(&mut group);
        for &shots in &shot_sizes {
            bench_shots(
                &mut group,
                BenchmarkId::from_parameter(shots),
                kind.clone(),
                &circuit,
                shots,
                SEED,
            );
        }
        group.finish();
    }

    let mut circuit = Circuit::new(100, 100);
    for q in 0..50 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 50..100 {
        for k in 0..4 {
            circuit.add_gate(Gate::Cx, &[(q - 50 + k) % 50, q]);
        }
    }
    circuit.measure_all();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.001);
    noise.with_readout_error(0.02, 0.05);

    let mut group = c.benchmark_group("noisy_sampling");
    configure_group(&mut group);
    group.bench_function(BenchmarkId::new("gpu_readout", "parity_fan_100q_1m"), |b| {
        b.iter(|| {
            let mut sampler = prism_q::compile_noisy(&circuit, &noise, SEED)
                .unwrap()
                .with_gpu(ctx.clone());
            black_box(sampler.try_sample_counts(1_000_000).unwrap());
        });
    });
    group.finish();
}

// ---- Density matrix & observable queries on the device ----

fn dm_sweep_sizes() -> &'static [usize] {
    if is_fast() { &[10] } else { &[10, 12, 13] }
}

fn dm_device_backend(ctx: &Arc<GpuContext>, n: usize) -> DensityMatrixBackend {
    let circuit = circuits::random_circuit(n, 2, SEED);
    let mut backend = DensityMatrixBackend::new(42).with_gpu(ctx.clone());
    backend.init(n, 1).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    ctx.synchronize().unwrap();
    backend
}

fn bench_dm_op(
    group: &mut BenchmarkGroup<'_, WallTime>,
    ctx: &Arc<GpuContext>,
    label: &str,
    n: usize,
    mut op: impl FnMut(&mut DensityMatrixBackend),
) {
    group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
        let mut backend = dm_device_backend(ctx, n);
        b.iter(|| {
            op(&mut backend);
            ctx.synchronize().unwrap();
        });
    });
}

fn bench_gpu_dm_groups(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu_dm/noisy_channels");
    configure_group(&mut group);
    let amp_damp = amplitude_damping_kraus(0.05);
    let zz = correlated_zz_kraus(0.02);
    let hzz = h_conjugated_zz_kraus(0.02);
    for &n in dm_sweep_sizes() {
        bench_dm_op(&mut group, &ctx, "kraus_amp_damp", n, |b| {
            b.apply_1q_kraus(0, &amp_damp)
        });
        bench_dm_op(&mut group, &ctx, "depolarizing_2q", n, |b| {
            b.apply_2q_depolarizing(0, n - 1, 0.02)
        });
        bench_dm_op(&mut group, &ctx, "kraus_2q_adjacent", n, |b| {
            b.apply_2q_kraus(2, 3, &zz)
        });
        bench_dm_op(&mut group, &ctx, "kraus_2q_dense", n, |b| {
            b.apply_2q_kraus(2, 3, &hzz)
        });
        bench_dm_op(&mut group, &ctx, "kraus_2q_dense_q0", n, |b| {
            b.apply_2q_kraus(0, n - 1, &hzz)
        });
    }
    group.finish();

    let dm_kind = BackendKind::DensityMatrixGpu {
        context: ctx.clone(),
    };
    bench_run_sweep(
        c.benchmark_group("gpu_dm/rzz_layers_fused"),
        &[10, 12],
        dm_kind.clone(),
        SEED,
        |n| circuits::qaoa_circuit(n, 6, SEED),
    );
    bench_run_sweep(
        c.benchmark_group("gpu_dm/hea_l5"),
        &[10, 12],
        dm_kind.clone(),
        SEED,
        |n| circuits::hardware_efficient_ansatz(n, 5, SEED),
    );
    bench_run_sweep(
        c.benchmark_group("gpu_dm/random_d10"),
        &[10, 12],
        dm_kind.clone(),
        SEED,
        |n| circuits::random_circuit(n, 10, SEED),
    );

    let mut group = c.benchmark_group("gpu_dm/gradient");
    configure_group(&mut group);
    for &n in &[10usize, 12] {
        let circuit = circuits::hardware_efficient_ansatz(n, 1, SEED);
        let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
        let mut params = Parameters::new(2);
        params.link(0, 0);
        params.link(1, 1);
        let ham = z_chain_hamiltonian(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(dm_kind.clone())
                        .noise(&noise)
                        .seed(SEED)
                        .expectation_gradient_shift(&ham, &params)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("gpu_dm/rdm");
    configure_group(&mut group);
    for &n in &[10usize, 12] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let mut dm = DensityMatrixBackend::new(SEED).with_gpu(ctx.clone());
        dm.init(n, 0).unwrap();
        dm.apply_instructions(&circuit.instructions).unwrap();
        ctx.synchronize().unwrap();

        let sub3 = [0, n / 3, (2 * n) / 3];
        let sub4 = [0, n / 4, n / 2, (3 * n) / 4];
        group.bench_function(BenchmarkId::new("rdm_2q", n), |b| {
            b.iter(|| black_box(dm.reduced_density_matrix_2q(0, n - 1).unwrap()));
        });
        group.bench_function(BenchmarkId::new("rdm_3q", n), |b| {
            b.iter(|| black_box(dm.reduced_density_matrix(black_box(&sub3)).unwrap()));
        });
        group.bench_function(BenchmarkId::new("rdm_4q", n), |b| {
            b.iter(|| black_box(dm.reduced_density_matrix(black_box(&sub4)).unwrap()));
        });
    }
    group.finish();
}

fn bench_gpu_hamiltonian_query<R>(
    mut group: BenchmarkGroup<'_, WallTime>,
    sizes: &[usize],
    kind: BackendKind,
    mut query: impl FnMut(&BackendKind, &Circuit, &PauliObservable) -> R,
) {
    configure_group(&mut group);
    for (name, build) in [
        ("tfim", ising_hamiltonian as fn(usize) -> PauliObservable),
        ("heisenberg", heisenberg_hamiltonian),
    ] {
        for &n in sizes {
            let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
            let observable = build(n);
            group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                b.iter(|| black_box(query(&kind, circ, &observable)));
            });
        }
    }
    group.finish();
}

fn bench_gpu_observable_and_export(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let kind = gpu_kind(&ctx);
    let sizes_24: &[usize] = if is_fast() { &[20] } else { &[20, 22, 24] };
    let sizes_22: &[usize] = if is_fast() { &[20] } else { &[20, 22] };

    let mut group = c.benchmark_group("gpu/pauli_expect");
    configure_group(&mut group);
    let observables: Vec<Vec<PauliTerm>> = (0..8)
        .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
        .chain((0..8).map(|q| vec![PauliTerm::x(2 * q), PauliTerm::y(2 * q + 1)]))
        .collect();
    for &n in sizes_24 {
        let circuit = circuits::random_circuit(n, 2, SEED);
        bench_expectation(
            &mut group,
            BenchmarkId::from_parameter(n),
            kind.clone(),
            &circuit,
            &observables,
            SEED,
        );
    }
    group.finish();

    let mut group = c.benchmark_group("gpu/marginals");
    configure_group(&mut group);
    for &n in sizes_24 {
        let circuit = circuits::random_circuit(n, 2, SEED);
        bench_marginals(
            &mut group,
            BenchmarkId::from_parameter(n),
            kind.clone(),
            &circuit,
            SEED,
        );
    }
    group.finish();

    bench_gpu_hamiltonian_query(
        c.benchmark_group("gpu/pauli_sum_grouped"),
        sizes_24,
        kind.clone(),
        |kind, circ, obs| {
            sim::simulate(circ)
                .backend(kind.clone())
                .seed(SEED)
                .observable_expectation(obs)
                .unwrap()
        },
    );
    bench_gpu_hamiltonian_query(
        c.benchmark_group("gpu/observable_variance"),
        sizes_22,
        kind.clone(),
        |kind, circ, obs| {
            sim::simulate(circ)
                .backend(kind.clone())
                .seed(SEED)
                .observable_variance(obs)
                .unwrap()
        },
    );
    {
        let mut group = c.benchmark_group("gpu/observable_variance_jw");
        configure_group(&mut group);
        let n = 20usize;
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observable =
            PauliObservable::from_terms(circuits::jordan_wigner_hamiltonian(n, 3000, SEED))
                .unwrap();
        group.bench_with_input(BenchmarkId::new("jw_3000", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(kind.clone())
                        .seed(SEED)
                        .observable_variance(&observable)
                        .unwrap(),
                )
            });
        });
        let mut real_circuit = Circuit::new(n, 0);
        for layer in 0..5 {
            for q in 0..n {
                real_circuit.add_gate(Gate::Ry(0.19 + 0.07 * ((q + layer) as f64)), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                real_circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
            for q in (layer..n).step_by(3) {
                real_circuit.add_gate(Gate::Cx, &[q, (q + 5) % n]);
            }
        }
        for q in 0..n {
            real_circuit.add_gate(Gate::Ry(0.31 + 0.05 * (q as f64)), &[q]);
        }
        let even_jw_terms: Vec<(f64, Vec<PauliTerm>)> =
            circuits::jordan_wigner_hamiltonian(n, 3000, SEED)
                .into_iter()
                .filter(|(_, factors)| {
                    factors
                        .iter()
                        .filter(|t| matches!(t.axis, prism_q::PauliAxis::Y))
                        .count()
                        .is_multiple_of(2)
                })
                .collect();
        let even_jw_obs = PauliObservable::from_terms(even_jw_terms).unwrap();
        let auto_gpu = BackendKind::AutoGpu {
            context: ctx.clone(),
        };
        let mut heis_obs = PauliObservable::new();
        for q in 0..n - 1 {
            heis_obs
                .add_term(1.0, vec![PauliTerm::x(q), PauliTerm::x(q + 1)])
                .unwrap();
            heis_obs
                .add_term(1.0, vec![PauliTerm::y(q), PauliTerm::y(q + 1)])
                .unwrap();
            heis_obs
                .add_term(1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
                .unwrap();
        }
        group.bench_with_input(
            BenchmarkId::new("real_heisenberg", n),
            &real_circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(auto_gpu.clone())
                            .seed(SEED)
                            .observable_variance(&heis_obs)
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("real_jw_3000", n),
            &real_circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(auto_gpu.clone())
                            .seed(SEED)
                            .observable_variance(&even_jw_obs)
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("real_jw_3000_exp", n),
            &real_circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(auto_gpu.clone())
                            .seed(SEED)
                            .observable_expectation(&even_jw_obs)
                            .unwrap(),
                    )
                });
            },
        );
        group.finish();
    }

    let mut group = c.benchmark_group("gpu/export");
    configure_group(&mut group);
    let export_sizes: &[usize] = if is_fast() { &[22] } else { &[22, 24] };
    for &n in export_sizes {
        let mut circuit = Circuit::new(n, 1);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for (id, measure) in [
            (BenchmarkId::from_parameter(n), false),
            (BenchmarkId::new("scaled", n), true),
        ] {
            if measure {
                circuit.add_measure(0, 0);
            }
            let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
            backend.init(n, 1).unwrap();
            backend.apply_instructions(&circuit.instructions).unwrap();
            let _ = backend.export_statevector().unwrap();
            group.bench_function(id, |b| {
                b.iter(|| black_box(backend.export_statevector().unwrap()));
            });
        }
    }
    group.finish();
}

fn real_so4_mat(a: f64, b: f64, g: f64) -> [[Complex64; 4]; 4] {
    let (sa, ca) = a.sin_cos();
    let (sb, cb) = b.sin_cos();
    let (sg, cg) = g.sin_cos();
    let r01 = [
        [ca, -sa, 0.0, 0.0],
        [sa, ca, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let r12 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cb, -sb, 0.0],
        [0.0, sb, cb, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let r23 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, cg, -sg],
        [0.0, 0.0, sg, cg],
    ];
    let mul = |x: [[f64; 4]; 4], y: [[f64; 4]; 4]| {
        let mut out = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    out[i][j] += x[i][k] * y[k][j];
                }
            }
        }
        out
    };
    let m = mul(mul(r01, r12), r23);
    let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = Complex64::new(m[i][j], 0.0);
        }
    }
    out
}

fn real_benchmark_circuit(name: &str, n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    match name {
        "hea_real" => {
            for layer in 0..5 {
                for q in 0..n {
                    c.add_gate(Gate::Ry(0.17 * (q + 1) as f64 + 0.31 * layer as f64), &[q]);
                }
                for q in (layer % 2..n - 1).step_by(2) {
                    c.add_gate(Gate::Cx, &[q, q + 1]);
                }
            }
        }
        "grover" => {
            for q in 0..n {
                c.add_gate(Gate::H, &[q]);
            }
            let z_mat = [
                [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
            ];
            let mcz = Gate::Mcu(Box::new(prism_q::McuData::new(z_mat, (n - 1) as u8)));
            let targets: Vec<usize> = (0..n).collect();
            for _ in 0..3 {
                c.add_gate(mcz.clone(), &targets);
                for q in 0..n {
                    c.add_gate(Gate::H, &[q]);
                    c.add_gate(Gate::X, &[q]);
                }
                c.add_gate(mcz.clone(), &targets);
                for q in 0..n {
                    c.add_gate(Gate::X, &[q]);
                    c.add_gate(Gate::H, &[q]);
                }
            }
        }
        "so4_brickwork" => {
            for q in 0..n {
                c.add_gate(Gate::H, &[q]);
            }
            for layer in 0..6 {
                for q in (layer % 2..n - 1).step_by(2) {
                    let m = real_so4_mat(
                        0.13 * (q + 1) as f64,
                        -0.21 * (layer + 1) as f64,
                        0.09 * (q + layer + 1) as f64,
                    );
                    c.add_gate(Gate::Fused2q(Box::new(m)), &[q, q + 1]);
                }
            }
        }
        _ => unreachable!("unknown real GPU circuit {name}"),
    }
    c
}

fn bench_gpu_real_statevector(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let sizes: &[usize] = if is_fast() { &[20] } else { &[20, 22, 24, 26] };
    let circuits_list = ["hea_real", "grover", "so4_brickwork"];

    let mut real_group = c.benchmark_group("gpu/real_statevector");
    for name in circuits_list {
        for &n in sizes {
            if !ctx.fits_real_statevector_with_scratch(n).unwrap_or(false) {
                continue;
            }
            let mut backend = RealStatevectorBackend::new(42).with_gpu(ctx.clone());
            backend.init(n, 0).unwrap();
            let circuit = real_benchmark_circuit(name, n);
            let fused = fuse_circuit_for_profile(
                &circuit,
                backend.supports_fused_gates(),
                backend.fusion_state_qubits(n),
                backend.fusion_profile(n),
            )
            .into_owned();
            configure_width(&mut real_group, n);
            real_group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    backend.apply_instructions(&fused.instructions).unwrap();
                    ctx.synchronize().unwrap();
                });
            });
        }
    }
    real_group.finish();

    let mut base_group = c.benchmark_group("gpu/real_baseline");
    for name in circuits_list {
        for &n in sizes {
            let Some(mut backend) = resident_backend(&ctx, n) else {
                continue;
            };
            let circuit = real_benchmark_circuit(name, n);
            let fused = fuse_for(&backend, &circuit);
            configure_width(&mut base_group, n);
            base_group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    backend.apply_instructions(&fused.instructions).unwrap();
                    ctx.synchronize().unwrap();
                });
            });
        }
    }
    base_group.finish();
}

fn auto_real_benchmark_circuit(name: &str, n: usize) -> Circuit {
    match name {
        "hea_real" => {
            let mut c = Circuit::new(n, 0);
            for layer in 0..5 {
                for q in 0..n {
                    c.add_gate(Gate::Ry(0.17 * (q + 1) as f64 + 0.31 * layer as f64), &[q]);
                }
                for q in (layer % 2..n - 1).step_by(2) {
                    c.add_gate(Gate::Cx, &[q, q + 1]);
                }
                for q in 0..n / 2 {
                    c.add_gate(Gate::Cx, &[q, (q + 5 + layer) % n]);
                }
            }
            c
        }
        "so4_brickwork" => {
            let mut c = Circuit::new(n, 0);
            for q in 0..n {
                c.add_gate(Gate::H, &[q]);
            }
            for layer in 0..6 {
                for q in (layer % 2..n - 1).step_by(2) {
                    let m = real_so4_mat(
                        0.13 * (q + 1) as f64,
                        -0.21 * (layer + 1) as f64,
                        0.09 * (q + layer + 1) as f64,
                    );
                    c.add_gate(Gate::Fused2q(Box::new(m)), &[q, q + 1]);
                }
                for q in 0..n / 2 {
                    let m = real_so4_mat(
                        0.11 * (q + 1) as f64,
                        0.17 * (layer + 1) as f64,
                        -0.07 * (q + layer + 1) as f64,
                    );
                    c.add_gate(Gate::Fused2q(Box::new(m)), &[q, (q + 5 + layer) % n]);
                }
            }
            c
        }
        _ => real_benchmark_circuit(name, n),
    }
}

fn bench_gpu_auto_real(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let sizes: &[usize] = if is_fast() { &[20] } else { &[18, 20, 22, 24] };
    let circuits_list = ["hea_real", "grover", "so4_brickwork"];

    let mut exp_group = c.benchmark_group("gpu/auto_real_expect");
    for name in circuits_list {
        for &n in sizes {
            if !ctx.fits_statevector_with_scratch(n).unwrap_or(false) {
                continue;
            }
            let circuit = auto_real_benchmark_circuit(name, n);
            let obs = vec![
                vec![PauliTerm::z(0)],
                vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
                vec![PauliTerm::z(n / 2)],
                vec![PauliTerm::z(n / 2), PauliTerm::z(n / 2 + 1)],
            ];
            configure_width(&mut exp_group, n);
            exp_group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    black_box(
                        prism_q::simulate(black_box(&circuit))
                            .gpu_auto(ctx.clone())
                            .seed(42)
                            .expectation_values(black_box(&obs))
                            .unwrap(),
                    )
                });
            });
        }
    }
    exp_group.finish();

    let mut sample_group = c.benchmark_group("gpu/auto_real_sample");
    let sample_n = if is_fast() { 20 } else { 24 };
    if ctx.fits_statevector_with_scratch(sample_n).unwrap_or(false) {
        let mut circ = auto_real_benchmark_circuit("hea_real", sample_n);
        circ.measure_all();
        configure_width(&mut sample_group, sample_n);
        sample_group.bench_function(
            BenchmarkId::new("shots_hea_real", format!("{sample_n}_10k")),
            |b| {
                b.iter(|| {
                    black_box(
                        prism_q::simulate(black_box(&circ))
                            .gpu_auto(ctx.clone())
                            .seed(42)
                            .shots(10_000)
                            .unwrap(),
                    )
                });
            },
        );
        sample_group.bench_function(
            BenchmarkId::new("counts_hea_real", format!("{sample_n}_100k")),
            |b| {
                b.iter(|| {
                    black_box(
                        prism_q::simulate(black_box(&circ))
                            .gpu_auto(ctx.clone())
                            .seed(42)
                            .sample_counts(100_000)
                            .unwrap(),
                    )
                });
            },
        );
    }
    sample_group.finish();

    let mut ctrl_group = c.benchmark_group("gpu/auto_real_control");
    let ctrl_sizes: &[usize] = if is_fast() { &[20] } else { &[20, 24] };
    for &n in ctrl_sizes {
        if !ctx.fits_statevector_with_scratch(n).unwrap_or(false) {
            continue;
        }
        let qft = circuits::qft_circuit(n);
        let obs = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(n - 1)]];
        configure_width(&mut ctrl_group, n);
        ctrl_group.bench_function(BenchmarkId::new("qft_complex", n), |b| {
            b.iter(|| {
                black_box(
                    prism_q::simulate(black_box(&qft))
                        .gpu_auto(ctx.clone())
                        .seed(42)
                        .expectation_values(black_box(&obs))
                        .unwrap(),
                )
            });
        });
    }
    ctrl_group.finish();
}

/// `AutoGpu` work that stays on the host and splits across cores: the 200-point
/// `hea_l2_sweep` batches and one circuit of independent blocks. `run_batch/14` sits at
/// the device crossover, runs in order, and is the control.
fn bench_gpu_auto_host_split(c: &mut Criterion) {
    const POINTS: u64 = 200;

    let Some(ctx) = shared_ctx() else { return };
    let auto_gpu = BackendKind::AutoGpu { context: ctx };

    let mut group = c.benchmark_group("gpu/auto_host_split");
    configure_group(&mut group);

    for n in [8, 12, 14] {
        let sweep: Vec<Circuit> = (0..POINTS)
            .map(|k| circuits::hardware_efficient_ansatz(n, 2, SEED + k))
            .collect();
        group.bench_with_input(BenchmarkId::new("run_batch", n), &sweep, |b, sweep| {
            b.iter(|| black_box(sim::run_batch(sweep, auto_gpu.clone(), SEED).unwrap()));
        });
    }

    for n in [8, 12] {
        let template = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let params = Parameters::all_rotations(&template);
        let points = binding_points(&params, POINTS);
        let mut prepared =
            PreparedCircuit::with_backend(template, params, auto_gpu.clone()).unwrap();
        group.bench_function(BenchmarkId::new("prepared_many", n), |b| {
            b.iter(|| black_box(prepared.run_many(&points, SEED).unwrap()));
        });
    }

    let blocks = circuits::independent_random_blocks(4, 12, 10, SEED);
    group.bench_function(BenchmarkId::new("blocks_run", "4x12"), |b| {
        b.iter(|| black_box(run_with(auto_gpu.clone(), &blocks, SEED).unwrap()));
    });

    group.finish();
}

// ============================================================================
// GPU SpectralDm forward evolution and noisy reverse-mode adjoint gradients
// ============================================================================

fn spectral_hea_circuit(n: usize, depth: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut state: u64 = SEED.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_angle = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        0.15 + 2.6 * u
    };
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(next_angle()), &[q]);
            c.add_gate(Gate::Rz(next_angle()), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

fn spectral_real_hea_circuit(n: usize, depth: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut state: u64 = SEED.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_angle = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        0.15 + 2.6 * u
    };
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(next_angle()), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

/// Brickwork patches of `b` qubits joined by single CX gates that cycle over adjacent cuts.
fn supersite_circuit(patches: usize, b: usize, cross: usize) -> Circuit {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut c = Circuit::new(patches * b, 0);
    let mut layer = 0;
    let mut brickwork = |c: &mut Circuit, rng: &mut ChaCha8Rng, layers: usize| {
        for _ in 0..layers {
            for off in (0..patches).map(|p| p * b) {
                for q in off..off + b {
                    c.add_gate(Gate::Rx(rng.random_range(-1.5..1.5)), &[q]);
                    c.add_gate(Gate::Rz(rng.random_range(-1.5..1.5)), &[q]);
                }
                for q in (off + layer % 2..off + b - 1).step_by(2) {
                    c.add_gate(Gate::Cx, &[q, q + 1]);
                    c.add_gate(Gate::Rzz(rng.random_range(-0.9..0.9)), &[q, q + 1]);
                }
            }
            layer += 1;
        }
    };
    brickwork(&mut c, &mut rng, 5);
    for cut in (0..patches - 1).cycle().take(cross) {
        let qa = cut * b + rng.random_range(0..b);
        let qb = (cut + 1) * b + rng.random_range(0..b);
        c.add_gate(Gate::Cx, &[qa, qb]);
        brickwork(&mut c, &mut rng, 1);
    }
    brickwork(&mut c, &mut rng, 5);
    c
}

fn bench_gpu_supersite(c: &mut Criterion) {
    use prism_q::engines::supersite::{SuperSiteOptions, SuperSiteState};

    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu_supersite");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(4));

    let circuit = supersite_circuit(4, 16, 12);
    group.bench_function("host/64q_4x16_12cx", |b| {
        b.iter(|| {
            let mut st = SuperSiteState::new(&[16; 4], SuperSiteOptions::default()).unwrap();
            st.apply_circuit(black_box(&circuit)).unwrap();
            black_box(st.truncation_discarded())
        });
    });
    for patches in [4, 5] {
        let circuit = supersite_circuit(patches, 16, 4 * (patches - 1));
        let id = format!(
            "device/{}q_{patches}x16_{}cx",
            16 * patches,
            4 * (patches - 1)
        );
        group.bench_function(id, |b| {
            b.iter(|| {
                let sizes = vec![16; patches];
                let options = SuperSiteOptions::default();
                let mut st = SuperSiteState::new_with_gpu(&sizes, options, ctx.clone()).unwrap();
                st.apply_circuit(black_box(&circuit)).unwrap();
                ctx.synchronize().unwrap();
                black_box(st.truncation_discarded())
            });
        });
    }
    group.finish();
}

fn bench_gpu_spectral_dm(c: &mut Criterion) {
    use prism_q::engines::spectral_dm::{
        SpectralDmOptions, SpectralDmState, run_spectral_dm_gradient_with_gpu,
    };
    use prism_q::{GateFilter, NoiseBuilder, Parameters, PauliObservable};

    let Some(ctx) = shared_ctx() else { return };

    // Warm up CUDA kernels and cuBLAS handle outside timed iterations.
    {
        let warm_c = spectral_hea_circuit(8, 1);
        let warm_n = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 1e-3 },
            )
            .build(&warm_c)
            .unwrap();
        let mut warm =
            SpectralDmState::new_with_gpu(8, SpectralDmOptions::default(), ctx.clone()).unwrap();
        warm.evolve(&warm_c, Some(&warm_n)).unwrap();
        let _ = ctx.synchronize();
    }

    let mut group = c.benchmark_group("gpu_spectral_dm");
    group.sampling_mode(criterion::SamplingMode::Flat);
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(4));

    let fwd_sizes: &[usize] = if is_fast() { &[16] } else { &[16, 18] };
    let opts = SpectralDmOptions {
        max_rank: 32,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: true,
    };
    for &n in fwd_sizes {
        if !ctx.fits_spectral_dm(n, opts.max_rank).unwrap_or(false) {
            continue;
        }
        let circuit = spectral_hea_circuit(n, 3);
        let noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 3e-4 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 8e-4 },
            )
            .build(&circuit)
            .unwrap();
        let obs = [PauliTerm::z(0)];
        group.bench_function(BenchmarkId::new("hea_d3_r32", n), |b| {
            b.iter(|| {
                let mut st = SpectralDmState::new_with_gpu(n, opts, ctx.clone()).unwrap();
                st.evolve(black_box(&circuit), Some(black_box(&noise)))
                    .unwrap();
                black_box(st.pauli_expectation(&obs).unwrap())
            });
        });

        let real_circuit = spectral_real_hea_circuit(n, 3);
        let real_noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 3e-4 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 8e-4 },
            )
            .build(&real_circuit)
            .unwrap();
        group.bench_function(BenchmarkId::new("real_hea_d3_r32", n), |b| {
            b.iter(|| {
                let mut st = SpectralDmState::new_with_gpu(n, opts, ctx.clone()).unwrap();
                st.evolve(black_box(&real_circuit), Some(black_box(&real_noise)))
                    .unwrap();
                black_box(st.pauli_expectation(&obs).unwrap())
            });
        });
    }

    let grad_n = 16;
    if ctx.fits_spectral_dm(grad_n, opts.max_rank).unwrap_or(false) {
        let circuit = spectral_hea_circuit(grad_n, 2);
        let noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 3e-4 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 8e-4 },
            )
            .build(&circuit)
            .unwrap();
        let params = Parameters::all_rotations(&circuit);
        let ham = PauliObservable::from_terms([
            (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
            (-0.5, vec![PauliTerm::x(4), PauliTerm::y(9)]),
        ])
        .unwrap();
        let grad_opts = SpectralDmOptions {
            max_rank: 32,
            eigen_cutoff: 1e-14,
            fuse_unitary_runs: false,
        };
        group.bench_function(BenchmarkId::new("gradient_d2_r32", grad_n), |b| {
            b.iter(|| {
                let out = run_spectral_dm_gradient_with_gpu(
                    black_box(&circuit),
                    Some(black_box(&noise)),
                    black_box(&ham),
                    black_box(&params),
                    grad_opts,
                    ctx.clone(),
                )
                .unwrap();
                black_box(out.gradient)
            });
        });

        let real_grad_circuit = spectral_real_hea_circuit(grad_n, 2);
        let real_grad_noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 3e-4 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 8e-4 },
            )
            .build(&real_grad_circuit)
            .unwrap();
        let real_params = Parameters::all_rotations(&real_grad_circuit);
        let real_ham = PauliObservable::from_terms([
            (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
            (-0.5, vec![PauliTerm::x(4), PauliTerm::x(9)]),
        ])
        .unwrap();
        group.bench_function(BenchmarkId::new("real_gradient_d2_r32", grad_n), |b| {
            b.iter(|| {
                let out = run_spectral_dm_gradient_with_gpu(
                    black_box(&real_grad_circuit),
                    Some(black_box(&real_grad_noise)),
                    black_box(&real_ham),
                    black_box(&real_params),
                    grad_opts,
                    ctx.clone(),
                )
                .unwrap();
                black_box(out.gradient)
            });
        });
    }

    group.finish();
}

fn cyclotomic_clifford_t_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = prism_q::CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    for layer in 0..depth {
        for q in 0..n {
            match rng.random_range(0..9u8) {
                0 => {
                    b.h(q);
                }
                1 => {
                    b.t(q);
                }
                2 => {
                    b.tdg(q);
                }
                3 => {
                    b.s(q);
                }
                4 => {
                    b.sdg(q);
                }
                5 => {
                    b.x(q);
                }
                6 => {
                    b.y(q);
                }
                7 => {
                    b.z(q);
                }
                _ => {
                    b.sx(q);
                }
            }
        }
        let mut q = layer % 2;
        while q + 1 < n {
            match rng.random_range(0..3u8) {
                0 => {
                    b.cx(q, q + 1);
                }
                1 => {
                    b.cz(q, q + 1);
                }
                _ => {
                    b.swap(q, q + 1);
                }
            }
            q += 2;
        }
    }
    b.build()
}

fn bench_gpu_cyclotomic(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/cyclotomic");
    let sizes: &[usize] = if is_fast() { &[24] } else { &[24, 26, 28] };
    let opts = prism_q::engines::cyclotomic::CyclotomicOptions::default();

    for &n in sizes {
        let circuit = cyclotomic_clifford_t_circuit(n, 16, SEED);
        configure_width(&mut group, n);
        {
            if let Ok(mut oracle) =
                prism_q::engines::cyclotomic::CyclotomicGpuOracle::new(n, ctx.clone())
            {
                group.bench_function(BenchmarkId::new("fp_d16", n), |b| {
                    b.iter(|| {
                        black_box(
                            oracle
                                .check_zero_support(black_box(&circuit), &[0, 1, 7], None, opts)
                                .unwrap(),
                        )
                    });
                });
            }
        }
        {
            if let Some(mut backend) = resident_backend(&ctx, n) {
                let fused = fuse_circuit_for_profile(
                    &circuit,
                    backend.supports_fused_gates(),
                    backend.fusion_state_qubits(n),
                    prism_q::circuit::fusion::FusionProfile::Device,
                );
                group.bench_function(BenchmarkId::new("complex64_d16", n), |b| {
                    b.iter(|| {
                        backend
                            .apply_instructions(black_box(&fused.instructions))
                            .unwrap();
                        ctx.synchronize().unwrap();
                    });
                });
            }
        }
    }

    if !is_fast() && ctx.vram_available().unwrap_or(0) >= 9 * (1usize << 30) {
        let n = 31;
        let circuit = cyclotomic_clifford_t_circuit(n, 8, SEED);
        if let Ok(mut oracle) =
            prism_q::engines::cyclotomic::CyclotomicGpuOracle::new(n, ctx.clone())
        {
            group.sample_size(10);
            group.sampling_mode(SamplingMode::Flat);
            group.warm_up_time(Duration::from_millis(200));
            group.measurement_time(Duration::from_secs(3));
            group.bench_function(BenchmarkId::new("fp_eq_d8", n), |b| {
                b.iter(|| {
                    black_box(
                        oracle
                            .check_equivalence(black_box(&circuit), black_box(&circuit), opts)
                            .unwrap(),
                    )
                });
            });
        }
    }

    group.finish();
}

fn kicked_ising_2d(
    rows: usize,
    cols: usize,
    depth: usize,
    rx_angle: f64,
    rzz_angle: f64,
    p_depol: f64,
) -> (Circuit, NoiseModel) {
    let n = rows * cols;
    let mut c = Circuit::new(n, 0);
    let mut edges = Vec::new();
    for r in 0..rows {
        for col in 0..cols {
            let u = r * cols + col;
            if col + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols));
            }
        }
    }
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Rx(rx_angle), &[q]);
        }
        for &(u, v) in &edges {
            c.add_gate(Gate::Rzz(rzz_angle), &[u, v]);
        }
    }
    let mut after_gate = vec![Vec::new(); c.instructions.len()];
    if p_depol > 0.0 {
        for (idx, inst) in c.instructions.iter().enumerate() {
            if let Instruction::Gate { targets, .. } = inst {
                if targets.len() == 1 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::Depolarizing { p: p_depol },
                        qubits: smallvec![targets[0]],
                    });
                } else if targets.len() == 2 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::TwoQubitDepolarizing { p: p_depol },
                        qubits: smallvec![targets[0], targets[1]],
                    });
                }
            }
        }
    }
    (
        c,
        NoiseModel {
            after_gate,
            readout: Vec::new(),
        },
    )
}

fn heavy_hex_127(
    depth: usize,
    rx_angle: f64,
    rzz_angle: f64,
    p_depol: f64,
) -> (Circuit, NoiseModel) {
    let n = 127usize;
    let mut c = Circuit::new(n, 0);
    let mut edges = Vec::new();
    for q in 0..n - 1 {
        if q % 15 != 14 {
            edges.push((q, q + 1));
        }
    }
    for row in 0..7 {
        let base = row * 15;
        for col in (0..15).step_by(4) {
            let u = base + col;
            let v = u + 15;
            if v < n {
                edges.push((u, v));
            }
        }
    }
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Rx(rx_angle), &[q]);
        }
        for &(u, v) in &edges {
            c.add_gate(Gate::Rzz(rzz_angle), &[u, v]);
        }
    }
    let mut after_gate = vec![Vec::new(); c.instructions.len()];
    if p_depol > 0.0 {
        for (idx, inst) in c.instructions.iter().enumerate() {
            if let Instruction::Gate { targets, .. } = inst {
                if targets.len() == 1 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::Depolarizing { p: p_depol },
                        qubits: smallvec![targets[0]],
                    });
                } else if targets.len() == 2 {
                    after_gate[idx].push(NoiseEvent {
                        channel: NoiseChannel::TwoQubitDepolarizing { p: p_depol },
                        qubits: smallvec![targets[0], targets[1]],
                    });
                }
            }
        }
    }
    (
        c,
        NoiseModel {
            after_gate,
            readout: Vec::new(),
        },
    )
}

fn bench_gpu_pauli_path(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/pauli_path");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);

    let (circ_50, noise_50) = kicked_ising_2d(5, 10, 8, 0.30, -0.25, 0.02);
    let obs_50 = [PauliTerm::z(22)];
    let budgets_50: &[usize] = if is_fast() {
        &[65_536]
    } else {
        &[262_144, 1_048_576]
    };
    for &b_cap in budgets_50 {
        group.bench_function(BenchmarkId::new("ising_50q_d8_noisy_gpu", b_cap), |b| {
            b.iter(|| {
                let res = prism_q::engines::unified_pauli::run_pauli_path_observable_budgeted_gpu(
                    &ctx,
                    black_box(&circ_50),
                    black_box(&noise_50),
                    black_box(&obs_50),
                    b_cap,
                )
                .unwrap();
                black_box(res.mean)
            });
        });
        group.bench_function(BenchmarkId::new("ising_50q_d8_spd_gpu", b_cap), |b| {
            b.iter(|| {
                let res = prism_q::engines::unified_pauli::run_spd_observable_budgeted_gpu(
                    &ctx,
                    black_box(&circ_50),
                    black_box(&obs_50),
                    b_cap,
                )
                .unwrap();
                black_box(res.mean)
            });
        });
        if b_cap <= 262_144 {
            group.bench_function(BenchmarkId::new("ising_50q_d8_spd_cpu", b_cap), |b| {
                b.iter(|| {
                    let res = prism_q::engines::unified_pauli::run_spd_observable_budgeted(
                        black_box(&circ_50),
                        black_box(&obs_50),
                        b_cap,
                    )
                    .unwrap();
                    black_box(res.mean)
                });
            });
        }
    }

    let (circ_127, noise_127) = heavy_hex_127(10, 0.30, -0.25, 0.02);
    let obs_127 = [PauliTerm::z(63)];
    let budgets_127: &[usize] = if is_fast() {
        &[65_536]
    } else {
        &[262_144, 1_048_576, 4_194_304]
    };
    for &b_cap in budgets_127 {
        group.bench_function(BenchmarkId::new("heavy_hex_127q_d10_gpu", b_cap), |b| {
            b.iter(|| {
                let res = prism_q::engines::unified_pauli::run_pauli_path_observable_budgeted_gpu(
                    &ctx,
                    black_box(&circ_127),
                    black_box(&noise_127),
                    black_box(&obs_127),
                    b_cap,
                )
                .unwrap();
                black_box(res.mean)
            });
        });
    }

    group.finish();
}

fn hea_real_circuit(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut state = SEED.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_angle = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        0.15 + 2.4 * u
    };
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(next_angle()), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

fn bench_gpu_adjoint(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let mut group = c.benchmark_group("gpu/adjoint");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);

    let real_sizes: &[usize] = if is_fast() { &[16] } else { &[20, 24, 26] };
    for &n in real_sizes {
        let circ = hea_real_circuit(n, 5);
        let params = Parameters::all_rotations(&circ);
        let ham = ising_hamiltonian(n);
        if ctx.fits_real_statevector(n + 1).unwrap_or(false) {
            group.bench_function(BenchmarkId::new("hea_real_l5_gpu", n), |b| {
                b.iter(|| {
                    let g = prism_q::simulate(black_box(&circ))
                        .backend(BackendKind::StatevectorGpu {
                            context: ctx.clone(),
                        })
                        .seed(42)
                        .expectation_gradient(black_box(&ham), black_box(&params))
                        .unwrap();
                    black_box(g.gradient)
                });
            });
        }
        if n <= 24 {
            group.bench_function(BenchmarkId::new("hea_real_l5_cpu", n), |b| {
                b.iter(|| {
                    let g = sim::gradient::run_expectation_gradient(
                        black_box(&circ),
                        black_box(&ham),
                        black_box(&params),
                        42,
                    )
                    .unwrap();
                    black_box(g.gradient)
                });
            });
        }
    }

    let cplx_sizes: &[usize] = if is_fast() { &[16] } else { &[20, 24] };
    for &n in cplx_sizes {
        let hea = circuits::hardware_efficient_ansatz(n, 5, SEED);
        let hea_params = Parameters::all_rotations(&hea);
        let ham = ising_hamiltonian(n);
        if ctx.fits_statevector(n + 1).unwrap_or(false) {
            group.bench_function(BenchmarkId::new("hea_l5_gpu", n), |b| {
                b.iter(|| {
                    let g = prism_q::simulate(black_box(&hea))
                        .backend(BackendKind::StatevectorGpu {
                            context: ctx.clone(),
                        })
                        .seed(42)
                        .expectation_gradient(black_box(&ham), black_box(&hea_params))
                        .unwrap();
                    black_box(g.gradient)
                });
            });
        }

        let qaoa = circuits::qaoa_circuit(n, 3, SEED);
        let qaoa_params = Parameters::all_rotations(&qaoa);
        if ctx.fits_statevector(n + 1).unwrap_or(false) {
            group.bench_function(BenchmarkId::new("qaoa_l3_gpu", n), |b| {
                b.iter(|| {
                    let g = prism_q::simulate(black_box(&qaoa))
                        .backend(BackendKind::StatevectorGpu {
                            context: ctx.clone(),
                        })
                        .seed(42)
                        .expectation_gradient(black_box(&ham), black_box(&qaoa_params))
                        .unwrap();
                    black_box(g.gradient)
                });
            });
        }
    }

    {
        let n = 20usize;
        let hea = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let hea_params = Parameters::all_rotations(&hea);
        let jw_ham =
            PauliObservable::from_terms(circuits::jordan_wigner_hamiltonian(n, 3000, SEED))
                .unwrap();
        if ctx.fits_statevector(n + 1).unwrap_or(false) {
            group.bench_function(BenchmarkId::new("jw_3000_gpu", n), |b| {
                b.iter(|| {
                    let g = prism_q::simulate(black_box(&hea))
                        .backend(BackendKind::StatevectorGpu {
                            context: ctx.clone(),
                        })
                        .seed(42)
                        .expectation_gradient(black_box(&jw_ham), black_box(&hea_params))
                        .unwrap();
                    black_box(g.gradient)
                });
            });
            let real_hea = hea_real_circuit(n, 2);
            let real_params = Parameters::all_rotations(&real_hea);
            let even_jw_terms: Vec<(f64, Vec<PauliTerm>)> =
                circuits::jordan_wigner_hamiltonian(n, 3000, SEED)
                    .into_iter()
                    .filter(|(_, factors)| {
                        factors
                            .iter()
                            .filter(|t| matches!(t.axis, prism_q::PauliAxis::Y))
                            .count()
                            .is_multiple_of(2)
                    })
                    .collect();
            let even_jw_ham = PauliObservable::from_terms(even_jw_terms).unwrap();
            group.bench_function(BenchmarkId::new("real_jw_3000_gpu", n), |b| {
                b.iter(|| {
                    let g = prism_q::simulate(black_box(&real_hea))
                        .backend(BackendKind::StatevectorGpu {
                            context: ctx.clone(),
                        })
                        .seed(42)
                        .expectation_gradient(black_box(&even_jw_ham), black_box(&real_params))
                        .unwrap();
                    black_box(g.gradient)
                });
            });

            let points: Vec<Vec<f64>> = (0..5)
                .map(|k| {
                    (0..hea_params.num_slots())
                        .map(|j| 0.13 * (k + 1) as f64 + 0.017 * j as f64)
                        .collect()
                })
                .collect();
            let mut prepared = prism_q::PreparedCircuit::with_backend(
                hea.clone(),
                hea_params.clone(),
                BackendKind::StatevectorGpu {
                    context: ctx.clone(),
                },
            )
            .unwrap()
            .prepare_adjoint(&jw_ham)
            .unwrap();
            group.bench_function(BenchmarkId::new("prepared_jw_3000_gpu", n), |b| {
                b.iter(|| {
                    for vals in &points {
                        black_box(prepared.evaluate(black_box(vals)).unwrap().gradient);
                    }
                });
            });
        }

        let real_circ = hea_real_circuit(n, 5);
        let real_params = Parameters::all_rotations(&real_circ);
        let real_ham = ising_hamiltonian(n);
        if ctx.fits_real_statevector(n + 1).unwrap_or(false) {
            let points: Vec<Vec<f64>> = (0..10)
                .map(|k| {
                    (0..real_params.num_slots())
                        .map(|j| -0.19 * (k + 1) as f64 + 0.023 * j as f64)
                        .collect()
                })
                .collect();
            let mut prepared = prism_q::PreparedCircuit::with_backend(
                real_circ,
                real_params.clone(),
                BackendKind::StatevectorGpu {
                    context: ctx.clone(),
                },
            )
            .unwrap()
            .prepare_adjoint(&real_ham)
            .unwrap();
            group.bench_function(BenchmarkId::new("prepared_hea_real_l5_gpu", n), |b| {
                b.iter(|| {
                    for vals in &points {
                        black_box(prepared.evaluate(black_box(vals)).unwrap().gradient);
                    }
                });
            });
        }
    }

    {
        // One-shot AutoGpu expectation_gradient on a U(1)-conserving 24q 3x4 Hubbard circuit.
        let (rows, cols, n_up, n_dn, depth) = (3usize, 4usize, 4usize, 4usize, 4usize);
        let sites = rows * cols;
        let n = 2 * sites;
        let mut circ = Circuit::new(n, 0);
        for i in 0..n_up {
            circ.add_gate(Gate::X, &[i]);
        }
        for i in 0..n_dn {
            circ.add_gate(Gate::X, &[sites + i]);
        }
        let mut edges = Vec::new();
        for r in 0..rows {
            for col in 0..cols {
                let s = r * cols + col;
                if col + 1 < cols {
                    edges.push((s, s + 1));
                }
                if r + 1 < rows {
                    edges.push((s, s + cols));
                }
            }
        }
        let mut state = SEED ^ 0x517C_C1B7_2722_0A95;
        let mut next_angle = |lo: f64, hi: f64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            lo + (hi - lo) * u
        };
        for _ in 0..depth {
            for &(a, b) in &edges {
                let t_up = next_angle(-0.4, 0.4);
                circ.add_pauli_rotation(t_up, &[PauliTerm::x(a), PauliTerm::x(b)]);
                circ.add_pauli_rotation(t_up, &[PauliTerm::y(a), PauliTerm::y(b)]);
                let t_dn = next_angle(-0.4, 0.4);
                circ.add_pauli_rotation(t_dn, &[PauliTerm::x(sites + a), PauliTerm::x(sites + b)]);
                circ.add_pauli_rotation(t_dn, &[PauliTerm::y(sites + a), PauliTerm::y(sites + b)]);
            }
            for s in 0..sites {
                circ.add_gate(Gate::Rzz(next_angle(-0.5, 0.5)), &[s, sites + s]);
                circ.add_gate(Gate::Rz(next_angle(-0.3, 0.3)), &[s]);
            }
        }
        let mut ham = PauliObservable::new();
        for &(a, b) in &edges {
            ham.add_term(-0.5, vec![PauliTerm::x(a), PauliTerm::x(b)])
                .unwrap();
            ham.add_term(-0.5, vec![PauliTerm::y(a), PauliTerm::y(b)])
                .unwrap();
            ham.add_term(-0.5, vec![PauliTerm::x(sites + a), PauliTerm::x(sites + b)])
                .unwrap();
            ham.add_term(-0.5, vec![PauliTerm::y(sites + a), PauliTerm::y(sites + b)])
                .unwrap();
        }
        for s in 0..sites {
            ham.add_term(0.75, vec![PauliTerm::z(s), PauliTerm::z(sites + s)])
                .unwrap();
        }
        let params = Parameters::all_rotations(&circ);
        group.bench_function(BenchmarkId::new("auto_gpu_hubbard_4up4dn", n), |b| {
            b.iter(|| {
                let g = prism_q::simulate(black_box(&circ))
                    .gpu_auto(ctx.clone())
                    .seed(42)
                    .expectation_gradient(black_box(&ham), black_box(&params))
                    .unwrap();
                black_box(g.gradient)
            });
        });

        // One-shot AutoGpu expectation_gradient on a U(1)-conserving 24q XY-QAOA circuit (k=4).
        let mut xy_circ = Circuit::new(n, 0);
        for i in 0..4usize {
            xy_circ.add_gate(Gate::X, &[(i * n) / 4]);
        }
        let ring: Vec<(usize, usize)> = (0..n).map(|q| (q, (q + 1) % n)).collect();
        for _ in 0..4usize {
            for &(a, b) in &ring {
                xy_circ.add_gate(Gate::Rzz(next_angle(-0.4, 0.4)), &[a, b]);
            }
            for &(a, b) in &ring {
                let beta = next_angle(-0.35, 0.35);
                xy_circ.add_pauli_rotation(beta, &[PauliTerm::x(a), PauliTerm::x(b)]);
                xy_circ.add_pauli_rotation(beta, &[PauliTerm::y(a), PauliTerm::y(b)]);
            }
        }
        let mut xy_ham = PauliObservable::new();
        for &(a, b) in &ring {
            xy_ham
                .add_term(0.5, vec![PauliTerm::z(a), PauliTerm::z(b)])
                .unwrap();
            xy_ham
                .add_term(-0.25, vec![PauliTerm::x(a), PauliTerm::x(b)])
                .unwrap();
            xy_ham
                .add_term(-0.25, vec![PauliTerm::y(a), PauliTerm::y(b)])
                .unwrap();
        }
        let xy_params = Parameters::all_rotations(&xy_circ);
        group.bench_function(BenchmarkId::new("auto_gpu_xy_qaoa_k4", n), |b| {
            b.iter(|| {
                let g = prism_q::simulate(black_box(&xy_circ))
                    .gpu_auto(ctx.clone())
                    .seed(42)
                    .expectation_gradient(black_box(&xy_ham), black_box(&xy_params))
                    .unwrap();
                black_box(g.gradient)
            });
        });
    }

    group.finish();
}

fn pauli_rot_trotter_circuit(n: usize, layers: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.21 + 0.03 * q as f64), &[q]);
    }
    for layer in 0..layers {
        for q in 0..n.saturating_sub(3) {
            let theta = 0.13 + 0.017 * ((layer * n + q) as f64);
            circuit.add_pauli_rotation(
                theta,
                &[
                    PauliTerm::x(q),
                    PauliTerm::y(q + 1),
                    PauliTerm::z(q + 2),
                    PauliTerm::x(q + 3),
                ],
            );
        }
    }
    circuit
}

fn bench_gpu_pauli_rot_and_rdm(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let sizes: &[usize] = if is_fast() { &[20] } else { &[20, 24] };

    let mut group = c.benchmark_group("gpu/pauli_rot");
    for &n in sizes {
        let Some(mut backend) = resident_backend(&ctx, n) else {
            continue;
        };
        let circuit = pauli_rot_trotter_circuit(n, 2);
        let fused = fuse_for(&backend, &circuit);
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("trotter4_l2", n), |b| {
            b.iter(|| {
                backend.apply_instructions(&fused.instructions).unwrap();
                ctx.synchronize().unwrap();
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("gpu/rdm");
    for &n in sizes {
        let Some(mut backend) = resident_backend(&ctx, n) else {
            continue;
        };
        let prep = fuse_for(&backend, &circuits::hardware_efficient_ansatz(n, 2, SEED));
        backend.apply_instructions(&prep.instructions).unwrap();
        ctx.synchronize().unwrap();

        let sub3 = [0, n / 3, (2 * n) / 3];
        let sub4 = [0, n / 4, n / 2, (3 * n) / 4];
        configure_width(&mut group, n);
        group.bench_function(BenchmarkId::new("sv_rdm_3q", n), |b| {
            b.iter(|| black_box(backend.reduced_density_matrix(black_box(&sub3)).unwrap()));
        });
        group.bench_function(BenchmarkId::new("sv_rdm_4q", n), |b| {
            b.iter(|| black_box(backend.reduced_density_matrix(black_box(&sub4)).unwrap()));
        });
        group.bench_function(BenchmarkId::new("sv_schmidt_3q", n), |b| {
            b.iter(|| black_box(backend.schmidt_values(black_box(&sub3)).unwrap()));
        });
    }
    group.finish();
}

fn gpu_bb_qldpc_fixture(
    l: usize,
    m: usize,
    a_terms: [(usize, usize); 3],
    b_terms: [(usize, usize); 3],
    rounds: usize,
    p: f64,
    shots: usize,
) -> (prism_q::DetectorErrorModel, prism_q::PackedShots) {
    let block = l * m;
    let num_detectors = rounds * block;
    let shift = |row: usize, dx: usize, dy: usize| -> usize {
        let rx = row / m;
        let ry = row % m;
        ((rx + dx) % l) * m + ((ry + dy) % m)
    };
    let mut text = String::new();
    let mut columns: Vec<Vec<usize>> = Vec::new();
    for r in 0..rounds {
        for side in 0..2 {
            let terms = if side == 0 { a_terms } else { b_terms };
            for q in 0..block {
                let mut dets = Vec::with_capacity(3);
                for (dx, dy) in terms {
                    dets.push(r * block + shift(q, (l - dx % l) % l, (m - dy % m) % m));
                }
                dets.sort_unstable();
                text.push_str(&format!("error({p})"));
                for &d in &dets {
                    text.push_str(&format!(" D{d}"));
                }
                if side == 0 && q < 12 {
                    text.push_str(&format!(" L{q}"));
                }
                text.push('\n');
                columns.push(dets);
            }
        }
        if r + 1 < rounds {
            for c in 0..block {
                let d0 = r * block + c;
                let d1 = (r + 1) * block + c;
                text.push_str(&format!("error({p}) D{d0} D{d1}\n"));
                columns.push(vec![d0, d1]);
            }
        }
    }
    let model = prism_q::DetectorErrorModel::from_text(&text).unwrap();
    let mut state = SEED ^ (shots as u64) ^ p.to_bits();
    let mut next_u = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let s_words = shots.div_ceil(64);
    let mut mm_data = vec![0u64; num_detectors * s_words];
    for shot in 0..shots {
        for dets in &columns {
            if next_u() < p {
                for &d in dets {
                    mm_data[d * s_words + shot / 64] ^= 1u64 << (shot % 64);
                }
            }
        }
    }
    let dets = prism_q::PackedShots::from_meas_major(mm_data, shots, num_detectors);
    (model, dets)
}

fn bench_gpu_qec_relay_bp(c: &mut Criterion) {
    let Some(ctx) = shared_ctx() else { return };
    let shots = if is_fast() { 4096 } else { 65_536 };

    let mut group = c.benchmark_group("gpu_qec_relay_bp");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));

    type BbCase = (
        &'static str,
        usize,
        usize,
        [(usize, usize); 3],
        [(usize, usize); 3],
        f64,
    );
    let cases: &[BbCase] = &[
        (
            "bb144_r12_p2e-2",
            12,
            6,
            [(3, 0), (0, 1), (0, 2)],
            [(0, 3), (1, 0), (2, 0)],
            0.020,
        ),
        (
            "bb144_r12_p1e-4",
            12,
            6,
            [(3, 0), (0, 1), (0, 2)],
            [(0, 3), (1, 0), (2, 0)],
            1e-4,
        ),
        (
            "bb288_r12_p15e-3",
            12,
            12,
            [(3, 0), (0, 2), (0, 7)],
            [(0, 3), (1, 0), (2, 0)],
            0.015,
        ),
    ];

    for &(label, l, m, a_terms, b_terms, p) in cases {
        let (model, dets) = gpu_bb_qldpc_fixture(l, m, a_terms, b_terms, 12, p, shots);
        let dec = prism_q::BpOsdDecoder::from_model(&model)
            .unwrap()
            .with_localized_statistics(true)
            .with_relay_legs(8)
            .with_gpu(ctx.clone());
        // Warm up Tanner graph upload and kernel cache outside timed iterations.
        let _ = dec.decode_packed(&dets).unwrap();
        let _ = ctx.synchronize();
        group.bench_with_input(BenchmarkId::new(label, shots), &dets, |b, input| {
            b.iter(|| black_box(dec.decode_packed(black_box(input)).unwrap()));
        });
    }

    group.finish();
}

criterion_group! {
    name = benches;
    config = common::criterion_config();
    targets =
        bench_gpu_sv_sweeps,
        bench_gpu_direct_kernel,
        bench_gpu_observable_and_export,
        bench_gpu_throughput,
        bench_gpu_real_statevector,
        bench_gpu_auto_real,
        bench_gpu_auto_host_split,
        bench_gpu_floor,
        bench_gpu_readout,
        bench_gpu_sample,
        bench_noisy_kraus_groups,
        bench_stab_groups,
        bench_stab_bts_groups,
        bench_gpu_dm_groups,
        bench_gpu_spectral_dm,
        bench_gpu_supersite,
        bench_gpu_cyclotomic,
        bench_gpu_pauli_path,
        bench_gpu_adjoint,
        bench_gpu_pauli_rot_and_rdm,
        bench_gpu_qec_relay_bp
}
criterion_main!(benches);
