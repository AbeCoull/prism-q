//! Loopback distributed benchmarks: thread-transport rank pairs measuring
//! exchange-path and steady-state dispatch costs without an MPI environment.
//! Loopback exchanges move at memcpy speed, so these rows resolve packing,
//! copying, and per-gate dispatch cost rather than network latency.
//!
//! Runs with `cargo bench --bench bench_distributed --features "parallel
//! distributed bench-internal"`.

#![cfg(all(feature = "distributed", feature = "bench-internal"))]

use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use num_complex::Complex64;
use prism_q::DistributedStatevectorBackend;
use prism_q::backend::Backend;
use prism_q::circuit::{Circuit, Instruction, fusion::fuse_circuit};
use prism_q::circuits;
use prism_q::distributed::loopback::run_ranks;
use prism_q::gates::{Gate, Multi2qData};
use prism_q::{
    NoiseChannel, NoiseEvent, NoiseModel, Parameters, PauliObservable, PauliTerm, simulate,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

mod common;
use common::{SEED, configure_group, is_fast};

fn sizes(fast: &'static [usize], full: &'static [usize]) -> &'static [usize] {
    if is_fast() { fast } else { full }
}

fn bench_direct_ranks(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: BenchmarkId,
    circuit: &Circuit,
    ranks: usize,
    relabel: bool,
) {
    group.bench_with_input(id, circuit, |b, circ| {
        b.iter(|| {
            let amplitudes = run_ranks(ranks, |ctx| {
                let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                backend.set_relabel(relabel);
                backend
                    .init(circ.num_qubits, circ.num_classical_bits)
                    .unwrap();
                backend.apply_instructions(&circ.instructions).unwrap();
                backend.exchange_amplitudes()
            });
            std::hint::black_box(amplitudes);
        });
    });
}

fn bench_direct_sweep(
    mut group: BenchmarkGroup<'_, WallTime>,
    ns: &[usize],
    ranks: usize,
    mut build: impl FnMut(usize) -> Circuit,
) {
    configure_group(&mut group);
    for &n in ns {
        let circuit = build(n);
        bench_direct_ranks(
            &mut group,
            BenchmarkId::from_parameter(n),
            &circuit,
            ranks,
            false,
        );
    }
    group.finish();
}

/// `layers` rounds of a seeded Rx or Ry on every qubit followed by a nearest
/// neighbour CX ring. Every layer visits every qubit in index order, so the
/// working set cycles through the whole register.
fn cyclic_wall(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n {
            let theta = rng.random_range(0.0..std::f64::consts::TAU);
            let gate = if rng.random_bool(0.5) {
                Gate::Rx(theta)
            } else {
                Gate::Ry(theta)
            };
            circuit.add_gate(gate, &[q]);
        }
        for q in 0..n {
            circuit.add_gate(Gate::Cx, &[q, (q + 1) % n]);
        }
    }
    circuit
}

/// Fused QAOA behind one SWAP, so the qubit map is non-identity for every
/// batched payload: the steady state the permuted-map dispatch pays for.
fn bench_steady_state_batched(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/steady_state_batched");
    configure_group(&mut group);

    for &n in sizes(&[12], &[16, 20]) {
        let fused = fuse_circuit(&circuits::qaoa_circuit(n, 3, SEED), true).into_owned();
        let mut prefix = Circuit::new(n, 0);
        prefix.add_gate(Gate::Swap, &[0, n - 1]);
        group.bench_with_input(BenchmarkId::from_parameter(n), &fused, |b, fused| {
            b.iter(|| {
                let messages = run_ranks(2, |ctx| {
                    let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                    backend
                        .init(fused.num_qubits, fused.num_classical_bits)
                        .unwrap();
                    backend.apply_instructions(&prefix.instructions).unwrap();
                    backend.apply_instructions(&fused.instructions).unwrap();
                    backend.exchange_messages()
                });
                std::hint::black_box(messages);
            });
        });
    }

    group.finish();
}

/// Boundary SWAPs in direct-exchange mode: the half-slice pack path.
fn bench_boundary_swap_direct(c: &mut Criterion) {
    bench_direct_sweep(
        c.benchmark_group("distributed/boundary_swap_direct"),
        sizes(&[14], &[18, 20]),
        2,
        |n| {
            let mut circuit = Circuit::new(n, 0);
            circuit.add_gate(Gate::X, &[0]);
            for _ in 0..8 {
                circuit.add_gate(Gate::Swap, &[0, n - 1]);
            }
            circuit
        },
    );
}

/// A wall of non-diagonal one qubit gates on the global qubit in
/// direct-exchange mode: every gate exchanges the full slice and combines the
/// received half with its own.
fn bench_global_1q_wall(c: &mut Criterion) {
    bench_direct_sweep(
        c.benchmark_group("distributed/global_1q_wall"),
        sizes(&[14], &[18, 20]),
        2,
        |n| {
            let top = n - 1;
            let mut circuit = Circuit::new(n, 0);
            for _ in 0..8 {
                circuit.add_gate(Gate::H, &[top]);
                circuit.add_gate(Gate::Rx(0.3), &[top]);
            }
            circuit
        },
    );
}

/// Controlled gates and a Multi2q star onto one global qubit in
/// direct-exchange mode: the sublattice pack and shared-run exchange paths.
fn bench_controlled_star_direct(c: &mut Criterion) {
    let c64 = |re: f64| Complex64::new(re, 0.0);
    let z = c64(0.0);
    let x_mat = [[z, c64(1.0)], [c64(1.0), z]];
    let cx_mat = [
        [c64(1.0), z, z, z],
        [z, c64(1.0), z, z],
        [z, z, z, c64(1.0)],
        [z, z, c64(1.0), z],
    ];
    let cry_mat = |theta: f64| {
        let (sin, cos) = (theta / 2.0).sin_cos();
        [
            [c64(1.0), z, z, z],
            [z, c64(1.0), z, z],
            [z, z, c64(cos), c64(-sin)],
            [z, z, c64(sin), c64(cos)],
        ]
    };

    bench_direct_sweep(
        c.benchmark_group("distributed/controlled_star_direct"),
        sizes(&[14], &[18, 20]),
        2,
        |n| {
            let top = n - 1;
            let mut circuit = Circuit::new(n, 0);
            for q in 0..3 {
                circuit.add_gate(Gate::H, &[q]);
            }
            circuit.add_gate(Gate::Cx, &[0, top]);
            circuit.add_gate(Gate::mcu(x_mat, 2), &[0, 1, top]);
            let gates = vec![
                (0, top, cx_mat),
                (1, top, cry_mat(0.3)),
                (2, top, cry_mat(0.8)),
            ];
            circuit.add_gate(
                Gate::Multi2q(Box::new(Multi2qData::new(gates))),
                &[0, 1, 2, top],
            );
            circuit
        },
    );
}

/// A wall of dense Fused2q gates on both rank bits at four ranks in
/// direct-exchange mode: the two step butterfly exchange for a two qubit gate
/// over two global qubits.
fn bench_fused_2q_two_global(c: &mut Criterion) {
    let ry = |theta: f64| {
        let (sin, cos) = (theta / 2.0).sin_cos();
        [
            [Complex64::new(cos, 0.0), Complex64::new(-sin, 0.0)],
            [Complex64::new(sin, 0.0), Complex64::new(cos, 0.0)],
        ]
    };
    let rx = |theta: f64| {
        let (sin, cos) = (theta / 2.0).sin_cos();
        [
            [Complex64::new(cos, 0.0), Complex64::new(0.0, -sin)],
            [Complex64::new(0.0, -sin), Complex64::new(cos, 0.0)],
        ]
    };
    let (a, b) = (ry(0.3), rx(0.7));
    let mut mat = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (r, row) in mat.iter_mut().enumerate() {
        for (col, entry) in row.iter_mut().enumerate() {
            *entry = a[r >> 1][col >> 1] * b[r & 1][col & 1];
        }
    }

    bench_direct_sweep(
        c.benchmark_group("distributed/fused_2q_two_global"),
        sizes(&[14], &[18, 20]),
        4,
        |n| {
            let mut circuit = Circuit::new(n, 0);
            for _ in 0..8 {
                circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[n - 2, n - 1]);
            }
            circuit
        },
    );
}

/// Terminal shot sampling of a uniform state at two and four ranks: the
/// per-rank cumulative distribution, the owner draws, and the gather that
/// carries the sampled indices back to every rank.
fn bench_sample_indices(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/sample_indices");
    configure_group(&mut group);

    const SHOTS: usize = 4096;
    for &n in sizes(&[12], &[20]) {
        let mut circuit = Circuit::new(n, 0);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for ranks in [2usize, 4] {
            let id = BenchmarkId::new(n.to_string(), format!("{ranks}ranks"));
            group.bench_with_input(id, &circuit, |b, circ| {
                b.iter(|| {
                    let indices = run_ranks(ranks, |ctx| {
                        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                        backend.set_relabel(false);
                        backend
                            .init(circ.num_qubits, circ.num_classical_bits)
                            .unwrap();
                        backend.apply_instructions(&circ.instructions).unwrap();
                        backend.sample_state_indices(SHOTS, SEED).unwrap()
                    });
                    std::hint::black_box(indices);
                });
            });
        }
    }

    group.finish();
}

/// The cyclic wall with relabeling on at two and four ranks: each layer scans
/// every qubit, so a gate on a rank bit position relabels the qubit in and the
/// eviction it forces is needed again within the same layer.
fn bench_cyclic_wall(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/cyclic_wall");
    configure_group(&mut group);

    for &n in sizes(&[16], &[20, 22]) {
        let circuit = cyclic_wall(n, 3, SEED);
        for ranks in [2usize, 4] {
            let id = BenchmarkId::new(format!("ranks{ranks}"), n);
            bench_direct_ranks(&mut group, id, &circuit, ranks, true);
        }
    }

    group.finish();
}

/// One event of `channel` after every gate, on each of its targets.
fn per_target_noise(circuit: &Circuit, channel: &NoiseChannel) -> NoiseModel {
    let after_gate = circuit
        .instructions
        .iter()
        .map(|instr| match instr {
            Instruction::Gate { targets, .. } => targets
                .iter()
                .map(|&q| NoiseEvent {
                    channel: channel.clone(),
                    qubits: [q].into_iter().collect(),
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    NoiseModel {
        after_gate,
        readout: Vec::new(),
    }
}

/// Lockstep noisy trajectories of a measured two-layer cyclic wall at two and
/// four ranks against the noiseless floor.
fn bench_noisy_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/noisy_shots");
    configure_group(&mut group);

    const SHOTS: usize = 16;
    let real = |re: f64| Complex64::new(re, 0.0);
    let gamma = 0.01_f64;
    let keep = (1.0 - gamma).sqrt();
    let (diag, off, s) = (0.5 * (1.0 + keep), 0.5 * (1.0 - keep), 0.5 * gamma.sqrt());
    let channels: [(&str, Option<NoiseChannel>); 4] = [
        ("noiseless", None),
        ("depolarizing", Some(NoiseChannel::Depolarizing { p: 0.01 })),
        ("damping", Some(NoiseChannel::AmplitudeDamping { gamma })),
        (
            "kraus_1q",
            Some(NoiseChannel::Custom {
                kraus: vec![
                    [[real(diag), real(off)], [real(off), real(diag)]],
                    [[real(s), real(-s)], [real(s), real(-s)]],
                ],
            }),
        ),
    ];

    for &n in sizes(&[12], &[16]) {
        let mut circuit = Circuit::new(n, n);
        circuit.instructions = cyclic_wall(n, 2, SEED).instructions;
        circuit.measure_all();
        for (name, channel) in &channels {
            let noise = channel.as_ref().map(|ch| per_target_noise(&circuit, ch));
            for ranks in [2usize, 4] {
                let id = BenchmarkId::new(format!("{name}/{n}"), format!("{ranks}ranks"));
                group.bench_with_input(id, &circuit, |b, circ| {
                    b.iter(|| {
                        let shots = run_ranks(ranks, |ctx| {
                            let mut builder = simulate(circ).distributed(ctx).seed(SEED);
                            if let Some(model) = noise.as_ref() {
                                builder = builder.noise(model);
                            }
                            builder.shots(SHOTS).unwrap()
                        });
                        std::hint::black_box(shots);
                    });
                });
            }
        }
    }

    group.finish();
}

/// Multi-term Hamiltonian Pauli expectation evaluation across four ranks:
/// 32 terms spanning local Z/X/Y and all three non-zero partner ranks.
fn bench_pauli_expectations(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/pauli_expectations");
    configure_group(&mut group);

    for &n in sizes(&[14], &[18, 20]) {
        let circuit = cyclic_wall(n, 2, SEED);
        let top = n - 1;
        let hi = n - 2;
        let mut observables = Vec::with_capacity(32);
        for q in 0..8 {
            let l = q % (n - 2);
            observables.push(vec![PauliTerm::z(l), PauliTerm::z(top)]);
            observables.push(vec![PauliTerm::x(l), PauliTerm::x(hi)]);
            observables.push(vec![PauliTerm::y(l), PauliTerm::x(top)]);
            observables.push(vec![PauliTerm::x(l), PauliTerm::y(hi), PauliTerm::x(top)]);
        }
        let id = BenchmarkId::new("32terms_4ranks", n);
        group.bench_with_input(id, &circuit, |b, circ| {
            b.iter(|| {
                let vals = run_ranks(4, |ctx| {
                    let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
                    backend
                        .init(circ.num_qubits, circ.num_classical_bits)
                        .unwrap();
                    backend.apply_instructions(&circ.instructions).unwrap();
                    backend.pauli_expectations(&observables).unwrap()
                });
                std::hint::black_box(vals);
            });
        });
    }

    group.finish();
}

/// Operator variance of a 16-term non-commuting Hamiltonian across four ranks,
/// measuring single-pass distributed operator moments against re-running `H^2`.
fn bench_observable_variance(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/observable_variance");
    configure_group(&mut group);

    for &n in sizes(&[14], &[16, 18]) {
        let circuit = cyclic_wall(n, 2, SEED);
        let top = n - 1;
        let hi = n - 2;
        let mut terms = Vec::with_capacity(16);
        for q in 0..4 {
            let l = q % (n - 2);
            let w = 0.25 + 0.1 * q as f64;
            terms.push((w, vec![PauliTerm::z(l), PauliTerm::z(top)]));
            terms.push((-w, vec![PauliTerm::x(l), PauliTerm::x(hi)]));
            terms.push((0.5 * w, vec![PauliTerm::y(l), PauliTerm::x(top)]));
            terms.push((0.3 * w, vec![PauliTerm::x(hi), PauliTerm::y(top)]));
        }
        let obs = PauliObservable::from_terms(terms).unwrap();
        let id = BenchmarkId::new("16terms_4ranks", n);
        group.bench_with_input(id, &circuit, |b, circ| {
            b.iter(|| {
                let vars = run_ranks(4, |ctx| {
                    simulate(circ)
                        .distributed(ctx)
                        .seed(SEED)
                        .observable_variance(&obs)
                        .unwrap()
                        .variance
                });
                std::hint::black_box(vars);
            });
        });
    }

    group.finish();
}

/// Distributed adjoint backpropagation on a 2-layer cyclic ansatz across four
/// ranks against a 16-term non-commuting Hamiltonian.
fn bench_adjoint_gradient(c: &mut Criterion) {
    let mut group = c.benchmark_group("distributed/adjoint_gradient");
    configure_group(&mut group);

    for &n in sizes(&[12], &[14, 16]) {
        let circuit = cyclic_wall(n, 2, SEED);
        let params = Parameters::all_rotations(&circuit);
        let top = n - 1;
        let hi = n - 2;
        let mut terms = Vec::with_capacity(16);
        for q in 0..4 {
            let l = q % (n - 2);
            let w = 0.25 + 0.1 * q as f64;
            terms.push((w, vec![PauliTerm::z(l), PauliTerm::z(top)]));
            terms.push((-w, vec![PauliTerm::x(l), PauliTerm::x(hi)]));
            terms.push((0.5 * w, vec![PauliTerm::y(l), PauliTerm::x(top)]));
            terms.push((0.3 * w, vec![PauliTerm::x(hi), PauliTerm::y(top)]));
        }
        let obs = PauliObservable::from_terms(terms).unwrap();
        let id = BenchmarkId::new("cyclic2_4ranks", n);
        group.bench_with_input(id, &circuit, |b, circ| {
            b.iter(|| {
                let grads = run_ranks(4, |ctx| {
                    simulate(circ)
                        .distributed(ctx)
                        .seed(SEED)
                        .expectation_gradient(&obs, &params)
                        .unwrap()
                        .gradient
                });
                std::hint::black_box(grads);
            });
        });
    }

    group.finish();
}

/// GPU-backed distributed shards on a 4-layer cyclic wall across two loopback
/// ranks, exercising GPU tiled local windows plus double-buffered overlapped
/// relabel exchanges.
#[cfg(feature = "gpu")]
fn bench_gpu_shards(c: &mut Criterion) {
    if !prism_q::gpu::GpuContext::is_available() {
        return;
    }
    let gpu = prism_q::gpu::GpuContext::new(0).unwrap();
    let mut group = c.benchmark_group("distributed/gpu_shards");
    configure_group(&mut group);

    for &n in sizes(&[16], &[22, 23]) {
        let circuit = cyclic_wall(n, 4, SEED);
        let id = BenchmarkId::new("cyclic4_2ranks", n);
        group.bench_with_input(id, &circuit, |b, circ| {
            b.iter(|| {
                let probs = run_ranks(2, |ctx| {
                    let mut backend =
                        DistributedStatevectorBackend::new(ctx, SEED).with_gpu(gpu.clone());
                    backend.set_relabel(true);
                    backend
                        .init(circ.num_qubits, circ.num_classical_bits)
                        .unwrap();
                    backend.apply_instructions(&circ.instructions).unwrap();
                    backend.qubit_probability(0).unwrap()
                });
                std::hint::black_box(probs);
            });
        });
    }

    group.finish();
}

#[cfg(not(feature = "gpu"))]
fn bench_gpu_shards(_c: &mut Criterion) {}

criterion_group! {
    name = benches;
    config = common::criterion_config();
    targets =
        bench_steady_state_batched,
        bench_boundary_swap_direct,
        bench_global_1q_wall,
        bench_controlled_star_direct,
        bench_fused_2q_two_global,
        bench_sample_indices,
        bench_cyclic_wall,
        bench_noisy_shots,
        bench_pauli_expectations,
        bench_observable_variance,
        bench_adjoint_gradient,
        bench_gpu_shards
}
criterion_main!(benches);
