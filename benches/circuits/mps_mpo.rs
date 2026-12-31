use super::common::fixtures::{
    dense_entanglement_circuit, mps_measured_brickwork_circuit, product_observables,
    u1_xxz_brickwork_circuit,
};
use super::common::{
    SEED, bench_run, bench_run_sweep, configure_group, configure_group_at, ising_hamiltonian,
    mid_measure_circuit, run_shots_with, run_shots_with_noise, with_terminal_measurements,
};
use super::{SAMPLING_QUBITS, SAMPLING_SHOTS};
use criterion::{BenchmarkId, Criterion, SamplingMode};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, MpsBackend, PauliTerm, TrotterOrder, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

fn mps_adjacent_phase_circuit(n_qubits: usize, rounds: usize) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, 0);

    for q in 0..n_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }

    for _ in 0..rounds {
        for q in 0..n_qubits {
            circuit.add_gate(Gate::Ry(0.17 + q as f64 * 0.003), &[q]);
        }
        for q in (0..n_qubits.saturating_sub(1)).step_by(2) {
            circuit.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_8), &[q, q + 1]);
        }
    }

    circuit
}

fn mps_long_range_phase_circuit(n_qubits: usize, rounds: usize) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, 0);

    for q in 0..n_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }

    for _ in 0..rounds {
        for q in 0..n_qubits {
            circuit.add_gate(Gate::Ry(0.17 + q as f64 * 0.003), &[q]);
        }
        for q in 0..(n_qubits / 2) {
            let partner = n_qubits - 1 - q;
            circuit.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_8), &[q, partner]);
        }
    }

    circuit
}

fn run_mps_apply_only(circuit: &Circuit, max_bond_dim: usize) {
    let mut backend = MpsBackend::new(SEED, max_bond_dim);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    black_box(backend.classical_results());
}

fn run_mps_apply_only_with_epsilon(circuit: &Circuit, max_bond_dim: usize, epsilon: f64) {
    let mut backend = MpsBackend::new(SEED, max_bond_dim);
    backend.set_svd_epsilon(epsilon);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    black_box(backend.classical_results());
}

// ---- MPS backend ----

fn bench_mps_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/random_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::Mps { max_bond_dim: 64 },
            &circuit,
            42,
        );
    }

    // Bond 256 is the Auto-dispatch and Python default. This family peaks at
    // bond 4, far below either cap, so the row does the same work as the 64-cap
    // row and guards against the cap entering the cost path.
    let circuit = circuits::random_circuit(20, 10, SEED);
    bench_run(
        &mut group,
        BenchmarkId::new("b256", 20),
        BackendKind::Mps { max_bond_dim: 256 },
        &circuit,
        42,
    );
    group.finish();
}

fn bench_mps_noisy_trajectory(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/noisy_trajectory");
    configure_group(&mut group);

    for &(n, depth, shots) in &[(12usize, 8usize, 4usize), (16, 10, 1), (24, 10, 1)] {
        let circuit = with_terminal_measurements(circuits::brickwork_circuit(n, depth, SEED));
        for (name, noise) in [
            (
                "amplitude_damping_b16",
                prism_q::NoiseModel::with_amplitude_damping(&circuit, 0.01),
            ),
            (
                "depolarizing_b16",
                prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01),
            ),
        ] {
            group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        run_shots_with_noise(
                            BackendKind::Mps { max_bond_dim: 16 },
                            circ,
                            &noise,
                            shots,
                            SEED,
                        )
                        .unwrap(),
                    )
                });
            });
        }
    }

    let hea = with_terminal_measurements(circuits::hardware_efficient_ansatz(20, 10, SEED));
    for (name, p) in [
        ("depolarizing_hea_b64_p01", 0.01_f64),
        ("depolarizing_hea_b64_p05", 0.05_f64),
    ] {
        let noise = prism_q::NoiseBuilder::new()
            .after_gates(
                prism_q::GateFilter::all().arity(1),
                prism_q::NoiseChannel::Depolarizing { p },
            )
            .after_gates_joint(
                prism_q::GateFilter::all().arity(2),
                prism_q::NoiseChannel::TwoQubitDepolarizing { p },
            )
            .build(&hea)
            .unwrap();
        group.bench_with_input(BenchmarkId::new(name, 20), &hea, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with_noise(
                        BackendKind::Mps { max_bond_dim: 64 },
                        circ,
                        &noise,
                        8,
                        SEED,
                    )
                    .unwrap(),
                )
            });
        });
    }
    group.finish();
}

fn bench_mps_linear_chain(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("mps/linear_chain_d10"),
        &[4, 8, 16, 32, 64],
        BackendKind::Mps { max_bond_dim: 64 },
        42,
        |n| dense_entanglement_circuit(n, 10),
    );
}

fn bench_mps_hotspots(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/hotspots");
    configure_group(&mut group);

    for &n in &[16, 32] {
        let adjacent = mps_adjacent_phase_circuit(n, 4);
        group.bench_with_input(
            BenchmarkId::new("adjacent_cp_r4", n),
            &adjacent,
            |b, circ| {
                b.iter(|| run_mps_apply_only(circ, 64));
            },
        );

        let long_range = mps_long_range_phase_circuit(n, 4);
        group.bench_with_input(
            BenchmarkId::new("long_range_cp_r4", n),
            &long_range,
            |b, circ| {
                b.iter(|| run_mps_apply_only(circ, 64));
            },
        );
    }

    let meas_reset = mid_measure_circuit(32, 3);
    group.bench_function("measure_reset_32q_r3", |b| {
        b.iter(|| run_mps_apply_only(&meas_reset, 64));
    });

    // The same shape at bond: the row above peaks at bond one, so it cannot
    // reach the walk a measurement leaves behind. Shape pinned in
    // `tests/integration/bench_fixture_routing.rs`.
    let meas_brickwork = mps_measured_brickwork_circuit(16, 3, SEED);
    group.bench_function("measure_brickwork_16q_r3", |b| {
        b.iter(|| run_mps_apply_only(&meas_brickwork, 64));
    });

    // Routed long-range pairs sit adjacent after the SWAPs and peak at bond 2,
    // so this row matches the 64-cap row and guards the routing path against
    // cap-dependent cost at the bond 256 default.
    let long_range_256 = mps_long_range_phase_circuit(32, 4);
    group.bench_with_input(
        BenchmarkId::new("long_range_cp_r4_b256", 32),
        &long_range_256,
        |b, circ| {
            b.iter(|| run_mps_apply_only(circ, 256));
        },
    );

    group.finish();
}

// The chi ladder: the one MPS group whose bond growth reaches the caps
// (uncapped peaks 512 at 18q and 1024 at 20q against corpus peaks of 4
// elsewhere), so these rows price the cap itself rather than allocation
// and traversal. Shape pinned in `tests/integration/bench_fixture_routing.rs`.
fn bench_mps_brickwork(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/brickwork_d24");
    configure_group(&mut group);

    for &n in &[18, 20] {
        let circuit = circuits::brickwork_circuit(n, 24, SEED);
        for &cap in &[32usize, 64, 256] {
            group.bench_with_input(
                BenchmarkId::new(format!("b{cap}"), n),
                &circuit,
                |b, circ| {
                    b.iter(|| run_mps_apply_only(circ, cap));
                },
            );
        }
    }

    // Epsilon companion to the b256 rung: the raised threshold cuts the
    // low-weight Schmidt tail before the cap discards real weight.
    let circuit = circuits::brickwork_circuit(18, 24, SEED);
    group.bench_with_input(BenchmarkId::new("b256_e3", 18), &circuit, |b, circ| {
        b.iter(|| run_mps_apply_only_with_epsilon(circ, 256, 1e-3));
    });

    // The two-site update at bond on its own: at 12 qubits the peak bond stays
    // under both the cap and the rank at which a threshold cut takes the
    // orthogonality center, so no cut truncates or walks. Shape pinned in
    // `tests/integration/bench_fixture_routing.rs`.
    let circuit = circuits::brickwork_circuit(12, 24, SEED);
    group.bench_with_input(BenchmarkId::new("b256", 12), &circuit, |b, circ| {
        b.iter(|| run_mps_apply_only(circ, 256));
    });

    group.finish();
}

fn bench_mps_lowent(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/lowent");
    configure_group_at(&mut group, 10);
    group.sampling_mode(SamplingMode::Flat);

    for &(n, depth, cap) in &[(100usize, 12usize, 64usize), (100, 16, 64), (500, 12, 64)] {
        let circuit = circuits::brickwork_circuit(n, depth, SEED);
        group.bench_with_input(
            BenchmarkId::new(format!("d{depth}_b{cap}"), n),
            &circuit,
            |b, circ| {
                b.iter(|| run_mps_apply_only(circ, cap));
            },
        );
    }

    group.finish();
}

fn bench_mps_rdm(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/rdm");
    configure_group(&mut group);

    let n = 16;
    let circuit = circuits::brickwork_circuit(n, 16, SEED);
    let mut backend = MpsBackend::new(SEED, 64);
    backend.init(n, 0).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();

    // Non-center site 1q RDM (center sits at 0, site 8 triggers full left env + site contraction).
    group.bench_function("site_1q_b64/16", |b| {
        b.iter(|| black_box(backend.reduced_density_matrix_1q(n / 2).unwrap()));
    });

    // Multi-site gapped 2q and 3q RDM through `reduced_density_sites`.
    group.bench_function("sites_2q_gap_b64/16", |b| {
        b.iter(|| black_box(backend.reduced_density_matrix(&[5, 8]).unwrap()));
    });
    group.bench_function("sites_3q_gap_b64/16", |b| {
        b.iter(|| black_box(backend.reduced_density_matrix(&[5, 7, 9]).unwrap()));
    });

    group.finish();
}

// Fidelity between two chains in one site order: the cross environment plus both
// norms, each a full sweep over the chain.
fn bench_mps_overlap(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/overlap");
    configure_group(&mut group);

    // The U(1) and Fermi-Hubbard chains are mostly exact zeros, which the dense rows
    // never hold. The mixed row has a sparse chain on one side only.
    // Only the bond 128 sites are large enough for faer to use several threads.
    type Family = (fn(usize, usize, u64) -> Circuit, usize);
    let dense: Family = (circuits::brickwork_circuit, 16);
    let u1: Family = (u1_xxz_brickwork_circuit, 16);
    let hubbard: Family = (multisym_fermi_hubbard_circuit, 8);
    let rows = [
        ("fidelity_b16", dense, dense, 32, 16),
        ("fidelity_b64", dense, dense, 32, 64),
        ("fidelity_b128", dense, dense, 20, 128),
        ("fidelity_u1_b8", u1, u1, 32, 8),
        ("fidelity_u1_b32", u1, u1, 32, 32),
        ("fidelity_u1_b64", u1, u1, 32, 64),
        ("fidelity_hubbard_b32", hubbard, hubbard, 32, 32),
        ("fidelity_hubbard_dense_b32", hubbard, dense, 32, 32),
    ];
    for (label, left, right, n, bond) in rows {
        let chain = |(circuit, layers): Family, seed: u64| {
            let mut backend = MpsBackend::new(SEED, bond);
            backend.init(n, 0).unwrap();
            backend
                .apply_instructions(&circuit(n, layers, seed).instructions)
                .unwrap();
            backend
        };
        let (left, right) = (chain(left, SEED), chain(right, SEED + 1));
        group.bench_function(BenchmarkId::new(label, n), |b| {
            b.iter(|| black_box(left.overlap_sq(&right).unwrap()));
        });
    }

    group.finish();
}

// The routed family: per-layer random matchings keep the entangling gates
// non-adjacent at real bond, so this row prices SWAP routing where the
// other MPS rows cannot reach it. Shape pinned in
// `tests/integration/bench_fixture_routing.rs`.
fn bench_mps_matched(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/matched_d12");
    configure_group(&mut group);

    let circuit = circuits::matched_brickwork_circuit(16, 12, SEED);
    group.bench_with_input(BenchmarkId::new("b64", 16), &circuit, |b, circ| {
        b.iter(|| run_mps_apply_only(circ, 64));
    });

    group.finish();
}

fn bench_mps_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/sampling");
    configure_group(&mut group);

    for &n in &SAMPLING_QUBITS {
        let circuit = with_terminal_measurements(dense_entanglement_circuit(n, 4));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(
                        BackendKind::Mps { max_bond_dim: 32 },
                        circ,
                        SAMPLING_SHOTS,
                        SEED,
                    )
                    .unwrap(),
                )
            });
        });
    }

    group.finish();
}

fn bench_mps_sampling_lowent(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/sampling_lowent");
    configure_group_at(&mut group, 10);
    group.sampling_mode(SamplingMode::Flat);

    for &(n, depth, cap, shot_list) in &[
        (100usize, 8usize, 64usize, &[100usize, 1_000, 10_000][..]),
        (500usize, 8usize, 64usize, &[100usize, 1_000][..]),
    ] {
        let circuit = circuits::brickwork_circuit(n, depth, SEED);
        let mut prepared = MpsBackend::new(SEED, cap);
        prepared.init(n, 0).unwrap();
        prepared.apply_instructions(&circuit.instructions).unwrap();
        for &shots in shot_list {
            group.bench_function(
                BenchmarkId::new(format!("n{n}_d{depth}_b{cap}"), shots),
                |b| {
                    b.iter(|| black_box(prepared.sample_basis_states(shots, SEED).unwrap()));
                },
            );
        }
    }

    let u1_circ = u1_xxz_brickwork_circuit(32, 10, SEED);
    let mut u1_prepared = MpsBackend::new(SEED, 128);
    u1_prepared.init(32, 0).unwrap();
    u1_prepared
        .apply_instructions(&u1_circ.instructions)
        .unwrap();
    for &shots in &[1_000usize, 10_000] {
        group.bench_function(BenchmarkId::new("u1_xxz_32q_b128", shots), |b| {
            b.iter(|| black_box(u1_prepared.sample_basis_states(shots, SEED).unwrap()));
        });
    }

    group.finish();
}

fn bench_mpo_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mpo/sampling");
    configure_group_at(&mut group, 10);
    group.sampling_mode(SamplingMode::Flat);

    for &(n, bond, shot_list) in &[
        (12usize, 32usize, &[1_000usize, 10_000][..]),
        (20usize, 32usize, &[1_000usize][..]),
    ] {
        let circuit = circuits::brickwork_circuit(n, 8, SEED);
        let noise = mpo_noisy_brickwork_model(&circuit);
        let mut prepared = prism_q::MpoBackend::new(SEED, bond);
        prepared.evolve_with_noise(&circuit, Some(&noise)).unwrap();
        for &shots in shot_list {
            group.bench_function(BenchmarkId::new(format!("n{n}_b{bond}"), shots), |b| {
                b.iter(|| black_box(prepared.sample_basis_states(shots, SEED).unwrap()));
            });
        }
    }

    group.finish();
}

// Diagnostic row: the chain is built once, so the row prices one SVD of the
// center site at the middle cut, the walk having settled there on the first
// call.
fn bench_mps_entropy(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/entropy");
    configure_group(&mut group);

    let n = 18;
    let circuit = circuits::brickwork_circuit(n, 24, SEED);
    let mut backend = MpsBackend::new(SEED, 64);
    backend.init(n, 0).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    let subsystem: Vec<usize> = (0..n / 2).collect();
    group.bench_function("brickwork_d24_18", |b| {
        b.iter(|| black_box(backend.entanglement_entropy(&subsystem).unwrap()));
    });

    group.finish();
}

// Observables at real bond: twelve brickwork layers cross every cut six times,
// so the cuts with six sites either side of the 64-qubit chain can reach bond
// 64, the cap, and the environment sweeps run there. The marginals row prices
// the whole terminal; the Pauli row builds the chain once and prices the sweeps
// alone, over the `product/expectation/pauli` observables. Shape pinned in
// `tests/integration/bench_fixture_routing.rs`.
fn bench_mps_observables(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/observables");
    configure_group(&mut group);

    let n = 64;
    let circuit = circuits::brickwork_circuit(n, 12, SEED);
    group.bench_with_input(BenchmarkId::new("marginals_b64", n), &circuit, |b, circ| {
        b.iter(|| {
            black_box(
                sim::simulate(circ)
                    .backend(BackendKind::Mps { max_bond_dim: 64 })
                    .seed(42)
                    .marginals()
                    .unwrap(),
            )
        });
    });

    let mut backend = MpsBackend::new(SEED, 64);
    backend.init(n, 0).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    let observables = product_observables(n);
    group.bench_function(BenchmarkId::new("pauli_b64", n), |b| {
        b.iter(|| black_box(backend.pauli_expectations(&observables).unwrap()));
    });

    group.finish();
}

fn mpo_noisy_brickwork_model(circuit: &Circuit) -> prism_q::NoiseModel {
    prism_q::NoiseBuilder::new()
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::Depolarizing { p: 0.01 },
        )
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::AmplitudeDamping { gamma: 0.01 },
        )
        .build(circuit)
        .unwrap()
}

fn bench_noisy_expectation(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    id: BenchmarkId,
    kind: BackendKind,
    circuit: &Circuit,
    noise: &prism_q::NoiseModel,
    obs: &[Vec<PauliTerm>],
) {
    group.bench_function(id, |b| {
        b.iter(|| {
            black_box(
                sim::simulate(circuit)
                    .backend(kind.clone())
                    .noise(noise)
                    .seed(SEED)
                    .expectation_values(obs)
                    .unwrap(),
            )
        });
    });
}

fn bench_mpo_brickwork(c: &mut Criterion) {
    let mut group = c.benchmark_group("mpo/brickwork_noisy");
    configure_group(&mut group);

    for &n in &[12usize, 20, 32] {
        let circuit = circuits::brickwork_circuit(n, 10, SEED);
        let noise = mpo_noisy_brickwork_model(&circuit);
        let obs = [vec![PauliTerm::z(n / 2)]];
        for &bond in &[16usize, 32, 64] {
            bench_noisy_expectation(
                &mut group,
                BenchmarkId::new(format!("b{bond}"), n),
                BackendKind::Mpo { max_bond_dim: bond },
                &circuit,
                &noise,
                &obs,
            );
        }
    }

    group.finish();
}

fn bench_mpo_tfim_damping(c: &mut Criterion) {
    let mut group = c.benchmark_group("mpo/tfim_damping");
    configure_group(&mut group);

    for &n in &[16usize, 32] {
        let mut circuit = Circuit::new(n, 0);
        circuit.add_trotter(&ising_hamiltonian(n), 0.1, 4, TrotterOrder::First);
        let noise = prism_q::NoiseBuilder::new()
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::AmplitudeDamping { gamma: 0.02 },
            )
            .build(&circuit)
            .unwrap();
        let obs = [vec![PauliTerm::z(n / 2)]];
        for &bond in &[32usize, 64] {
            bench_noisy_expectation(
                &mut group,
                BenchmarkId::new(format!("b{bond}"), n),
                BackendKind::Mpo { max_bond_dim: bond },
                &circuit,
                &noise,
                &obs,
            );
        }
    }

    group.finish();
}

fn bench_mpo_vs_dm(c: &mut Criterion) {
    let mut group = c.benchmark_group("mpo/vs_dm_12q");
    configure_group(&mut group);

    let circuit = circuits::brickwork_circuit(12, 10, SEED);
    let noise = mpo_noisy_brickwork_model(&circuit);
    let obs = [vec![PauliTerm::z(6)]];
    for (label, kind) in [
        ("mpo_b32", BackendKind::Mpo { max_bond_dim: 32 }),
        ("density_matrix", BackendKind::DensityMatrix),
    ] {
        bench_noisy_expectation(
            &mut group,
            BenchmarkId::from_parameter(label),
            kind,
            &circuit,
            &noise,
            &obs,
        );
    }

    group.finish();
}

fn bench_mitm_mps_spd(c: &mut Criterion) {
    let mut group = c.benchmark_group("mitm/mps_spd");
    configure_group(&mut group);

    let n = 30usize;
    let mut ising = Circuit::new(n, 0);
    ising.add_trotter(&ising_hamiltonian(n), 0.35, 8, TrotterOrder::First);
    let obs = [PauliTerm::z(n / 2)];
    let opts = prism_q::engines::unified_pauli::MitmOptions {
        mps_max_bond_dim: 128,
        spd_truncation: prism_q::SpdTruncation::Budget { max_terms: 16_384 },
        ..Default::default()
    };

    group.bench_function(BenchmarkId::new("tfim_30q_s8", "mitm_online"), |b| {
        b.iter(|| {
            let res = prism_q::engines::unified_pauli::run_mitm_observable(
                black_box(&ising),
                black_box(&obs),
                opts,
            )
            .unwrap();
            black_box(res.value)
        });
    });

    group.bench_function(BenchmarkId::new("tfim_30q_s8", "mps_b256"), |b| {
        b.iter(|| {
            let mut mps = MpsBackend::new(SEED, 256);
            mps.init(n, 0).unwrap();
            mps.apply_instructions(&ising.instructions).unwrap();
            let list = [obs.to_vec()];
            black_box(mps.pauli_expectations(&list).unwrap()[0])
        });
    });

    group.finish();
}

fn bench_mps_u1_xxz(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/u1_xxz");
    configure_group_at(&mut group, 10);
    group.sampling_mode(SamplingMode::Flat);

    for &(n, layers, cap) in &[
        (32usize, 12usize, 128usize),
        (32, 14, 256),
        (64, 12, 128),
        (64, 12, 256),
    ] {
        let circuit = u1_xxz_brickwork_circuit(n, layers, SEED);
        group.bench_with_input(
            BenchmarkId::new(format!("b{cap}"), n),
            &circuit,
            |b, circ| {
                b.iter(|| run_mps_apply_only(circ, cap));
            },
        );
    }

    group.finish();
}

fn multisym_fermi_hubbard_circuit(n_qubits: usize, steps: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let sites = n_qubits / 2;
    for s in 0..sites {
        let q = if s.is_multiple_of(2) {
            2 * s
        } else {
            2 * s + 1
        };
        circuit.add_gate(Gate::X, &[q]);
    }
    let dt = 0.25;
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let fswap = [
        [one, zero, zero, zero],
        [zero, zero, one, zero],
        [zero, one, zero, zero],
        [zero, zero, zero, Complex64::new(-1.0, 0.0)],
    ];
    let hop = |t: f64| {
        let diag = Complex64::new((dt * t).cos(), 0.0);
        let off = Complex64::new(0.0, -(dt * t).sin());
        [
            [one, zero, zero, zero],
            [zero, diag, off, zero],
            [zero, off, diag, zero],
            [zero, zero, zero, one],
        ]
    };
    for _ in 0..steps {
        for s in 0..sites {
            let u = 0.6 + 0.5 * rng.random::<f64>();
            circuit.add_gate(Gate::Rzz(dt * u), &[2 * s, 2 * s + 1]);
        }
        for parity in 0..2 {
            for s in (parity..sites - 1).step_by(2) {
                let q0 = 2 * s;
                let t_up = 0.7 + 0.4 * rng.random::<f64>();
                let t_dn = 0.7 + 0.4 * rng.random::<f64>();
                circuit.add_gate(Gate::Fused2q(Box::new(fswap)), &[q0 + 1, q0 + 2]);
                circuit.add_gate(Gate::Fused2q(Box::new(hop(t_up))), &[q0, q0 + 1]);
                circuit.add_gate(Gate::Fused2q(Box::new(hop(t_dn))), &[q0 + 2, q0 + 3]);
                circuit.add_gate(Gate::Fused2q(Box::new(fswap)), &[q0 + 1, q0 + 2]);
            }
        }
        for q in 0..n_qubits {
            let mu = (rng.random::<f64>() - 0.5) * dt;
            circuit.add_gate(Gate::Rz(mu), &[q]);
        }
    }
    circuit
}

fn multisym_tfim_plus_circuit(n_qubits: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    for q in 0..n_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }
    let dt = 0.25;
    for layer in 0..layers {
        let start = layer % 2;
        for q in (start..n_qubits.saturating_sub(1)).step_by(2) {
            let j = 0.8 + 0.4 * rng.random::<f64>();
            circuit.add_gate(Gate::Rzz(2.0 * dt * j), &[q, q + 1]);
        }
        for q in 0..n_qubits {
            let h = 0.6 + 0.4 * rng.random::<f64>();
            circuit.add_gate(Gate::Rx(2.0 * dt * h), &[q]);
        }
    }
    circuit
}

fn multisym_kitaev_circuit(n_qubits: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    for q in (1..n_qubits).step_by(2) {
        circuit.add_gate(Gate::X, &[q]);
    }
    let dt = 0.35;
    let zero = Complex64::new(0.0, 0.0);
    for layer in 0..layers {
        let start = layer % 2;
        for q in (start..n_qubits.saturating_sub(1)).step_by(2) {
            let jx = 0.8 + 0.4 * rng.random::<f64>();
            let jy = -0.5 - 0.3 * rng.random::<f64>();
            let jz = 0.3 + 0.4 * rng.random::<f64>();
            let e_zz = Complex64::from_polar(1.0, -dt * jz);
            let e_opp = Complex64::from_polar(1.0, dt * jz);
            let a = e_zz * Complex64::new((dt * (jx - jy)).cos(), 0.0);
            let b = e_zz * Complex64::new(0.0, -(dt * (jx - jy)).sin());
            let c = e_opp * Complex64::new((dt * (jx + jy)).cos(), 0.0);
            let d = e_opp * Complex64::new(0.0, -(dt * (jx + jy)).sin());
            let mat = [
                [a, zero, zero, b],
                [zero, c, d, zero],
                [zero, d, c, zero],
                [b, zero, zero, a],
            ];
            circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
        }
        for q in 0..n_qubits {
            let hz = (rng.random::<f64>() - 0.5) * dt;
            circuit.add_gate(Gate::Rz(hz), &[q]);
        }
    }
    circuit
}

fn bench_mps_multisym(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/multisym");
    configure_group_at(&mut group, 10);
    group.sampling_mode(SamplingMode::Flat);

    let fh = multisym_fermi_hubbard_circuit(32, 8, SEED);
    group.bench_function("fermi_hubbard_32q_chi256", |b| {
        b.iter(|| run_mps_apply_only(&fh, 256));
    });

    let tfim = multisym_tfim_plus_circuit(64, 12, SEED);
    group.bench_function("tfim_64q_chi128", |b| {
        b.iter(|| run_mps_apply_only(&tfim, 128));
    });

    let kitaev = multisym_kitaev_circuit(32, 12, SEED);
    group.bench_function("kitaev_32q_chi128", |b| {
        b.iter(|| run_mps_apply_only(&kitaev, 128));
    });

    group.finish();
}

fn permute_1d_brickwork(n: usize, depth: usize, seed: u64) -> (Circuit, Circuit) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut native = Circuit::new(n, 0);
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let mut shuffled = Circuit::new(n, 0);
    for layer in 0..depth {
        for (q, &pq) in perm.iter().enumerate() {
            let a = rng.random_range(0.1..2.5);
            let b = rng.random_range(0.1..2.5);
            native.add_gate(Gate::Ry(a), &[q]);
            native.add_gate(Gate::Rz(b), &[q]);
            shuffled.add_gate(Gate::Ry(a), &[pq]);
            shuffled.add_gate(Gate::Rz(b), &[pq]);
        }
        let mut q = layer % 2;
        while q + 1 < n {
            native.add_gate(Gate::Cx, &[q, q + 1]);
            shuffled.add_gate(Gate::Cx, &[perm[q], perm[q + 1]]);
            q += 2;
        }
    }
    (native, shuffled)
}

fn bench_mps_mpo_1d_reorder(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/1d_reorder");
    configure_group_at(&mut group, 10);
    group.sampling_mode(SamplingMode::Flat);

    let (native24, shuffled24) = permute_1d_brickwork(24, 16, SEED);
    group.bench_function("shuffled_brickwork_24q_chi64", |b| {
        b.iter(|| run_mps_apply_only(&shuffled24, 64));
    });
    group.bench_function("native_brickwork_24q_chi64", |b| {
        b.iter(|| run_mps_apply_only(&native24, 64));
    });
    group.finish();

    let mut mpo_group = c.benchmark_group("mpo/1d_reorder");
    configure_group_at(&mut mpo_group, 10);
    mpo_group.sampling_mode(SamplingMode::Flat);
    let (_, shuffled12) = permute_1d_brickwork(12, 8, SEED);
    let nm12 = prism_q::sim::noise::NoiseModel::uniform_depolarizing(&shuffled12, 0.02);
    let obs = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(6)]];
    mpo_group.bench_function("shuffled_brickwork_12q_chi32", |b| {
        b.iter(|| {
            black_box(
                sim::simulate(&shuffled12)
                    .backend(BackendKind::Mpo { max_bond_dim: 32 })
                    .noise(&nm12)
                    .seed(42)
                    .expectation_values(&obs)
                    .unwrap(),
            )
        });
    });
    mpo_group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_mps_scaling(c);
    bench_mps_noisy_trajectory(c);
    bench_mps_linear_chain(c);
    bench_mps_hotspots(c);
    bench_mps_brickwork(c);
    bench_mps_lowent(c);
    bench_mps_rdm(c);
    bench_mps_overlap(c);
    bench_mps_u1_xxz(c);
    bench_mps_multisym(c);
    bench_mps_matched(c);
    bench_mps_sampling(c);
    bench_mps_sampling_lowent(c);
    bench_mpo_sampling(c);
    bench_mps_entropy(c);
    bench_mps_observables(c);
    bench_mpo_brickwork(c);
    bench_mpo_tfim_damping(c);
    bench_mpo_vs_dm(c);
    bench_mitm_mps_spd(c);
    bench_mps_mpo_1d_reorder(c);
}
