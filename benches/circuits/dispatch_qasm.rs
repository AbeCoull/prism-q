use super::common::fixtures::{random_clifford_circuit, random_t_insertion_circuit};
use super::common::{
    SEED, bench_run, bench_run_sweep, bench_shots, configure_group, configure_group_timed,
    two_local_z_observables, with_terminal_measurements,
};
use super::sparse_product::random_single_qubit_circuit;
use super::statevector::{qft_like_circuit, real_sv_circuit};
use criterion::{BenchmarkId, Criterion};
use prism_q::circuit::{Circuit, Instruction};
use prism_q::gates::Gate;
use prism_q::{BackendKind, PauliTerm, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;
use std::time::Duration;

/// Brick layers of generic two-qubit blocks, three CX with random rotations
/// between, so an MPS bond grows fourfold per layer at every cut a layer crosses.
fn su4_brickwork_circuit(n_qubits: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let tau = std::f64::consts::TAU;
    for layer in 0..depth {
        for i in (layer % 2..n_qubits - 1).step_by(2) {
            for _ in 0..3 {
                for q in [i, i + 1] {
                    circuit.add_gate(Gate::Ry(rng.random::<f64>() * tau), &[q]);
                    circuit.add_gate(Gate::Rz(rng.random::<f64>() * tau), &[q]);
                }
                circuit.add_gate(Gate::Cx, &[i, i + 1]);
            }
        }
    }
    circuit
}

/// Random-circuit-sampling brick layers: random `Rz Ry Rz` on every qubit, then CX on
/// alternating pairs.
fn rcs_brickwork_circuit(n_qubits: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let tau = std::f64::consts::TAU;
    for layer in 0..depth {
        for q in 0..n_qubits {
            circuit.add_gate(Gate::Rz(rng.random::<f64>() * tau), &[q]);
            circuit.add_gate(Gate::Ry(rng.random::<f64>() * tau), &[q]);
            circuit.add_gate(Gate::Rz(rng.random::<f64>() * tau), &[q]);
        }
        for i in (layer % 2..n_qubits - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[i, i + 1]);
        }
    }
    circuit
}

/// H on every qubit, then each non-identity string of the seeded Jordan-Wigner
/// operator truncated to `t_count` terms, rotated by pi/4 with its coefficient's sign.
fn jordan_wigner_clifford_t_circuit(n: usize, t_count: usize, seed: u64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for (coefficient, factors) in &circuits::jordan_wigner_hamiltonian(n, t_count, seed) {
        if !factors.is_empty() {
            c.add_pauli_rotation(std::f64::consts::FRAC_PI_4.copysign(*coefficient), factors);
        }
    }
    c
}

/// `depth` layers of random single-qubit Cliffords, `t_count` T or Tdg gates
/// spread evenly across the layers, and a CX on a random pairing of all qubits.
fn wide_clifford_t_circuit(n: usize, t_count: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let cliffords = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::X,
        Gate::Y,
        Gate::Z,
    ];
    let shuffle = |order: &mut [usize], rng: &mut ChaCha8Rng| {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.random_range(0..=i));
        }
    };
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(
                cliffords[rng.random_range(0..cliffords.len())].clone(),
                &[q],
            );
        }
        let layer_t = t_count * (layer + 1) / depth - t_count * layer / depth;
        let mut order: Vec<usize> = (0..n).collect();
        shuffle(&mut order, &mut rng);
        for &q in order.iter().take(layer_t) {
            let gate = if rng.random_bool(0.5) {
                Gate::T
            } else {
                Gate::Tdg
            };
            c.add_gate(gate, &[q]);
        }
        shuffle(&mut order, &mut rng);
        for pair in order.as_chunks::<2>().0 {
            c.add_gate(Gate::Cx, &[pair[0], pair[1]]);
        }
    }
    c
}

// ---- Cross-backend comparisons ----

fn bench_compare_clifford(c: &mut Criterion) {
    let mut group = c.benchmark_group("compare/clifford_d10");
    configure_group(&mut group);

    let backends: &[(&str, BackendKind)] = &[
        ("statevector", BackendKind::Statevector),
        ("stabilizer", BackendKind::Stabilizer),
        ("sparse", BackendKind::Sparse),
        ("mps_64", BackendKind::Mps { max_bond_dim: 64 }),
        ("auto", BackendKind::Auto),
    ];

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = random_clifford_circuit(n, 10, SEED);
        for &(name, ref kind) in backends {
            bench_run(
                &mut group,
                BenchmarkId::new(name, n),
                kind.clone(),
                &circuit,
                42,
            );
        }
    }
    group.finish();
}

fn bench_compare_single_qubit(c: &mut Criterion) {
    let mut group = c.benchmark_group("compare/single_qubit_d10");
    configure_group(&mut group);

    let backends: &[(&str, BackendKind)] = &[
        ("statevector", BackendKind::Statevector),
        ("product", BackendKind::ProductState),
        ("auto", BackendKind::Auto),
    ];

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = random_single_qubit_circuit(n, 10, SEED);
        for &(name, ref kind) in backends {
            bench_run(
                &mut group,
                BenchmarkId::new(name, n),
                kind.clone(),
                &circuit,
                42,
            );
        }
    }
    group.finish();
}

// ---- Auto dispatch sweeps ----

/// The expectation terminal under `Auto` at the widths where the scalar tensor
/// route is tried first. `random_d10` is Clifford+T, so the Clifford register takes
/// it ahead of the tensor route; the next two rows take the tensor route, and the last
/// three are the families the bounded dry run rejects, so they carry its overhead on
/// top of the statevector run and gate it.
fn bench_auto_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/expectation");
    configure_group(&mut group);

    let rows: Vec<(&str, Circuit)> = vec![
        ("random_d10/24", circuits::random_circuit(24, 10, SEED)),
        ("qaoa_l3/24", circuits::qaoa_circuit(24, 3, SEED)),
        ("brickwork_d4/20", circuits::brickwork_circuit(20, 4, SEED)),
        ("qft/20", circuits::qft_circuit(20)),
        ("qv_d20/20", circuits::quantum_volume_circuit(20, 20, SEED)),
        (
            "hea_l8/22",
            circuits::hardware_efficient_ansatz(22, 8, SEED),
        ),
    ];
    for (name, circuit) in rows {
        let n = circuit.num_qubits;
        let observables: Vec<Vec<PauliTerm>> = (0..8)
            .map(|k| {
                let a = (k * n / 8) % n;
                let b = (a + n / 3 + 1) % n;
                vec![PauliTerm::z(a), PauliTerm::z(b)]
            })
            .collect();
        group.bench_with_input(BenchmarkId::from_parameter(name), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Auto)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

/// `Auto` expectations above the statevector cap, where MPS is the fallback.
///
/// `su4_brick_d6` drives the MPS bond to 64 while one `Z` has a twelve-qubit
/// cone; `brickwork_d10` plans one `Z` under the MPS estimate, and
/// `brickwork_d10_zz` plans eight two-local terms over it, so its dry run
/// declines; `brickwork_d8_local` holds the bond at 16 along the whole chain
/// while its `Z` and adjacent `ZZ` cones stay local, the MPS run growing with
/// width and the contraction not (`/64` against `/128` brackets the crossover);
/// `hea_l2` and `su4_brick_d4` stay under the MPS cost at which the dry run is
/// worth attempting; `rcs_d4` holds the same observables on four layers, where the
/// contraction stays flat with width and the MPS run does not.
fn bench_auto_expectation_above_cap(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/expectation_above_cap");
    configure_group(&mut group);

    let local = |n: usize| vec![vec![PauliTerm::z(n / 2)]];
    let two_local = two_local_z_observables;
    let z_and_adjacent_zz = |n: usize| -> Vec<Vec<PauliTerm>> {
        let singles = (0..4).map(|k| vec![PauliTerm::z(k * n / 4 + n / 8)]);
        let pairs = (0..4).map(|k| {
            let a = k * n / 4 + n / 16 + k;
            vec![PauliTerm::z(a), PauliTerm::z(a + 1)]
        });
        singles.chain(pairs).collect()
    };
    let rows: Vec<(&str, Circuit, Vec<Vec<PauliTerm>>)> = vec![
        (
            "su4_brick_d6/64",
            su4_brickwork_circuit(64, 6, SEED),
            local(64),
        ),
        (
            "brickwork_d10/48",
            circuits::brickwork_circuit(48, 10, SEED),
            local(48),
        ),
        (
            "hea_l2/64",
            circuits::hardware_efficient_ansatz(64, 2, SEED),
            two_local(64),
        ),
        (
            "su4_brick_d4/64",
            su4_brickwork_circuit(64, 4, SEED),
            two_local(64),
        ),
        (
            "brickwork_d10_zz/48",
            circuits::brickwork_circuit(48, 10, SEED),
            two_local(48),
        ),
        (
            "brickwork_d8_local/256",
            circuits::brickwork_circuit(256, 8, SEED),
            z_and_adjacent_zz(256),
        ),
        (
            "brickwork_d8_local/128",
            circuits::brickwork_circuit(128, 8, SEED),
            z_and_adjacent_zz(128),
        ),
        (
            "brickwork_d8_local/64",
            circuits::brickwork_circuit(64, 8, SEED),
            z_and_adjacent_zz(64),
        ),
        (
            "rcs_d4/256",
            rcs_brickwork_circuit(256, 4, SEED),
            z_and_adjacent_zz(256),
        ),
        (
            "rcs_d4/128",
            rcs_brickwork_circuit(128, 4, SEED),
            z_and_adjacent_zz(128),
        ),
        (
            "rcs_d4/64",
            rcs_brickwork_circuit(64, 4, SEED),
            z_and_adjacent_zz(64),
        ),
        (
            "rcs_d4/32",
            rcs_brickwork_circuit(32, 4, SEED),
            z_and_adjacent_zz(32),
        ),
        (
            "tfim_s4/32",
            {
                let angle = 0.2;
                let mut c = Circuit::new(32, 0);
                for _ in 0..4 {
                    for parity in [0, 1] {
                        for i in (parity..31).step_by(2) {
                            c.add_gate(Gate::Rzz(angle), &[i, i + 1]);
                        }
                    }
                    for q in 0..32 {
                        c.add_gate(Gate::Rx(angle), &[q]);
                    }
                }
                c
            },
            [2, 14, 20, 23]
                .into_iter()
                .map(|q| vec![PauliTerm::z(q)])
                .chain(
                    [2, 5, 16, 19]
                        .into_iter()
                        .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)]),
                )
                .collect(),
        ),
        (
            "tfim_s4/128",
            {
                let angle = 0.2;
                let mut c = Circuit::new(128, 0);
                for _ in 0..4 {
                    for parity in [0, 1] {
                        for i in (parity..127).step_by(2) {
                            c.add_gate(Gate::Rzz(angle), &[i, i + 1]);
                        }
                    }
                    for q in 0..128 {
                        c.add_gate(Gate::Rx(angle), &[q]);
                    }
                }
                c
            },
            z_and_adjacent_zz(128),
        ),
    ];
    for (name, circuit, observables) in rows {
        group.bench_with_input(BenchmarkId::from_parameter(name), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Auto)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// `Auto` beside the backend it passes over, at the sizes where a routing
/// constant switches. Each set brackets one constant so the boundary can be
/// read off the two arms either side of it: the factored-stabilizer floor (16
/// qubits with a largest block of 2), the exact stabilizer-rank budget (`n`
/// less twice `ceil(log2 n)`, which is 10 at 20 qubits), and the Pauli
/// marginals floor (12 qubits).
///
/// Boundaries bracketed elsewhere and not repeated here: the factored override
/// in `factored/dynamic_advantage`, the dense families in `auto/random_d10` against
/// the per-backend `random_d10` groups, and the scalar tensor route in `auto/expectation`.
fn bench_auto_crossover(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/crossover");
    configure_group(&mut group);

    // An explicit kind on an independent-component circuit takes the decomposed
    // route and runs that kind once per block, so no `BackendKind` puts one
    // factored-stabilizer backend across the whole circuit: only Auto's
    // override does, above the floor. The `factored` arm reaches it at every
    // size through `run_on`, which brackets the floor from below and, above
    // it, runs what `auto` runs. Depth 200 rather than 10 because at depth 10
    // these rows sit near 500 us, where two arms running the same route read
    // 14% to 48% apart on the reference host. The grid runs 8 to 160 qubits
    // at blocks of 2 to 16, so each constant's crossover reads along one axis
    // with the other held. Blocks of 2, 4 and 6 reach under the 16-qubit floor,
    // where `auto` takes the decomposed route. At 64 qubits and below every arm also builds the per-block
    // probabilities, as a run returns them there.
    for &(blocks, block_size) in &[
        (2usize, 16usize),
        (3, 16),
        (4, 16),
        (6, 16),
        (8, 16),
        (10, 16),
        (2, 8),
        (3, 8),
        (4, 8),
        (8, 8),
        (12, 8),
        (20, 8),
        (3, 6),
        (4, 6),
        (8, 6),
        (4, 4),
        (5, 4),
        (6, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (40, 4),
        (6, 3),
        (8, 3),
        (16, 3),
        (8, 2),
        (10, 2),
        (12, 2),
        (16, 2),
        (32, 2),
        (48, 2),
        (80, 2),
        (4, 2),
        (6, 2),
        (3, 4),
        (2, 6),
        (2, 4),
        (7, 2),
    ] {
        let n = blocks * block_size;
        let circuit = circuits::local_clifford_blocks(blocks, block_size, 200, SEED);
        let id = format!("fstab_{n}q_b{block_size}");
        bench_run(
            &mut group,
            BenchmarkId::new("auto", &id),
            BackendKind::Auto,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("decomposed", &id),
            BackendKind::Stabilizer,
            &circuit,
            42,
        );
        group.bench_with_input(BenchmarkId::new("factored", &id), &circuit, |b, circ| {
            b.iter(|| {
                let mut backend = prism_q::FactoredStabilizerBackend::new(42);
                sim::run_on(&mut backend, circ).unwrap();
            });
        });
    }

    for &t in &[6usize, 10, 12] {
        let circuit = random_t_insertion_circuit(20, t, SEED);
        let id = format!("rank_20q_{t}t");
        bench_run(
            &mut group,
            BenchmarkId::new("auto", &id),
            BackendKind::Auto,
            &circuit,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("statevector", &id),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    for &n in &[10usize, 12, 16] {
        let circuit = random_t_insertion_circuit(n, 8, SEED);
        let id = format!("spd_{n}q_8t");
        for (name, kind) in [
            ("auto", BackendKind::Auto),
            ("statevector", BackendKind::Statevector),
        ] {
            group.bench_with_input(BenchmarkId::new(name, &id), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(42)
                            .marginals()
                            .unwrap(),
                    )
                });
            });
        }
    }

    // T gates spread through random-pairing layers, so every qubit's light
    // cone holds most of them and the Pauli sum grows with the T count. Each
    // width has one row the Pauli route wins and one it loses to the
    // statevector.
    for &(n, t) in &[(12usize, 8usize), (12, 24), (16, 24), (16, 32)] {
        let circuit = wide_clifford_t_circuit(n, t, 12, SEED);
        let id = format!("spd_wide_{n}q_{t}t");
        group.bench_with_input(BenchmarkId::new("auto", &id), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Auto)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        });
    }

    // Jordan-Wigner strings of weight 1 up to the full register at pi/4, so the
    // circuit is Clifford+T with one T per string. The Pauli sum sits near the
    // work budget, so how SPD charges a `PauliRot` string decides whether `auto`
    // keeps it or hands it back to the backend tree.
    let circuit = jordan_wigner_clifford_t_circuit(14, 24, SEED);
    for (name, kind) in [
        ("auto", BackendKind::Auto),
        ("statevector", BackendKind::Statevector),
    ] {
        group.bench_with_input(
            BenchmarkId::new(name, "spd_jw_14q_24t"),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(42)
                            .marginals()
                            .unwrap(),
                    )
                });
            },
        );
    }

    group.finish();
}

fn bench_auto_random(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("auto/random_d10"),
        &[4, 6, 8, 10, 12, 14, 16, 18, 20],
        BackendKind::Auto,
        42,
        |n| circuits::random_circuit(n, 10, SEED),
    );
}

fn bench_auto_qft(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("auto/qft_like"),
        &[4, 6, 8, 10, 12, 14, 16],
        BackendKind::Auto,
        42,
        qft_like_circuit,
    );
}

fn bench_auto_qft_textbook(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("auto/qft_textbook"),
        &[4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
        BackendKind::Auto,
        42,
        circuits::qft_circuit,
    );
}

fn bench_auto_qpe(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/qpe_t_gate");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16, 18, 20, 22] {
        let circuit = circuits::phase_estimation_circuit(n);
        let label = format!("{}q", n);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(label),
            BackendKind::Auto,
            &circuit,
            42,
        );
    }

    group.finish();
}

fn bench_auto_hea(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("auto/hea_l5"),
        &[4, 6, 8, 10, 12, 14, 16, 18, 20],
        BackendKind::Auto,
        42,
        |n| circuits::hardware_efficient_ansatz(n, 5, SEED),
    );
}

fn bench_auto_clifford(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("auto/clifford_d10"),
        &[4, 6, 8, 10, 12, 14, 16, 18, 20],
        BackendKind::Auto,
        42,
        |n| circuits::clifford_heavy_circuit(n, 10, SEED),
    );
}

fn bench_auto_scalability(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/scalability_d5");
    configure_group_timed(
        &mut group,
        10,
        Duration::from_millis(100),
        Duration::from_millis(500),
    );

    for n in (2..=26).step_by(2) {
        let circuit = circuits::random_circuit(n, 5, SEED);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::Auto,
            &circuit,
            42,
        );
    }

    group.finish();
}

/// `k` rotated qubits on a connected register: `2^k` basis states in support at
/// bond dimension at most 2, the shape least favourable to the sparse route.
fn wide_support_circuit(n: usize, k: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..k {
        c.add_gate(Gate::Ry(0.3 + 0.1 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cz, &[q, q + 1]);
    }
    for q in k..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rz(0.2), &[q]);
    }
    c
}

fn long_range_sparse_walk_circuit(n: usize, k: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let seeds: Vec<usize> = (0..k).map(|i| i * n / k).collect();
    for (idx, &s) in seeds.iter().enumerate() {
        c.add_gate(Gate::Ry(0.3 + 0.13 * idx as f64), &[s]);
        c.add_gate(Gate::Rz(0.5 + 0.17 * idx as f64), &[s]);
    }
    let stride = (n / 3).max(2);
    for step in 0..2 {
        for (i, &s) in seeds.iter().enumerate() {
            let target = (s + (step + 1) * stride + i) % n;
            if target != s {
                c.add_gate(Gate::Cx, &[s, target]);
            }
        }
        for q in 0..n {
            if !seeds.contains(&q) {
                let src = seeds[(q * 7 + step) % k];
                c.add_gate(Gate::Cx, &[src, q]);
            }
        }
        for i in 0..k {
            let a = seeds[i];
            let b = seeds[(i + k / 2) % k];
            if a != b {
                c.add_gate(Gate::Cz, &[a, b]);
            }
            c.add_gate(Gate::T, &[a]);
        }
    }
    c
}

/// Schoolbook `k x k` multiplier on `5k + 1` qubits with both inputs in uniform
/// superposition: one ripple-carry addition per multiplier bit, so the support stays at
/// `4^k`.
fn multiplier_circuit(k: usize) -> Circuit {
    fn ccx(c: &mut Circuit, a: usize, b: usize, t: usize) {
        c.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &[a, b, t]);
    }
    let carry = 5 * k;
    let addend = |j: usize| 2 * k + j;
    let mut c = Circuit::new(5 * k + 1, 0);
    for q in 0..2 * k {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..k {
        let sum = |j: usize| 3 * k + i + j;
        let below = |j: usize| if j == 0 { carry } else { addend(j - 1) };
        for j in 0..k {
            ccx(&mut c, j, k + i, addend(j));
        }
        for j in 0..k {
            c.add_gate(Gate::Cx, &[addend(j), sum(j)]);
            c.add_gate(Gate::Cx, &[addend(j), below(j)]);
            ccx(&mut c, below(j), sum(j), addend(j));
        }
        c.add_gate(Gate::Cx, &[addend(k - 1), sum(k)]);
        for j in (0..k).rev() {
            ccx(&mut c, below(j), sum(j), addend(j));
            c.add_gate(Gate::Cx, &[addend(j), below(j)]);
            c.add_gate(Gate::Cx, &[below(j), sum(j)]);
        }
        for j in 0..k {
            ccx(&mut c, j, k + i, addend(j));
        }
    }
    c
}

/// One QAOA layer on a ring with antipodal chords, whose support fills the register.
fn qaoa_3reg_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    let ring = (0..n).map(|q| (q, (q + 1) % n));
    for (a, b) in ring.chain((0..n / 2).map(|q| (q, q + n / 2))) {
        c.add_gate(Gate::Rzz(0.3 + 0.002 * a as f64), &[a, b]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rx(0.7 + 0.003 * q as f64), &[q]);
    }
    c
}

/// Shots past the statevector cap, where `Auto` picks between the sparse map
/// and the MPS by the circuit's support.
fn bench_auto_sparse_support(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/sparse_support_shots");
    configure_group(&mut group);

    let cases = [
        ("w_state/32", circuits::w_state_circuit(32)),
        ("w_state/64", circuits::w_state_circuit(64)),
        ("wide_k6/64", wide_support_circuit(64, 6)),
        ("wide_k12/64", wide_support_circuit(64, 12)),
        ("sparse_walk_30_k10", long_range_sparse_walk_circuit(30, 10)),
        ("multiplier_8x8", multiplier_circuit(8)),
        ("qaoa_3reg_40", qaoa_3reg_circuit(40)),
    ];
    for (name, circuit) in cases {
        let circuit = with_terminal_measurements(circuit);
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(name),
            BackendKind::Auto,
            &circuit,
            1024,
            SEED,
        );
    }

    group.finish();
}

// ---- Decomposition benchmarks ----

/// A measured `n`-qubit register whose only gates are 20-qubit random layers, spread
/// evenly over it so every other qubit is an idle block.
fn padded_dense_circuit(n: usize) -> Circuit {
    let stride = n / 20;
    let mut padded = Circuit::new(n, 0);
    for inst in &rcs_brickwork_circuit(20, 6, SEED).instructions {
        if let Instruction::Gate { gate, targets } = inst {
            let spread: Vec<usize> = targets.iter().map(|&q| q * stride).collect();
            padded.add_gate(gate.clone(), &spread);
        }
    }
    with_terminal_measurements(padded)
}

fn bench_decomposition(c: &mut Criterion) {
    let mut group = c.benchmark_group("decomposition");
    configure_group(&mut group);

    for &total_q in &[8, 12, 16, 20] {
        let n_pairs = total_q / 2;
        let circuit = circuits::independent_bell_pairs(n_pairs);

        bench_run(
            &mut group,
            BenchmarkId::new("bell_decomposed", total_q),
            BackendKind::Statevector,
            &circuit,
            42,
        );

        group.bench_with_input(
            BenchmarkId::new("bell_monolithic", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    let mut sv = prism_q::StatevectorBackend::new(42);
                    sim::run_on(&mut sv, circ).unwrap();
                });
            },
        );
    }

    for &block_size in &[2, 4, 5, 10] {
        let num_blocks = 20 / block_size;
        let circuit = circuits::independent_random_blocks(num_blocks, block_size, 5, SEED);

        bench_run(
            &mut group,
            BenchmarkId::new(format!("20q_block{}_decomposed", block_size), block_size),
            BackendKind::Statevector,
            &circuit,
            42,
        );

        group.bench_with_input(
            BenchmarkId::new(format!("20q_block{}_monolithic", block_size), block_size),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    let mut sv = prism_q::StatevectorBackend::new(42);
                    sim::run_on(&mut sv, circ).unwrap();
                });
            },
        );
    }

    // 16 shots keep an evolution per shot affordable as the other side of an A/B.
    bench_shots(
        &mut group,
        BenchmarkId::new("padded_20q_shots16", 100),
        BackendKind::Auto,
        &padded_dense_circuit(100),
        16,
        42,
    );

    group.finish();
}

/// Layers of random `H`, `S`, `X` on every qubit and a CX on each neighbour pair,
/// measured: the shape where parsing outweighs a stabilizer run.
fn clifford_layers(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(
                [Gate::H, Gate::S, Gate::X][rng.random_range(0..3)].clone(),
                &[q],
            );
        }
        for q in (0..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    with_terminal_measurements(c)
}

fn bench_qasm_parse(c: &mut Criterion) {
    let mut group = c.benchmark_group("qasm/parse");
    configure_group(&mut group);

    let cases = [
        ("clifford_1000q_d100", clifford_layers(1000, 100, SEED)),
        ("random_d200/24", circuits::random_circuit(24, 200, SEED)),
        ("qv/24", circuits::quantum_volume_circuit(24, 24, SEED)),
    ];
    for (name, circuit) in cases {
        let text = prism_q::circuit::qasm_export::to_qasm3(&circuit).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(name), &text, |b, text| {
            b.iter(|| black_box(prism_q::circuit::openqasm::parse(black_box(text)).unwrap()));
        });
    }

    for (name, qubits, calls, call) in [
        (
            "controlled_matrix_64",
            3,
            64,
            "ctrl @ ecr q[0], q[1], q[2];\n",
        ),
        (
            "fractional_matrix_64",
            2,
            64,
            "pow(0.5) @ ecr q[0], q[1];\n",
        ),
        (
            "fractional_matrix_3q_32",
            3,
            32,
            "pow(0.5) @ ccx q[0], q[1], q[2];\n",
        ),
    ] {
        let text = format!("OPENQASM 3.0;\nqubit[{qubits}] q;\n{}", call.repeat(calls));
        group.bench_with_input(BenchmarkId::from_parameter(name), &text, |b, text| {
            b.iter(|| black_box(prism_q::circuit::openqasm::parse(black_box(text)).unwrap()));
        });
    }

    let text = gate_library_source(100, 2000, 16);
    group.bench_with_input(
        BenchmarkId::from_parameter("gate_library_100x2000"),
        &text,
        |b, text| {
            b.iter(|| black_box(prism_q::circuit::openqasm::parse(black_box(text)).unwrap()));
        },
    );

    group.finish();
}

/// `defs` two-qubit gate definitions of eight statements each, then `calls`
/// calls cycling through them on neighbouring qubits.
fn gate_library_source(defs: usize, calls: usize, n: usize) -> String {
    let mut text = format!("OPENQASM 3.0;\nqubit[{n}] q;\n");
    for d in 0..defs {
        text.push_str(&format!(
            "gate g{d}(t) a, b {{ h a; rz(t) b; cx a, b; ry(t / 2) a; \
             cx b, a; rx(t) b; s a; cx a, b; }}\n"
        ));
    }
    for k in 0..calls {
        let q = k % (n - 1);
        text.push_str(&format!("g{}(0.{k}) q[{q}], q[{}];\n", k % defs, q + 1));
    }
    text
}

fn bench_auto_specialized(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto_specialized");
    configure_group(&mut group);

    // 20q 2D (4x5) real HEA at cap + 1 (max_statevector_qubits = 19) -> exact
    // RealStatevector instead of approximate MPS fallback.
    let n_real = 20;
    let mut real_hea = Circuit::new(n_real, 0);
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    for _ in 0..2 {
        for q in 0..n_real {
            real_hea.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for r in 0..4 {
            for c in 0..4 {
                real_hea.add_gate(Gate::Cx, &[r * 5 + c, r * 5 + c + 1]);
            }
        }
        for r in 0..3 {
            for c in 0..5 {
                real_hea.add_gate(Gate::Cx, &[r * 5 + c, (r + 1) * 5 + c]);
            }
        }
    }
    let real_obs = two_local_z_observables(n_real);
    let real_limits = prism_q::Limits::new().max_statevector_qubits(n_real - 1);
    group.bench_with_input(
        BenchmarkId::new("real_hea_cap_plus_1", n_real),
        &real_hea,
        |b, circ| {
            b.iter(|| {
                black_box(
                    prism_q::simulate(black_box(circ))
                        .limits(real_limits)
                        .seed(42)
                        .expectation_values(black_box(&real_obs))
                        .unwrap(),
                )
            });
        },
    );

    // 20q hypergraph CCZ state -> HypergraphC3 exact expectations.
    let n_hg = 20;
    let mut hg = Circuit::new(n_hg, 0);
    for q in 0..n_hg {
        hg.add_gate(Gate::H, &[q]);
    }
    let ccz = Gate::mcu(Gate::Z.matrix_2x2(), 2);
    for i in 0..n_hg - 2 {
        hg.add_gate(ccz.clone(), &[i, i + 1, i + 2]);
    }
    let hg_obs: Vec<Vec<PauliTerm>> = (0..4)
        .map(|q| vec![PauliTerm::x(q), PauliTerm::z((q + 1) % n_hg)])
        .collect();
    group.bench_with_input(BenchmarkId::new("hypergraph_c3", n_hg), &hg, |b, circ| {
        b.iter(|| {
            black_box(sim::run_expectation_values(black_box(circ), black_box(&hg_obs), 42).unwrap())
        });
    });

    // 20q symmetric K_{5,5,5,5} QAOA (p=2) -> OrbitQuotient (DickeEngine, dim 1296).
    let n_orb = 20;
    let mut orb = Circuit::new(n_orb, 0);
    for q in 0..n_orb {
        orb.add_gate(Gate::H, &[q]);
    }
    for (gamma, beta) in [(0.31, 0.43), (0.27, 0.39)] {
        for b0 in 0..4 {
            for b1 in (b0 + 1)..4 {
                for i in 0..5 {
                    for j in 0..5 {
                        orb.add_gate(Gate::Rzz(gamma), &[b0 * 5 + i, b1 * 5 + j]);
                    }
                }
            }
        }
        for q in 0..n_orb {
            orb.add_gate(Gate::Rx(beta), &[q]);
        }
    }
    let orb_obs: Vec<Vec<PauliTerm>> = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(5)],
        vec![PauliTerm::z(5), PauliTerm::z(10)],
        vec![PauliTerm::z(10), PauliTerm::z(15)],
    ];
    group.bench_with_input(
        BenchmarkId::new("orbit_twin_k5x4", n_orb),
        &orb,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::run_expectation_values(black_box(circ), black_box(&orb_obs), 42).unwrap(),
                )
            });
        },
    );

    // 30q sparse-support walk (1024 active basis states) -> Sparse expectation route.
    let sparse_walk = long_range_sparse_walk_circuit(30, 10);
    let sparse_obs: Vec<Vec<PauliTerm>> = (0..4).map(|k| vec![PauliTerm::z(k * 7)]).collect();
    group.bench_with_input(
        BenchmarkId::new("sparse_walk_expect", 30),
        &sparse_walk,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::run_expectation_values(black_box(circ), black_box(&sparse_obs), 42)
                        .unwrap(),
                )
            });
        },
    );

    // 14q Clifford+T circuit with terminal measurements (< 16q register floor) whose 24 T
    // gates teleport to all Clifford -> CompiledSampler vs TerminalStatevector.
    let n_zx = 14;
    let mut zx = Circuit::new(n_zx, 0);
    for q in 0..n_zx {
        zx.add_gate(Gate::H, &[q]);
    }
    for k in 0..12 {
        let a = k % n_zx;
        let b = (k + 1) % n_zx;
        let d = (k + 2) % n_zx;
        zx.add_gate(Gate::T, &[a]);
        zx.add_gate(Gate::Cx, &[a, b]);
        zx.add_gate(Gate::H, &[b]);
        zx.add_gate(Gate::Cx, &[b, d]);
        zx.add_gate(Gate::Cx, &[b, d]);
        zx.add_gate(Gate::H, &[b]);
        zx.add_gate(Gate::Cx, &[a, b]);
        zx.add_gate(Gate::Tdg, &[a]);
    }
    for q in 0..n_zx - 1 {
        zx.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let zx_measured = with_terminal_measurements(zx);
    group.bench_with_input(
        BenchmarkId::new("zx_teleport_shots", n_zx),
        &zx_measured,
        |b, circ| {
            b.iter(|| {
                black_box(
                    prism_q::simulate(black_box(circ))
                        .seed(42)
                        .sample_counts(1_000)
                        .unwrap(),
                )
            });
        },
    );

    group.finish();
}

fn bench_auto_real_below_cap(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/real_below_cap");
    configure_group(&mut group);

    for (family, widths) in [
        ("hea_real", &[20usize, 22, 24][..]),
        ("so4_brickwork", &[20usize, 22][..]),
        ("grover", &[22usize][..]),
        ("mixed_1q_2q_diag", &[20usize, 22][..]),
    ] {
        for &n in widths {
            let circuit = real_sv_circuit(family, n);
            group.bench_with_input(
                BenchmarkId::new(format!("run/{family}"), n),
                &circuit,
                |b, circ| {
                    b.iter(|| {
                        black_box(
                            prism_q::simulate(black_box(circ))
                                .backend(BackendKind::Auto)
                                .seed(42)
                                .run()
                                .unwrap(),
                        )
                    });
                },
            );
        }
    }

    for &(n, shots, label) in &[
        (20usize, 10_000usize, "counts_10k/hea_real"),
        (22usize, 10_000usize, "counts_10k/hea_real"),
        (20usize, 100_000usize, "counts_100k/hea_real"),
    ] {
        let measured = with_terminal_measurements(real_sv_circuit("hea_real", n));
        group.bench_with_input(BenchmarkId::new(label, n), &measured, |b, circ| {
            b.iter(|| {
                black_box(
                    prism_q::simulate(black_box(circ))
                        .backend(BackendKind::Auto)
                        .seed(42)
                        .sample_counts(shots)
                        .unwrap(),
                )
            });
        });
    }

    for &n in &[20usize, 22] {
        let circuit = real_sv_circuit("hea_real", n);
        let z_obs: Vec<Vec<PauliTerm>> = (0..8)
            .map(|k| {
                let a = (k * n / 8) % n;
                let b = (a + n / 3 + 1) % n;
                vec![PauliTerm::z(a), PauliTerm::z(b)]
            })
            .collect();
        group.bench_with_input(
            BenchmarkId::new("expect_z8/hea_real", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        prism_q::simulate(black_box(circ))
                            .backend(BackendKind::Auto)
                            .seed(42)
                            .expectation_values(black_box(&z_obs))
                            .unwrap(),
                    )
                });
            },
        );
    }

    {
        let n = 20usize;
        let circuit = real_sv_circuit("hea_real", n);
        let xy_obs: Vec<Vec<PauliTerm>> = (0..64)
            .map(|k| {
                let a = k % n;
                let b = (k + 1 + (k / n) * 3) % n;
                if k % 3 == 0 {
                    vec![PauliTerm::x(a), PauliTerm::x(b)]
                } else if k % 3 == 1 {
                    vec![PauliTerm::y(a), PauliTerm::y(b)]
                } else {
                    vec![PauliTerm::x(a), PauliTerm::z(b)]
                }
            })
            .collect();
        group.bench_with_input(
            BenchmarkId::new("expect_xy64/hea_real", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        prism_q::simulate(black_box(circ))
                            .backend(BackendKind::Auto)
                            .seed(42)
                            .expectation_values(black_box(&xy_obs))
                            .unwrap(),
                    )
                });
            },
        );
    }

    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_compare_clifford(c);
    bench_compare_single_qubit(c);
    bench_auto_expectation(c);
    bench_auto_expectation_above_cap(c);
    bench_auto_crossover(c);
    bench_auto_random(c);
    bench_auto_qft(c);
    bench_auto_qft_textbook(c);
    bench_auto_qpe(c);
    bench_auto_hea(c);
    bench_auto_clifford(c);
    bench_auto_scalability(c);
    bench_auto_sparse_support(c);
    bench_auto_specialized(c);
    bench_auto_real_below_cap(c);
    bench_decomposition(c);
    bench_qasm_parse(c);
}
