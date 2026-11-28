//! Macrobenchmarks: circuit family sweeps (qubit count and depth).
//!
//! Use `--features bench-fast` for a quick run that reduces warmup and
//! measurement time. Omit for the full suite with default Criterion timing.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::backend::tensornetwork::TensorNetworkBackend;
#[cfg(feature = "bench-internal")]
use prism_q::backend::tensornetwork::{scalar_expectation, scalar_expectation_capped};
use prism_q::circuit::dynamic::ClassicalType;
use prism_q::circuit::fusion::fuse_circuit;
use prism_q::circuit::{Circuit, SmallVec};
use prism_q::circuits;
use prism_q::gates::Gate;
use prism_q::sim;
use prism_q::sim::gradient::{run_expectation_gradient, run_expectation_gradient_shift};
use prism_q::sim::{run_expectation_values, run_observable_expectation};
use prism_q::{
    BackendKind, ClassicalCondition, DynamicProgram, DynamicProgramBuilder, Instruction, Limits,
    MpsBackend, Parameters, PauliAxis, PauliObservable, PauliTerm, PreparedCircuit, TrotterOrder,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;
use std::time::Duration;

mod common;
use common::fixtures::{
    DENSE_UNITARY_LAYERS, clifford_t_expectation_observables, clifford_t_layers_mid_circuit,
    dense_unitary_layers, distinct_t_layers, guarded_s_mid_circuit, local_clifford_t_layers,
    product_observables, random_clifford_t_layers, random_t_insertion_circuit,
    scrambled_clifford_t_circuit, sparse_entanglement_circuit,
    stabilizer_rank_mid_circuit_shot_circuit,
};
use common::{
    PAULI_PATH_EPSILON, PAULI_PATH_MAX_TERMS, PAULI_PATH_NOISE, SEED, amplitude_damping_kraus,
    configure_group, configure_group_at, configure_group_timed, correlated_zz_kraus,
    h_conjugated_zz_kraus, heisenberg_hamiltonian, ising_hamiltonian, mid_measured_chain,
    non_clifford_noise_circuit, run_shots_with, run_shots_with_noise, run_with,
    with_terminal_measurements,
};

/// Statevector rows above 26q, opted in via `PRISM_BENCH_HIGH_QUBITS=<max>`.
///
/// Off by default: a dense `.run()` holds the statevector and its readback
/// probability vector at once, so 28q peaks near 6 GiB and 30q near 24 GiB.
/// `<max>` bounds the largest row a host admits.
fn high_qubit_sizes() -> Vec<usize> {
    let cap: usize = std::env::var("PRISM_BENCH_HIGH_QUBITS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    [28, 30].into_iter().filter(|&n| n <= cap).collect()
}

// ---- Bench-specific circuit builders (not shared) ----

fn qft_like_circuit(n_qubits: usize) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, 0);

    for i in 0..n_qubits {
        circuit.add_gate(Gate::H, &[i]);
        for j in (i + 1)..n_qubits {
            let theta = std::f64::consts::TAU / (1u64 << (j - i)) as f64;
            circuit.add_gate(Gate::cphase(theta), &[i, j]);
        }
    }

    circuit
}

fn dense_entanglement_circuit(n_qubits: usize, depth: usize) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, 0);

    for _ in 0..depth {
        for q in 0..n_qubits {
            circuit.add_gate(Gate::H, &[q]);
        }
        for q in 0..n_qubits - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }

    circuit
}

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

fn random_clifford_circuit(n_qubits: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let cliffords = [Gate::H, Gate::S, Gate::Sdg, Gate::X, Gate::Y, Gate::Z];

    for layer in 0..depth {
        for q in 0..n_qubits {
            let gate_idx = rng.random_range(0..cliffords.len());
            circuit.add_gate(cliffords[gate_idx].clone(), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n_qubits - 1).step_by(2) {
            if rng.random_bool(0.5) {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    }
    circuit
}

fn random_single_qubit_circuit(n_qubits: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n_qubits, 0);
    let gates = [Gate::H, Gate::X, Gate::Y, Gate::Z, Gate::S, Gate::T];

    for _ in 0..depth {
        for q in 0..n_qubits {
            let gate_idx = rng.random_range(0..gates.len());
            circuit.add_gate(gates[gate_idx].clone(), &[q]);
        }
    }
    circuit
}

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

fn mps_measure_reset_circuit(n_qubits: usize, rounds: usize) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, n_qubits);

    for q in 0..n_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n_qubits.saturating_sub(1) {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }

    for round in 0..rounds {
        let parity = round % 2;
        for q in (parity..n_qubits).step_by(2) {
            circuit.add_measure(q, q);
            circuit.add_reset(q);
            circuit.add_gate(Gate::H, &[q]);
            if q + 1 < n_qubits {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    }

    circuit
}

/// Linear cluster state on qubits `1..n` with qubit 0 as a re-attachable leaf.
/// Each round applies S to the first `sweep_qubits` qubits, re-entangles
/// qubit 0 via H plus CZ, then measures it. Z-measuring a leaf vertex removes
/// only that vertex, so the chain stays one entangled cluster and every
/// measurement pays the destabilizer rebuild. `sweep_qubits` sets the gate
/// load between measurements: 2 leaves the rebuild dominant, `n_qubits`
/// prices the shape under a full gate sweep.
fn interleaved_measure_chain_circuit(
    n_qubits: usize,
    rounds: usize,
    sweep_qubits: usize,
) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, rounds);

    for q in 1..n_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 1..n_qubits - 1 {
        circuit.add_gate(Gate::Cz, &[q, q + 1]);
    }

    for round in 0..rounds {
        for q in 0..sweep_qubits {
            circuit.add_gate(Gate::S, &[q]);
        }
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::Cz, &[0, 1]);
        circuit.add_measure(0, round);
    }

    circuit
}

fn compiled_filtered_bell_pairs_circuit(n_pairs: usize) -> Circuit {
    with_terminal_measurements(circuits::independent_bell_pairs(n_pairs))
}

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

/// Uniform depolarizing at `p_single`, plus a two-qubit depolarizing event at
/// `p_pair` on every two-qubit gate, on top of the single-qubit events that
/// gate's targets already carry.
fn pair_depolarizing_noise(circuit: &Circuit, p_single: f64, p_pair: f64) -> prism_q::NoiseModel {
    let mut model = prism_q::NoiseModel::uniform_depolarizing(circuit, p_single);
    for (events, instruction) in model.after_gate.iter_mut().zip(&circuit.instructions) {
        if let Instruction::Gate { targets, .. } = instruction
            && targets.len() == 2
        {
            events.push(prism_q::NoiseEvent {
                channel: prism_q::NoiseChannel::TwoQubitDepolarizing { p: p_pair },
                qubits: targets.iter().copied().collect(),
            });
        }
    }
    model
}

/// [`non_clifford_noise_circuit`] with qubit 0 measured into an extra bit halfway
/// through, so the measurement is followed by more gates.
fn non_clifford_mid_measure_circuit(n_qubits: usize, depth: usize) -> Circuit {
    let full = non_clifford_noise_circuit(n_qubits, depth);
    let per_layer = 4 * n_qubits - 1;
    let mut circuit = Circuit::new(n_qubits, n_qubits + 1);
    for (index, instruction) in full.instructions.into_iter().enumerate() {
        if index == per_layer * (depth / 2) {
            circuit.add_measure(0, n_qubits);
        }
        circuit.instructions.push(instruction);
    }
    circuit
}

/// `circuit` with a witness qubit flipped under `if (c[mid_bit])` right after each
/// measurement into `mid_bit`, then measured into a new last bit. The witness bit
/// copies the value the guard read.
fn with_readout_witness(circuit: Circuit, mid_bit: usize) -> Circuit {
    let witness = circuit.num_qubits;
    let witness_bit = circuit.num_classical_bits;
    let mut out = Circuit::new(witness + 1, witness_bit + 1);
    for instruction in circuit.instructions {
        let guards = matches!(
            instruction,
            Instruction::Measure { classical_bit, .. } if classical_bit == mid_bit
        );
        out.instructions.push(instruction);
        if guards {
            out.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(mid_bit),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[witness]),
            });
        }
    }
    out.add_measure(witness, witness_bit);
    out
}

/// Readout `(p01, p10)` on every bit but the witness of [`with_readout_witness`].
fn witness_readout_noise(circuit: &Circuit, p01: f64, p10: f64) -> prism_q::NoiseModel {
    let mut noise = prism_q::NoiseModel::uniform_depolarizing(circuit, 1e-3);
    noise.with_readout_error(p01, p10);
    noise.set_bit_readout_error(circuit.num_classical_bits - 1, 0.0, 0.0);
    noise
}

/// Run once outside the timed loop and check the row's route, and that the guard read
/// the flipped bit: the witness disagrees with `mid_bit` only on gate noise, where a
/// flip of the finished record alone would split them at the readout rate.
fn assert_guard_reads_flipped_bit(
    circuit: &Circuit,
    noise: &prism_q::NoiseModel,
    shots: usize,
    mid_bit: usize,
    route: prism_q::ResolvedBackend,
) {
    let result = run_shots_with_noise(BackendKind::Auto, circuit, noise, shots, SEED).unwrap();
    assert_eq!(result.metadata.backend, route);
    let witness_bit = circuit.num_classical_bits - 1;
    let split = result
        .shots
        .iter()
        .filter(|shot| shot[mid_bit] != shot[witness_bit])
        .count();
    assert!(split * 100 < shots, "{split} of {shots} shots split");
}

/// Brickwork layers between rounds of mid-circuit measurement.
///
/// `mps_measure_reset_circuit` holds bond one from end to end, since a
/// controlled-not on two plus states is the identity, so it prices the
/// bookkeeping a measurement does rather than the work at bond. This one
/// rebuilds real bond between its rounds.
fn mps_measured_brickwork_circuit(n_qubits: usize, rounds: usize) -> Circuit {
    let mut circuit = Circuit::new(n_qubits, n_qubits);
    for round in 0..rounds {
        let layers = circuits::brickwork_circuit(n_qubits, 5, SEED);
        circuit.instructions.extend(layers.instructions);
        for q in (round % 2..n_qubits).step_by(4) {
            circuit.add_measure(q, q);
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

// ---- Statevector: qubit-count sweeps ----

fn bench_statevector_random(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/random_d10");
    configure_group(&mut group);

    let mut sizes = vec![4, 8, 12, 15, 16, 17, 20, 22, 24];
    sizes.extend(high_qubit_sizes());
    for &n in &sizes {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_statevector_qft(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qft_like");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 14, 16] {
        let circuit = qft_like_circuit(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

/// Setup cost of a variational sweep: 100 points of the same ansatz.
///
/// `rebuild` constructs and fuses the circuit at every point, which is what a
/// sweep does without a parameter surface. `bind` holds one [`PreparedCircuit`]
/// and rebinds, reusing the recorded fusion plan. Both arms live in this one
/// binary so an A/B compares them without a second build; see `benches/README.md`
/// on why a reference worktree cannot resolve a change that adds linked code.
///
/// Setup only, no simulation: the claim is amortized setup, and the apply cost
/// that would otherwise dominate is identical on both arms.
fn bench_parameter_sweep(c: &mut Criterion) {
    const POINTS: usize = 100;

    let mut group = c.benchmark_group("sweep_setup");
    configure_group(&mut group);

    // Quantum volume carries a far higher guard-to-site ratio than the ansatz
    // shapes, so it is the row that shows what replay costs rather than what it
    // saves.
    let shapes: [(&str, usize); 9] = [
        ("hea", 12),
        ("hea", 16),
        ("hea", 20),
        ("qaoa", 12),
        ("qaoa", 16),
        ("qaoa", 20),
        ("qv", 12),
        ("qv", 20),
        ("diag_mixed", 16),
    ];

    for (tag, n) in shapes {
        let build = move || match tag {
            "qaoa" => circuits::qaoa_circuit(n, 3, SEED),
            "qv" => circuits::quantum_volume_circuit(n, 5, SEED),
            "diag_mixed" => circuits::diagonal_mixed_circuit(n, 6, SEED),
            _ => circuits::hardware_efficient_ansatz(n, 5, SEED),
        };
        let template = build();
        let params = Parameters::all_rotations(&template);
        let points: Vec<Vec<f64>> = (0..POINTS)
            .map(|k| {
                let mut rng = ChaCha8Rng::seed_from_u64(SEED.wrapping_add(k as u64));
                (0..params.num_slots())
                    .map(|_| rng.random::<f64>() * std::f64::consts::TAU)
                    .collect()
            })
            .collect();

        group.bench_function(BenchmarkId::new("rebuild", format!("{tag}/{n}")), |b| {
            b.iter(|| {
                for values in &points {
                    let mut circuit = build();
                    for link in params.links() {
                        if let Instruction::Gate {
                            gate:
                                Gate::Rx(t) | Gate::Ry(t) | Gate::Rz(t) | Gate::Rzz(t) | Gate::P(t),
                            ..
                        } = &mut circuit.instructions[link.instruction]
                        {
                            *t = values[link.slot];
                        }
                    }
                    black_box(fuse_circuit(&circuit, true).into_owned());
                }
            });
        });

        group.bench_function(BenchmarkId::new("bind", format!("{tag}/{n}")), |b| {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            b.iter(|| {
                for values in &points {
                    black_box(prepared.bind_fused(values).unwrap().instructions.len());
                }
            });
        });
    }

    // OpenQASM 3.0 parametric U + cp template: default 0.0 placeholder angles exercise
    // capture recovery on a template whose initial binding collapses to identity.
    {
        use std::fmt::Write as _;
        let (n, layers) = (16usize, 5usize);
        let mut source = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
        let mut body = format!("qubit[{n}] q;\n");
        let mut p = 0usize;
        for _ in 0..layers {
            for q in 0..n {
                let (a, b, c) = (p, p + 1, p + 2);
                p += 3;
                let _ = writeln!(
                    source,
                    "input float[64] p{a};\ninput float[64] p{b};\ninput float[64] p{c};"
                );
                let _ = writeln!(body, "U(p{a}, p{b}, p{c}) q[{q}];");
            }
            for q in 0..n - 1 {
                let k = p;
                p += 1;
                let _ = writeln!(source, "input float[64] p{k};");
                let _ = writeln!(body, "cp(p{k}) q[{q}], q[{}];", q + 1);
            }
        }
        source.push_str(&body);
        let (template, params) = prism_q::circuit::openqasm::parse_parametric(&source).unwrap();
        let points: Vec<Vec<f64>> = (0..POINTS)
            .map(|k| {
                let mut rng = ChaCha8Rng::seed_from_u64(SEED.wrapping_add(k as u64));
                (0..params.num_slots())
                    .map(|_| rng.random::<f64>() * std::f64::consts::TAU)
                    .collect()
            })
            .collect();

        group.bench_function(BenchmarkId::new("rebuild", format!("qasm_u_cp/{n}")), |b| {
            b.iter(|| {
                for values in &points {
                    let circuit = params.bind(&template, values).unwrap();
                    black_box(fuse_circuit(&circuit, true).into_owned());
                }
            });
        });

        group.bench_function(BenchmarkId::new("bind", format!("qasm_u_cp/{n}")), |b| {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            b.iter(|| {
                for values in &points {
                    black_box(prepared.bind_fused(values).unwrap().instructions.len());
                }
            });
        });
    }

    group.finish();
}

fn bench_statevector_hea(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/hea_l5");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = circuits::hardware_efficient_ansatz(n, 5, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_statevector_clifford(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/clifford_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_statevector_qft_textbook(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qft_textbook");
    configure_group(&mut group);

    let mut sizes = vec![4, 8, 12, 16, 20, 22, 24, 26];
    sizes.extend(high_qubit_sizes());
    for &n in &sizes {
        let circuit = circuits::qft_circuit(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

/// An expanded `n`-qubit QFT as OpenQASM 2.0 in the gate order Qiskit's QFT
/// decomposes to: `h` on the top qubit, `cp(pi/2^d)` to each lower qubit, final
/// swaps. `inverse` emits the exact reverse with negated angles.
fn qft_qasm(n: usize, inverse: bool) -> String {
    let sign = if inverse { "-" } else { "" };
    let mut gates = Vec::new();
    for j in (0..n).rev() {
        gates.push(format!("h q[{j}];"));
        for k in (0..j).rev() {
            gates.push(format!("cp({sign}pi/{}) q[{j}],q[{k}];", 1u64 << (j - k)));
        }
    }
    for i in 0..n / 2 {
        gates.push(format!("swap q[{i}],q[{}];", n - 1 - i));
    }
    if inverse {
        gates.reverse();
    }
    let mut text = format!("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[{n}];\n");
    for gate in gates {
        text.push_str(&gate);
        text.push('\n');
    }
    text
}

// The QFT as it arrives from a QASM file: gate by gate, not as the `QftBlock`
// `qft_textbook` builds.
fn bench_statevector_qft_qasm(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qft_qasm");
    configure_group(&mut group);

    for &n in &[16, 20, 24] {
        let circuit = prism_q::circuit::openqasm::parse(&qft_qasm(n, false)).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();

    let mut group = c.benchmark_group("statevector/iqft_qasm");
    configure_group(&mut group);
    let circuit = prism_q::circuit::openqasm::parse(&qft_qasm(20, true)).unwrap();
    group.bench_with_input(BenchmarkId::from_parameter(20), &circuit, |b, circ| {
        b.iter(|| {
            run_with(BackendKind::Statevector, circ, 42).unwrap();
        });
    });
    group.finish();
}

fn bench_statevector_qpe(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qpe_t_gate");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 14, 16, 20, 22] {
        let circuit = circuits::phase_estimation_circuit(n);
        let label = format!("{}q", n);
        group.bench_with_input(BenchmarkId::from_parameter(label), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// ---- Statevector: QAOA ----

fn bench_statevector_qaoa(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qaoa_l3");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 14, 15, 16, 17, 20] {
        let circuit = circuits::qaoa_circuit(n, 3, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_statevector_controlled_rotation(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/controlled_rotation_l5");
    configure_group(&mut group);

    for &n in &[10, 12, 14, 16, 18, 20] {
        let circuit = circuits::controlled_rotation_circuit(n, 5, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

/// One `Cu` per pair with the control below the target (`low_ctrl`) or above it
/// (`high_ctrl`), applied without fusion so the row prices the kernel alone.
fn bench_statevector_cu_kernel(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/cu_kernel");
    configure_group(&mut group);

    for &n in &[12usize, 20] {
        let pairs: Vec<(usize, usize)> = (0..n - 1)
            .flat_map(|lo| [(lo, lo + 1), (lo, (lo + n / 2).min(n - 1))])
            .filter(|&(lo, hi)| lo < hi)
            .collect();
        let rotation = Gate::Ry(0.37).matrix_2x2();
        for (name, low_ctrl) in [("low_ctrl", true), ("high_ctrl", false)] {
            let mut circuit = Circuit::new(n, 0);
            for &(lo, hi) in &pairs {
                let (control, target) = if low_ctrl { (lo, hi) } else { (hi, lo) };
                circuit.add_gate(Gate::cu(rotation), &[control, target]);
            }
            let mut prep = Circuit::new(n, 0);
            for q in 0..n {
                prep.add_gate(Gate::H, &[q]);
            }
            let mut backend = StatevectorBackend::new(SEED);
            backend.init(n, 0).unwrap();
            backend.apply_instructions(&prep.instructions).unwrap();
            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| backend.apply_instructions(&circuit.instructions).unwrap());
            });
        }
    }
    group.finish();
}

/// A wall of dense `Fused2q` on non-adjacent pairs applied straight to the
/// backend, the path a two-qubit Kraus branch takes; fusion batches every
/// such gate in the circuit rows.
fn bench_statevector_fused_2q_kernel(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/fused_2q_kernel");
    configure_group(&mut group);

    let h = std::f64::consts::FRAC_1_SQRT_2;
    let hh: [[Complex64; 4]; 4] = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let sign = if (r & c).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            Complex64::new(sign * h * h, 0.0)
        })
    });
    for &n in &[16usize, 20, 22] {
        let mut circuit = Circuit::new(n, 0);
        for lo in 0..n - 2 {
            let hi = (lo + n / 2).min(n - 1);
            if hi > lo + 1 {
                circuit.add_gate(Gate::Fused2q(Box::new(hh)), &[lo, hi]);
            }
        }
        let mut backend = StatevectorBackend::new(SEED);
        backend.init(n, 0).unwrap();
        group.bench_function(BenchmarkId::new("nonadjacent", n), |b| {
            b.iter(|| backend.apply_instructions(&circuit.instructions).unwrap());
        });
    }
    group.finish();
}

/// QAOA on a ring plus a random perfect matching, `H` on every qubit first.
///
/// `qaoa_circuit` puts its `Rzz` on a chain, whose runs of consecutive edges
/// touch few qubits each; a matching's edges do not, which is the shape that
/// decides how a `BatchRzz` groups its lookups.
fn bench_statevector_qaoa_ring_matching(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qaoa_ring_matching");
    configure_group(&mut group);

    for &n in &[20, 24] {
        let mut rng = ChaCha8Rng::seed_from_u64(SEED);
        let mut circuit = Circuit::new(n, 0);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        let mut edges: Vec<(usize, usize)> = (0..n).map(|q| (q, (q + 1) % n)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, rng.random_range(0..=i));
        }
        edges.extend(
            order
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| (pair[0], pair[1])),
        );
        for _ in 0..3 {
            let gamma = rng.random::<f64>() * std::f64::consts::PI;
            let beta = rng.random::<f64>() * std::f64::consts::PI;
            for &(a, b) in &edges {
                circuit.add_gate(Gate::Rzz(gamma), &[a, b]);
            }
            for q in 0..n {
                circuit.add_gate(Gate::Rx(beta), &[q]);
            }
        }
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// One first-order Trotter step of the seeded Jordan-Wigner two-body operator,
// truncated to the 200 largest coefficients. The recognizing constructor
// lowers weight-1 and ZZ terms, so the native arm mixes named rotations with
// `PauliRot` strings; the ladder arm pre-expands those strings, so the delta
// isolates the native kernel against the fused CNOT-ladder form.
fn trotter_step_circuit(n: usize) -> Circuit {
    let terms = circuits::jordan_wigner_hamiltonian(n, 200, SEED);
    let dt = 0.05;
    let mut c = Circuit::new(n, 0);
    for (coefficient, factors) in &terms {
        if factors.is_empty() {
            continue;
        }
        c.add_pauli_rotation(2.0 * coefficient * dt, factors);
    }
    c
}

fn bench_statevector_trotter(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/trotter");
    configure_group(&mut group);

    for &n in &[16, 20] {
        let native = trotter_step_circuit(n);
        let ladder = prism_q::circuit::expand_pauli_rotations(&native).into_owned();
        group.bench_with_input(BenchmarkId::new("native", n), &native, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
        group.bench_with_input(BenchmarkId::new("ladder", n), &ladder, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// One second-order step of the Heisenberg chain through the product-formula
// builder. The `XX` and `YY` couplings reach `PauliRot`, `ZZ` lowers to `Rzz`
// and the fields to named rotations, so the row prices the mixed stream the
// builder emits under the default pipeline rather than one kernel.
fn bench_statevector_trotter_builder(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/trotter_builder");
    configure_group(&mut group);

    for &n in &[16, 20] {
        let mut circuit = Circuit::new(n, 0);
        circuit.add_trotter(&heisenberg_hamiltonian(n), 0.1, 1, TrotterOrder::Second);
        group.bench_with_input(BenchmarkId::new("heisenberg", n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// Gates on the parallel `DiagonalBatch` sweep: the fused stream carrying a
// `DiagonalBatch` is pinned by `fusion_diag_mixed_batches_and_matches_unfused`.
fn bench_statevector_diag_mixed(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/diag_mixed_l6");
    configure_group(&mut group);

    for &n in &[14, 15, 16, 20, 22] {
        let circuit = circuits::diagonal_mixed_circuit(n, 6, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// ---- Hardware two-qubit bases ----

/// One `cx a, b` rewritten into a hardware two-qubit basis, `{a}` and `{b}`
/// standing for the two qubit indices.
///
/// Every transpiled circuit arrives in one of these bases, and each rewrite here
/// is exact up to a global phase. The `ecr` form inverts the parser's own `ecr`
/// decomposition. The `rxx` form follows from `rxx = (h (x) h) rzz (h (x) h)`
/// and `cz = e^{i pi/4} rz(-pi/2) rz(-pi/2) rzz(pi/2)`. `ms(0, 0, 0.25)` is the
/// same unitary as `rxx(pi/2)`, so those two rows separate the `Fused2q`
/// lowering from the native Pauli rotation on identical arithmetic.
const HARDWARE_BASIS_REWRITES: [(&str, &str); 3] = [
    (
        "ecr",
        "ecr q[{a}], q[{b}];\nx q[{a}];\nrz(-pi/2) q[{a}];\nrx(-pi/2) q[{b}];\n",
    ),
    (
        "rxx",
        "h q[{a}];\nrxx(pi/2) q[{a}], q[{b}];\nh q[{a}];\nrz(-pi/2) q[{a}];\nrx(-pi/2) q[{b}];\n",
    ),
    (
        "ms",
        "h q[{a}];\nms(0, 0, 0.25) q[{a}], q[{b}];\nh q[{a}];\nrz(-pi/2) q[{a}];\nrx(-pi/2) q[{b}];\n",
    ),
];

fn dense_probabilities(circuit: &Circuit) -> Vec<f64> {
    run_with(BackendKind::Statevector, circuit, SEED)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec()
}

/// `circuit` with every `cx` replaced by `rewrite`, round-tripped through the
/// parser so the row measures the lowering the parser actually produces.
///
/// The rewrite is checked against the original state before it is benched. A
/// wrong identity would otherwise be reported as a slow basis.
fn hardware_basis_circuit(circuit: &Circuit, name: &str, rewrite: &str) -> Circuit {
    let qasm = prism_q::circuit::qasm_export::to_qasm3(circuit).unwrap();
    let mut out = String::with_capacity(qasm.len() * 3);
    for line in qasm.lines() {
        match line
            .strip_prefix("cx q[")
            .and_then(|rest| rest.split_once("], q["))
        {
            Some((a, rest)) => {
                let b = rest.trim_end_matches("];");
                out.push_str(&rewrite.replace("{a}", a).replace("{b}", b));
            }
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    let rewritten = prism_q::circuit::openqasm::parse(&out).unwrap();
    let expected = dense_probabilities(circuit);
    let got = dense_probabilities(&rewritten);
    assert!(
        got.len() == expected.len() && got.iter().zip(&expected).all(|(g, e)| (g - e).abs() < 1e-9),
        "the {name} rewrite is not the circuit it claims to re-express"
    );
    rewritten
}

// `random_d10/20` in each hardware two-qubit basis against the `cx` original.
// The rows differ only by the single-qubit gates the rewrite adds, so what they
// measure is how much of that fusion absorbs.
fn bench_statevector_hardware_basis(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/hardware_basis");
    configure_group(&mut group);

    let base = circuits::random_circuit(20, 10, SEED);
    group.bench_with_input(BenchmarkId::new("cx", 20), &base, |b, circ| {
        b.iter(|| {
            run_with(BackendKind::Statevector, circ, 42).unwrap();
        });
    });
    for (name, rewrite) in HARDWARE_BASIS_REWRITES {
        let circuit = hardware_basis_circuit(&base, name, rewrite);
        group.bench_with_input(BenchmarkId::new(name, 20), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// The density-matrix half of the same question, at the width where its `2n`
// buffer clears the fusion floors.
fn bench_density_matrix_hardware_basis(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/hardware_basis");
    configure_group(&mut group);

    let base = circuits::random_circuit(12, 10, SEED);
    let run = |circ: &Circuit| {
        black_box(
            sim::simulate(circ)
                .backend(BackendKind::DensityMatrix)
                .seed(SEED)
                .run()
                .unwrap(),
        );
    };
    group.bench_with_input(BenchmarkId::new("cx", 12), &base, |b, circ| {
        b.iter(|| run(circ));
    });
    for (name, rewrite) in HARDWARE_BASIS_REWRITES {
        let circuit = hardware_basis_circuit(&base, name, rewrite);
        group.bench_with_input(BenchmarkId::new(name, 12), &circuit, |b, circ| {
            b.iter(|| run(circ));
        });
    }

    group.finish();
}

// ---- Pauli path engine ----

/// Shot count the crossover group's trajectory arm draws. The construction below refuses a
/// width whose reported discarded mass exceeds this arm's own standard error, so the two
/// arms are compared at equal target error rather than at equal effort.
const PAULI_PATH_SHOTS: usize = 1000;

/// The observable both arms answer: `Z` on qubit 0.
///
/// Weight, not width, is what decides whether the path arm is in its polynomial
/// regime. At this weight the sum holds 11 terms from 20 qubits to 100; at weight
/// 2 on the same circuit it reaches the budget by 30 qubits and reports a
/// discarded mass far above the trajectory arm's standard error, which is what
/// `term_count_is_width_independent_at_unit_weight` pins.
fn single_z() -> Vec<PauliTerm> {
    vec![PauliTerm::z(0)]
}

/// Mean of `(-1)^bit0` over noisy shots, the trajectory estimate of `Z` on qubit
/// 0.
fn trajectory_single_z(circuit: &Circuit, noise: &prism_q::NoiseModel, shots: usize) -> f64 {
    let result =
        run_shots_with_noise(BackendKind::Statevector, circuit, noise, shots, SEED).unwrap();
    let total: f64 = result
        .shots
        .iter()
        .map(|bits| if bits[0] { -1.0 } else { 1.0 })
        .sum();
    total / shots as f64
}

// The Pauli path engine against the route a caller takes today.
//
// Both arms answer the same number, `Z` on qubit 0 of a two-layer
// hardware-efficient ansatz under 1% depolarizing: the path arm propagates the
// observable back through the channels, the trajectory arm averages measured bits
// over 1000 noisy shots, and the density matrix evaluates the mixture exactly at
// the one width that fits it. The trajectory arm stops at 16 qubits because each
// sample runs 1000 full statevector evolutions and 20 costs about 140 seconds a
// sample; the path arm continues to 100, which is the crossover this group exists
// to locate.
fn bench_pauli_path_noisy_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("pauli_path/noisy_expectation");
    configure_group(&mut group);

    for &n in &[20usize, 30, 50, 100] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, PAULI_PATH_NOISE);
        let observables = vec![single_z()];
        let probe = prism_q::sim::unified_pauli::run_pauli_path_observable(
            &circuit,
            &noise,
            &observables[0],
            PAULI_PATH_EPSILON,
            PAULI_PATH_MAX_TERMS,
        )
        .unwrap();
        let shot_error = 1.0 / (PAULI_PATH_SHOTS as f64).sqrt();
        assert!(
            probe.total_discarded <= shot_error,
            "at {n} qubits the path arm discarded {} against a {shot_error} shot error, so the \
             two arms are not at equal target error",
            probe.total_discarded
        );
        group.bench_with_input(BenchmarkId::new("path", n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    sim::simulate(&circuit)
                        .backend(BackendKind::PauliPath {
                            epsilon: PAULI_PATH_EPSILON,
                            max_terms: PAULI_PATH_MAX_TERMS,
                        })
                        .noise(&noise)
                        .seed(SEED)
                        .expectation_values(&observables)
                        .unwrap(),
                );
            });
        });
    }

    for &n in &[12usize, 16] {
        let circuit = with_terminal_measurements(circuits::hardware_efficient_ansatz(n, 2, SEED));
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, PAULI_PATH_NOISE);
        group.bench_with_input(BenchmarkId::new("trajectory", n), &n, |b, _| {
            b.iter(|| {
                black_box(trajectory_single_z(&circuit, &noise, PAULI_PATH_SHOTS));
            });
        });
    }

    let n = 12;
    let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
    let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, PAULI_PATH_NOISE);
    let observables = vec![single_z()];
    group.bench_with_input(BenchmarkId::new("density_matrix", n), &n, |b, _| {
        b.iter(|| {
            black_box(
                sim::simulate(&circuit)
                    .backend(BackendKind::DensityMatrix)
                    .noise(&noise)
                    .seed(SEED)
                    .expectation_values(&observables)
                    .unwrap(),
            );
        });
    });

    group.finish();
}

fn bench_statevector_qv(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qv");
    configure_group(&mut group);

    for &n in &[8, 12, 15, 16, 17, 20, 22, 24] {
        let circuit = circuits::quantum_volume_circuit(n, n, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_statevector_w_state(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/w_state");
    configure_group(&mut group);

    for &n in &[8, 12, 16, 20] {
        let circuit = circuits::w_state_circuit(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// ---- Statevector: depth sweep ----

fn bench_statevector_depth_sweep(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/depth_sweep_12q");
    configure_group(&mut group);

    let depths = vec![5, 10, 20, 50, 100];
    for &depth in &depths {
        let circuit = circuits::random_circuit(12, depth, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(depth), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// ---- Statevector: entanglement structure ----

fn bench_statevector_entanglement(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/entanglement_16q_d10");
    configure_group(&mut group);

    let sparse = sparse_entanglement_circuit(16, 10);
    group.bench_function("sparse", |b| {
        b.iter(|| {
            run_with(BackendKind::Statevector, &sparse, 42).unwrap();
        });
    });

    let dense = dense_entanglement_circuit(16, 10);
    group.bench_function("dense", |b| {
        b.iter(|| {
            run_with(BackendKind::Statevector, &dense, 42).unwrap();
        });
    });

    group.finish();
}

// Fusion leaves a `Gate::Unitary` whole and the fixture has nothing else to fuse, so
// these rows time the dense gather-scatter kernel at the two widest matrices it takes.
fn bench_statevector_dense_unitary(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/dense_unitary");
    configure_group(&mut group);

    for k in [3usize, 4] {
        for n in [20usize, 24] {
            let circuit = dense_unitary_layers(n, k, DENSE_UNITARY_LAYERS, SEED);
            group.bench_with_input(BenchmarkId::new(format!("k{k}"), n), &circuit, |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Statevector, circ, 42).unwrap();
                });
            });
        }
    }

    group.finish();
}

// ---- Statevector: scalability sweep (2–26 qubits) ----

fn bench_statevector_scalability(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/scalability_d5");
    configure_group_timed(
        &mut group,
        10,
        Duration::from_millis(100),
        Duration::from_millis(500),
    );

    for n in (2..=26).step_by(2) {
        let circuit = circuits::random_circuit(n, 5, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

// The marginals terminal on the default backend, which had no row. Two
// fixtures because the cost splits by how much of it is the evolution: the
// ansatz spends most of the row applying gates, the GHZ chain almost none, so
// the readout shows up at a different fraction of each.
fn bench_statevector_marginals(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/marginals");
    configure_group(&mut group);

    for &n in &[18usize, 20, 22] {
        let circuit = circuits::hardware_efficient_ansatz(n, 3, SEED);
        group.bench_with_input(BenchmarkId::new("hea_l3", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Statevector)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        });
    }

    for &n in &[18usize, 20, 22] {
        let circuit = circuits::ghz_circuit(n);
        group.bench_with_input(BenchmarkId::new("ghz", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Statevector)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

// Diagnostic row: the state is built once, so each row prices one partial
// trace over the complement of `k` qubits spread across the register, the
// threaded reduce included.
fn bench_statevector_rdm(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/rdm");
    configure_group(&mut group);

    let n = 20;
    let circuit = circuits::brickwork_circuit(n, 10, SEED);
    let mut backend = StatevectorBackend::new(SEED);
    backend.init(n, 0).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    for k in [1usize, 4, 8] {
        let subsystem: Vec<usize> = (0..k).map(|i| i * n / k).collect();
        group.bench_function(format!("{n}_k{k}"), |b| {
            b.iter(|| black_box(backend.reduced_density_matrix(&subsystem).unwrap()));
        });
    }

    group.finish();
}

// A Braket `state_vector` result reverses the basis index of every amplitude
// on the way out, since qubit 0 is the most significant bit there and the
// least significant one here. The circuit is a product state so the row is
// dominated by the export and the reversal rather than by the evolution.
fn bench_braket_state_vector(c: &mut Criterion) {
    let mut group = c.benchmark_group("braket/state_vector");
    configure_group(&mut group);

    for &n in &[20usize, 22] {
        let mut builder = prism_q::CircuitBuilder::new(n);
        for qubit in 0..n {
            builder.h(qubit);
        }
        let circuit = builder.build();
        let specs = [prism_q::circuit::braket::ResultSpec::StateVector];
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .seed(SEED)
                        .braket_results(&specs)
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

// ---- Stabilizer backend ----

fn bench_stabilizer_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer/scaling");
    configure_group(&mut group);

    for &n in &[10, 50, 100, 500, 1000, 5000] {
        let circuit = random_clifford_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Stabilizer, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

// Long-range Clifford pairs, where the two halves of a CX land in different
// tableau words. Every entangling gate in `stabilizer/scaling` is
// nearest-neighbour, so the batched cross-word kernel runs there only on the
// pairs that happen to straddle a word boundary. 5000 is left out: at depth 10
// the sparse gate index carries that width to the end of the circuit and the
// cross-word kernel never runs, and the depth that hands the run over costs a
// second per iteration.
fn bench_stabilizer_random_pairs(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer/random_pairs");
    configure_group(&mut group);

    for &n in &[500, 1000] {
        let circuit = circuits::clifford_random_pairs(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Stabilizer, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

// `stabilizer/random_pairs` at depths 50 and 100; every other `stabilizer/*`
// gate row is depth 10.
fn bench_stabilizer_random_pairs_deep(c: &mut Criterion) {
    for depth in [50, 100] {
        let mut group = c.benchmark_group(format!("stabilizer/random_pairs_d{depth}"));
        configure_group(&mut group);

        for &n in &[500, 1000] {
            let circuit = circuits::clifford_random_pairs(n, depth, SEED);
            group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Stabilizer, circ, 42).unwrap();
                });
            });
        }
        group.finish();
    }
}

fn bench_stabilizer_measurement(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer/measurement");
    configure_group(&mut group);

    for &n in &[10, 50, 100, 500, 1000, 5000] {
        let mut circuit = circuits::ghz_circuit(n);
        circuit.measure_all();

        group.bench_with_input(
            BenchmarkId::new("ghz_measure_all", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Stabilizer, circ, 42).unwrap();
                });
            },
        );
    }

    // Every qubit of a CNOT wall collapses at random, where the GHZ chain
    // collapses once and reads the rest off deterministically. That makes the
    // per-collapse index maintenance the cost, and nothing else in the corpus
    // drives a run of random collapses this long.
    for &n in &[1000, 2000, 4000] {
        let mut circuit = Circuit::new(n, n);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for d in 0..10 {
            let mut q = d % 2;
            while q + 1 < n {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
                q += 2;
            }
        }
        circuit.measure_all();

        group.bench_with_input(
            BenchmarkId::new("wall_measure_all", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Stabilizer, circ, 42).unwrap();
                });
            },
        );
    }

    // Three words per row keeps the run below the batched measurement path, so
    // each collapse goes through the per-instruction measurement on one dense
    // cluster where most outcomes are random.
    let n = 192;
    let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
    group.bench_with_input(
        BenchmarkId::new("single_cluster_measure_all", n),
        &circuit,
        |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Stabilizer, circ, 42).unwrap();
            });
        },
    );

    // Random pairs leave a dense tableau, so nearly every outcome is random and each
    // collapse rewrites most stabilizer rows, where the wall above keeps rows local.
    for &n in &[500, 1000] {
        let mut circuit = circuits::clifford_random_pairs(n, 20, SEED);
        circuit.measure_all();
        group.bench_with_input(
            BenchmarkId::new("dense_measure_all", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Stabilizer, circ, 42).unwrap();
                });
            },
        );
    }
    group.finish();
}

// The dense terminals alone, on a tableau prepared outside the timed loop. Every
// brick CX is placed, so the factored backend holds one cluster and both
// backends reduce the same width.
fn bench_stabilizer_dense_terminals(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer/dense_terminal");
    configure_group(&mut group);

    let n = 18;
    let circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
    let mut stab = prism_q::StabilizerBackend::new(42);
    sim::run_on(&mut stab, &circuit).unwrap();
    let mut fstab = prism_q::FactoredStabilizerBackend::new(42);
    sim::run_on(&mut fstab, &circuit).unwrap();

    let backends: [(&str, &dyn Backend); 2] =
        [("stabilizer", &stab), ("factored_stabilizer", &fstab)];
    for (name, backend) in backends {
        group.bench_function(BenchmarkId::new(format!("{name}_probabilities"), n), |b| {
            b.iter(|| black_box(backend.probabilities().unwrap()));
        });
        group.bench_function(BenchmarkId::new(format!("{name}_statevector"), n), |b| {
            b.iter(|| black_box(backend.export_statevector().unwrap()));
        });
    }
    group.finish();
}

// ---- Factored stabilizer backend ----

fn bench_factored_stabilizer_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/scaling");
    configure_group(&mut group);

    for &n in &[10, 50, 100, 500, 1000] {
        let circuit = random_clifford_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

// `random_clifford_circuit` places each brick CX with probability one half, so
// after ten layers roughly one bond in thirty stays open and the clusters
// settle near thirty qubits: below the word-batching floor, and small enough
// that a full sweep is cache-resident. This fixture places every CX, so the
// register collapses to one cluster and the rows price the regime where this
// backend degenerates to a single wide tableau.
//
// Two depths because the cost splits in two there. The cluster forms in the
// second layer whatever the depth, so `d10` is dominated by the merge chain
// that builds it and `d40` by the gate stream that follows.
fn bench_factored_stabilizer_single_cluster(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/single_cluster");
    configure_group(&mut group);

    for &depth in &[10usize, 40] {
        for &n in &[256usize, 500, 1000] {
            let circuit = circuits::clifford_heavy_circuit(n, depth, SEED);
            group.bench_with_input(
                BenchmarkId::new(format!("d{depth}"), n),
                &circuit,
                |b, circ| {
                    b.iter(|| {
                        run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
                    });
                },
            );
        }
    }
    group.finish();
}

fn bench_factored_stabilizer_local(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/local_blocks");
    configure_group(&mut group);

    for &(blocks, block_size) in &[(5, 2), (5, 4), (10, 5), (20, 5), (50, 5)] {
        let n = blocks * block_size;
        let circuit = circuits::local_clifford_blocks(blocks, block_size, 10, SEED);
        group.bench_with_input(
            BenchmarkId::new(format!("{}x{}", blocks, block_size), n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
                });
            },
        );
    }
    group.finish();
}

fn bench_factored_stabilizer_measurement(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/measurement");
    configure_group(&mut group);

    for &n in &[10, 50, 100, 500] {
        let mut circuit = circuits::ghz_circuit(n);
        circuit.measure_all();

        group.bench_with_input(
            BenchmarkId::new("ghz_measure_all", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
                });
            },
        );
    }

    for &n in &[50, 100, 500] {
        let circuit = interleaved_measure_chain_circuit(n, 10, n);
        group.bench_with_input(
            BenchmarkId::new("interleaved_chain_r10", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
                });
            },
        );

        let lean = interleaved_measure_chain_circuit(n, 10, 2);
        group.bench_with_input(
            BenchmarkId::new("interleaved_chain_lean_r10", n),
            &lean,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
                });
            },
        );
    }

    // One cluster over the whole register, then every qubit measured in turn.
    // Most collapses are random and each lands on the cluster that is left, so
    // the per-measurement cost on a wide cluster is what these rows price.
    for &n in &[256, 512] {
        let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
        group.bench_with_input(
            BenchmarkId::new("single_cluster_measure_all", n),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::FactoredStabilizer, circ, 42).unwrap();
                });
            },
        );
    }
    group.finish();
}

// Bell pairs cut between the two halves of the register: no pair straddles
// the cut, so no cluster reaches the rank kernel and the rows price the work
// of sorting the subsystem's qubits by cluster across thousands of clusters.
fn bench_factored_stabilizer_cut_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored_stabilizer/cut_rank");
    configure_group(&mut group);

    for &n in &[2000usize, 8000] {
        let circuit = circuits::independent_bell_pairs(n / 2);
        let mut backend = prism_q::FactoredStabilizerBackend::new(42);
        sim::run_on(&mut backend, &circuit).unwrap();
        let subsystem: Vec<usize> = (0..n / 2).collect();
        group.bench_function(BenchmarkId::new("bell_pairs_half", n), |b| {
            b.iter(|| black_box(backend.entanglement_entropy(&subsystem).unwrap()));
        });
    }
    group.finish();
}

// ---- Sparse backend ----

fn bench_sparse_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/random_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Sparse, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

/// One Z term keeps the readout at one map walk, so the rows price the gate
/// kernels rather than a dense probability export whose presence would depend
/// on the host memory cap.
fn z0_observable() -> Vec<Vec<PauliTerm>> {
    vec![vec![PauliTerm::new(0, PauliAxis::Z)]]
}

fn bench_sparse_walk(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/walk_k12");
    configure_group(&mut group);

    let observables = z0_observable();
    for &n in &[32, 48, 64] {
        let circuit = circuits::sparse_walk_circuit(n, 12, 5, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Sparse)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// Map against dense on one workload as the H prefix widens: entries go
/// 2^8 to 2^20 on a 20-qubit register while the layer stream stays identical,
/// so the pair of arms traces the load-factor crossover.
fn bench_sparse_densify(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/densify");
    configure_group(&mut group);

    let observables = z0_observable();
    for &k in &[8, 12, 14, 16, 18, 20] {
        let circuit = circuits::sparse_walk_circuit(20, k, 2, SEED);
        for (arm, kind) in [
            ("map", BackendKind::Sparse),
            ("dense", BackendKind::Statevector),
        ] {
            group.bench_with_input(BenchmarkId::new(arm, k), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(42)
                            .expectation_values(&observables)
                            .unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

// ---- MPS backend ----

fn bench_mps_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/random_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 16, 20] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Mps { max_bond_dim: 64 }, circ, 42).unwrap();
            });
        });
    }

    // Bond 256 is the Auto-dispatch and Python default. This family peaks at
    // bond 4, far below either cap, so the row does the same work as the 64-cap
    // row and guards against the cap entering the cost path.
    let circuit = circuits::random_circuit(20, 10, SEED);
    group.bench_with_input(BenchmarkId::new("b256", 20), &circuit, |b, circ| {
        b.iter(|| {
            run_with(BackendKind::Mps { max_bond_dim: 256 }, circ, 42).unwrap();
        });
    });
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
    group.finish();
}

fn bench_mps_linear_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps/linear_chain_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 16, 32, 64] {
        let circuit = dense_entanglement_circuit(n, 10);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Mps { max_bond_dim: 64 }, circ, 42).unwrap();
            });
        });
    }

    group.finish();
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

    let meas_reset = mps_measure_reset_circuit(32, 3);
    group.bench_function("measure_reset_32q_r3", |b| {
        b.iter(|| run_mps_apply_only(&meas_reset, 64));
    });

    // The same shape at bond: the row above peaks at bond one, so it cannot
    // reach the walk a measurement leaves behind. Shape pinned in
    // `tests/integration/bench_fixture_routing.rs`.
    let meas_brickwork = mps_measured_brickwork_circuit(16, 3);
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

// ---- Native shot sampling on the polynomial-state backends ----

/// Sizes past the dense probability cap, where the sampler is the only path to
/// a bitstring. The 24q row stays inside the cap so the polynomial cost can be
/// read against the dense route on the same circuit family.
const SAMPLING_QUBITS: [usize; 4] = [24, 32, 48, 64];

const SAMPLING_SHOTS: usize = 1_000;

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

/// Shot count for both sparse sampling groups: sized so the sampling loop is
/// roughly half of a populated row (measured against the bare run of the same
/// fixture), and high enough to lift the empty-map rows off the microsecond
/// scale this host cannot resolve.
const SPARSE_SAMPLING_SHOTS: usize = 20_000;

/// Two map entries, so the rows price shot conversion, not sampling over a
/// populated map; `sparse/sampling_k12` holds the populated case.
fn bench_sparse_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/sampling");
    configure_group(&mut group);

    for &n in &SAMPLING_QUBITS {
        let circuit = with_terminal_measurements(circuits::ghz_circuit(n));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(BackendKind::Sparse, circ, SPARSE_SAMPLING_SHOTS, SEED).unwrap(),
                )
            });
        });
    }
    group.finish();
}

fn bench_sparse_sampling_populated(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/sampling_k12");
    configure_group(&mut group);

    for &n in &[32, 64] {
        let circuit = with_terminal_measurements(circuits::sparse_walk_circuit(n, 12, 2, SEED));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(BackendKind::Sparse, circ, SPARSE_SAMPLING_SHOTS, SEED).unwrap(),
                )
            });
        });
    }
    group.finish();
}

/// Trajectory noise on the map, over the `sparse/sampling_k12` fixture. The
/// damping jump is neither diagonal nor antidiagonal, so it takes the general
/// branch of the single-qubit kernel, and the no-jump branch is a sub-unit
/// diagonal that pays a prune pass; both send a basis state to at most one, so
/// the map stays at or under 4096 entries. The depolarizing arm runs the same
/// trajectory engine with X, Y and Z alone, none of which reach either path,
/// so it is the group's control.
fn bench_sparse_noisy_walk(c: &mut Criterion) {
    let mut group = c.benchmark_group("sparse/noisy_walk_k12");
    configure_group(&mut group);

    for &n in &[32, 64] {
        let circuit = with_terminal_measurements(circuits::sparse_walk_circuit(n, 12, 2, SEED));
        let damping = prism_q::NoiseModel::with_amplitude_damping(&circuit, 0.01);
        let depolarizing = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        for (arm, noise) in [
            ("amplitude_damping", &damping),
            ("depolarizing", &depolarizing),
        ] {
            group.bench_with_input(BenchmarkId::new(arm, n), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        run_shots_with_noise(BackendKind::Sparse, circ, noise, 32, SEED).unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

const NATIVE_COUNTS_SHOTS: usize = 100_000;

/// `sample_counts` on the native samplers, over the `mps/sampling` and sparse
/// sampling fixtures. The GHZ row has two outcomes and a near-empty map, so it
/// prices the histogram alone; the walk row holds up to 4096 outcomes.
fn bench_native_counts(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_counts");
    configure_group(&mut group);

    let rows = [
        (
            "mps/dense_d4_24",
            BackendKind::Mps { max_bond_dim: 32 },
            with_terminal_measurements(dense_entanglement_circuit(24, 4)),
        ),
        (
            "sparse/ghz_64",
            BackendKind::Sparse,
            with_terminal_measurements(circuits::ghz_circuit(64)),
        ),
        (
            "sparse/walk_k12_64",
            BackendKind::Sparse,
            with_terminal_measurements(circuits::sparse_walk_circuit(64, 12, 2, SEED)),
        ),
    ];
    for (label, kind, circuit) in rows {
        group.bench_with_input(
            BenchmarkId::new(label, NATIVE_COUNTS_SHOTS),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(SEED)
                            .sample_counts(NATIVE_COUNTS_SHOTS)
                            .unwrap(),
                    )
                });
            },
        );
    }
    group.finish();
}

// ---- Product state backend ----

fn bench_product_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/scaling_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 16, 32, 64, 128, 256] {
        let circuit = random_single_qubit_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::ProductState, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

/// Product sampling is `O(shots·n)` with no `2^n` term anywhere, so the widths
/// go past where the other samplers stop. The row exists to show the cost is
/// linear in `n`: each step doubles the width and should double the time.
const PRODUCT_SAMPLING_QUBITS: [usize; 4] = [64, 128, 256, 512];

fn bench_product_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/sampling");
    configure_group(&mut group);

    for &n in &PRODUCT_SAMPLING_QUBITS {
        let circuit = with_terminal_measurements(random_single_qubit_circuit(n, 10, SEED));
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with(BackendKind::ProductState, circ, SAMPLING_SHOTS, SEED).unwrap(),
                )
            });
        });
    }
    group.finish();
}

// The product backend's own Pauli evaluation, `O(1)` per factor: `pauli` asks for a `Z`
// on every qubit and an `XX` on every bond, `marginals` takes the per-qubit `Z` route
// that skips the dense probability vector.
fn bench_product_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/expectation");
    configure_group(&mut group);

    for &n in &PRODUCT_SAMPLING_QUBITS {
        let circuit = circuits::single_qubit_rotation_circuit(n, 10, SEED);
        let observables = product_observables(n);
        group.bench_with_input(BenchmarkId::new("pauli", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::ProductState)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("marginals", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::ProductState)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        });
    }
    group.finish();
}

const PRODUCT_NOISY_SHOTS: usize = 100;

// One product state per shot with a depolarizing draw after every gate, the trajectory
// loop with no `2^n` term to hide it.
fn bench_product_noisy_trajectory(c: &mut Criterion) {
    let mut group = c.benchmark_group("product/noisy_trajectory");
    configure_group(&mut group);

    for &n in &PRODUCT_SAMPLING_QUBITS {
        let mut circuit = circuits::single_qubit_rotation_circuit(n, 10, SEED);
        circuit.measure_all();
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    run_shots_with_noise(
                        BackendKind::ProductState,
                        circ,
                        &noise,
                        PRODUCT_NOISY_SHOTS,
                        SEED,
                    )
                    .unwrap(),
                )
            });
        });
    }
    group.finish();
}

// ---- Tensor Network backend ----

fn bench_tn_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/random_d10");
    configure_group(&mut group);

    for &n in &[4, 8, 12] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::TensorNetwork, circ, 42).unwrap();
            });
        });
    }
    group.finish();
}

fn bench_tn_linear_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/linear_chain");
    configure_group(&mut group);

    for &n in &[4, 8, 12] {
        let circuit = dense_entanglement_circuit(n, 5);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::TensorNetwork, circ, 42).unwrap();
            });
        });
    }
    group.finish();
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
/// At seven layers the plain greedy tree is non-monotonic in width, peaking at
/// 16.8M elements at 30 and 50 qubits against 1.05M at 40. The noisy restarts
/// and the fused-circuit plan bring the tree these rows contract to 1.05M
/// elements at 30 and 40 qubits and 2.1M at 50. A planner change moves these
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
#[cfg(feature = "bench-internal")]
fn bench_tn_sliced_contraction(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/sliced_hea_l7");
    configure_group(&mut group);

    for (label, n, cap) in [("50", 50, 1 << 20), ("40_cap18", 40, 1 << 18)] {
        let circuit = circuits::hardware_efficient_ansatz(n, 7, SEED);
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

/// Mid-circuit measurement on a chain, where the measurement path's cost
/// lands mid-run rather than at the terminal readout.
fn bench_tn_midmeasure_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("tn/midmeasure_chain");
    configure_group(&mut group);

    for &n in &[16, 20] {
        let circuit = mid_measured_chain(n, 4);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::TensorNetwork, circ, 42).unwrap();
            });
        });
    }
    group.finish();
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
    group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
        b.iter(|| {
            run_shots_with_noise(BackendKind::TensorNetwork, circ, &noise, 100, 42).unwrap();
        });
    });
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
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_shots_with(BackendKind::TensorNetwork, circ, 32, 42).unwrap();
            });
        });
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
            group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                b.iter(|| {
                    run_with(kind.clone(), circ, 42).unwrap();
                });
            });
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
            group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                b.iter(|| {
                    run_with(kind.clone(), circ, 42).unwrap();
                });
            });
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
    let two_local = |n: usize| -> Vec<Vec<PauliTerm>> {
        (0..8)
            .map(|k| {
                let a = (k * n / 8) % n;
                let b = (a + n / 3 + 1) % n;
                vec![PauliTerm::z(a), PauliTerm::z(b)]
            })
            .collect()
    };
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
        group.bench_with_input(BenchmarkId::new("auto", &id), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
        group.bench_with_input(BenchmarkId::new("decomposed", &id), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Stabilizer, circ, 42).unwrap();
            });
        });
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
        group.bench_with_input(BenchmarkId::new("auto", &id), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
        group.bench_with_input(BenchmarkId::new("statevector", &id), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Statevector, circ, 42).unwrap();
            });
        });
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

fn bench_auto_random(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/random_d10");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16, 18, 20] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_qft(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/qft_like");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16] {
        let circuit = qft_like_circuit(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_qft_textbook(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/qft_textbook");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16, 18, 20, 22] {
        let circuit = circuits::qft_circuit(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_qpe(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/qpe_t_gate");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16, 18, 20, 22] {
        let circuit = circuits::phase_estimation_circuit(n);
        let label = format!("{}q", n);
        group.bench_with_input(BenchmarkId::from_parameter(label), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_hea(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/hea_l5");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16, 18, 20] {
        let circuit = circuits::hardware_efficient_ansatz(n, 5, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_clifford(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_d10");
    configure_group(&mut group);

    for &n in &[4, 6, 8, 10, 12, 14, 16, 18, 20] {
        let circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
    }

    group.finish();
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
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_with(BackendKind::Auto, circ, 42).unwrap();
            });
        });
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
    ];
    for (name, circuit) in cases {
        let circuit = with_terminal_measurements(circuit);
        group.bench_with_input(BenchmarkId::from_parameter(name), &circuit, |b, circ| {
            b.iter(|| black_box(run_shots_with(BackendKind::Auto, circ, 1024, SEED).unwrap()));
        });
    }

    group.finish();
}

// ---- Decomposition benchmarks ----

fn bench_decomposition(c: &mut Criterion) {
    let mut group = c.benchmark_group("decomposition");
    configure_group(&mut group);

    for &total_q in &[8, 12, 16, 20] {
        let n_pairs = total_q / 2;
        let circuit = circuits::independent_bell_pairs(n_pairs);

        group.bench_with_input(
            BenchmarkId::new("bell_decomposed", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Statevector, circ, 42).unwrap();
                });
            },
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

        group.bench_with_input(
            BenchmarkId::new(format!("20q_block{}_decomposed", block_size), block_size),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_with(BackendKind::Statevector, circ, 42).unwrap();
                });
            },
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

    group.finish();
}

// ---- Adjoint gradient benchmarks ----

/// A small weighted Z-chain Hamiltonian over the first few qubits.
fn z_chain_hamiltonian(n: usize) -> PauliObservable {
    PauliObservable::from_terms(
        (0..n - 1).map(|q| (1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)])),
    )
    .unwrap()
}

/// Add `delta` to the angle of every gate bound to parameter `slot`.
fn shift_slot(circuit: &Circuit, params: &Parameters, slot: usize, delta: f64) -> Circuit {
    let mut out = circuit.clone();
    for link in params.links().iter().filter(|l| l.slot == slot) {
        if let Instruction::Gate {
            gate: Gate::Rx(t) | Gate::Ry(t) | Gate::Rz(t) | Gate::Rzz(t) | Gate::P(t),
            ..
        } = &mut out.instructions[link.instruction]
        {
            *t += delta;
        }
    }
    out
}

/// Central finite-difference gradient over all parameters, the current user
/// alternative to the adjoint method (two forward expectation runs per slot).
fn finite_diff_gradient(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
) -> Vec<f64> {
    let hamiltonian = hamiltonian.terms();
    let observables: Vec<Vec<PauliTerm>> = hamiltonian.iter().map(|(_, p)| p.clone()).collect();
    let eps = 1e-5;
    let expval = |c: &Circuit| -> f64 {
        let per_term = run_expectation_values(c, &observables, 42).unwrap();
        hamiltonian
            .iter()
            .zip(per_term)
            .map(|((coeff, _), v)| coeff * v)
            .sum()
    };
    (0..params.num_slots())
        .map(|slot| {
            let plus = expval(&shift_slot(circuit, params, slot, eps));
            let minus = expval(&shift_slot(circuit, params, slot, -eps));
            (plus - minus) / (2.0 * eps)
        })
        .collect()
}

fn bench_gradient(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/hea_l2");
    configure_group(&mut group);

    for &n in &[14, 18, 20, 22] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let params = Parameters::all_rotations(&circuit);
        let ham = z_chain_hamiltonian(n);

        group.bench_with_input(BenchmarkId::new("adjoint", n), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient(circ, &ham, &params, 42).unwrap()));
        });
        group.bench_with_input(BenchmarkId::new("finitediff", n), &circuit, |b, circ| {
            b.iter(|| black_box(finite_diff_gradient(circ, &ham, &params)));
        });
        group.bench_with_input(BenchmarkId::new("paramshift", n), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient_shift(circ, &ham, &params, 42).unwrap()));
        });
    }

    group.finish();
}

/// Parameter shift under a noise model: every evaluation evolves the exact
/// mixture, so two linked slots cost five density-matrix evolutions.
fn bench_gradient_density_matrix(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/density_matrix");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let circuit = circuits::hardware_efficient_ansatz(n, 1, SEED);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        let mut params = Parameters::new(2);
        params.link(0, 0);
        params.link(1, 1);
        let ham = z_chain_hamiltonian(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .noise(&noise)
                        .seed(SEED)
                        .expectation_gradient_shift(&ham, &params)
                        .unwrap(),
                )
            });
        });
    }

    group.finish();
}

fn bench_gradient_qaoa(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/qaoa_l1");
    configure_group(&mut group);

    for &n in &[14, 18, 20] {
        let circuit = circuits::qaoa_circuit(n, 1, SEED);
        let params = Parameters::all_rotations(&circuit);
        let ham = z_chain_hamiltonian(n);

        group.bench_with_input(BenchmarkId::new("adjoint", n), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient(circ, &ham, &params, 42).unwrap()));
        });
        group.bench_with_input(BenchmarkId::new("finitediff", n), &circuit, |b, circ| {
            b.iter(|| black_box(finite_diff_gradient(circ, &ham, &params)));
        });
    }

    group.finish();
}

/// A fixed entangling prefix (non-trainable) followed by a trainable
/// single-qubit-rotation layer, with a local single-qubit observable. Exercises
/// the backward-sweep early termination (prefix skipped) and light-cone
/// sandwich pruning (only the in-cone trainable gate contributes).
fn prefix_local_circuit(n: usize, prefix_layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for layer in 0..prefix_layers {
        for q in 0..n {
            c.add_gate(Gate::H, &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    for q in 0..n {
        c.add_gate(Gate::Ry(0.1 + 0.01 * q as f64), &[q]);
    }
    c
}

fn bench_gradient_prefix(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/prefix_local");
    configure_group(&mut group);

    for &n in &[16, 18, 20] {
        let circuit = prefix_local_circuit(n, 6);
        let params = Parameters::all_rotations(&circuit);
        let ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();

        group.bench_with_input(BenchmarkId::new("adjoint", n), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient(circ, &ham, &params, 42).unwrap()));
        });
    }

    group.finish();
}

/// Parameter shift on either side of the kernels' parallel floor: below 14 qubits
/// the `2P` shifted evaluations split across workers, from 14 up each runs on
/// parallel kernels.
fn bench_gradient_shift_small(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/shift_small");
    configure_group(&mut group);

    for &n in &[8, 10, 12, 14, 16] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let params = Parameters::all_rotations(&circuit);
        let ham = z_chain_hamiltonian(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient_shift(circ, &ham, &params, 42).unwrap()));
        });
    }

    group.finish();
}

/// A 200-point parameter sweep: one ansatz shape, fresh angles per point. `loop`
/// runs each circuit on its own and is the control for `run_batch`.
fn bench_batch_sweep(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch/hea_l2_sweep");
    configure_group(&mut group);

    for &n in &[4, 8, 10, 12, 14, 16, 18] {
        // 50 points at 18 qubits keeps an iteration under about 500 ms.
        let points: u64 = if n >= 18 { 50 } else { 200 };
        let sweep: Vec<Circuit> = (0..points)
            .map(|k| circuits::hardware_efficient_ansatz(n, 2, SEED + k))
            .collect();
        group.bench_with_input(BenchmarkId::new("run_batch", n), &sweep, |b, sweep| {
            b.iter(|| black_box(sim::run_batch(sweep, BackendKind::Auto, SEED).unwrap()));
        });
        group.bench_with_input(BenchmarkId::new("loop", n), &sweep, |b, sweep| {
            b.iter(|| {
                for circ in sweep {
                    black_box(run_with(BackendKind::Auto, circ, SEED).unwrap());
                }
            });
        });
    }

    group.finish();
}

/// `count` bindings for `params`, each drawn uniformly from `[0, 2pi)` on its
/// own seeded stream.
fn binding_points(params: &Parameters, count: u64) -> Vec<Vec<f64>> {
    (0..count)
        .map(|k| {
            let mut rng = ChaCha8Rng::seed_from_u64(SEED.wrapping_add(k));
            (0..params.num_slots())
                .map(|_| rng.random::<f64>() * std::f64::consts::TAU)
                .collect()
        })
        .collect()
}

/// Twenty energy evaluations of a two-layer ansatz, the inner loop of a
/// variational optimizer. `simulate_loop` binds a fresh circuit and hands it to
/// `simulate`, which plans dispatch and fuses at every point. `prepared` calls
/// the terminal on a held [`PreparedCircuit`], which replays the fusion plan
/// into the backend it holds.
fn bench_prepared_energy(c: &mut Criterion) {
    const POINTS: u64 = 20;

    let mut group = c.benchmark_group("prepared/hea_l2_energy");
    configure_group(&mut group);

    for &n in &[8, 10, 12, 14] {
        let template = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let params = Parameters::all_rotations(&template);
        let points = binding_points(&params, POINTS);
        let hamiltonian = ising_hamiltonian(n);

        group.bench_function(BenchmarkId::new("simulate_loop", n), |b| {
            b.iter(|| {
                for values in &points {
                    let bound = params.bind(&template, values).unwrap();
                    let energy = sim::simulate(&bound)
                        .seed(SEED)
                        .observable_expectation(&hamiltonian)
                        .unwrap();
                    black_box(energy.mean);
                }
            });
        });
        group.bench_function(BenchmarkId::new("prepared", n), |b| {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            b.iter(|| {
                for values in &points {
                    let energy = prepared
                        .observable_expectation(values, &hamiltonian, SEED)
                        .unwrap();
                    black_box(energy.mean);
                }
            });
        });
    }

    group.finish();
}

/// `observable_variance` of a Hamiltonian through the default route, which lands on the
/// host statevector at these widths: one run, then `<H>` and `<H^2>` together.
fn bench_observable_variance(c: &mut Criterion) {
    let mut group = c.benchmark_group("observable/variance");
    configure_group(&mut group);
    for (name, build) in [
        ("tfim", ising_hamiltonian as fn(usize) -> PauliObservable),
        ("heisenberg", heisenberg_hamiltonian),
    ] {
        for &n in &[16, 20] {
            let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
            let observable = build(n);
            group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .seed(SEED)
                            .observable_variance(&observable)
                            .unwrap(),
                    )
                });
            });
        }
    }
    group.finish();
}

/// MaxCut cost on a ring: `n` `ZZ` edges, one Z-only commuting group.
fn maxcut_ring_hamiltonian(n: usize) -> PauliObservable {
    let edges = (0..n).map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z((q + 1) % n)]));
    PauliObservable::from_terms(edges.collect::<Vec<_>>()).unwrap()
}

/// One weighted-observable evaluation, mean and grouped variance, on a
/// two-layer ansatz held in a [`PreparedCircuit`] at a fixed binding, so the
/// row is the circuit run plus the reduction with no planning or fusion.
fn bench_observable_reduction(c: &mut Criterion) {
    let mut group = c.benchmark_group("observable");
    configure_group(&mut group);

    for (name, build) in [
        ("tfim", ising_hamiltonian as fn(usize) -> PauliObservable),
        ("maxcut_ring", maxcut_ring_hamiltonian),
        ("heisenberg", heisenberg_hamiltonian),
    ] {
        for &n in &[8, 10, 12, 14] {
            let template = circuits::hardware_efficient_ansatz(n, 2, SEED);
            let params = Parameters::all_rotations(&template);
            let values = binding_points(&params, 1).remove(0);
            let observable = build(n);
            let mut prepared = PreparedCircuit::new(template, params).unwrap();
            group.bench_function(BenchmarkId::new(name, n), |b| {
                b.iter(|| {
                    black_box(
                        prepared
                            .observable_expectation(&values, &observable, SEED)
                            .unwrap(),
                    )
                });
            });
        }
    }

    group.finish();
}

/// A 200-binding sweep of a two-layer ansatz through one [`PreparedCircuit`].
/// `prepared_loop` calls `run` per binding and is the control for
/// `prepared_many`, which splits the bindings across cores below 15 qubits.
fn bench_prepared_sweep(c: &mut Criterion) {
    const POINTS: u64 = 200;

    let mut group = c.benchmark_group("prepared/hea_l2_sweep");
    configure_group(&mut group);

    for &n in &[4, 8, 10, 12] {
        let template = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let params = Parameters::all_rotations(&template);
        let points = binding_points(&params, POINTS);

        group.bench_function(BenchmarkId::new("prepared_many", n), |b| {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            b.iter(|| black_box(prepared.run_many(&points, SEED).unwrap()));
        });
        group.bench_function(BenchmarkId::new("prepared_loop", n), |b| {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            b.iter(|| {
                for values in &points {
                    black_box(prepared.run(values, SEED).unwrap());
                }
            });
        });
    }

    group.finish();
}

// A Trotter ansatz over the largest Jordan-Wigner strings of the seeded
// two-body operator, on an alternating occupation reference. The recognizing
// constructor lowers the weight-1 and ZZ generators, so the stream mixes named
// rotations with `PauliRot` and the gradient runs over both.
fn vqe_ansatz(n: usize, generators: &[Vec<PauliTerm>], values: &[f64]) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for (theta, factors) in values.iter().zip(generators) {
        c.add_pauli_rotation(*theta, factors);
    }
    c
}

/// One variational loop iteration: evaluate the weighted observable, take the
/// adjoint gradient, step the parameters.
///
/// `rebuild` constructs the ansatz at every iteration, which is what a loop
/// without a parameter surface does; `bind` holds one [`PreparedCircuit`] and
/// rebinds. Both arms live in this one binary so an A/B compares them without a
/// second build; see `benches/README.md` on why a reference worktree cannot
/// resolve a change that adds linked code.
///
/// The `sweep_setup` group times the same two arms with no simulation. This one
/// pays the evaluation and gradient cost the setup is amortized over, so the two
/// rows together say what share of a real iteration the parameter surface moves.
fn bench_vqe_loop(c: &mut Criterion) {
    const GENERATORS: usize = 16;
    const OBSERVABLE_TERMS: usize = 64;
    const LEARNING_RATE: f64 = 0.01;

    let mut group = c.benchmark_group("vqe");
    configure_group(&mut group);

    for &n in &[12, 16] {
        let terms = circuits::jordan_wigner_hamiltonian(n, OBSERVABLE_TERMS, SEED);
        let observable = PauliObservable::from_terms(terms.clone()).unwrap();
        let generators: Vec<Vec<PauliTerm>> = terms
            .iter()
            .map(|(_, factors)| factors.clone())
            .filter(|factors| !factors.is_empty())
            .take(GENERATORS)
            .collect();
        let values: Vec<f64> = (0..generators.len())
            .map(|k| 0.05 + 0.01 * k as f64)
            .collect();

        let template = vqe_ansatz(n, &generators, &values);
        let params = Parameters::all_rotations(&template);

        let iteration = |circuit: &Circuit| {
            let energy = run_observable_expectation(circuit, &observable, 42).unwrap();
            let grad = run_expectation_gradient(circuit, &observable, &params, 42).unwrap();
            let stepped: Vec<f64> = values
                .iter()
                .zip(&grad.gradient)
                .map(|(v, g)| v - LEARNING_RATE * g)
                .collect();
            (energy.mean, stepped)
        };

        group.bench_function(BenchmarkId::new("rebuild", n), |b| {
            b.iter(|| {
                let circuit = vqe_ansatz(n, &generators, &values);
                black_box(iteration(&circuit));
            });
        });

        group.bench_function(BenchmarkId::new("bind", n), |b| {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            b.iter(|| {
                let circuit = prepared.bind(&values).unwrap();
                black_box(iteration(circuit));
            });
        });
    }

    group.finish();
}

fn bench_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("expectation/pauli_sum");
    configure_group(&mut group);

    for &n in &[14, 16, 18, 20] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observables: Vec<Vec<PauliTerm>> = (0..n - 1)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .collect();

        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_values(circ, &observables, 42).unwrap()));
        });
    }

    group.finish();
}

/// `expectation/pauli_sum` runs `Auto` and resolves to the statevector family,
/// so it never reaches the factored observable path. `hardware_efficient_ansatz`
/// is one connected component, so the factored state is a single sub-state
/// spanning every qubit.
fn bench_expectation_factored(c: &mut Criterion) {
    let mut group = c.benchmark_group("expectation/pauli_sum_factored");
    configure_group(&mut group);

    for &n in &[16, 20] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observables: Vec<Vec<PauliTerm>> = (0..n - 1)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .collect();

        for &(name, ref kind) in &[
            ("factored", BackendKind::Factored),
            ("statevector", BackendKind::Statevector),
        ] {
            group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(kind.clone())
                            .seed(42)
                            .expectation_values(&observables)
                            .unwrap(),
                    )
                });
            });
        }
    }

    group.finish();
}

/// Observable evaluation on the backends that answer from their own
/// representation instead of a dense amplitude buffer. Same circuit family and
/// observable shape as `expectation/pauli_sum_factored`, with the same
/// `statevector` control arm; sparse stops at 16 qubits because its state is
/// dense here and the per-observable walk is a hash lookup per stored
/// amplitude.
fn bench_expectation_native(c: &mut Criterion) {
    for &(group_name, ref kind, ref sizes) in &[
        (
            "expectation/pauli_sum_sparse",
            BackendKind::Sparse,
            vec![12usize, 16],
        ),
        (
            "expectation/pauli_sum_mps",
            BackendKind::Mps { max_bond_dim: 64 },
            vec![16usize, 20],
        ),
    ] {
        let mut group = c.benchmark_group(group_name);
        configure_group(&mut group);

        for &n in sizes {
            let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
            let observables: Vec<Vec<PauliTerm>> = (0..n - 1)
                .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
                .collect();

            for &(name, ref arm) in &[
                ("native", kind.clone()),
                ("statevector", BackendKind::Statevector),
            ] {
                group.bench_with_input(BenchmarkId::new(name, n), &circuit, |b, circ| {
                    b.iter(|| {
                        black_box(
                            sim::simulate(circ)
                                .backend(arm.clone())
                                .seed(42)
                                .expectation_values(&observables)
                                .unwrap(),
                        )
                    });
                });
            }
        }

        group.finish();
    }
}

/// Observable evaluation on a prepared density matrix.
///
/// Evolution is outside the timed section here, unlike the groups above. A
/// `4^n` buffer costs seconds to evolve and microseconds to read observables
/// off, so a whole-pipeline row cannot resolve a change to the reduction.
/// No in-group control arm: the statevector answers observables through the
/// simulation helper rather than the trait method, so it cannot be timed on
/// the same footing. The statevector arms of the groups above serve instead.
///
/// The `jordan_wigner` rows read the seeded operator of
/// `expectation/pauli_sum_grouped` off the mixture, capped at 2000 strings: 1329
/// at 10 qubits and 2000 at 12. Each evolves its state the first time a filter
/// selects it: the 12-qubit buffer is 256 MB, and setup outside a routine runs on
/// every invocation of this target.
fn bench_expectation_density_matrix(c: &mut Criterion) {
    use prism_q::backend::Backend;
    use prism_q::backend::density_matrix::DensityMatrixBackend;

    let mut group = c.benchmark_group("expectation/pauli_sum_density_matrix");
    configure_group(&mut group);

    for &n in &[8usize, 10] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observables: Vec<Vec<PauliTerm>> = (0..n - 1)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .collect();

        let mut dm = DensityMatrixBackend::new(SEED);
        sim::run_on(&mut dm, &circuit).unwrap();
        group.bench_with_input(BenchmarkId::new("native", n), &dm, |b, backend| {
            b.iter(|| black_box(backend.pauli_expectations(&observables).unwrap()));
        });
    }

    for &n in &[10usize, 12] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observables: Vec<Vec<PauliTerm>> = circuits::jordan_wigner_hamiltonian(n, 2000, SEED)
            .into_iter()
            .map(|(_, factors)| factors)
            .collect();

        let mut prepared = None;
        group.bench_function(BenchmarkId::new("jordan_wigner", n), |b| {
            let dm = prepared.get_or_insert_with(|| {
                let mut dm = DensityMatrixBackend::new(SEED);
                sim::run_on(&mut dm, &circuit).unwrap();
                dm
            });
            b.iter(|| black_box(dm.pauli_expectations(&observables).unwrap()));
        });
    }

    group.finish();
}

/// Pauli strings on a prepared register of many independent clusters, every
/// string confined to the first cluster or two. The factored-stabilizer rows
/// leave each cluster's destabilizers stale after its gates, so the cost of a
/// call is the clusters it rebuilds; the factored rows hold one sub-state per
/// qubit, so it is the per-string work outside the touched sub-states.
fn bench_expectation_clustered(c: &mut Criterion) {
    let mut group = c.benchmark_group("expectation/pauli_strings_clustered");
    configure_group(&mut group);

    for &(blocks, block_size) in &[(16usize, 32usize), (16, 128)] {
        let n = blocks * block_size;
        let circuit = circuits::local_clifford_blocks(blocks, block_size, 10, SEED);
        let mut backend = prism_q::FactoredStabilizerBackend::new(42);
        sim::run_on(&mut backend, &circuit).unwrap();
        let observables: Vec<Vec<PauliTerm>> = (0..8)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::x(q + 1)])
            .collect();
        group.bench_function(
            BenchmarkId::new(format!("factored_stabilizer_{blocks}x{block_size}"), n),
            |b| b.iter(|| black_box(backend.pauli_expectations(&observables).unwrap())),
        );
    }

    for &n in &[256usize, 1024] {
        let circuit = circuits::single_qubit_rotation_circuit(n, 2, SEED);
        let mut backend = prism_q::FactoredBackend::new(42);
        sim::run_on(&mut backend, &circuit).unwrap();
        let observables: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
        group.bench_function(BenchmarkId::new("factored_product", n), |b| {
            b.iter(|| black_box(backend.pauli_expectations(&observables).unwrap()))
        });
    }

    group.finish();
}

/// Weighted-observable evaluation at a molecular-Hamiltonian term count:
/// 2000 Jordan-Wigner strings per size. The `grouped` arm is the
/// qubit-wise-commuting route with variance; the `ungrouped` control is the
/// pre-existing batched per-term path with weights applied caller-side, which
/// the grouped route shares no evaluation code with. Observable evaluation
/// dominates the iteration, not the circuit run.
fn bench_expectation_grouped(c: &mut Criterion) {
    let mut group = c.benchmark_group("expectation/pauli_sum_grouped");
    configure_group_timed(
        &mut group,
        10,
        Duration::from_secs(1),
        Duration::from_secs(10),
    );

    for &n in &[16, 20] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let terms = circuits::jordan_wigner_hamiltonian(n, 2000, SEED);
        let observable = PauliObservable::from_terms(terms.clone()).unwrap();
        let obs_vecs: Vec<Vec<PauliTerm>> =
            terms.iter().map(|(_, factors)| factors.clone()).collect();
        let coefficients: Vec<f64> = terms.iter().map(|(c, _)| *c).collect();

        group.bench_with_input(BenchmarkId::new("grouped", n), &circuit, |b, circ| {
            b.iter(|| black_box(run_observable_expectation(circ, &observable, 42).unwrap()));
        });
        group.bench_with_input(BenchmarkId::new("ungrouped", n), &circuit, |b, circ| {
            b.iter(|| {
                let values = run_expectation_values(circ, &obs_vecs, 42).unwrap();
                let mean: f64 = coefficients.iter().zip(&values).map(|(c, v)| c * v).sum();
                black_box(mean)
            });
        });
    }

    group.finish();
}

// ---- Factored backend benchmarks ----

fn bench_factored_random(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/random_d10");
    configure_group(&mut group);

    for &n in &[16, 20, 24] {
        let circuit = circuits::random_circuit(n, 10, SEED);

        group.bench_with_input(BenchmarkId::new("statevector", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Statevector, circ, 42).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("factored", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
        });
    }

    group.finish();
}

fn bench_factored_independent(c: &mut Criterion) {
    let mut group = c.benchmark_group("factored/independent");
    configure_group(&mut group);

    for &total_q in &[16, 20, 24] {
        let circuit = circuits::independent_random_blocks(total_q / 4, 4, 5, SEED);

        group.bench_with_input(
            BenchmarkId::new("statevector", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| run_with(BackendKind::Statevector, circ, 42).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new("factored", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
            },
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

        group.bench_with_input(
            BenchmarkId::new("statevector", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| run_with(BackendKind::Statevector, circ, 42).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new("factored", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
            },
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
        group.bench_with_input(BenchmarkId::new("statevector", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Statevector, circ, 42).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("factored", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
        });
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
            group.bench_with_input(
                BenchmarkId::new(format!("{n}q"), shots),
                &circuit,
                |b, circ| {
                    b.iter(|| {
                        black_box(run_shots_with(BackendKind::Factored, circ, shots, SEED).unwrap())
                    });
                },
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

        group.bench_with_input(BenchmarkId::new("statevector", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Statevector, circ, 42).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("factored", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
        });
        group.bench_with_input(
            BenchmarkId::new("factored_no_collapse", n),
            &control,
            |b, circ| {
                b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
            },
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
        group.bench_with_input(
            BenchmarkId::new("amplitude_damping", total_q),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_shots_with_noise(BackendKind::Factored, circ, &damping, 32, SEED).unwrap();
                });
            },
        );

        let thermal = thermal_noise_model(&circuit);
        group.bench_with_input(BenchmarkId::new("thermal", total_q), &circuit, |b, circ| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Factored, circ, &thermal, 32, SEED).unwrap();
            });
        });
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

        group.bench_with_input(BenchmarkId::new("statevector", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Statevector, circ, 42).unwrap());
        });
        group.bench_with_input(BenchmarkId::new("factored", n), &circuit, |b, circ| {
            b.iter(|| run_with(BackendKind::Factored, circ, 42).unwrap());
        });
    }

    group.finish();
}

fn stabilizer_rank_terminal_shot_circuit(n_qubits: usize, t_count: usize, seed: u64) -> Circuit {
    let mut circuit = random_t_insertion_circuit(n_qubits, t_count, seed);
    let measured = n_qubits.min(4);
    circuit.num_classical_bits = measured;
    for q in 0..measured {
        circuit.add_measure(q, q);
    }
    circuit
}

fn bench_stabilizer_rank_shot_case(
    group: &mut criterion::BenchmarkGroup<criterion::measurement::WallTime>,
    n_qubits: usize,
    t_count: usize,
    shot_count: usize,
) {
    let branch_count = 1usize << t_count;
    let terminal = stabilizer_rank_terminal_shot_circuit(n_qubits, t_count, SEED);
    let id = format!("{n_qubits}q_chi{branch_count}_{shot_count}shots");
    group.bench_function(BenchmarkId::new("shots_terminal", &id), |b| {
        b.iter(|| {
            run_shots_with(
                BackendKind::StabilizerRank,
                black_box(&terminal),
                black_box(shot_count),
                SEED,
            )
            .unwrap();
        });
    });

    let mid = stabilizer_rank_mid_circuit_shot_circuit(n_qubits, t_count, SEED);
    group.bench_function(BenchmarkId::new("shots_mid_circuit", &id), |b| {
        b.iter(|| {
            run_shots_with(
                BackendKind::StabilizerRank,
                black_box(&mid),
                black_box(shot_count),
                SEED,
            )
            .unwrap();
        });
    });
}

fn bench_clifford_t(c: &mut Criterion) {
    let mut group = c.benchmark_group("clifford_t");
    configure_group(&mut group);

    let n = 10;
    for &t in &[1, 2, 4, 8, 12] {
        let circuit = random_t_insertion_circuit(n, t, SEED);

        group.bench_function(BenchmarkId::new("spd", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                prism_q::run_spd(&circuit, 0.0, 0).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("spp_10k", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                prism_q::run_spp(&circuit, 10_000, 42).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("statevector", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                run_with(BackendKind::Statevector, &circuit, 42).unwrap();
            });
        });
    }

    for &n in &[5, 15, 20] {
        let circuit = random_t_insertion_circuit(n, 4, SEED);

        group.bench_function(BenchmarkId::new("spd", format!("{n}q_4t")), |b| {
            b.iter(|| {
                prism_q::run_spd(&circuit, 0.0, 0).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("statevector", format!("{n}q_4t")), |b| {
            b.iter(|| {
                run_with(BackendKind::Statevector, &circuit, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_stabilizer_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("stabilizer_rank");
    configure_group(&mut group);

    let n = 10;
    for &t in &[2, 4, 8, 12] {
        let circuit = random_t_insertion_circuit(n, t, SEED);
        group.bench_function(BenchmarkId::new("stab_rank", format!("{n}q_{t}t")), |b| {
            b.iter(|| {
                prism_q::run_stabilizer_rank(&circuit, 42).unwrap();
            });
        });
    }

    for &t in &[2, 4, 8, 12] {
        let circuit = scrambled_clifford_t_circuit(n, t, SEED);
        group.bench_function(
            BenchmarkId::new("stab_rank_scrambled", format!("{n}q_{t}t")),
            |b| {
                b.iter(|| {
                    prism_q::run_stabilizer_rank(&circuit, 42).unwrap();
                });
            },
        );
    }

    for &t in &[22, 24] {
        let circuit = scrambled_clifford_t_circuit(24, t, SEED);
        group.bench_function(
            BenchmarkId::new("stab_rank_scrambled", format!("24q_{t}t")),
            |b| {
                b.iter(|| {
                    prism_q::run_stabilizer_rank(&circuit, 42).unwrap();
                });
            },
        );
    }
    let circuit = scrambled_clifford_t_circuit(24, 24, SEED);
    group.bench_function(BenchmarkId::new("statevector_probs", "24q_24t"), |b| {
        b.iter(|| {
            run_with(BackendKind::Statevector, &circuit, 42).unwrap();
        });
    });

    // Approximate mode: higher T-counts with bounded terms
    for &t in &[16, 20] {
        let circuit = random_t_insertion_circuit(n, t, SEED);
        let id = format!("{n}q_{t}t");

        group.bench_function(BenchmarkId::new("approx_256", &id), |b| {
            b.iter(|| {
                prism_q::run_stabilizer_rank_approx(&circuit, 256, 42).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("approx_1024", &id), |b| {
            b.iter(|| {
                prism_q::run_stabilizer_rank_approx(&circuit, 1024, 42).unwrap();
            });
        });
    }

    let shot_count = 64;
    for &n in &[32, 64, 128] {
        for &t in &[1, 2, 3, 4] {
            bench_stabilizer_rank_shot_case(&mut group, n, t, shot_count);
        }
    }
    bench_stabilizer_rank_shot_case(&mut group, 1000, 1, shot_count);

    let t = 4;
    for &n in &[32, 64] {
        let mut terminal = scrambled_clifford_t_circuit(n, t, SEED);
        terminal.num_classical_bits = 4;
        for q in 0..4 {
            terminal.add_measure(q, q);
        }
        let id = format!("{n}q_chi{}_{shot_count}shots", 1usize << t);
        group.bench_function(BenchmarkId::new("shots_terminal_scrambled", &id), |b| {
            b.iter(|| {
                run_shots_with(
                    BackendKind::StabilizerRank,
                    black_box(&terminal),
                    black_box(shot_count),
                    SEED,
                )
                .unwrap();
            });
        });
    }

    group.finish();
}

fn bench_auto_clifford_t_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_t_shots");
    configure_group(&mut group);

    for &n in &[16, 20, 24] {
        let circuit = random_clifford_t_layers(n, 10, 10, SEED);
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{n}q_t10")),
            &circuit,
            |b, circ| {
                b.iter(|| black_box(run_shots_with(BackendKind::Auto, circ, 1024, SEED).unwrap()));
            },
        );
    }

    group.finish();
}

/// `Auto` expectation values and marginals on unitary Clifford+T circuits, the routes the
/// product-gauge register takes part by part. The 30, 32 and 64 qubit rows pass the
/// register's width cap of 20 and the statevector cap; `layers_24q_t24` fits both. Eight
/// two-local observables of mixed axes per expectation row. Routes pinned in
/// `tests/integration/bench_fixture_routing.rs`.
fn bench_auto_clifford_t_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_t_expectation");
    configure_group(&mut group);

    let rows: Vec<(&str, Circuit)> = vec![
        ("layers_30q_t40", random_clifford_t_layers(30, 10, 40, SEED)),
        ("layers_32q_t40", random_clifford_t_layers(32, 10, 40, SEED)),
        (
            "local_layers_64q_t40",
            local_clifford_t_layers(64, 10, 40, SEED),
        ),
        ("layers_24q_t24", random_clifford_t_layers(24, 10, 24, SEED)),
    ];
    for (name, circuit) in rows {
        let circuit = circuit.without_measurements();
        let observables = clifford_t_expectation_observables(circuit.num_qubits);
        group.bench_with_input(
            BenchmarkId::new("expectation", name),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(BackendKind::Auto)
                            .seed(42)
                            .expectation_values(&observables)
                            .unwrap(),
                    )
                });
            },
        );
    }
    let circuit = random_clifford_t_layers(24, 10, 24, SEED).without_measurements();
    group.bench_with_input(
        BenchmarkId::new("marginals", "layers_24q_t24"),
        &circuit,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Auto)
                        .seed(42)
                        .marginals()
                        .unwrap(),
                )
            });
        },
    );
    group.finish();
}

/// Clifford+T shots priced on each engine that can take them: the Clifford register
/// (`register`), the dense statevector (`statevector`), what `Auto` picks (`auto`), and,
/// for circuits with a mid-circuit measurement, the stabilizer-rank branches (`rank_mid`)
/// against the statevector walk (`statevector_mid`) and what `Auto` picks (`auto_mid`).
/// Routes pinned in
/// `tests/integration/bench_fixture_routing.rs`.
fn bench_auto_clifford_t_price(c: &mut Criterion) {
    let mut group = c.benchmark_group("auto/clifford_t_price");
    configure_group(&mut group);

    let mut shots_row = |arm: &str, id: String, kind: BackendKind, circuit: Circuit, shots| {
        group.bench_with_input(BenchmarkId::new(arm, id), &circuit, |b, circ| {
            b.iter(|| black_box(run_shots_with(kind.clone(), circ, shots, SEED).unwrap()));
        });
    };
    let layers = |n, t| random_clifford_t_layers(n, 10, t, SEED);
    let scrambled = |n, t| {
        let mut circuit = scrambled_clifford_t_circuit(n, t, SEED);
        circuit.measure_all();
        circuit
    };
    let rank = BackendKind::StabilizerRank;
    let dense = BackendKind::Statevector;
    let high: Vec<usize> = high_qubit_sizes()
        .into_iter()
        .filter(|&n| n == 28)
        .collect();

    for (n, t) in [
        (26, 24),
        (28, 24),
        (30, 24),
        (32, 24),
        (26, 10),
        (26, 20),
        (20, 40),
    ] {
        shots_row(
            "register",
            format!("layers_{n}q_t{t}"),
            rank.clone(),
            layers(n, t),
            1024,
        );
    }
    for (n, t) in [
        (26, 16),
        (26, 18),
        (26, 20),
        (20, 20),
        (22, 20),
        (32, 20),
        (32, 24),
        (32, 28),
        (32, 30),
    ] {
        let id = format!("scrambled_{n}q_t{t}");
        shots_row("register", id, rank.clone(), scrambled(n, t), 1024);
    }
    let mut onelayer = random_t_insertion_circuit(20, 80, SEED);
    onelayer.measure_all();
    for (arm, kind) in [
        ("register", rank.clone()),
        ("factored", BackendKind::Factored),
        ("auto", BackendKind::Auto),
    ] {
        shots_row(arm, "onelayer_20q_t80".into(), kind, onelayer.clone(), 1024);
    }
    for (arm, kind) in [
        ("register", rank.clone()),
        ("statevector", dense.clone()),
        ("auto", BackendKind::Auto),
    ] {
        let circuit = distinct_t_layers(17, 10, 16, SEED);
        shots_row(arm, "distinct_17q_t16".into(), kind, circuit, 1024);
    }

    let layer_widths = [22, 24, 26].into_iter().chain(high.iter().copied());
    for n in layer_widths {
        for (arm, kind) in [("statevector", dense.clone()), ("auto", BackendKind::Auto)] {
            shots_row(arm, format!("layers_{n}q_t24"), kind, layers(n, 24), 1024);
        }
    }
    for (n, t) in [(20, 20), (22, 20), (24, 20), (28, 26)] {
        let id = format!("scrambled_{n}q_t{t}");
        shots_row("statevector", id, dense.clone(), scrambled(n, t), 1024);
    }
    for (n, t) in [(22, 20), (26, 30)] {
        let id = format!("scrambled_{n}q_t{t}");
        shots_row("auto", id, BackendKind::Auto, scrambled(n, t), 1024);
    }
    for (arm, kind) in [("statevector", dense.clone()), ("auto", BackendKind::Auto)] {
        shots_row(arm, "layers_20q_t40".into(), kind, layers(20, 40), 1024);
    }
    shots_row(
        "auto",
        "local_layers_72q_d20_t72".into(),
        BackendKind::Auto,
        local_clifford_t_layers(72, 20, 72, SEED),
        1024,
    );

    for (t, shots) in [(6, 16), (8, 4)] {
        for n in [26, 32] {
            let id = format!("mid_{n}q_t{t}_{shots}shots");
            let circuit = stabilizer_rank_mid_circuit_shot_circuit(n, t, SEED);
            shots_row("rank_mid", id, rank.clone(), circuit, shots);
        }
    }
    for n in [22, 24, 26] {
        let circuit = clifford_t_layers_mid_circuit(n, 10, 8, SEED);
        for (arm, kind) in [
            ("statevector_mid", dense.clone()),
            ("auto_mid", BackendKind::Auto),
        ] {
            shots_row(arm, format!("layers_{n}q_t8"), kind, circuit.clone(), 64);
        }
    }
    for n in [26, 32] {
        let id = format!("mid_{n}q_t6_16shots");
        let circuit = stabilizer_rank_mid_circuit_shot_circuit(n, 6, SEED);
        shots_row("auto_mid", id, BackendKind::Auto, circuit, 16);
    }
    for n in [24, 32] {
        for t in [6, 8] {
            let circuit = guarded_s_mid_circuit(n, t, SEED);
            let id = format!("guarded_s_{n}q_t{t}");
            shots_row("auto_mid", id, BackendKind::Auto, circuit, 4);
        }
    }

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

fn bench_compiled_sampler(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiled_sampler");
    configure_group(&mut group);

    for rank in [9, 63, 64, 65] {
        let mut circuit = Circuit::new(rank, rank);
        for q in 0..rank {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.measure_all();
        let mut sampler = prism_q::compile_measurements(&circuit, SEED).unwrap();
        assert_eq!(sampler.rank(), rank);
        group.bench_function(BenchmarkId::new("single_shot", rank), |b| {
            b.iter(|| black_box(sampler.sample()));
        });
    }

    // Rank 4096 over 4096 measurements, where a flip table would take 64 MiB.
    let mut hadamard_wide = Circuit::new(4096, 4096);
    for q in 0..4096 {
        hadamard_wide.add_gate(Gate::H, &[q]);
    }
    hadamard_wide.measure_all();
    group.bench_function(BenchmarkId::new("compile", "hadamard_4096q"), |b| {
        b.iter(|| prism_q::compile_measurements(&hadamard_wide, SEED).unwrap());
    });
    group.bench_function(BenchmarkId::new("single_shot", 4096), |b| {
        let mut sampler = prism_q::compile_measurements(&hadamard_wide, SEED).unwrap();
        b.iter(|| black_box(sampler.sample()));
    });

    for &n in &[100, 500, 1000] {
        let mut circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
        circuit.measure_all();

        let id = format!("noiseless_{}q_10k", n);
        group.bench_function(BenchmarkId::new("noiseless", &id), |b| {
            b.iter(|| {
                prism_q::run_shots_compiled(&circuit, 10_000, SEED).unwrap();
            });
        });

        group.bench_function(BenchmarkId::new("one_shot", format!("{n}q")), |b| {
            b.iter(|| sim::simulate(&circuit).seed(SEED).shots(1).unwrap());
        });

        let id_lut = format!("lut_only_{}q_10k", n);
        group.bench_function(BenchmarkId::new("lut_only", &id_lut), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk(10_000));
        });

        let id_packed = format!("packed_{}q_10k", n);
        group.bench_function(BenchmarkId::new("packed", &id_packed), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(10_000));
        });

        for layout in ["meas_major", "shot_major"] {
            let id = format!("{layout}_{n}q_10k");
            group.bench_function(BenchmarkId::new("packed_counts", id), |b| {
                let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
                let packed = sampler.sample_bulk_packed(10_000);
                let packed = if layout == "meas_major" {
                    packed.to_meas_major()
                } else {
                    packed.to_shot_major()
                };
                b.iter(|| black_box(packed.counts()));
            });
        }

        // Under 256 shots the bit-sliced sampler takes its scalar kernel on x86.
        let id_packed_small = format!("packed_{}q_200", n);
        group.bench_function(BenchmarkId::new("packed", &id_packed_small), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(200));
        });

        let compile_id = format!("clifford_{n}q");
        group.bench_function(BenchmarkId::new("compile_forward", &compile_id), |b| {
            b.iter(|| prism_q::compile_forward(&circuit, SEED).unwrap());
        });

        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        let id_noisy = format!("noisy_{}q_10k", n);
        group.bench_function(BenchmarkId::new("noisy", &id_noisy), |b| {
            b.iter(|| {
                prism_q::run_shots_noisy(&circuit, &noise, 10_000, SEED).unwrap();
            });
        });
    }

    // Rank one, so nearly every measurement is deterministic, and the CX chain
    // leaves each destabilizer dense: the shape that prices the deterministic
    // branch rather than the collapses the Clifford rows above spend on.
    for &n in &[1000, 5000] {
        let circuit = with_terminal_measurements(circuits::ghz_circuit(n));
        group.bench_function(BenchmarkId::new("compile", format!("ghz_{n}q")), |b| {
            b.iter(|| prism_q::compile_measurements(&circuit, SEED).unwrap());
        });
    }

    // Rank zero: X on alternate qubits then a CX chain, so every measurement is
    // deterministic and the histogram holds a single outcome.
    let mut deterministic = Circuit::new(100, 0);
    for q in (0..100).step_by(2) {
        deterministic.add_gate(Gate::X, &[q]);
    }
    for q in 0..99 {
        deterministic.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let deterministic = with_terminal_measurements(deterministic);
    for &shots in &[100_000, 1_000_000] {
        group.bench_function(
            BenchmarkId::new("deterministic_counts", format!("100q_{shots}")),
            |b| {
                let mut sampler = prism_q::compile_measurements(&deterministic, SEED).unwrap();
                b.iter(|| sampler.sample_counts(shots));
            },
        );
    }

    group.finish();
}

fn bench_noisy_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("noisy_sampling");
    configure_group(&mut group);

    let clifford = with_terminal_measurements(circuits::clifford_heavy_circuit(100, 10, SEED));
    let clifford_noise = prism_q::NoiseModel::uniform_depolarizing(&clifford, 0.001);
    group.bench_function(
        BenchmarkId::new("compiled_pauli", "clifford_100q_10k"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &clifford, &clifford_noise, 10_000, SEED)
                    .unwrap();
            });
        },
    );

    // The same circuit and shot count as `compiled_pauli`, with a pair event on
    // every CX. Each firing shot draws one of the 15 non-identity products and
    // XORs the four propagated rows the pair contributes, a second pass over
    // the record on top of the single-qubit rows.
    let pair_noise = pair_depolarizing_noise(&clifford, 0.001, 0.01);
    group.bench_function(
        BenchmarkId::new("compiled_pair", "clifford_100q_10k"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &clifford, &pair_noise, 10_000, SEED)
                    .unwrap();
            });
        },
    );

    // Readout error on every record, applied to the packed record after the
    // reference outcomes are folded in. The rates are asymmetric and below
    // 0.5, which is the thinned geometric-skip path rather than the per-shot
    // draw a rate at or above 0.5 takes.
    let mut readout_noise = prism_q::NoiseModel::uniform_depolarizing(&clifford, 0.001);
    readout_noise.with_readout_error(0.02, 0.05);
    group.bench_function(
        BenchmarkId::new("compiled_readout", "clifford_100q_10k"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &clifford, &readout_noise, 10_000, SEED)
                    .unwrap();
            });
        },
    );

    for n in [12usize, 16] {
        let circuit = with_terminal_measurements(circuits::clifford_heavy_circuit(n, 10, SEED));
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        group.bench_function(
            BenchmarkId::new("low_rank", format!("clifford_{n}q_10k")),
            |b| {
                b.iter(|| {
                    run_shots_with_noise(BackendKind::Auto, &circuit, &noise, 10_000, SEED)
                        .unwrap();
                });
            },
        );
    }

    // Either side of the width where host statevector trajectories stop splitting one
    // shot per worker.
    for n in [16usize, 18, 20] {
        let circuit = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        group.bench_function(
            BenchmarkId::new("trajectory_pauli", format!("non_clifford_{n}q_512")),
            |b| {
                b.iter(|| {
                    run_shots_with_noise(BackendKind::Auto, &circuit, &noise, 512, SEED).unwrap();
                });
            },
        );
    }

    let non_clifford = non_clifford_noise_circuit(12, 4);
    let non_clifford_noise = prism_q::NoiseModel::uniform_depolarizing(&non_clifford, 0.001);
    group.bench_function(
        BenchmarkId::new("trajectory_pauli", "non_clifford_12q_512"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(
                    BackendKind::Auto,
                    &non_clifford,
                    &non_clifford_noise,
                    512,
                    SEED,
                )
                .unwrap();
            });
        },
    );

    // Uniform depolarizing on every gate target, 1000 shots. At 1e-3 about four
    // shots in five draw no error at all; at 1e-2 one in seven to ten does.
    for n in [10usize, 12] {
        let circuit = non_clifford_noise_circuit(n, 4);
        for (tag, p) in [("p1e-3", 1e-3), ("p1e-2", 1e-2)] {
            let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, p);
            group.bench_function(
                BenchmarkId::new("trajectory_pauli", format!("non_clifford_{n}q_{tag}_1000")),
                |b| {
                    b.iter(|| {
                        run_shots_with_noise(BackendKind::Auto, &circuit, &noise, 1000, SEED)
                            .unwrap();
                    });
                },
            );
        }
    }

    // A mid-circuit measurement collapses each shot's state on its own outcome,
    // so this shape keeps one trajectory per shot whatever the error pattern.
    let mid_measured = non_clifford_mid_measure_circuit(10, 4);
    let mid_noise = prism_q::NoiseModel::uniform_depolarizing(&mid_measured, 1e-3);
    group.bench_function(
        BenchmarkId::new(
            "trajectory_pauli_mid_measure",
            "non_clifford_10q_p1e-3_1000",
        ),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &mid_measured, &mid_noise, 1000, SEED)
                    .unwrap();
            });
        },
    );

    // The same shape with a guard reading the mid-circuit bit under readout error, so
    // every measurement flips its bit as it writes it.
    let guarded = with_readout_witness(non_clifford_mid_measure_circuit(10, 4), 10);
    let guarded_noise = witness_readout_noise(&guarded, 0.02, 0.05);
    assert_guard_reads_flipped_bit(
        &guarded,
        &guarded_noise,
        1000,
        10,
        prism_q::ResolvedBackend::Statevector,
    );
    group.bench_function(
        BenchmarkId::new("trajectory_readout_guard", "non_clifford_11q_p1e-3_1000"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &guarded, &guarded_noise, 1000, SEED)
                    .unwrap();
            });
        },
    );

    // The correlated two-qubit branch, the only trajectory path that reads a
    // two-qubit reduced density matrix and applies the selected operator as a
    // `Fused2q`. One `2^n` reduction plus one `2^n` gate pass per event, plus a
    // boxed 4x4 per event, against the single gate pass a Pauli branch costs.
    // Same circuit shape and shot count as `trajectory_pauli`, so the pair is
    // comparable; the noise differs and nothing else does.
    let correlated_noise = prism_q::NoiseBuilder::new()
        .after_gates_joint(
            prism_q::GateFilter::all().named("cx"),
            correlated_zz_channel(0.001),
        )
        .build(&non_clifford)
        .unwrap();
    group.bench_function(
        BenchmarkId::new("trajectory_kraus_2q", "non_clifford_12q_512"),
        |b| {
            b.iter(|| {
                run_shots_with_noise(
                    BackendKind::Statevector,
                    &non_clifford,
                    &correlated_noise,
                    512,
                    SEED,
                )
                .unwrap();
            });
        },
    );

    // Amplitude and phase damping on every gate target. Their branch weight reads
    // P(1), so no error pattern can be drawn ahead of the state: the shots walk their
    // shared no-jump state once, one pass per event, and each runs its own trajectory
    // from its first jump draw. The depolarizing arm on the same circuit draws its
    // patterns first and simulates each distinct one once, the floor the damping arms
    // are read against.
    let hea = with_terminal_measurements(circuits::hardware_efficient_ansatz(12, 3, SEED));
    let gamma = 1e-3;
    let amplitude_damping = prism_q::NoiseModel::with_amplitude_damping(&hea, gamma);
    let phase_damping = prism_q::NoiseBuilder::new()
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::PhaseDamping { gamma },
        )
        .build(&hea)
        .unwrap();
    let depolarizing = prism_q::NoiseModel::uniform_depolarizing(&hea, gamma);
    for (arm, tag, noise) in [
        (
            "trajectory_amplitude_damping",
            "hea_12q_g1e-3_1000",
            &amplitude_damping,
        ),
        (
            "trajectory_phase_damping",
            "hea_12q_g1e-3_1000",
            &phase_damping,
        ),
        ("trajectory_pauli", "hea_12q_p1e-3_1000", &depolarizing),
    ] {
        group.bench_function(BenchmarkId::new(arm, tag), |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Auto, &hea, noise, 1000, SEED).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_compiled_sampler_scale(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiled_sampler_scale");
    configure_group(&mut group);

    let n = 100;
    let mut circuit = circuits::clifford_heavy_circuit(n, 10, SEED);
    circuit.measure_all();

    for &shots in &[100_000, 1_000_000, 10_000_000] {
        let label = format!("packed_100q_{shots}");
        group.bench_function(BenchmarkId::new("packed", &label), |b| {
            let mut sampler = prism_q::compile_forward(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(shots));
        });
    }

    group.finish();
}

fn bench_compiled_sampler_filtered(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiled_sampler_filtered");
    configure_group(&mut group);

    for &n_pairs in &[50, 250, 500] {
        let circuit = compiled_filtered_bell_pairs_circuit(n_pairs);
        let n = circuit.num_qubits;

        let compile_id = format!("bell_pairs_{n}q");
        group.bench_function(BenchmarkId::new("compile", &compile_id), |b| {
            b.iter(|| prism_q::compile_measurements(&circuit, SEED).unwrap());
        });

        let packed_id = format!("bell_pairs_{n}q_10k");
        group.bench_function(BenchmarkId::new("packed", &packed_id), |b| {
            let mut sampler = prism_q::compile_measurements(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_bulk_packed(10_000));
        });

        let counts_id = format!("bell_pairs_{n}q_10k");
        group.bench_function(BenchmarkId::new("counts", &counts_id), |b| {
            let mut sampler = prism_q::compile_measurements(&circuit, SEED).unwrap();
            b.iter(|| sampler.sample_counts(10_000));
        });
    }

    group.finish();
}

fn bench_spp(c: &mut Criterion) {
    let mut group = c.benchmark_group("spp");
    configure_group(&mut group);

    let num_samples = 10_000;

    for &n in &[20, 50, 100] {
        let circuit = random_t_insertion_circuit(n, 8, SEED);
        let id = format!("{n}q_8t");

        group.bench_function(BenchmarkId::new("spp_10k", &id), |b| {
            b.iter(|| {
                prism_q::sim::unified_pauli::run_spp(&circuit, num_samples, 42).unwrap();
            });
        });
    }

    let circuit_100t = random_t_insertion_circuit(20, 100, SEED);
    group.bench_function(BenchmarkId::new("spp_10k", "20q_100t"), |b| {
        b.iter(|| {
            prism_q::sim::unified_pauli::run_spp(&circuit_100t, num_samples, 42).unwrap();
        });
    });

    let circuit_1000t = random_t_insertion_circuit(50, 1000, SEED);
    group.bench_function(BenchmarkId::new("spp_10k", "50q_1000t"), |b| {
        b.iter(|| {
            prism_q::sim::unified_pauli::run_spp(&circuit_1000t, num_samples, 42).unwrap();
        });
    });

    // `PauliRot` strings: weight 2 on the Heisenberg chain, 2 to 16 on the
    // Jordan-Wigner step.
    let mut heisenberg = Circuit::new(16, 0);
    heisenberg.add_trotter(&heisenberg_hamiltonian(16), 0.1, 1, TrotterOrder::Second);
    let mut jordan_wigner = Circuit::new(16, 0);
    for (coefficient, factors) in &circuits::jordan_wigner_hamiltonian(16, 200, SEED) {
        if !factors.is_empty() {
            jordan_wigner.add_pauli_rotation(0.1 * coefficient, factors);
        }
    }
    for (name, circuit) in [
        ("heisenberg_16q", &heisenberg),
        ("jw_trotter_16q", &jordan_wigner),
    ] {
        group.bench_function(BenchmarkId::new("spp_10k", name), |b| {
            b.iter(|| {
                prism_q::sim::unified_pauli::run_spp(circuit, num_samples, 42).unwrap();
            });
        });
    }

    group.finish();
}

fn bench_coalesce_baseline(c: &mut Criterion) {
    let mut group = c.benchmark_group("coalesce_baseline");
    configure_group(&mut group);

    let num_samples = 10_000;

    for &(n, depth, t_frac, label) in &[
        (10, 20, 0.05, "10q_d20_t5pct"),
        (10, 50, 0.05, "10q_d50_t5pct"),
        (20, 20, 0.05, "20q_d20_t5pct"),
        (50, 20, 0.05, "50q_d20_t5pct"),
        (100, 10, 0.05, "100q_d10_t5pct"),
    ] {
        let circuit = circuits::clifford_t_circuit(n, depth, t_frac, SEED);

        group.bench_function(BenchmarkId::new("spp_10k", label), |b| {
            b.iter(|| {
                prism_q::sim::unified_pauli::run_spp(&circuit, num_samples, 42).unwrap();
            });
        });
    }

    group.finish();
}

// ---- Density matrix (explicit backend, constructed directly) ----

fn run_dm_apply_only(circuit: &Circuit) {
    let mut backend = DensityMatrixBackend::new(42);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    black_box(backend.probabilities().unwrap());
}

fn bench_density_matrix_unitary_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/unitary_layers");
    configure_group(&mut group);

    for &n in &[4, 7, 8, 10, 12] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_dm_apply_only(circ);
            });
        });
    }

    group.finish();
}

/// The `Rzz` counterpart of `density_matrix/unitary_layers`: the denominator a
/// change to the `Rzz` sandwich has to move, against a circuit that also runs
/// `n` one-qubit rotations per layer.
///
/// Runs through `apply_instructions` like its sibling, so no fusion pass sees it
/// and the backend receives bare `Rzz`. `qaoa_circuit` emits `n - 1` `Rzz` and
/// `n` `Rx` per layer; depth 6 keeps the row's cost near `unitary_layers` at the
/// same width. Read this row by its absolute delta rather than its percentage:
/// the iteration builds a fresh backend, so a `4^n` allocation and first touch
/// sit in the denominator alongside the gates.
fn bench_density_matrix_rzz_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/rzz_layers");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let circuit = circuits::qaoa_circuit(n, 6, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                run_dm_apply_only(circ);
            });
        });
    }

    group.finish();
}

/// The same layers through the `Simulate` terminal, the entry point that runs
/// the fusion pipeline.
///
/// `density_matrix/rzz_layers` calls `apply_instructions` directly and receives
/// bare `Rzz` whatever the fusion floors say, so it cannot see a batching
/// change. This row is where a layer's commuting `Rzz` gates reach the backend
/// as one `BatchRzz`. The floors are gated on buffer width, which for this
/// backend is `2n`, so both widths here clear the diagonal batch floor.
fn bench_density_matrix_rzz_layers_fused(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/rzz_layers_fused");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let circuit = circuits::qaoa_circuit(n, 6, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .seed(SEED)
                        .run()
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

/// One bare `Rzz` sandwich in isolation, at target pairs either side of
/// `min(q0, q1) = 3`.
///
/// A full pass branches only on index bits, so it costs the same wherever the
/// targets sit. Half the sixteen entry classes carry a combined phase of 1, and
/// each class covers aligned runs of `2^min(q0, q1)` amplitudes, so a pass that
/// skips those classes saves memory traffic only where a skipped run spans whole
/// cache lines: from 3 at any 16-byte alignment, and at 2 only on a buffer that
/// starts on a line. The backend skips from 3. `adjacent` `(2, 3)` and
/// `q2_qtop` `(2, n - 1)` sit just below that floor and time the full pass,
/// `adjacent_q3` `(3, 4)` and `q3_qtop` `(3, n - 1)` are the same two shapes on
/// it, and `q0_qtop` `(0, n - 1)` is the far end, where no run fills a line.
fn bench_density_matrix_rzz_sandwich(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/rzz_sandwich");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let mut prepared = None;
        for &(q0, q1, label) in &[
            (2usize, 3usize, "adjacent"),
            (0, n - 1, "q0_qtop"),
            (2, n - 1, "q2_qtop"),
            (3, 4, "adjacent_q3"),
            (3, n - 1, "q3_qtop"),
        ] {
            let instruction = Instruction::Gate {
                gate: Gate::Rzz(0.7),
                targets: SmallVec::from_slice(&[q0, q1]),
            };
            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
                let backend = prepared.get_or_insert_with(|| dm_backend(n));
                b.iter(|| backend.apply(&instruction).unwrap());
            });
        }
    }

    group.finish();
}

/// The same layers through the `Simulate` terminal, the only density-matrix
/// entry point that runs `fuse_circuit`.
///
/// `density_matrix/unitary_layers` calls `apply_instructions` directly and so
/// never reaches the fusion pipeline whatever `supports_fused_gates` returns.
/// Widths bracket the fusion constants: 8 is below `MIN_QUBITS_FOR_FUSION` and
/// fuses nothing, which makes it the in-group control; 10 admits one-qubit
/// fusion only; 12 adds the two-qubit and tiled passes.
fn bench_density_matrix_fused_layers(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/fused_layers");
    configure_group(&mut group);

    for &n in &[8, 10, 12] {
        let circuit = circuits::random_circuit(n, 10, SEED);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .seed(SEED)
                        .run()
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

/// `run` on a held [`PreparedCircuit`] on the density matrix, alternating two
/// bindings so each iteration replays the fusion plan with new angles.
///
/// The sibling of `density_matrix/rzz_layers_fused`, which fuses the same
/// circuit through `simulate`. Widths 6 and 8 sit below the statevector fusion
/// floors at the circuit width but clear them at the `2n` buffer width.
fn bench_density_matrix_prepared(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/prepared");
    configure_group(&mut group);

    for &n in &[6, 8, 10, 12] {
        let template = circuits::qaoa_circuit(n, 6, SEED);
        let params = Parameters::all_rotations(&template);
        let points = binding_points(&params, 2);
        group.bench_function(BenchmarkId::new("qaoa", n), |b| {
            let mut prepared = PreparedCircuit::with_backend(
                template.clone(),
                params.clone(),
                BackendKind::DensityMatrix,
            )
            .unwrap();
            let mut k = 0;
            b.iter(|| {
                k ^= 1;
                black_box(prepared.run(&points[k], SEED).unwrap())
            });
        });
    }

    group.finish();
}

/// The two noisy-sampling routes over the same circuit and noise model, swept
/// over width and shot count.
///
/// One exact density-matrix evolution answers any shot count, so the exact
/// route is near flat in shots and grows as `4^n`; the trajectory route
/// re-simulates per shot, so it is linear in shots and grows as `2^n`. Two
/// shot counts per width give both the intercept and the slope, which is what
/// a routing rule keyed on width alone cannot have.
fn bench_density_matrix_exact_vs_trajectory(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/exact_vs_trajectory");
    configure_group(&mut group);

    for &n in &[8usize, 10, 12] {
        let circuit = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        for &shots in &[256usize, 4096] {
            for (label, kind) in [
                ("exact", BackendKind::DensityMatrix),
                ("trajectory", BackendKind::Statevector),
            ] {
                group.bench_function(BenchmarkId::new(label, format!("{n}q_{shots}")), |b| {
                    b.iter(|| {
                        run_shots_with_noise(kind.clone(), &circuit, &noise, shots, SEED).unwrap();
                    });
                });
            }
        }
    }

    group.finish();
}

/// Trajectories carrying per-shot memory: leak flags on the `exact_vs_trajectory`
/// circuit at 12 and 16 qubits, and quasi-static detuning plus amplitude drift at 12
/// qubits over 1000 shots. Leakage at `1e-3` per gate target with seepage back keeps a
/// few leaked qubits live per shot, so the blocked-gate and reset paths both run.
fn bench_noise_with_memory(c: &mut Criterion) {
    let mut group = c.benchmark_group("noise/memory_trajectory");
    configure_group(&mut group);

    for &n in &[12usize, 16] {
        let circuit = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseBuilder::new()
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::Depolarizing { p: 0.001 },
            )
            .after_gates_joint(
                prism_q::GateFilter::all().arity(2),
                prism_q::NoiseChannel::LeakageTransport { p: 0.1 },
            )
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::Leakage { p: 0.001 },
            )
            .after_gates(
                prism_q::GateFilter::all(),
                prism_q::NoiseChannel::Seepage { p: 0.05 },
            )
            .build(&circuit)
            .unwrap();
        group.bench_function(BenchmarkId::new("leakage", format!("{n}q_128")), |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 128, SEED)
                    .unwrap();
            });
        });
    }

    let n = 12;
    let circuit = non_clifford_noise_circuit(n, 4);
    let drift = prism_q::DriftDistribution::independent(vec![2.0e4; n])
        .with_neighbour_correlation((0..n - 1).map(|q| (q, q + 1)), 0.3);
    let noise = prism_q::NoiseBuilder::new()
        .schedule(prism_q::GateTimes::new(35e-9, 300e-9))
        .scheduled_idle(vec![(100e-6, 80e-6); n])
        .quasi_static_detuning(drift)
        .over_rotation_drift(prism_q::GateFilter::all().named("rz"), 0.01)
        .build(&circuit)
        .unwrap();
    group.bench_function(BenchmarkId::new("drift", format!("{n}q_1000")), |b| {
        b.iter(|| {
            run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 1000, SEED).unwrap();
        });
    });

    group.finish();
}

/// Exact noisy evolution on circuit and noise shapes whose two-qubit gates
/// have cheap native kernels (CX chains, controlled phases) or whose noise
/// skips the two-qubit gates, from widths where the buffer sits in cache to
/// the first past an 8 MB last-level cache.
///
/// The `transmon` rows lower the transmon calibration preset: relaxation on
/// every target plus pair depolarizing after each CX. `transmon_scheduled`
/// adds the preset's scheduled idling, which puts relaxation on every qubit a
/// layer leaves idle; the CX chain serializes, so it runs one layer of the
/// circuit where `transmon` runs two to keep both rows near the same cost.
fn bench_density_matrix_exact_noise(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/exact_noise");
    configure_group(&mut group);

    let ghz_chain = |n: usize| {
        let mut circuit = Circuit::new(n, 0);
        for _ in 0..3 {
            circuit.add_gate(Gate::H, &[0]);
            for q in 0..n - 1 {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        with_terminal_measurements(circuit)
    };
    let gate_qft = |n: usize| {
        let mut circuit = Circuit::new(n, 0);
        for i in 0..n {
            circuit.add_gate(Gate::H, &[i]);
            for j in i + 1..n {
                let theta = std::f64::consts::PI / (1u64 << (j - i)) as f64;
                circuit.add_gate(Gate::cphase(theta), &[j, i]);
            }
        }
        with_terminal_measurements(circuit)
    };
    let one_qubit_noise = |circuit: &Circuit| {
        let mut noise = prism_q::NoiseModel::uniform_depolarizing(circuit, 0.001);
        for (inst, events) in circuit.instructions.iter().zip(&mut noise.after_gate) {
            if matches!(inst, Instruction::Gate { targets, .. } if targets.len() > 1) {
                events.clear();
            }
        }
        noise
    };

    let mut rows = Vec::new();
    for n in [6, 8, 9, 10] {
        let ghz = ghz_chain(n);
        let qft = gate_qft(n);
        let random = non_clifford_noise_circuit(n, 4);
        let ghz_noise = prism_q::NoiseModel::uniform_depolarizing(&ghz, 0.001);
        let qft_noise = prism_q::NoiseModel::uniform_depolarizing(&qft, 0.001);
        let random_noise = one_qubit_noise(&random);
        rows.push(("ghz_depolarizing", n, ghz, ghz_noise));
        rows.push(("qft_depolarizing", n, qft, qft_noise));
        rows.push(("random_1q_noise", n, random, random_noise));
    }
    for n in [4, 7] {
        let random = non_clifford_noise_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&random, 0.001);
        rows.push(("random_depolarizing", n, random, noise));
    }
    for n in [9, 10] {
        let transmon = prism_q::sim::calibration::presets::superconducting_transmon(n);
        let circuit = non_clifford_noise_circuit(n, 2);
        let noise = transmon.to_noise_model(&circuit).unwrap();
        rows.push(("transmon", n, circuit, noise));
        let circuit = non_clifford_noise_circuit(n, 1);
        let noise = transmon.to_scheduled_noise_model(&circuit).unwrap();
        rows.push(("transmon_scheduled", n, circuit, noise));
    }

    for (label, n, circuit, noise) in &rows {
        group.bench_function(BenchmarkId::new(*label, n), |b| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::DensityMatrix, circuit, noise, 256, SEED)
                    .unwrap();
            });
        });
    }

    group.finish();
}

/// The noiseless exact-mixture free function, which evolves the density
/// matrix itself rather than through `Simulate`: one-qubit X and Y
/// expectations on the `density_matrix/fused_layers` circuit family at four
/// layers.
fn bench_density_matrix_exact_expectation(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/exact_expectation");
    configure_group(&mut group);

    for n in [8, 10] {
        let circuit = circuits::random_circuit(n, 4, SEED);
        let observables: Vec<Vec<PauliTerm>> = (0..n)
            .flat_map(|q| [vec![PauliTerm::x(q)], vec![PauliTerm::y(q)]])
            .collect();
        group.bench_function(BenchmarkId::new("noiseless", n), |b| {
            b.iter(|| {
                black_box(
                    prism_q::density_matrix_expectation_values(&circuit, &observables, None, SEED)
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

/// Kraus set for symmetric one-qubit depolarizing at rate `p`.
fn depolarizing_kraus(p: f64) -> Vec<[[Complex64; 2]; 2]> {
    let c = |re: f64| Complex64::new(re, 0.0);
    let zero = c(0.0);
    let w = c((p / 3.0).sqrt());
    let iw = Complex64::new(0.0, (p / 3.0).sqrt());
    vec![
        [[c((1.0 - p).sqrt()), zero], [zero, c((1.0 - p).sqrt())]],
        [[zero, w], [w, zero]],
        [[zero, -iw], [iw, zero]],
        [[w, zero], [zero, -w]],
    ]
}

fn correlated_zz_channel(p: f64) -> prism_q::NoiseChannel {
    prism_q::NoiseChannel::Kraus2q {
        kraus: correlated_zz_kraus(p),
    }
}

fn dm_backend(n: usize) -> DensityMatrixBackend {
    let circuit = circuits::random_circuit(n, 2, SEED);
    let mut backend = DensityMatrixBackend::new(42);
    backend.init(n, 1).unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    backend
}

/// Channel, measurement, and diagnostic sweeps over the `4^n` buffer.
///
/// The channel mix is amplitude damping and symmetric depolarizing through
/// `apply_1q_kraus`, plus symmetric two-qubit depolarizing. Measure and reset
/// run at qubit 0 and at the top qubit, the two ends of the `2^(qubit+n)` row
/// stride. Widths stop at 12: `4^14` is 4.3 GB per buffer, too large to iterate.
fn bench_density_matrix_noisy_channels(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/noisy_channels");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let amp_damp = amplitude_damping_kraus(0.05);
        group.bench_with_input(BenchmarkId::new("kraus_amp_damp", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_1q_kraus(0, &amp_damp));
        });

        let depol = depolarizing_kraus(0.02);
        group.bench_with_input(BenchmarkId::new("kraus_depolarizing", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_1q_kraus(n - 1, &depol));
        });

        group.bench_with_input(BenchmarkId::new("depolarizing_2q", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_depolarizing(0, n - 1, 0.02));
        });

        // The general two-qubit channel: every set compiles to one 16x16
        // superoperator, and at these widths the compile is under 0.01% of the
        // row, so each row reads its sweep and not the operator count. The zz
        // pair compiles to a diagonal superoperator and takes the contiguous
        // one-multiply pass; the three pairs pin its position independence.
        let zz = correlated_zz_kraus(0.02);
        group.bench_with_input(BenchmarkId::new("kraus_2q_q0_qtop", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(0, n - 1, &zz));
        });
        group.bench_with_input(BenchmarkId::new("kraus_2q_adjacent", n), &n, |b, &_n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(2, 3, &zz));
        });
        group.bench_with_input(BenchmarkId::new("kraus_2q_mid", n), &n, |b, &_n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(1, 2, &zz));
        });

        // The same channel with off-diagonal structure, which fills the
        // superoperator and holds the dense sweep: `(2, 3)` reads its
        // four-block step and `(0, n-1)` the one-block fallback, where a
        // two-block step once measured +0.2% and +1.9% against one and was
        // dropped. The sweep's cost is data-independent, so these compare
        // directly against the zz rows at the same pairs.
        let hzz = h_conjugated_zz_kraus(0.02);
        group.bench_with_input(BenchmarkId::new("kraus_2q_dense", n), &n, |b, &_n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(2, 3, &hzz));
        });
        group.bench_with_input(BenchmarkId::new("kraus_2q_dense_q0", n), &n, |b, &n| {
            let mut backend = dm_backend(n);
            b.iter(|| backend.apply_2q_kraus(0, n - 1, &hzz));
        });

        // A `Fused2q` that no `Multi2q` batch absorbs, which is what fusion
        // emits for an isolated two-qubit run. It takes the bra register
        // through `conjugate_gate`; without that arm it costs two extra
        // full-buffer conjugations, and no circuit row reaches it because the
        // brick layers in `random_circuit` batch every run.
        let mut prepared = None;
        group.bench_with_input(BenchmarkId::new("fused_2q_gate", n), &n, |b, &n| {
            let backend = prepared.get_or_insert_with(|| dm_backend(n));
            let fused = Instruction::Gate {
                gate: Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())),
                targets: SmallVec::from_slice(&[0, 1]),
            };
            b.iter(|| backend.apply(&fused).unwrap());
        });

        for &(qubit, label) in &[(0usize, "measure_q0"), (n - 1, "measure_qtop")] {
            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
                let mut backend = dm_backend(n);
                let measure = Instruction::Measure {
                    qubit,
                    classical_bit: 0,
                };
                b.iter(|| backend.apply(&measure).unwrap());
            });
        }

        for &(qubit, label) in &[(0usize, "reset_q0"), (n - 1, "reset_qtop")] {
            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, &n| {
                let mut backend = dm_backend(n);
                b.iter(|| backend.reset(qubit).unwrap());
            });
        }

        let mut prepared = None;
        group.bench_with_input(BenchmarkId::new("purity", n), &n, |b, &n| {
            let backend = prepared.get_or_insert_with(|| dm_backend(n));
            b.iter(|| black_box(backend.purity()));
        });
    }

    group.finish();
}

/// The exact noisy route, reachable through `Simulate` since the noise model
/// reached this backend. One mixed-state evolution then a draw per shot, so the
/// row tracks the `4^n` sweep count and is nearly flat in the shot count.
fn bench_density_matrix_noisy_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/noisy_shots");
    configure_group(&mut group);

    for &n in &[8, 10] {
        let mut circuit = circuits::random_circuit(n, 4, SEED);
        circuit.measure_all();
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.01);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                run_shots_with_noise(BackendKind::DensityMatrix, &circuit, &noise, 1024, SEED)
                    .unwrap();
            });
        });
    }

    group.finish();
}

/// The per-shot density-matrix route: a mid-circuit measurement feeding a
/// conditional keeps the shot loop off the terminal-probabilities shortcut,
/// so every shot replays the circuit the shot path fused (or did not).
fn bench_density_matrix_shots_fused(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/shots_fused");
    configure_group(&mut group);

    for &n in &[10, 12] {
        let mut circuit = circuits::random_circuit(n, 4, SEED);
        circuit.num_classical_bits = n;
        let middle = circuit.instructions.len() / 2;
        circuit.instructions.insert(
            middle,
            Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(0),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[1]),
            },
        );
        circuit.instructions.insert(
            middle,
            Instruction::Measure {
                qubit: 0,
                classical_bit: 0,
            },
        );
        circuit.measure_all();
        group.bench_with_input(BenchmarkId::from_parameter(n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(run_shots_with(BackendKind::DensityMatrix, circ, 2, SEED).unwrap());
            });
        });
    }

    group.finish();
}

/// Clifford layers over `n` qubits, emitted either as bare instructions or as
/// one guarded region per layer.
///
/// The guard holds for every layer, so both forms execute the same gates.
fn layered_clifford_body(circuit: &mut Circuit, n: usize, depth: usize, seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let cliffords = [Gate::H, Gate::S, Gate::Sdg, Gate::X, Gate::Y, Gate::Z];
    for layer in 0..depth {
        for q in 0..n {
            let pick = rng.random_range(0..cliffords.len());
            circuit.add_gate(cliffords[pick].clone(), &[q]);
        }
        for q in ((layer % 2)..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
}

fn guarded_layers_circuit(n: usize, depth: usize, guard: Option<ClassicalCondition>) -> Circuit {
    let mut circuit = Circuit::new(n, 1);
    circuit.add_measure(0, 0);
    for layer in 0..depth {
        let mut body = Circuit::new(n, 1);
        layered_clifford_body(&mut body, n, 1, SEED ^ layer as u64);
        match &guard {
            Some(condition) => {
                if let Some(region) =
                    prism_q::circuit::guarded(condition.clone(), body.instructions)
                {
                    circuit.instructions.push(region);
                }
            }
            None => circuit.instructions.extend(body.instructions),
        }
    }
    circuit
}

/// What a guard costs: identical Clifford layers, once wrapped in a per-layer
/// guarded region that always holds and once emitted bare.
///
/// The statevector pair is dominated by fusion rather than by the branch, since
/// no pass fuses inside a region body or across its boundary. The `nofuse_`
/// pair on the stabilizer backend, which declines fused gates so the pass is
/// skipped on both sides, is the one that prices the branch alone.
fn bench_dynamic_guarded_region(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/guarded_region");
    configure_group(&mut group);

    for &n in &[16usize, 20] {
        let taken = ClassicalCondition::BitIsZero(0);
        let guarded_circuit = guarded_layers_circuit(n, 20, Some(taken));
        let plain_circuit = guarded_layers_circuit(n, 20, None);

        group.bench_function(format!("{n}"), |b| {
            b.iter(|| run_with(BackendKind::Statevector, &guarded_circuit, SEED).unwrap());
        });
        group.bench_function(format!("unguarded_{n}"), |b| {
            b.iter(|| run_with(BackendKind::Statevector, &plain_circuit, SEED).unwrap());
        });

        // The stabilizer backend declines fused gates, so the fusion pass is
        // skipped for both forms and the pair prices the branch alone.
        group.bench_function(format!("nofuse_{n}"), |b| {
            b.iter(|| run_with(BackendKind::Stabilizer, &guarded_circuit, SEED).unwrap());
        });
        group.bench_function(format!("nofuse_unguarded_{n}"), |b| {
            b.iter(|| run_with(BackendKind::Stabilizer, &plain_circuit, SEED).unwrap());
        });
    }

    group.finish();
}

/// A region guarded on a bit no preceding measurement writes, so it can never
/// be taken. Prices the coarse sampling predicate: the `absent` row is the same
/// circuit with the region deleted.
fn dead_region_circuit(n: usize, with_region: bool) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    if with_region {
        let mut body = Circuit::new(n, n);
        body.add_gate(Gate::X, &[0]);
        body.add_gate(Gate::Cx, &[0, 1]);
        if let Some(region) =
            prism_q::circuit::guarded(ClassicalCondition::BitIsOne(n - 1), body.instructions)
        {
            circuit.instructions.push(region);
        }
    }
    layered_clifford_body(&mut circuit, n, 10, SEED);
    circuit.measure_all();
    circuit
}

fn bench_dynamic_dead_region(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/dead_region");
    configure_group(&mut group);

    for &n in &[16usize, 20] {
        let with_region = dead_region_circuit(n, true);
        let without_region = dead_region_circuit(n, false);

        group.bench_function(format!("{n}"), |b| {
            b.iter(|| run_shots_with(BackendKind::Auto, &with_region, 1_000, SEED).unwrap());
        });
        group.bench_function(format!("absent_{n}"), |b| {
            b.iter(|| run_shots_with(BackendKind::Auto, &without_region, 1_000, SEED).unwrap());
        });
    }

    group.finish();
}

/// A region that genuinely branches on a measured bit, so the run replays once
/// per shot. The `terminal` row is the same circuit with the region deleted,
/// which samples one evolved distribution.
fn shot_cliff_circuit(n: usize, with_region: bool) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    layered_clifford_body(&mut circuit, n, 6, SEED);
    circuit.add_measure(0, 0);
    if with_region {
        let mut body = Circuit::new(n, n);
        body.add_gate(Gate::X, &[1]);
        body.add_gate(Gate::Cx, &[1, 2]);
        if let Some(region) =
            prism_q::circuit::guarded(ClassicalCondition::BitIsOne(0), body.instructions)
        {
            circuit.instructions.push(region);
        }
    }
    for q in 1..n {
        circuit.add_measure(q, q);
    }
    circuit
}

fn bench_dynamic_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/shots");
    configure_group(&mut group);

    let n = 16;
    let with_region = shot_cliff_circuit(n, true);
    let without_region = shot_cliff_circuit(n, false);

    for &shots in &[1_000usize, 10_000] {
        group.bench_function(format!("{shots}"), |b| {
            b.iter(|| run_shots_with(BackendKind::Auto, &with_region, shots, SEED).unwrap());
        });
        group.bench_function(format!("terminal_{shots}"), |b| {
            b.iter(|| run_shots_with(BackendKind::Auto, &without_region, shots, SEED).unwrap());
        });
    }

    group.finish();
}

/// Random Ry/Rz layers with brick CX, a measurement of qubit 0 after `depth`
/// layers, then `depth` more layers and a measurement of the last qubit.
fn mid_circuit_rotation_circuit(n: usize, depth: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, 2);
    let mut layers = |circuit: &mut Circuit| {
        for layer in 0..depth {
            for q in 0..n {
                circuit.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
                circuit.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            }
            for q in ((layer % 2)..n - 1).step_by(2) {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    };
    layers(&mut circuit);
    circuit.add_measure(0, 0);
    layers(&mut circuit);
    circuit.add_measure(n - 1, 1);
    circuit
}

/// A mid-circuit measurement replays the circuit once per shot. The 16-qubit row
/// runs fewer shots because each one is a full `2^16` evolution.
fn bench_dynamic_mid_circuit_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/mid_circuit_shots");
    configure_group(&mut group);

    for &(n, shots) in &[
        (6usize, 1_000usize),
        (10, 1_000),
        (12, 1_000),
        (14, 200),
        (16, 32),
    ] {
        let circuit = mid_circuit_rotation_circuit(n, 2);
        group.bench_with_input(
            BenchmarkId::new(format!("{n}q"), shots),
            &circuit,
            |b, circ| {
                b.iter(|| run_shots_with(BackendKind::Auto, circ, shots, SEED).unwrap());
            },
        );
    }

    group.finish();
}

/// Two random Ry/Rz layers with brick CX, qubits 0 and 1 measured into bits `n`
/// and `n + 1`, two more layers, then every qubit measured.
fn mid_circuit_measure_all_circuit(n: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, n + 2);
    let mut layers = |circuit: &mut Circuit| {
        for layer in 0..2 {
            for q in 0..n {
                circuit.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
                circuit.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            }
            for q in ((layer % 2)..n - 1).step_by(2) {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    };
    layers(&mut circuit);
    circuit.add_measure(0, n);
    circuit.add_measure(1, n + 1);
    layers(&mut circuit);
    circuit.measure_all();
    circuit
}

/// Mid-circuit measurements followed by a full readout: nearly every shot ends
/// on its own record.
fn bench_dynamic_mid_circuit_measure_all(c: &mut Criterion) {
    let shots = 1_000usize;
    let mut group = c.benchmark_group("dynamic/mid_circuit_measure_all");
    configure_group(&mut group);
    for &n in &[12usize, 16] {
        let circuit = mid_circuit_measure_all_circuit(n);
        group.bench_with_input(
            BenchmarkId::new(format!("{n}q"), shots),
            &circuit,
            |b, circ| {
                b.iter(|| run_shots_with(BackendKind::Auto, circ, shots, SEED).unwrap());
            },
        );
    }
    group.finish();
}

/// `rounds` parity checks on `2n/3` data qubits and `n/3` ancillas: per round random
/// Ry/Rz on the data and a CX brick layer, then each ancilla gathers a data pair's
/// parity, is measured, conditions an X on the pair's first qubit, and is reset.
/// The data qubits are measured at the end.
fn parity_rounds_circuit(n: usize, rounds: usize) -> Circuit {
    let anc = n / 3;
    let data = 2 * anc;
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, rounds * anc + data);
    for r in 0..rounds {
        for q in 0..data {
            circuit.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            circuit.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in ((r % 2)..data - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for j in 0..anc {
            let a = data + j;
            let bit = r * anc + j;
            circuit.add_gate(Gate::Cx, &[2 * j, a]);
            circuit.add_gate(Gate::Cx, &[2 * j + 1, a]);
            circuit.add_measure(a, bit);
            circuit.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(bit),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[2 * j]),
            });
            circuit.add_reset(a);
        }
    }
    for q in 0..data {
        circuit.add_measure(q, rounds * anc + q);
    }
    circuit
}

/// Many mid-circuit measurements with feedback and reset: past the first dozen
/// splits nearly every shot follows its own outcome history, so the 18-qubit row
/// prices one `2^18` evolution per shot.
fn bench_dynamic_parity_rounds(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/parity_rounds");
    configure_group_at(&mut group, 10);
    for &(n, shots) in &[(12usize, 1_000usize), (18, 100)] {
        let circuit = parity_rounds_circuit(n, 3);
        group.bench_with_input(
            BenchmarkId::new(format!("{n}q"), shots),
            &circuit,
            |b, circ| {
                b.iter(|| run_shots_with(BackendKind::Auto, circ, shots, SEED).unwrap());
            },
        );
    }
    group.finish();
}

/// Clifford layers, a measurement of qubit 0 that conditions an X on qubit 1,
/// a reset of qubit 0, more layers, then every qubit measured. The condition and
/// the reset keep it off the compiled sampler, so Auto replays it per shot on a
/// tableau.
fn dynamic_clifford_circuit(n: usize, depth: usize) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    layered_clifford_body(&mut circuit, n, depth, SEED);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: SmallVec::from_slice(&[1]),
    });
    circuit.add_reset(0);
    layered_clifford_body(&mut circuit, n, depth, SEED ^ 1);
    circuit.measure_all();
    circuit
}

/// Per-shot tableau replays, clean and under depolarizing noise, at widths the
/// statevector parallel floor covers but the tableau row loops do not.
fn bench_dynamic_clifford_shots(c: &mut Criterion) {
    let shots = 1_000usize;

    let mut group = c.benchmark_group("dynamic/clifford_shots");
    configure_group(&mut group);
    for &n in &[16usize, 32, 64] {
        let circuit = dynamic_clifford_circuit(n, 4);
        group.bench_with_input(
            BenchmarkId::new(format!("{n}q"), shots),
            &circuit,
            |b, circ| {
                b.iter(|| run_shots_with(BackendKind::Auto, circ, shots, SEED).unwrap());
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("dynamic/noisy_clifford_shots");
    configure_group(&mut group);
    for &n in &[16usize, 64] {
        let circuit = dynamic_clifford_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        group.bench_with_input(
            BenchmarkId::new(format!("{n}q"), shots),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_shots_with_noise(BackendKind::Auto, circ, &noise, shots, SEED).unwrap()
                });
            },
        );
    }

    // A guard reading a bit under readout error. Symmetric readout stays on the
    // compiled sampler as an X on the measured alias; asymmetric readout lands that X
    // after the compiled sample, at the rate the record's value picks.
    let n = 16;
    let mut body = Circuit::new(n, n + 1);
    layered_clifford_body(&mut body, n, 4, SEED);
    body.add_measure(0, n);
    body.add_reset(0);
    layered_clifford_body(&mut body, n, 4, SEED ^ 1);
    body.measure_all();
    let circuit = with_readout_witness(body, n);
    for (tag, p01, p10, route) in [
        (
            "readout_symmetric",
            0.05,
            0.05,
            prism_q::ResolvedBackend::CompiledStabilizer,
        ),
        (
            "readout_asymmetric",
            0.02,
            0.05,
            prism_q::ResolvedBackend::CompiledStabilizer,
        ),
    ] {
        let noise = witness_readout_noise(&circuit, p01, p10);
        assert_guard_reads_flipped_bit(&circuit, &noise, shots, n, route);
        group.bench_with_input(
            BenchmarkId::new(format!("{tag}_{n}q"), shots),
            &circuit,
            |b, circ| {
                b.iter(|| {
                    run_shots_with_noise(BackendKind::Auto, circ, &noise, shots, SEED).unwrap()
                });
            },
        );
    }
    group.finish();
}

/// Neutrality row:an untouched statevector row re-run under a density-matrix
/// group name. The density-matrix backend shares no kernels with the
/// statevector path, so this must stay within the 5% regression gate.
fn bench_density_matrix_neutrality(c: &mut Criterion) {
    let mut group = c.benchmark_group("density_matrix/neutrality");
    configure_group(&mut group);

    let circuit = circuits::qft_circuit(22);
    group.bench_with_input(BenchmarkId::from_parameter(22), &circuit, |b, circ| {
        b.iter(|| {
            run_with(BackendKind::Statevector, circ, 42).unwrap();
        });
    });

    group.finish();
}

/// Independent blocks opening on a Clifford prefix, with a mid-circuit
/// measurement in each: Auto replays every shot on the decomposed route, each
/// block through its own Clifford prefix.
fn bench_dynamic_temporal_prefix_blocks(c: &mut Criterion) {
    let shots = 1_000usize;

    let mut group = c.benchmark_group("dynamic/temporal_prefix_blocks");
    configure_group(&mut group);
    for &block_size in &[6usize, 8] {
        let circuit = circuits::clifford_prefix_measured_blocks(2, block_size, 4, SEED);
        group.bench_with_input(
            BenchmarkId::new(format!("{}q", circuit.num_qubits), shots),
            &circuit,
            |b, circ| {
                b.iter(|| run_shots_with(BackendKind::Auto, circ, shots, SEED).unwrap());
            },
        );
    }
    group.finish();
}

/// Random Ry/Rz layers with brick CX over `n` qubits, then a repeat-until-success
/// loop on qubits 0 and 1 that succeeds with probability one half per attempt and
/// counts its attempts, then every other qubit measured.
fn rus_program(n: usize) -> DynamicProgram {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut b = DynamicProgramBuilder::new(n, n);
    for layer in 0..2 {
        for q in 0..n {
            b.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            b.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in ((layer % 2)..n - 1).step_by(2) {
            b.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let tries = b.declare("tries", ClassicalType::Uint { width: 8 }, 0i64.into());
    b.add_measure(0, 0);
    let condition = b.expr("c[0] && tries < 64").unwrap();
    b.begin_while("rus", condition);
    b.add_reset(0)
        .add_gate(Gate::H, &[0])
        .add_gate(Gate::Cx, &[0, 1])
        .add_gate(Gate::Rz(0.7), &[1])
        .add_gate(Gate::Cx, &[0, 1])
        .add_measure(0, 0);
    let next = b.expr("tries + 1").unwrap();
    b.assign(tries, next);
    b.end().unwrap();
    for q in 1..n {
        b.add_measure(q, q);
    }
    b.build().unwrap()
}

/// A dynamic program: on the host statevector the shots walk the loop together,
/// splitting at each attempt's measurement, then read every other qubit.
fn bench_dynamic_rus(c: &mut Criterion) {
    let shots = 1_000usize;
    let mut group = c.benchmark_group("dynamic/rus");
    configure_group(&mut group);
    for &n in &[10usize, 16] {
        let program = rus_program(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &program, |b, program| {
            b.iter(|| {
                prism_q::simulate_program(program)
                    .seed(SEED)
                    .shots(shots)
                    .unwrap()
            });
        });
    }
    group.finish();
}

/// The repeat-until-success program under amplitude damping after every gate, which
/// runs one noisy trajectory per shot instead of splitting shots by outcome history,
/// then the same with readout error on the bit the loop reads.
fn bench_dynamic_rus_noisy(c: &mut Criterion) {
    let shots = 1_000usize;
    let n = 10;
    let program = rus_program(n);
    let rules = prism_q::NoiseBuilder::new().after_gates(
        prism_q::GateFilter::all(),
        prism_q::NoiseChannel::AmplitudeDamping { gamma: 0.001 },
    );
    let mut group = c.benchmark_group("dynamic/rus_noisy");
    configure_group(&mut group);
    group.bench_function(BenchmarkId::from_parameter(n), |b| {
        b.iter(|| {
            prism_q::simulate_program(&program)
                .noise(&rules)
                .seed(SEED)
                .shots(shots)
                .unwrap()
        });
    });

    // Readout error on every bit, so the loop condition reads each attempt's flipped
    // bit. The loop leaves only on a read zero, which the record keeps.
    let rules = rules.uniform_readout_error(0.02, 0.05);
    let result = prism_q::simulate_program(&program)
        .noise(&rules)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(
        result.metadata.backend,
        prism_q::ResolvedBackend::Statevector
    );
    assert!(result.shots.iter().all(|shot| !shot[0]));
    group.bench_function(BenchmarkId::new("readout", n), |b| {
        b.iter(|| {
            prism_q::simulate_program(&program)
                .noise(&rules)
                .seed(SEED)
                .shots(shots)
                .unwrap()
        });
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = common::criterion_config();
    targets =
        // Statevector sweeps
    bench_statevector_random,
    bench_statevector_qft,
    bench_statevector_qft_textbook,
    bench_statevector_qft_qasm,
    bench_statevector_qpe,
    bench_statevector_hea,
    bench_statevector_qaoa,
    bench_statevector_controlled_rotation,
    bench_statevector_cu_kernel,
    bench_statevector_fused_2q_kernel,
    bench_statevector_qaoa_ring_matching,
    bench_statevector_trotter,
    bench_statevector_trotter_builder,
    bench_statevector_diag_mixed,
    bench_statevector_hardware_basis,
    bench_pauli_path_noisy_expectation,
    bench_statevector_qv,
    bench_statevector_w_state,
    bench_statevector_clifford,
    bench_statevector_depth_sweep,
    bench_statevector_entanglement,
    bench_statevector_dense_unitary,
    bench_statevector_scalability,
    bench_statevector_marginals,
    bench_statevector_rdm,
    bench_braket_state_vector,
    // Stabilizer
    bench_stabilizer_scaling,
    bench_stabilizer_random_pairs,
    bench_stabilizer_random_pairs_deep,
    bench_stabilizer_measurement,
    bench_stabilizer_dense_terminals,
    // Factored stabilizer
    bench_factored_stabilizer_scaling,
    bench_factored_stabilizer_single_cluster,
    bench_factored_stabilizer_local,
    bench_factored_stabilizer_measurement,
    bench_factored_stabilizer_cut_rank,
    // Sparse
    bench_sparse_scaling,
    bench_sparse_walk,
    bench_sparse_densify,
    bench_sparse_sampling,
    bench_sparse_sampling_populated,
    bench_sparse_noisy_walk,
    bench_native_counts,
    // MPS
    bench_mps_scaling,
    bench_mps_linear_chain,
    bench_mps_noisy_trajectory,
    bench_mps_hotspots,
    bench_mps_brickwork,
    bench_mps_matched,
    bench_mps_sampling,
    bench_mps_entropy,
    bench_mps_observables,
    // Product state
    bench_product_scaling,
    bench_product_sampling,
    bench_product_expectation,
    bench_product_noisy_trajectory,
    // Tensor network
    bench_tn_scaling,
    bench_tn_linear_chain,
    bench_tn_scalar_expectation,
    bench_tn_scalar_depth,
    bench_tn_scalar_wide_deep,
    bench_tn_scalar_tree_quality,
    bench_tn_sliced_contraction,
    bench_tn_bounded_contraction,
    bench_tn_grid_expectation,
    bench_tn_rdm_chain,
    bench_tn_midmeasure_chain,
    bench_tn_noisy_chain,
    bench_tn_sample_chain,
    bench_tn_sample_capped,
    // Auto dispatch
    bench_auto_expectation,
    bench_auto_expectation_above_cap,
    bench_auto_crossover,
    bench_auto_random,
    bench_auto_qft,
    bench_auto_qft_textbook,
    bench_auto_qpe,
    bench_auto_hea,
    bench_auto_clifford,
    bench_auto_scalability,
    bench_auto_sparse_support,
    // Cross-backend comparisons
    bench_compare_clifford,
    bench_compare_single_qubit,
    // Decomposition
    bench_decomposition,
    // Parameter sweep setup (rebuild vs rebind)
    bench_parameter_sweep,
    // Adjoint gradient (adjoint vs finite-difference per parameter)
    bench_gradient,
    bench_gradient_qaoa,
    bench_gradient_density_matrix,
    bench_gradient_prefix,
    bench_gradient_shift_small,
    bench_batch_sweep,
    // Prepared circuit terminals and sweeps
    bench_prepared_energy,
    bench_prepared_sweep,
    bench_observable_reduction,
    bench_observable_variance,
    // Variational loop iteration (rebuild vs rebind under simulation cost)
    bench_vqe_loop,
    // Forward Pauli-sum expectation (parallel-sandwich neutrality)
    bench_expectation,
    bench_expectation_factored,
    bench_expectation_native,
    bench_expectation_density_matrix,
    bench_expectation_clustered,
    bench_expectation_grouped,
    // Factored backend
    bench_factored_random,
    bench_factored_independent,
    bench_factored_dynamic,
    bench_factored_partial_independence,
    bench_factored_sampling,
    bench_factored_measure_split,
    bench_factored_dense,
    bench_factored_noise_kraus,
    bench_factored_disjoint_blocks,
    // Clifford+T (SPD/SPP)
    bench_clifford_t,
    // Stabilizer rank
    bench_stabilizer_rank,
    bench_auto_clifford_t_shots,
    bench_auto_clifford_t_price,
    bench_auto_clifford_t_expectation,
    bench_qasm_parse,
    // Compiled sampler (noiseless + noisy shot sampling)
    bench_compiled_sampler,
    // Noisy trajectory dispatch and compiled Pauli sampling
    bench_noisy_sampling,
    // Compiled sampler at scale (high shot counts)
    bench_compiled_sampler_scale,
    // Filtered compiled sampler (independent subsystem path)
    bench_compiled_sampler_filtered,
    // Stochastic Pauli Propagation (Clifford+T)
    bench_spp,
    // Coalescing baseline (interleaved Clifford+T)
    bench_coalesce_baseline,
    // Density matrix (explicit backend)
    bench_density_matrix_unitary_layers,
    bench_density_matrix_rzz_layers,
    bench_density_matrix_rzz_layers_fused,
    bench_density_matrix_hardware_basis,
    bench_density_matrix_rzz_sandwich,
    bench_density_matrix_fused_layers,
    bench_density_matrix_prepared,
    bench_density_matrix_exact_vs_trajectory,
    bench_density_matrix_exact_noise,
    bench_density_matrix_exact_expectation,
    bench_density_matrix_noisy_channels,
    bench_density_matrix_noisy_shots,
    bench_density_matrix_shots_fused,
    bench_density_matrix_neutrality,
    // Dynamic circuits (guard cost, dead-region predicate, per-shot cliff)
    bench_dynamic_guarded_region,
    bench_dynamic_dead_region,
    bench_dynamic_shots,
    bench_dynamic_mid_circuit_shots,
    bench_dynamic_mid_circuit_measure_all,
    bench_dynamic_parity_rounds,
    bench_dynamic_clifford_shots,
    bench_dynamic_temporal_prefix_blocks,
    bench_dynamic_rus,
    bench_dynamic_rus_noisy,
    // Trajectories with leak flags and quasi-static draws
    bench_noise_with_memory
}
criterion_main!(benches);
