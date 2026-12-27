use super::common::{
    SEED, configure_group, configure_group_timed, heisenberg_hamiltonian, ising_hamiltonian,
    run_with, z_chain_hamiltonian, zz_chain_observables,
};
use criterion::{BenchmarkId, Criterion};
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::circuit::Circuit;
use prism_q::circuit::fusion::fuse_circuit;
use prism_q::engines::unified_pauli::quotient::{
    CompiledPauliQuotient, PauliQuotientOptions, PauliQuotientWorkspace, run_pauli_quotient,
};
use prism_q::gates::Gate;
use prism_q::sim::gradient::{run_expectation_gradient, run_expectation_gradient_shift};
use prism_q::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use prism_q::sim::{run_expectation_values, run_observable_expectation};
use prism_q::{
    BackendKind, Instruction, Parameters, PauliObservable, PauliTerm, PreparedCircuit, circuits,
    sim,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;
use std::time::Duration;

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
        let points = binding_points(&params, POINTS as u64);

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
        let points = binding_points(&params, POINTS as u64);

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

/// QAOA on a ring with antipodal chords, one ZZ term per edge.
fn qaoa_3reg(n: usize, layers: usize) -> (Circuit, PauliObservable) {
    let edges: Vec<(usize, usize)> = (0..n)
        .map(|q| (q, (q + 1) % n))
        .chain((0..n / 2).map(|q| (q, q + n / 2)))
        .collect();
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for layer in 0..layers {
        for (k, &(a, b)) in edges.iter().enumerate() {
            let gamma = 0.3 + 0.1 * layer as f64 + 0.002 * k as f64;
            circuit.add_gate(Gate::Rzz(gamma), &[a, b]);
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.7 - 0.1 * layer as f64 + 0.003 * q as f64), &[q]);
        }
    }
    let ham = PauliObservable::from_terms(
        edges
            .iter()
            .map(|&(a, b)| (1.0, vec![PauliTerm::z(a), PauliTerm::z(b)])),
    )
    .unwrap();
    (circuit, ham)
}

/// First-order Trotter steps of the transverse-field Ising chain.
fn tfim_trotter(n: usize, steps: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for step in 0..steps {
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Rzz(0.21 + 0.01 * step as f64), &[q, q + 1]);
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.33 + 0.001 * q as f64), &[q]);
        }
    }
    circuit
}

/// Parameter shift past the statevector cap, one parameter per gate. `qaoa` and `tfim`
/// rows compile to Pauli DAGs; `hea_l2` spreads too far for those and compiles to the
/// quotient, so it also prices the abandoned first compile.
fn bench_gradient_shift_wide(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/shift_wide");
    configure_group(&mut group);

    let mut cases = Vec::new();
    for (n, layers) in [(40, 1), (40, 2), (100, 1)] {
        let (circuit, ham) = qaoa_3reg(n, layers);
        cases.push((format!("qaoa_3reg_{n}q_p{layers}"), circuit, ham));
    }
    cases.push((
        "tfim_40q_s5".to_string(),
        tfim_trotter(40, 5),
        ising_hamiltonian(40),
    ));
    cases.push((
        "hea_l2_40q".to_string(),
        circuits::hardware_efficient_ansatz(40, 2, SEED),
        ising_hamiltonian(40),
    ));
    for (name, circuit, ham) in cases {
        let params = Parameters::all_rotations(&circuit);
        group.bench_with_input(BenchmarkId::from_parameter(name), &circuit, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient_shift(circ, &ham, &params, 42).unwrap()));
        });
    }

    group.finish();
}

/// Ten optimizer steps on one `PreparedCircuit`, built inside the timed region. `hea_l4`
/// compiles to the quotient; `hea_l6` declines both compiles and holds that verdict
/// across the steps.
fn bench_gradient_shift_steps(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/shift_steps");
    configure_group(&mut group);

    let mut cases = Vec::new();
    for (n, layers) in [(12, 1), (20, 2)] {
        let (circuit, ham) = qaoa_3reg(n, layers);
        cases.push((format!("qaoa_3reg_{n}q_p{layers}"), circuit, ham));
    }
    for (n, layers) in [(12, 2), (12, 4), (12, 6)] {
        let circuit = circuits::hardware_efficient_ansatz(n, layers, SEED);
        cases.push((format!("hea_l{layers}_{n}q"), circuit, ising_hamiltonian(n)));
    }
    for (name, circuit, ham) in cases {
        let params = Parameters::all_rotations(&circuit);
        let start = params.values(&circuit).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(name), &circuit, |b, circ| {
            b.iter(|| {
                let mut prepared = PreparedCircuit::new(circ.clone(), params.clone()).unwrap();
                let mut values = start.clone();
                for _ in 0..10 {
                    let g = prepared
                        .expectation_gradient_shift(&values, &ham, SEED)
                        .unwrap();
                    for (value, d) in values.iter_mut().zip(&g.gradient) {
                        *value -= 0.05 * d;
                    }
                }
                black_box(values)
            });
        });
    }

    group.finish();
}

fn bench_gradient_shift_many(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/shift_many");
    configure_group(&mut group);
    let circuit = circuits::hardware_efficient_ansatz(12, 4, SEED);
    let ham = ising_hamiltonian(12);
    let params = Parameters::all_rotations(&circuit);
    let start = params.values(&circuit).unwrap();
    let points: Vec<Vec<f64>> = (0..256)
        .map(|b| start.iter().map(|v| v + 0.01 * b as f64).collect())
        .collect();
    let mut prepared = PreparedCircuit::new(circuit, params).unwrap();
    group.bench_function("hea_l4_12q_x256", |b| {
        b.iter(|| {
            black_box(
                prepared
                    .expectation_gradient_shift_many(&points, &ham, SEED)
                    .unwrap(),
            )
        });
    });
    group.finish();
}

/// `RXX` on neighbours, `RZ` and `RX` in rounds, read through the global Z parity. Layer
/// order needs `2n` bits of width and a reordered one 8 at three rounds.
fn chain_parity(n: usize, rounds: usize) -> (Circuit, PauliObservable) {
    let mut circuit = Circuit::new(n, 0);
    for round in 0..rounds {
        let shift = 0.1 * round as f64;
        for q in 0..n - 1 {
            circuit.add_pauli_rotation(0.4 + shift, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rz(0.3 + shift + 0.01 * q as f64), &[q]);
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.7 - shift), &[q]);
        }
    }
    let parity = PauliObservable::from_terms([(1.0, (0..n).map(PauliTerm::z).collect())]);
    (circuit, parity.unwrap())
}

/// The Pauli quotient engine by phase: numeric run, compile, replay. `complete` is dense
/// in commuting two-qubit gates and `hea_l4` in Clifford entanglers.
fn bench_pauli_quotient(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/quotient");
    configure_group(&mut group);

    let mut cases = Vec::new();
    for n in [12, 128] {
        let (circuit, ham) = chain_parity(n, 3);
        cases.push((format!("chain_parity_{n}q"), circuit, ham));
    }
    let (circuit, ham) = qaoa_3reg(40, 2);
    cases.push(("qaoa_3reg_40q_p2".to_string(), circuit, ham));
    cases.push((
        "hea_l4_12q".to_string(),
        circuits::hardware_efficient_ansatz(12, 4, SEED),
        ising_hamiltonian(12),
    ));
    let options = PauliQuotientOptions::default();
    for (name, circuit, ham) in cases {
        let params = Parameters::all_rotations(&circuit);
        let values = params.values(&circuit).unwrap();
        group.bench_function(format!("numeric/{name}"), |b| {
            b.iter(|| black_box(run_pauli_quotient(&circuit, &ham, &options).unwrap()));
        });
        group.bench_function(format!("compile/{name}"), |b| {
            b.iter(|| {
                black_box(
                    CompiledPauliQuotient::compile(&circuit, &ham, &params, &options).unwrap(),
                )
            });
        });
        let compiled = CompiledPauliQuotient::compile(&circuit, &ham, &params, &options).unwrap();
        let mut workspace = PauliQuotientWorkspace::default();
        group.bench_function(format!("value/{name}"), |b| {
            b.iter(|| black_box(compiled.eval_with(&values, &mut workspace).unwrap()));
        });
        let mut gradient = vec![0.0; values.len()];
        group.bench_function(format!("grad/{name}"), |b| {
            b.iter(|| {
                let value = compiled.eval_and_grad_into(&values, &mut gradient, &mut workspace);
                black_box(value.unwrap())
            });
        });
        let batch = vec![values.clone(); 256];
        group.bench_function(format!("value_x256/{name}"), |b| {
            b.iter(|| black_box(compiled.eval_many(&batch).unwrap()));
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
pub(super) fn binding_points(params: &Parameters, count: u64) -> Vec<Vec<f64>> {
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
    {
        let n = 20usize;
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observable =
            PauliObservable::from_terms(circuits::jordan_wigner_hamiltonian(n, 3000, SEED))
                .unwrap();
        group.bench_with_input(BenchmarkId::new("jw_3000", n), &circuit, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Statevector)
                        .seed(SEED)
                        .observable_variance(&observable)
                        .unwrap(),
                )
            });
        });

        let mut real_circ = Circuit::new(n, 0);
        for layer in 0..3 {
            for q in 0..n {
                real_circ.add_gate(Gate::Ry(0.19 + 0.07 * ((q + layer) as f64)), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                real_circ.add_gate(Gate::Cx, &[q, q + 1]);
            }
            for q in (layer..n).step_by(4) {
                real_circ.add_gate(Gate::Cx, &[q, (q + 5) % n]);
            }
        }
        let heis_obs = heisenberg_hamiltonian(n);
        group.bench_with_input(
            BenchmarkId::new("real_heisenberg", n),
            &real_circ,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .seed(SEED)
                            .observable_variance(&heis_obs)
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("real_jw_3000", n),
            &real_circ,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .seed(SEED)
                            .observable_variance(&observable)
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("real_jw_3000_exp", n),
            &real_circ,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .seed(SEED)
                            .observable_expectation(&observable)
                            .unwrap(),
                    )
                });
            },
        );
    }
    group.finish();
}

fn bench_gradient_jw(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient/jw_3000");
    configure_group(&mut group);
    let n = 20usize;
    let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
    let params = Parameters::all_rotations(&circuit);
    let ham =
        PauliObservable::from_terms(circuits::jordan_wigner_hamiltonian(n, 3000, SEED)).unwrap();
    group.bench_with_input(BenchmarkId::new("adjoint", n), &circuit, |b, circ| {
        b.iter(|| black_box(run_expectation_gradient(circ, &ham, &params, 42).unwrap()));
    });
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
        let observables = zz_chain_observables(n);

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
        let observables = zz_chain_observables(n);

        for (name, kind) in [
            ("factored", BackendKind::Factored),
            ("statevector", BackendKind::Statevector),
        ] {
            super::common::bench_expectation(
                &mut group,
                BenchmarkId::new(name, n),
                kind,
                &circuit,
                &observables,
                42,
            );
        }
    }

    group.finish();
}

/// Observable evaluation on the backends that answer from their own
/// representation instead of a dense amplitude buffer.
fn bench_expectation_native(c: &mut Criterion) {
    for (group_name, kind, sizes) in [
        (
            "expectation/pauli_sum_sparse",
            BackendKind::Sparse,
            &[12usize, 16][..],
        ),
        (
            "expectation/pauli_sum_mps",
            BackendKind::Mps { max_bond_dim: 64 },
            &[16usize, 20][..],
        ),
    ] {
        let mut group = c.benchmark_group(group_name);
        configure_group(&mut group);

        for &n in sizes {
            let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
            let observables = zz_chain_observables(n);

            for (name, arm) in [
                ("native", kind.clone()),
                ("statevector", BackendKind::Statevector),
            ] {
                super::common::bench_expectation(
                    &mut group,
                    BenchmarkId::new(name, n),
                    arm,
                    &circuit,
                    &observables,
                    42,
                );
            }
        }

        group.finish();
    }
}

/// Observable evaluation on a prepared density matrix.
fn bench_expectation_density_matrix(c: &mut Criterion) {
    let mut group = c.benchmark_group("expectation/pauli_sum_density_matrix");
    configure_group(&mut group);

    for &n in &[8usize, 10] {
        let circuit = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let observables = zz_chain_observables(n);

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

/// Globally entangled 4-sector Z2-symmetric circuit (`r = 4` symmetries `X_{B_k}`).
fn z2_sector_entangled_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    let sectors = 4usize;
    let block = n / sectors;
    for _ in 0..layers {
        for s in 0..sectors {
            let start = s * block;
            let end = if s + 1 == sectors { n } else { start + block };
            for q in start..end - 1 {
                c.add_gate(Gate::Rzz(rng.random::<f64>() * 2.0 - 1.0), &[q, q + 1]);
            }
            if end - start >= 3 {
                c.add_gate(
                    Gate::Rzz(rng.random::<f64>() * 2.0 - 1.0),
                    &[end - 1, start],
                );
            }
        }
        for s in 0..sectors {
            let a = s * block;
            let b = ((s + 1) % sectors) * block;
            c.add_pauli_rotation(
                rng.random::<f64>() * 2.0 - 1.0,
                &[PauliTerm::x(a), PauliTerm::x(b)],
            );
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(rng.random::<f64>() * 2.0 - 1.0), &[q]);
        }
    }
    c
}

/// Automatic GF(2) Z2 Pauli-symmetry tapering across expectation, adjoint
/// gradient, and noiseless density-matrix routes.
fn bench_tapering(c: &mut Criterion) {
    let mut group = c.benchmark_group("tapering");
    configure_group_timed(
        &mut group,
        10,
        Duration::from_secs(1),
        Duration::from_secs(10),
    );

    for &n in &[20usize, 24] {
        let z2_circ = z2_sector_entangled_circuit(n, 3, SEED);
        let z2_obs = PauliObservable::from_terms(
            (0..n - 1)
                .map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
                .chain((0..n).map(|q| (0.3, vec![PauliTerm::x(q)])))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        group.bench_with_input(BenchmarkId::new("z2_gauge_exp", n), &z2_circ, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .seed(SEED)
                        .observable_expectation(&z2_obs)
                        .unwrap(),
                )
            });
        });

        let qaoa_circ = circuits::qaoa_circuit(n, 2, SEED);
        let qaoa_obs = PauliObservable::from_terms(
            (0..n)
                .map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z((q + 1) % n)]))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        group.bench_with_input(
            BenchmarkId::new("qaoa_maxcut_exp", n),
            &qaoa_circ,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .seed(SEED)
                            .observable_expectation(&qaoa_obs)
                            .unwrap(),
                    )
                });
            },
        );
    }

    {
        let n = 20usize;
        let z2_circ = z2_sector_entangled_circuit(n, 2, SEED);
        let z2_params = Parameters::all_rotations(&z2_circ);
        let z2_obs = PauliObservable::from_terms(
            (0..n - 1)
                .map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        group.bench_with_input(BenchmarkId::new("z2_gauge_grad", n), &z2_circ, |b, circ| {
            b.iter(|| black_box(run_expectation_gradient(circ, &z2_obs, &z2_params, 42).unwrap()));
        });

        let qaoa_circ = circuits::qaoa_circuit(n, 2, SEED);
        let qaoa_params = Parameters::all_rotations(&qaoa_circ);
        let qaoa_obs = PauliObservable::from_terms(
            (0..n)
                .map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z((q + 1) % n)]))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        group.bench_with_input(
            BenchmarkId::new("qaoa_maxcut_grad", n),
            &qaoa_circ,
            |b, circ| {
                b.iter(|| {
                    black_box(run_expectation_gradient(circ, &qaoa_obs, &qaoa_params, 42).unwrap())
                });
            },
        );
    }

    {
        let n = 12usize;
        let dm_circ = z2_sector_entangled_circuit(n, 2, SEED);
        let dm_obs = PauliObservable::from_terms(
            (0..n - 1)
                .map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        group.bench_with_input(
            BenchmarkId::new("dm_z2_gauge_exp", n),
            &dm_circ,
            |b, circ| {
                b.iter(|| {
                    black_box(
                        sim::simulate(circ)
                            .backend(BackendKind::DensityMatrix)
                            .seed(SEED)
                            .observable_expectation(&dm_obs)
                            .unwrap(),
                    )
                });
            },
        );
    }

    group.finish();
}

fn shallow_2d_grid_circuit(rows: usize, cols: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = rows * cols;
    let mut layers = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                layers[c % 2].push((u, u + 1));
            }
            if r + 1 < rows {
                layers[2 + (r % 2)].push((u, u + cols));
            }
        }
    }
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..depth {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(rng.random_range(0.1..2.5)), &[q]);
            circuit.add_gate(Gate::Rz(rng.random_range(0.1..2.5)), &[q]);
        }
        for &(a, b) in &layers[layer % 4] {
            circuit.add_gate(Gate::Cx, &[a, b]);
        }
    }
    for q in 0..n {
        circuit.add_gate(Gate::Ry(rng.random_range(0.1..2.5)), &[q]);
    }
    circuit
}

/// Causal cone compaction, trailing Clifford peeling, and cone clustering on
/// shallow 2D grids plus a full cone brickwork abort control.
fn bench_expectation_causal_cone_prepass(c: &mut Criterion) {
    let mut group = c.benchmark_group("expectation/causal_cone_prepass");
    configure_group(&mut group);

    let grid20 = shallow_2d_grid_circuit(4, 5, 3, SEED);
    let single_z0 = vec![vec![PauliTerm::z(0)]];
    group.bench_with_input(
        BenchmarkId::from_parameter("grid20_local_z"),
        &grid20,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Statevector)
                        .seed(42)
                        .expectation_values(&single_z0)
                        .unwrap(),
                )
            });
        },
    );

    let mut grid20_tail = grid20.clone();
    for _ in 0..2 {
        for q in 0..20 {
            grid20_tail.add_gate(Gate::H, &[q]);
            grid20_tail.add_gate(Gate::S, &[q]);
        }
        for q in (0..20).step_by(2) {
            grid20_tail.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    group.bench_with_input(
        BenchmarkId::from_parameter("grid20_clifford_tail"),
        &grid20_tail,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::Statevector)
                        .seed(42)
                        .expectation_values(&single_z0)
                        .unwrap(),
                )
            });
        },
    );

    let mut full_h_obs: Vec<Vec<PauliTerm>> = (0..20).map(|q| vec![PauliTerm::z(q)]).collect();
    for r in 0..4 {
        for col in 0..5 {
            let u = r * 5 + col;
            if col + 1 < 5 {
                full_h_obs.push(vec![PauliTerm::z(u), PauliTerm::z(u + 1)]);
            }
            if r + 1 < 4 {
                full_h_obs.push(vec![PauliTerm::z(u), PauliTerm::z(u + 5)]);
            }
        }
    }
    group.bench_with_input(
        BenchmarkId::from_parameter("grid20_full_h"),
        &grid20,
        |b, circ| {
            b.iter(|| black_box(run_expectation_values(circ, &full_h_obs, 42).unwrap()));
        },
    );

    let grid12 = shallow_2d_grid_circuit(3, 4, 3, SEED);
    let mut nm12 = NoiseModel {
        after_gate: vec![Vec::new(); grid12.instructions.len()],
        readout: Vec::new(),
    };
    for (idx, inst) in grid12.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 1 {
                nm12.after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::Depolarizing { p: 0.01 },
                    qubits: vec![targets[0]].into(),
                });
            } else if targets.len() == 2 {
                nm12.after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
                    qubits: targets.to_vec().into(),
                });
            }
        }
    }
    group.bench_with_input(
        BenchmarkId::from_parameter("noisy_dm12_local_z"),
        &grid12,
        |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .noise(&nm12)
                        .seed(42)
                        .expectation_values(&single_z0)
                        .unwrap(),
                )
            });
        },
    );

    // `split` rows hold observables whose separate cones are cheaper than their merged
    // cone; `merged` rows hold observables whose cones overlap too far to separate.
    let neighbouring_zz = |first: usize, count: usize| -> Vec<Vec<PauliTerm>> {
        (first..first + count)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .collect()
    };
    let local_xyz = [PauliTerm::z, PauliTerm::x, PauliTerm::y]
        .into_iter()
        .flat_map(|axis| [vec![axis(8)], vec![axis(9)]])
        .collect();
    for (name, depth, observables) in [
        ("noisy_dm_split_zz8", 4, neighbouring_zz(4, 8)),
        ("noisy_dm_split_zz4", 4, neighbouring_zz(6, 4)),
        ("noisy_dm_merged_zz3", 4, neighbouring_zz(6, 3)),
        ("noisy_dm_merged_xyz6", 5, local_xyz),
    ] {
        let brickwork = circuits::brickwork_circuit(16, depth, SEED);
        let noise = NoiseModel::uniform_depolarizing(&brickwork, 0.001);
        group.bench_with_input(BenchmarkId::from_parameter(name), &brickwork, |b, circ| {
            b.iter(|| {
                black_box(
                    sim::simulate(circ)
                        .backend(BackendKind::DensityMatrix)
                        .noise(&noise)
                        .seed(42)
                        .expectation_values(&observables)
                        .unwrap(),
                )
            });
        });
    }

    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut bw20 = Circuit::new(20, 0);
    for layer in 0..12 {
        for q in 0..20 {
            bw20.add_gate(Gate::Ry(rng.random_range(0.1..2.0)), &[q]);
            bw20.add_gate(Gate::Rz(rng.random_range(0.1..2.0)), &[q]);
        }
        let mut q = layer % 2;
        while q + 1 < 20 {
            bw20.add_gate(Gate::Cx, &[q, q + 1]);
            q += 2;
        }
    }
    group.bench_with_input(
        BenchmarkId::from_parameter("brickwork20_d12_marginals"),
        &bw20,
        |b, circ| {
            b.iter(|| black_box(sim::simulate(circ).seed(42).marginals().unwrap()));
        },
    );

    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_parameter_sweep(c);
    bench_gradient(c);
    bench_gradient_density_matrix(c);
    bench_gradient_qaoa(c);
    bench_gradient_prefix(c);
    bench_gradient_shift_small(c);
    bench_gradient_shift_wide(c);
    bench_gradient_shift_steps(c);
    bench_gradient_shift_many(c);
    bench_pauli_quotient(c);
    bench_gradient_jw(c);
    bench_batch_sweep(c);
    bench_prepared_energy(c);
    bench_observable_variance(c);
    bench_observable_reduction(c);
    bench_prepared_sweep(c);
    bench_vqe_loop(c);
    bench_expectation(c);
    bench_expectation_factored(c);
    bench_expectation_native(c);
    bench_expectation_density_matrix(c);
    bench_expectation_clustered(c);
    bench_expectation_grouped(c);
    bench_tapering(c);
    bench_expectation_causal_cone_prepass(c);
}
