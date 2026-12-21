use super::common::fixtures::{
    DENSE_UNITARY_LAYERS, dense_entanglement_circuit, dense_unitary_layers,
    sparse_entanglement_circuit,
};
use super::common::{
    SEED, bench_run, bench_run_sweep, configure_group, configure_group_timed,
    heisenberg_hamiltonian, run_with,
};
use super::high_qubit_sizes;
use criterion::{BenchmarkId, Criterion};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, TrotterOrder, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;
use std::time::Duration;

// ---- Bench-specific circuit builders (not shared) ----

pub(super) fn qft_like_circuit(n_qubits: usize) -> Circuit {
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

// ---- Statevector: qubit-count sweeps ----

fn bench_statevector_random(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/random_d10");
    configure_group(&mut group);

    let mut sizes = vec![4, 8, 12, 15, 16, 17, 20, 22, 24];
    sizes.extend(high_qubit_sizes());
    for &n in &sizes {
        let circuit = circuits::random_circuit(n, 10, SEED);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    group.finish();
}

fn bench_statevector_qft(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/qft_like"),
        &[4, 8, 12, 14, 16],
        BackendKind::Statevector,
        42,
        qft_like_circuit,
    );
}

fn bench_statevector_hea(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/hea_l5"),
        &[4, 8, 12, 16, 20],
        BackendKind::Statevector,
        42,
        |n| circuits::hardware_efficient_ansatz(n, 5, SEED),
    );
}

fn bench_statevector_clifford(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/clifford_d10"),
        &[4, 8, 12, 16, 20],
        BackendKind::Statevector,
        42,
        |n| circuits::clifford_heavy_circuit(n, 10, SEED),
    );
}

fn bench_statevector_qft_textbook(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qft_textbook");
    configure_group(&mut group);

    let mut sizes = vec![4, 8, 12, 16, 20, 22, 24, 26];
    sizes.extend(high_qubit_sizes());
    for &n in &sizes {
        let circuit = circuits::qft_circuit(n);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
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
    bench_run_sweep(
        c.benchmark_group("statevector/qft_qasm"),
        &[16, 20, 24],
        BackendKind::Statevector,
        42,
        |n| prism_q::circuit::openqasm::parse(&qft_qasm(n, false)).unwrap(),
    );

    let mut group = c.benchmark_group("statevector/iqft_qasm");
    configure_group(&mut group);
    let circuit = prism_q::circuit::openqasm::parse(&qft_qasm(20, true)).unwrap();
    bench_run(
        &mut group,
        BenchmarkId::from_parameter(20),
        BackendKind::Statevector,
        &circuit,
        42,
    );
    group.finish();
}

fn bench_statevector_qpe(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/qpe_t_gate");
    configure_group(&mut group);

    for &n in &[4, 8, 12, 14, 16, 20, 22] {
        let circuit = circuits::phase_estimation_circuit(n);
        let label = format!("{}q", n);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(label),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    group.finish();
}

// ---- Statevector: QAOA ----

fn bench_statevector_qaoa(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/qaoa_l3"),
        &[4, 8, 12, 14, 15, 16, 17, 20],
        BackendKind::Statevector,
        42,
        |n| circuits::qaoa_circuit(n, 3, SEED),
    );
}

fn bench_statevector_controlled_rotation(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/controlled_rotation_l5"),
        &[10, 12, 14, 16, 18, 20],
        BackendKind::Statevector,
        42,
        |n| circuits::controlled_rotation_circuit(n, 5, SEED),
    );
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
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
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
        bench_run(
            &mut group,
            BenchmarkId::new("native", n),
            BackendKind::Statevector,
            &native,
            42,
        );
        bench_run(
            &mut group,
            BenchmarkId::new("ladder", n),
            BackendKind::Statevector,
            &ladder,
            42,
        );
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
        bench_run(
            &mut group,
            BenchmarkId::new("heisenberg", n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    group.finish();
}

// Gates on the parallel `DiagonalBatch` sweep: the fused stream carrying a
// `DiagonalBatch` is pinned by `fusion_diag_mixed_batches_and_matches_unfused`.
fn bench_statevector_diag_mixed(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/diag_mixed_l6"),
        &[14, 15, 16, 20, 22],
        BackendKind::Statevector,
        42,
        |n| circuits::diagonal_mixed_circuit(n, 6, SEED),
    );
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
pub(super) const HARDWARE_BASIS_REWRITES: [(&str, &str); 3] = [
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
pub(super) fn hardware_basis_circuit(circuit: &Circuit, name: &str, rewrite: &str) -> Circuit {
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
    bench_run(
        &mut group,
        BenchmarkId::new("cx", 20),
        BackendKind::Statevector,
        &base,
        42,
    );
    for (name, rewrite) in HARDWARE_BASIS_REWRITES {
        let circuit = hardware_basis_circuit(&base, name, rewrite);
        bench_run(
            &mut group,
            BenchmarkId::new(name, 20),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    group.finish();
}

fn bench_statevector_qv(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/qv"),
        &[8, 12, 15, 16, 17, 20, 22, 24],
        BackendKind::Statevector,
        42,
        |n| circuits::quantum_volume_circuit(n, n, SEED),
    );
}

fn bench_statevector_w_state(c: &mut Criterion) {
    bench_run_sweep(
        c.benchmark_group("statevector/w_state"),
        &[8, 12, 16, 20],
        BackendKind::Statevector,
        42,
        circuits::w_state_circuit,
    );
}

// ---- Statevector: depth sweep ----

fn bench_statevector_depth_sweep(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/depth_sweep_12q");
    configure_group(&mut group);

    let depths = vec![5, 10, 20, 50, 100];
    for &depth in &depths {
        let circuit = circuits::random_circuit(12, depth, SEED);
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(depth),
            BackendKind::Statevector,
            &circuit,
            42,
        );
    }

    group.finish();
}

// ---- Statevector: entanglement structure ----

fn bench_statevector_entanglement(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector/entanglement_16q_d10");
    configure_group(&mut group);

    let sparse = sparse_entanglement_circuit(16, 10);
    bench_run(
        &mut group,
        BenchmarkId::from_parameter("sparse"),
        BackendKind::Statevector,
        &sparse,
        42,
    );

    let dense = dense_entanglement_circuit(16, 10);
    bench_run(
        &mut group,
        BenchmarkId::from_parameter("dense"),
        BackendKind::Statevector,
        &dense,
        42,
    );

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
            bench_run(
                &mut group,
                BenchmarkId::new(format!("k{k}"), n),
                BackendKind::Statevector,
                &circuit,
                42,
            );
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
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(n),
            BackendKind::Statevector,
            &circuit,
            42,
        );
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

fn real_so4_mat_bench(a: f64, b: f64, c: f64) -> [[Complex64; 4]; 4] {
    let rot = |i: usize, j: usize, th: f64| {
        let mut m = [[0.0f64; 4]; 4];
        for (k, row) in m.iter_mut().enumerate() {
            row[k] = 1.0;
        }
        let cs = th.cos();
        let sn = th.sin();
        m[i][i] = cs;
        m[i][j] = -sn;
        m[j][i] = sn;
        m[j][j] = cs;
        m
    };
    let mul = |x: [[f64; 4]; 4], y: [[f64; 4]; 4]| {
        let mut o = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for col in 0..4 {
                for k in 0..4 {
                    o[r][col] += x[r][k] * y[k][col];
                }
            }
        }
        o
    };
    let m = mul(mul(rot(0, 1, a), rot(1, 2, b)), rot(2, 3, c));
    m.map(|row| row.map(|v| Complex64::new(v, 0.0)))
}

pub(super) fn real_sv_circuit(name: &str, n: usize) -> Circuit {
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
                for q in 0..n / 2 {
                    c.add_gate(Gate::Cx, &[q, (q + 5 + layer) % n]);
                }
            }
        }
        "so4_brickwork" => {
            for q in 0..n {
                c.add_gate(Gate::H, &[q]);
            }
            for layer in 0..6 {
                for q in (layer % 2..n - 1).step_by(2) {
                    let m = real_so4_mat_bench(
                        0.13 * (q + 1) as f64,
                        -0.21 * (layer + 1) as f64,
                        0.09 * (q + layer + 1) as f64,
                    );
                    c.add_gate(Gate::Fused2q(Box::new(m)), &[q, q + 1]);
                }
                for q in 0..n / 2 {
                    let m = real_so4_mat_bench(
                        0.11 * (q + 1) as f64,
                        0.17 * (layer + 1) as f64,
                        -0.07 * (q + layer + 1) as f64,
                    );
                    c.add_gate(Gate::Fused2q(Box::new(m)), &[q, (q + 5 + layer) % n]);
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
        "mixed_1q_2q_diag" => {
            for layer in 0..6 {
                for q in 0..n {
                    c.add_gate(Gate::Ry(0.19 * (q + 1) as f64 + 0.23 * layer as f64), &[q]);
                }
                for q in (layer % 2..n - 1).step_by(2) {
                    c.add_gate(Gate::Cz, &[q, q + 1]);
                }
                for q in ((layer + 1) % 2..n - 1).step_by(2) {
                    c.add_gate(Gate::Cx, &[q, q + 1]);
                }
                for q in 0..n / 4 {
                    let m = real_so4_mat_bench(
                        0.15 * (q + 1) as f64,
                        -0.11 * (layer + 1) as f64,
                        0.08 * (q + layer + 1) as f64,
                    );
                    c.add_gate(Gate::Fused2q(Box::new(m)), &[q, (q + 4 + layer) % n]);
                }
            }
        }
        _ => unreachable!("unknown real_sv benchmark circuit {name}"),
    }
    c
}

fn bench_real_statevector(c: &mut Criterion) {
    use prism_q::backend::real_statevector::RealStatevectorBackend;
    use prism_q::circuit::fusion::fuse_circuit_for_profile;

    let families = ["hea_real", "so4_brickwork", "grover", "mixed_1q_2q_diag"];
    for family in families {
        let mut group = c.benchmark_group(format!("real_sv/{family}"));
        configure_group(&mut group);
        for &n in &[16usize, 20, 22, 24] {
            let circuit = real_sv_circuit(family, n);
            let mut backend = RealStatevectorBackend::new(42);
            backend.init(n, 0).unwrap();
            let fused = fuse_circuit_for_profile(
                &circuit,
                backend.supports_fused_gates(),
                backend.fusion_state_qubits(n),
                backend.fusion_profile(n),
            )
            .into_owned();
            group.bench_function(BenchmarkId::from_parameter(n), |b| {
                b.iter(|| {
                    backend.init(n, 0).unwrap();
                    backend
                        .apply_instructions(black_box(&fused.instructions))
                        .unwrap();
                    black_box(backend.real_state_vector()[0]);
                });
            });
        }
        group.finish();

        let mut ref_group = c.benchmark_group(format!("real_sv_complex_ref/{family}"));
        configure_group(&mut ref_group);
        for &n in &[20usize, 22, 24] {
            let circuit = real_sv_circuit(family, n);
            let mut backend = StatevectorBackend::new(42);
            backend.init(n, 0).unwrap();
            let fused = fuse_circuit_for_profile(
                &circuit,
                backend.supports_fused_gates(),
                backend.fusion_state_qubits(n),
                backend.fusion_profile(n),
            )
            .into_owned();
            ref_group.bench_function(BenchmarkId::from_parameter(n), |b| {
                b.iter(|| {
                    backend.init(n, 0).unwrap();
                    backend
                        .apply_instructions(black_box(&fused.instructions))
                        .unwrap();
                    black_box(backend.state_vector()[0]);
                });
            });
        }
        ref_group.finish();
    }
}

fn build_hubbard_bench(
    rows: usize,
    cols: usize,
    n_up: usize,
    n_dn: usize,
    depth: usize,
    seed: u64,
) -> (Circuit, prism_q::PauliObservable) {
    use prism_q::{PauliObservable, PauliTerm};

    let sites = rows * cols;
    let n = 2 * sites;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for i in 0..n_up {
        circuit.add_gate(Gate::X, &[i]);
    }
    for i in 0..n_dn {
        circuit.add_gate(Gate::X, &[sites + i]);
    }
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let s = r * cols + c;
            if c + 1 < cols {
                edges.push((s, s + 1));
            }
            if r + 1 < rows {
                edges.push((s, s + cols));
            }
        }
    }
    for _ in 0..depth {
        for &(a, b) in &edges {
            let t_up = rng.random_range(-0.4..0.4);
            circuit.add_pauli_rotation(t_up, &[PauliTerm::x(a), PauliTerm::x(b)]);
            circuit.add_pauli_rotation(t_up, &[PauliTerm::y(a), PauliTerm::y(b)]);
            let t_dn = rng.random_range(-0.4..0.4);
            circuit.add_pauli_rotation(t_dn, &[PauliTerm::x(sites + a), PauliTerm::x(sites + b)]);
            circuit.add_pauli_rotation(t_dn, &[PauliTerm::y(sites + a), PauliTerm::y(sites + b)]);
        }
        for s in 0..sites {
            let u = rng.random_range(-0.5..0.5);
            circuit.add_gate(Gate::Rzz(u), &[s, sites + s]);
            let mu = rng.random_range(-0.3..0.3);
            circuit.add_gate(Gate::Rz(mu), &[s]);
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
    (circuit, ham)
}

fn build_xy_qaoa_bench(
    n: usize,
    k: usize,
    depth: usize,
    seed: u64,
) -> (Circuit, prism_q::PauliObservable) {
    use prism_q::{PauliObservable, PauliTerm};

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for i in 0..k {
        circuit.add_gate(Gate::X, &[(i * n) / k]);
    }
    let edges: Vec<(usize, usize)> = (0..n).map(|q| (q, (q + 1) % n)).collect();
    for _ in 0..depth {
        for &(a, b) in &edges {
            let g = rng.random_range(-0.4..0.4);
            circuit.add_gate(Gate::Rzz(g), &[a, b]);
        }
        for &(a, b) in &edges {
            let beta = rng.random_range(-0.35..0.35);
            circuit.add_pauli_rotation(beta, &[PauliTerm::x(a), PauliTerm::x(b)]);
            circuit.add_pauli_rotation(beta, &[PauliTerm::y(a), PauliTerm::y(b)]);
        }
    }
    let mut ham = PauliObservable::new();
    for &(a, b) in &edges {
        ham.add_term(0.5, vec![PauliTerm::z(a), PauliTerm::z(b)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::x(a), PauliTerm::x(b)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::y(a), PauliTerm::y(b)])
            .unwrap();
    }
    (circuit, ham)
}

fn bench_subspace(c: &mut Criterion) {
    use prism_q::Parameters;
    use prism_q::sim::gradient::run_expectation_gradient;

    let mut group = c.benchmark_group("subspace");
    configure_group(&mut group);
    group.sample_size(10);
    group.sampling_mode(criterion::SamplingMode::Flat);

    let (hub_exp_circ, hub_exp_ham) = build_hubbard_bench(3, 4, 4, 4, 6, SEED);
    group.bench_function("hubbard_24q_4up4dn_exp", |b| {
        b.iter(|| {
            black_box(
                sim::simulate(&hub_exp_circ)
                    .seed(SEED)
                    .observable_expectation(&hub_exp_ham)
                    .unwrap(),
            )
        });
    });

    let (hub_grad_circ, hub_grad_ham) = build_hubbard_bench(3, 4, 4, 4, 4, SEED);
    let hub_params = Parameters::all_rotations(&hub_grad_circ);
    group.bench_function("hubbard_24q_4up4dn_grad", |b| {
        b.iter(|| {
            black_box(
                run_expectation_gradient(&hub_grad_circ, &hub_grad_ham, &hub_params, SEED).unwrap(),
            )
        });
    });

    let (xy_circ, xy_ham) = build_xy_qaoa_bench(30, 4, 6, SEED);
    group.bench_function("xy_qaoa_30q_k4_exp", |b| {
        b.iter(|| {
            black_box(
                sim::simulate(&xy_circ)
                    .seed(SEED)
                    .observable_expectation(&xy_ham)
                    .unwrap(),
            )
        });
    });

    let gate_angle = |gate: &Gate| -> Option<f64> {
        match gate {
            Gate::Rz(t) | Gate::Rzz(t) => Some(*t),
            Gate::PauliRot(data) => Some(data.theta()),
            _ => None,
        }
    };
    let paired_u1_params = |circ: &Circuit| -> (Parameters, Vec<f64>) {
        use prism_q::{Instruction, ParamLink};
        let mut links = Vec::new();
        let mut vals = Vec::new();
        let mut i = 0usize;
        while i < circ.instructions.len() {
            let Instruction::Gate { gate, .. } = &circ.instructions[i] else {
                i += 1;
                continue;
            };
            let Some(theta) = gate_angle(gate) else {
                i += 1;
                continue;
            };
            let slot = vals.len();
            vals.push(theta);
            links.push(ParamLink {
                instruction: i,
                slot,
                scale: 1.0,
                offset: 0.0,
            });
            if matches!(gate, Gate::PauliRot(_))
                && i + 1 < circ.instructions.len()
                && let Instruction::Gate {
                    gate: next_gate @ Gate::PauliRot(_),
                    ..
                } = &circ.instructions[i + 1]
                && gate_angle(next_gate).is_some_and(|t| (t - theta).abs() < 1e-12)
            {
                links.push(ParamLink {
                    instruction: i + 1,
                    slot,
                    scale: 1.0,
                    offset: 0.0,
                });
                i += 2;
                continue;
            }
            i += 1;
        }
        (Parameters::from_links(links, vals.len()), vals)
    };

    {
        let (circ, ham) = build_hubbard_bench(3, 4, 4, 4, 2, SEED);
        let (params, base) = paired_u1_params(&circ);
        let points: Vec<Vec<f64>> = (0..5)
            .map(|k| base.iter().map(|&v| v + 0.05 * (k as f64)).collect())
            .collect();
        let mut prepared = prism_q::PreparedCircuit::new(circ, params)
            .unwrap()
            .prepare_adjoint(&ham)
            .unwrap();
        group.bench_function("hubbard_24q_4up4dn_prepared_grad", |b| {
            b.iter(|| {
                for vals in &points {
                    black_box(prepared.evaluate(black_box(vals)).unwrap());
                }
            });
        });
    }

    {
        let (circ, ham) = build_xy_qaoa_bench(30, 4, 2, SEED);
        let (params, base) = paired_u1_params(&circ);
        let points: Vec<Vec<f64>> = (0..5)
            .map(|k| base.iter().map(|&v| v + 0.05 * (k as f64)).collect())
            .collect();
        let mut prepared = prism_q::PreparedCircuit::new(circ, params)
            .unwrap()
            .prepare_adjoint(&ham)
            .unwrap();
        group.bench_function("xy_qaoa_30q_k4_prepared_grad", |b| {
            b.iter(|| {
                for vals in &points {
                    black_box(prepared.evaluate(black_box(vals)).unwrap());
                }
            });
        });
    }

    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_statevector_random(c);
    bench_statevector_qft(c);
    bench_statevector_hea(c);
    bench_statevector_clifford(c);
    bench_statevector_qft_textbook(c);
    bench_statevector_qft_qasm(c);
    bench_statevector_qpe(c);
    bench_statevector_qaoa(c);
    bench_statevector_controlled_rotation(c);
    bench_statevector_cu_kernel(c);
    bench_statevector_fused_2q_kernel(c);
    bench_statevector_qaoa_ring_matching(c);
    bench_statevector_trotter(c);
    bench_statevector_trotter_builder(c);
    bench_statevector_diag_mixed(c);
    bench_statevector_hardware_basis(c);
    bench_statevector_qv(c);
    bench_statevector_w_state(c);
    bench_statevector_depth_sweep(c);
    bench_statevector_entanglement(c);
    bench_statevector_dense_unitary(c);
    bench_statevector_scalability(c);
    bench_statevector_marginals(c);
    bench_statevector_rdm(c);
    bench_real_statevector(c);
    bench_braket_state_vector(c);
    bench_subspace(c);
}
