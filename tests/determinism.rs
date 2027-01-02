//! Thread-count determinism contract from `docs/architecture/threading-simd.md`:
//! bitwise equality on the deterministic-partitioning paths, seeded sampling
//! identity, and the 1e-12 stability bound on parallel reductions.

#![cfg(feature = "parallel")]

mod common;

use common::{SEED, count_gates, mix_seed};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::real_statevector::RealStatevectorBackend;
use prism_q::backend::stabilizer::StabilizerBackend;
use prism_q::circuit::dynamic::{
    BinaryOp, ClassicalExpr, ClassicalType, ClassicalValue, DynamicProgramBuilder,
};
use prism_q::circuit::{SmallVec, guarded};
use prism_q::circuits::qft_circuit;
use prism_q::{
    BackendKind, Circuit, ClassicalCondition, Gate, Instruction, McuData, NoiseModel, Parameters,
    PauliObservable, PauliTerm, PreparedCircuit, ResolvedBackend, StatevectorBackend, ThreadPool,
    run_on, run_on_state, run_shots_compiled, simulate, simulate_program,
};

#[cfg(not(miri))]
const THREADS_HI: usize = 4;
#[cfg(miri)]
const THREADS_HI: usize = 2;

// Miri sizes sit above the reduced parallel and fusion floors (8 under miri,
// see backend/mod.rs), so the same fused parallel kernels run on a state the
// interpreter can execute in minutes rather than hours.
#[cfg(not(miri))]
const DENSE_SIZES: &[usize] = &[10, 16, 18];
#[cfg(miri)]
const DENSE_SIZES: &[usize] = &[10];

#[cfg(not(miri))]
const QFT_SIZES: &[usize] = &[16, 20];
#[cfg(miri)]
const QFT_SIZES: &[usize] = &[10];

#[cfg(not(miri))]
const SAMPLING_QUBITS: usize = 16;
#[cfg(miri)]
const SAMPLING_QUBITS: usize = 10;

#[cfg(not(miri))]
const SAMPLING_SHOTS: usize = 4096;
#[cfg(miri)]
const SAMPLING_SHOTS: usize = 256;

// The size at which the dense circuit reaches every fused family named in
// `the_dense_circuit_still_reaches_the_fused_kernel_families`. Native needs 18
// for the diagonal batch floor; the miri floors all drop to 8, so 10 does it
// there.
#[cfg(not(miri))]
const FUSED_COVERAGE_QUBITS: usize = 18;
#[cfg(miri)]
const FUSED_COVERAGE_QUBITS: usize = 10;

// The narrowest register whose walk for counts splits across workers.
const TERMINAL_SAMPLING_QUBITS: usize = 18;

const REDUCTION_EPS: f64 = 1e-12;

fn in_pool<T: Send>(threads: usize, op: impl FnOnce() -> T + Send) -> T {
    ThreadPool::with_threads(threads)
        .expect("scoped Rayon pool")
        .install(op)
}

fn rx_matrix(theta: f64) -> [[Complex64; 2]; 2] {
    let (s, c) = (theta / 2.0).sin_cos();
    [
        [Complex64::new(c, 0.0), Complex64::new(0.0, -s)],
        [Complex64::new(0.0, -s), Complex64::new(c, 0.0)],
    ]
}

fn phase_matrix(theta: f64) -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::from_polar(1.0, theta)],
    ]
}

// Non-Clifford circuit whose fused form walks the parallel kernel families:
// 1q runs, CX with absorbable neighbors, Rzz and phase runs for the diagonal
// batch tiers, the three Pauli-rotation branches (pair mix at low and high
// pivot, Z-parity diagonal), plus Swap, Cu, and both Mcu shapes, which fuse
// into nothing and keep their own index-bijection kernels. The closing 1q run
// sits behind an Mcu target, where no Fused2q can take it, so it stays Fused.
fn representative_dense_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Ry(0.31 + 0.07 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Rz(0.11 * (q + 1) as f64), &[q]);
        c.add_gate(Gate::Cx, &[q, q + 1]);
        c.add_gate(Gate::Rx(0.23 + 0.05 * q as f64), &[q + 1]);
    }
    for q in (0..n - 1).step_by(2) {
        c.add_gate(Gate::Rzz(0.17 + 0.03 * q as f64), &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::P(0.05 + 0.02 * q as f64), &[q]);
    }
    c.add_pauli_rotation(0.19, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)]);
    c.add_pauli_rotation(0.27, &[PauliTerm::z(1), PauliTerm::z(3), PauliTerm::z(5)]);
    c.add_pauli_rotation(0.33, &[PauliTerm::z(0), PauliTerm::x(n - 1)]);
    c.add_pauli_rotation(0.21, &[PauliTerm::x(n - 3), PauliTerm::x(n - 1)]);
    c.add_gate(Gate::Swap, &[0, n - 1]);
    c.add_gate(Gate::Cu(Box::new(rx_matrix(0.4))), &[1, n - 2]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData::new(rx_matrix(0.7), 2))),
        &[0, 2, n - 3],
    );
    c.add_gate(
        Gate::Mcu(Box::new(McuData::new(phase_matrix(0.9), 2))),
        &[1, 3, n - 4],
    );
    c.add_gate(Gate::Rx(0.37), &[n - 3]);
    c.add_gate(Gate::Ry(0.41), &[n - 3]);
    c
}

fn amplitudes_with_threads(circuit: &Circuit, threads: usize) -> Vec<Complex64> {
    in_pool(threads, || {
        let mut backend = StatevectorBackend::new(SEED);
        run_on(&mut backend, circuit).expect("statevector run");
        backend.state_vector().to_vec()
    })
}

fn assert_bitwise_equal(base: &[Complex64], other: &[Complex64], label: &str) {
    assert_eq!(base.len(), other.len(), "{label}: length mismatch");
    for (idx, (a, b)) in base.iter().zip(other).enumerate() {
        assert!(
            a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits(),
            "{label}: amplitude {idx} differs bitwise: {a} vs {b}"
        );
    }
}

// Everything below asserts bitwise agreement, which unfused kernels satisfy
// just as well as fused ones, so a fusion floor moving out of reach would drain
// this file's coverage without turning a single test red. Pin the forms the
// circuit is built to produce instead. The three named here are the ones that
// survive both configurations: at the miri sizes the two-qubit runs are all
// swallowed by Multi2q, and a bare Fused2q appears only at the native width.
#[test]
fn the_dense_circuit_still_reaches_the_fused_kernel_families() {
    let circuit = representative_dense_circuit(FUSED_COVERAGE_QUBITS);
    let fused = prism_q::circuit::fusion::fuse_circuit(&circuit, true);
    for (label, want) in [
        (
            "Fused",
            &(|g: &Gate| matches!(g, Gate::Fused(_))) as &dyn Fn(&Gate) -> bool,
        ),
        ("Multi2q", &|g: &Gate| matches!(g, Gate::Multi2q(_))),
        ("BatchRzz", &|g: &Gate| matches!(g, Gate::BatchRzz(_))),
    ] {
        assert!(
            count_gates(&fused, want) > 0,
            "the {FUSED_COVERAGE_QUBITS}q fused stream carries no {label}, so the              parallel kernel it stands for is no longer covered here"
        );
    }
}

#[test]
fn unitary_amplitudes_bitwise_equal_across_thread_counts() {
    for &n in DENSE_SIZES {
        let circuit = representative_dense_circuit(n);
        let base = amplitudes_with_threads(&circuit, 1);
        let wide = amplitudes_with_threads(&circuit, THREADS_HI);
        assert_bitwise_equal(&base, &wide, &format!("dense {n}q"));
    }
}

// Past the last-level cache fusion stages the stream by tile geometry, which reads the
// hardware and never the pool.
#[cfg(not(miri))]
#[test]
fn staged_amplitudes_bitwise_equal_across_thread_counts() {
    for n in [20, 22] {
        for (name, circuit) in [
            ("dense", representative_dense_circuit(n)),
            (
                "hea",
                prism_q::circuits::hardware_efficient_ansatz(n, 5, SEED),
            ),
            ("qaoa", prism_q::circuits::qaoa_circuit(n, 3, SEED)),
            ("qv", prism_q::circuits::quantum_volume_circuit(n, 6, SEED)),
        ] {
            let base = amplitudes_with_threads(&circuit, 1);
            let wide = amplitudes_with_threads(&circuit, THREADS_HI);
            assert_bitwise_equal(&base, &wide, &format!("{name} {n}q"));
        }
    }
}

#[test]
fn qft_amplitudes_bitwise_equal_across_thread_counts() {
    for &n in QFT_SIZES {
        let circuit = qft_circuit(n);
        let dim = 1usize << n;
        let mut state: Vec<Complex64> = (0..dim)
            .map(|i| Complex64::new((i as f64 * 0.7).sin() + 0.2, (i as f64 * 0.3).cos()))
            .collect();
        let norm = state.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
        for amp in &mut state {
            *amp /= norm;
        }

        let run = |threads: usize| {
            in_pool(threads, || {
                let mut backend = StatevectorBackend::new(SEED);
                run_on_state(&mut backend, &circuit, &state).expect("qft run");
                backend.state_vector().to_vec()
            })
        };
        assert_bitwise_equal(&run(1), &run(THREADS_HI), &format!("qft {n}q"));
    }
}

// Ignored under miri: four full circuit executions for kernels the other
// tests already interpret; the sampling walk itself is safe sequential code.
#[test]
#[cfg_attr(miri, ignore)]
fn terminal_shots_and_counts_identical_across_thread_counts() {
    let mut circuit = representative_dense_circuit(TERMINAL_SAMPLING_QUBITS);
    circuit.measure_all();

    let shots = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .shots(SAMPLING_SHOTS)
                .expect("shots")
                .shots
        })
    };
    assert_eq!(shots(1), shots(THREADS_HI), "terminal shots differ");

    let counts = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .sample_counts(SAMPLING_SHOTS)
                .expect("counts")
                .counts
        })
    };
    assert_eq!(counts(1), counts(THREADS_HI), "terminal counts differ");
}

// Collapse probabilities come from a Rayon reduction whose combine order moves
// with the pool, so the post-measurement scale is ulp-stable, not bitwise.
// The seeded outcomes still agree unless a draw lands inside that ulp gap.
#[test]
fn midcircuit_collapse_ulp_stable_across_thread_counts() {
    let n = SAMPLING_QUBITS;
    let mut circuit = Circuit::new(n, 2);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Ry(0.29 + 0.05 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_measure(3, 0);
    circuit.add_reset(2);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.13 + 0.04 * q as f64), &[q]);
    }
    circuit.add_measure(n - 1, 1);

    let run = |threads: usize| {
        in_pool(threads, || {
            let mut backend = StatevectorBackend::new(SEED);
            let outcome = run_on(&mut backend, &circuit).expect("collapse run");
            (
                outcome.classical_bits,
                outcome.probabilities.expect("dense probabilities").to_vec(),
            )
        })
    };
    let (bits_base, probs_base) = run(1);
    let (bits_wide, probs_wide) = run(THREADS_HI);

    assert_eq!(bits_base, bits_wide, "seeded collapse outcomes differ");
    let max_diff = probs_base
        .iter()
        .zip(&probs_wide)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff <= REDUCTION_EPS,
        "post-collapse probabilities differ by {max_diff:e}"
    );
}

// Ignored under miri: the reduction it bounds is safe code, and the collapse
// test interprets the same reduce shape at a fraction of the cost.
#[test]
#[cfg_attr(miri, ignore)]
fn expectation_values_ulp_stable_across_thread_counts() {
    let circuit = representative_dense_circuit(SAMPLING_QUBITS);
    let observables = vec![
        vec![PauliTerm::z(0), PauliTerm::z(5)],
        vec![PauliTerm::x(2)],
        vec![PauliTerm::y(1), PauliTerm::z(7), PauliTerm::x(9)],
    ];

    let run = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .expectation_values(&observables)
                .expect("expectation values")
        })
    };
    let base = run(1);
    let wide = run(THREADS_HI);
    for (idx, (a, b)) in base.iter().zip(&wide).enumerate() {
        assert!(
            (a - b).abs() <= REDUCTION_EPS,
            "observable {idx} differs by {:e}",
            (a - b).abs()
        );
    }
}

// The grouped route reads a large group's mean and variance from a parallel
// moments reduction, on the state as run for a Z-only group and on a rotated
// copy otherwise.
#[test]
#[cfg_attr(miri, ignore)]
fn observable_expectation_ulp_stable_across_thread_counts() {
    let n = SAMPLING_QUBITS;
    let circuit = representative_dense_circuit(n);
    let chain = (0..n - 1).map(|q| (1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]));
    let field = (0..n).map(|q| (0.5, vec![PauliTerm::x(q)]));
    let pair = [(0.25, vec![PauliTerm::y(0), PauliTerm::y(3)])];
    let observable =
        PauliObservable::from_terms(chain.chain(field).chain(pair).collect::<Vec<_>>()).unwrap();

    let run = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .observable_expectation(&observable)
                .expect("observable expectation")
        })
    };
    let base = run(1);
    let wide = run(THREADS_HI);
    assert!(
        (base.mean - wide.mean).abs() <= REDUCTION_EPS,
        "mean differs"
    );
    let (base_groups, wide_groups) = (base.group_variances.unwrap(), wide.group_variances.unwrap());
    for (idx, (a, b)) in base_groups.iter().zip(&wide_groups).enumerate() {
        assert!(
            (a - b).abs() <= REDUCTION_EPS,
            "group {idx} variance differs by {:e}",
            (a - b).abs()
        );
    }
}

// Below the kernels' parallel floor a prepared sweep splits bindings across
// workers, each on its own copy, so which worker takes a binding must not
// reach the result.
#[test]
#[cfg_attr(miri, ignore)]
fn prepared_sweeps_bitwise_equal_across_thread_counts() {
    let template = prism_q::circuits::hardware_efficient_ansatz(10, 2, SEED);
    let params = Parameters::all_rotations(&template);
    let points: Vec<Vec<f64>> = (0..16)
        .map(|k| {
            (0..params.num_slots())
                .map(|s| 0.37 * (k * params.num_slots() + s) as f64)
                .collect()
        })
        .collect();
    let observables: Vec<Vec<PauliTerm>> = (0..9)
        .map(|q| vec![PauliTerm::z(q), PauliTerm::x(q + 1)])
        .collect();

    let sweep = |threads: usize| {
        in_pool(threads, || {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            let probabilities: Vec<Vec<f64>> = prepared
                .run_many(&points, SEED)
                .expect("run_many")
                .into_iter()
                .map(|outcome| outcome.probabilities.expect("probabilities").to_vec())
                .collect();
            let values = prepared
                .expectation_values_many(&points, &observables, SEED)
                .expect("expectation_values_many");
            (probabilities, values)
        })
    };
    let (base_probs, base_values) = sweep(1);
    let (wide_probs, wide_values) = sweep(THREADS_HI);
    assert_eq!(base_probs, wide_probs, "prepared run_many differs");
    assert_eq!(
        base_values, wide_values,
        "prepared expectation_values_many differs"
    );
}

// Below the kernels' parallel floor a batch splits its circuits across workers,
// each holding a backend across the circuits of its split, so which worker runs a
// circuit, and which widths its backend met before, must not reach the result.
#[test]
#[cfg_attr(miri, ignore)]
fn run_batch_bitwise_equal_across_thread_counts() {
    let circuits: Vec<Circuit> = (0..20)
        .map(|i| {
            let mut c = prism_q::circuits::hardware_efficient_ansatz(6 + i % 5, 2, SEED + i as u64);
            if i % 3 == 0 {
                c.num_classical_bits = c.num_qubits;
                for q in 0..c.num_qubits {
                    c.add_measure(q, q);
                }
            }
            c
        })
        .collect();
    let batch = |threads: usize| {
        in_pool(threads, || {
            prism_q::sim::run_batch(&circuits, BackendKind::Auto, SEED)
                .expect("run_batch")
                .into_iter()
                .map(|outcome| {
                    (
                        outcome.classical_bits,
                        outcome.probabilities.map(|p| p.to_vec()),
                    )
                })
                .collect::<Vec<_>>()
        })
    };
    let base = batch(1);
    for threads in [3, THREADS_HI] {
        assert_eq!(base, batch(threads), "{threads} threads");
    }
}

// Twelve-qubit gradient rows split across workers, one prepared copy per worker,
// so the rows each worker claims move with the thread count.
#[test]
#[cfg_attr(miri, ignore)]
fn prepared_gradient_batches_bitwise_equal_across_thread_counts() {
    let template = prism_q::circuits::hardware_efficient_ansatz(12, 2, SEED);
    let params = Parameters::all_rotations(&template);
    let hamiltonian = PauliObservable::from_terms((0..11).map(|q| {
        (
            0.5 + 0.1 * q as f64,
            vec![PauliTerm::z(q), PauliTerm::x(q + 1)],
        )
    }))
    .unwrap();
    let points: Vec<Vec<f64>> = (0..6)
        .map(|p| {
            (0..params.num_slots())
                .map(|k| 0.1 + 0.07 * (p * 31 + k) as f64)
                .collect()
        })
        .collect();
    let batch = |threads: usize| {
        in_pool(threads, || {
            let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
            let adjoint = prepared
                .expectation_gradient_many(&points, &hamiltonian, SEED)
                .unwrap();
            let shift = prepared
                .expectation_gradient_shift_many(&points[..2], &hamiltonian, SEED)
                .unwrap();
            (adjoint, shift)
        })
    };
    let base = batch(1);
    for threads in [3, THREADS_HI] {
        assert_eq!(base, batch(threads), "{threads} threads");
    }
}

// A parameter-shift gradient below the parallel floor splits its links into one
// chunk per worker, so the chunk boundaries move with the thread count.
#[test]
#[cfg_attr(miri, ignore)]
fn shift_gradient_bitwise_equal_across_thread_counts() {
    let circuit = prism_q::circuits::hardware_efficient_ansatz(10, 2, SEED);
    let params = Parameters::all_rotations(&circuit);
    let hamiltonian = prism_q::PauliObservable::from_terms((0..9).map(|q| {
        (
            0.5 + 0.1 * q as f64,
            vec![PauliTerm::z(q), PauliTerm::x(q + 1)],
        )
    }))
    .unwrap();
    let gradient = |threads: usize| {
        in_pool(threads, || {
            [BackendKind::Statevector, BackendKind::Auto].map(|kind| {
                simulate(&circuit)
                    .backend(kind)
                    .seed(SEED)
                    .expectation_gradient_shift(&hamiltonian, &params)
                    .expect("shift gradient")
            })
        })
    };
    let base = gradient(1);
    for threads in [3, THREADS_HI] {
        assert_eq!(base, gradient(threads), "{threads} threads");
    }
}

// The batched compiled sampler derives one RNG stream per worker, so its shot
// set is a function of the pool width: reproducible at a fixed thread count,
// documented as thread-count-dependent in threading-simd.md.
#[test]
fn compiled_sampler_reproducible_at_fixed_thread_count() {
    let mut circuit = prism_q::circuits::ghz_circuit(12);
    circuit.measure_all();

    let run = || {
        in_pool(THREADS_HI, || {
            run_shots_compiled(&circuit, 256, SEED)
                .expect("compiled sampling")
                .shots
        })
    };
    assert_eq!(
        run(),
        run(),
        "same seed and pool width must reproduce shots"
    );
}

// Long-range pairs keep all 1000 qubits live, so the forward compile takes the
// whole-register tableau, whose collapse passes split across the pool at this width.
// Sampling runs at one fixed width, so equal shots mean equal compiled rows.
#[test]
#[cfg_attr(miri, ignore)]
fn dense_forward_compile_identical_across_thread_counts() {
    let mut circuit = prism_q::circuits::clifford_random_pairs(1000, 20, SEED);
    circuit.measure_all();

    let compiled = |threads: usize| {
        let mut sampler = in_pool(threads, || {
            prism_q::compile_forward(&circuit, SEED).expect("forward compile")
        });
        let shots = in_pool(1, || sampler.sample_bulk_packed(256).into_data());
        (sampler.rank(), shots)
    };
    assert_eq!(
        compiled(1),
        compiled(THREADS_HI),
        "compiled sampler differs"
    );
}

// The sparse sampler uses the MPS substream family (streams 2 and up) at
// shot-block grain; same pins and miri ignore as the MPS case below.
#[test]
#[cfg_attr(miri, ignore)]
fn sparse_terminal_shots_identical_across_thread_counts() {
    let mut circuit = prism_q::circuits::sparse_walk_circuit(20, 12, 2, SEED);
    circuit.measure_all();
    let kind = BackendKind::Sparse;

    let shots = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .shots(SAMPLING_SHOTS)
                .expect("shots")
                .shots
        })
    };
    let single = shots(1);
    assert_eq!(single.len(), SAMPLING_SHOTS);
    assert_eq!(single, shots(THREADS_HI), "sparse terminal shots differ");
    assert_eq!(single, shots(1), "sparse terminal shots not seed stable");

    // A shot count off the block grain leaves a partial trailing block.
    let odd = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .shots(SAMPLING_SHOTS - 37)
                .expect("shots")
                .shots
        })
    };
    assert_eq!(
        odd(1),
        odd(THREADS_HI),
        "sparse shots differ at a partial block"
    );

    let counts = in_pool(THREADS_HI, || {
        simulate(&circuit)
            .backend(kind.clone())
            .seed(SEED)
            .sample_counts(SAMPLING_SHOTS)
            .expect("counts")
            .counts
    });
    assert_eq!(
        counts.values().sum::<u64>(),
        SAMPLING_SHOTS as u64,
        "sparse counts do not sum to the shot count"
    );
}

// The MPS sampler draws each shot from a substream keyed on (seed, shot), so
// the words are identical at any thread count; the pins are same-seed
// stability and counts summing to shots, never a fixed bitstring. Ignored
// under miri like the dense sampling case above.
#[test]
#[cfg_attr(miri, ignore)]
fn mps_terminal_shots_identical_across_thread_counts() {
    let mut circuit = prism_q::circuits::brickwork_circuit(12, 8, SEED);
    circuit.measure_all();
    let kind = BackendKind::Mps { max_bond_dim: 64 };

    let shots = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .shots(SAMPLING_SHOTS)
                .expect("shots")
                .shots
        })
    };
    let single = shots(1);
    assert_eq!(single.len(), SAMPLING_SHOTS);
    assert_eq!(single, shots(THREADS_HI), "mps terminal shots differ");
    assert_eq!(single, shots(1), "mps terminal shots not seed stable");

    let counts = in_pool(THREADS_HI, || {
        simulate(&circuit)
            .backend(kind.clone())
            .seed(SEED)
            .sample_counts(SAMPLING_SHOTS)
            .expect("counts")
            .counts
    });
    assert_eq!(
        counts.values().sum::<u64>(),
        SAMPLING_SHOTS as u64,
        "mps counts do not sum to the shot count"
    );
}

// `Auto` sends 16 T gates on a four-qubit register to the Clifford register, which reduces
// once and draws every shot from one table, so the words match at any thread count.
#[test]
#[cfg_attr(miri, ignore)]
fn clifford_register_terminal_shots_identical_across_thread_counts() {
    let n = 16;
    let mut circuit = Circuit::new(n, n);
    for _ in 0..4 {
        for q in 0..4 {
            circuit.add_gate(Gate::H, &[q]);
            circuit.add_gate(Gate::T, &[q]);
        }
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();

    let run = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .seed(SEED)
                .shots(SAMPLING_SHOTS)
                .expect("shots")
        })
    };
    let single = run(1);
    assert_eq!(single.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_eq!(single.shots.len(), SAMPLING_SHOTS);
    assert_eq!(
        single.shots,
        run(THREADS_HI).shots,
        "clifford register shots differ"
    );
    assert_eq!(
        single.shots,
        run(1).shots,
        "clifford register shots not seed stable"
    );
}

// `Auto` moves the measurements of a mid-circuit Clifford+T circuit to the end and draws
// every shot from the Clifford register's table, so the words match at any thread count.
#[test]
#[cfg_attr(miri, ignore)]
fn deferred_clifford_register_shots_identical_across_thread_counts() {
    let n = 16;
    let mut circuit = Circuit::new(n, 3);
    for q in 0..2 {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: SmallVec::from_slice(&[1]),
    });
    circuit.add_reset(0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 2);
    circuit.add_measure(1, 1);

    let run = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .seed(SEED)
                .shots(SAMPLING_SHOTS)
                .expect("shots")
        })
    };
    let single = run(1);
    assert_eq!(single.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_eq!(single.shots.len(), SAMPLING_SHOTS);
    assert_eq!(
        single.shots,
        run(THREADS_HI).shots,
        "deferred register shots differ"
    );
}

// The product and factored samplers draw 256-shot blocks on streams keyed by
// the block index, so the words match at any thread count, including a
// partial trailing block. Each fixture makes enough draws to fork its blocks.
fn assert_block_sampled_shots_stable(
    circuit: &Circuit,
    kind: &BackendKind,
    shots_per_run: usize,
    label: &str,
) {
    for num_shots in [shots_per_run, shots_per_run - 37] {
        let shots = |threads: usize| {
            in_pool(threads, || {
                simulate(circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .shots(num_shots)
                    .expect("shots")
                    .shots
            })
        };
        let single = shots(1);
        assert_eq!(single.len(), num_shots);
        assert_eq!(single, shots(THREADS_HI), "{label} shots differ");
        assert_eq!(single, shots(1), "{label} shots not seed stable");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn product_terminal_shots_identical_across_thread_counts() {
    let n = 24;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.23 + 0.11 * q as f64), &[q]);
    }
    circuit.measure_all();
    assert_block_sampled_shots_stable(
        &circuit,
        &BackendKind::ProductState,
        SAMPLING_SHOTS,
        "product",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn factored_terminal_shots_identical_across_thread_counts() {
    // Two sub-states, so two draws a shot: 10,000 shots clear the parallel floor.
    let mut circuit = prism_q::circuits::partially_independent_circuit(18, 5, SEED);
    circuit.measure_all();
    assert_block_sampled_shots_stable(&circuit, &BackendKind::Factored, 10_000, "factored");
}

const PER_SHOT_SHOTS: usize = 512;

// Rotations and CX on `qubits`, a measurement of the first into `bit`, then
// more rotations, so every shot replays the circuit.
fn add_mid_circuit_block(c: &mut Circuit, qubits: &[usize], bit: usize) {
    for (i, &q) in qubits.iter().enumerate() {
        c.add_gate(Gate::Ry(0.37 + 0.11 * i as f64), &[q]);
        c.add_gate(Gate::Rz(0.53 + 0.07 * i as f64), &[q]);
    }
    for pair in qubits.windows(2) {
        c.add_gate(Gate::Cx, pair);
    }
    c.add_measure(qubits[0], bit);
    for (i, &q) in qubits.iter().enumerate() {
        c.add_gate(Gate::Rx(0.29 + 0.13 * i as f64), &[q]);
    }
    for pair in qubits.windows(2).rev() {
        c.add_gate(Gate::Cx, pair);
    }
}

fn measure_every_qubit(c: &mut Circuit, first_bit: usize) {
    for q in 0..c.num_qubits {
        c.add_measure(q, first_bit + q);
    }
}

// Each shot runs on `mix_seed(SEED, i)` whether the loop splits or not, so the
// shots match a pool of one, a wider pool, and separate runs on those seeds.
fn assert_per_shot_matches_serial(circuit: &Circuit, route: ResolvedBackend) {
    let shots = |threads: usize| {
        in_pool(threads, || {
            simulate(circuit)
                .seed(SEED)
                .shots(PER_SHOT_SHOTS)
                .expect("shots")
        })
    };
    let single = shots(1);
    let wide = shots(THREADS_HI);
    assert_eq!(single.metadata.backend, route, "unexpected shot route");
    assert_eq!(single.shots, wide.shots, "per-shot bits differ");
    assert_eq!(
        format!("{:?}", single.metadata),
        format!("{:?}", wide.metadata),
        "per-shot metadata differs"
    );

    let separate: Vec<Vec<bool>> = (0..PER_SHOT_SHOTS)
        .map(|i| {
            simulate(circuit)
                .seed(mix_seed(SEED, i))
                .run()
                .expect("run")
                .classical_bits
        })
        .collect();
    assert_eq!(single.shots, separate, "shots differ from seeded runs");
}

// Noiseless mid-circuit shots on the statevector branch on outcomes, with
// split draws seeded by the outcome path, so no shot matches a run on its own
// seed; the pin is the pool width. From 10 qubits the two sides of a split run
// on separate workers. The readout after the last split draws from each branch's
// state, at 16 qubits through the parallel outcome distribution.
#[test]
#[cfg_attr(miri, ignore)]
fn mid_circuit_shots_identical_across_thread_counts() {
    for n in [8, 12, 16] {
        let mut circuit = Circuit::new(n, n + 1);
        add_mid_circuit_block(&mut circuit, &(0..n).collect::<Vec<_>>(), 0);
        measure_every_qubit(&mut circuit, 1);

        let shots = |threads: usize| {
            in_pool(threads, || {
                simulate(&circuit)
                    .seed(SEED)
                    .shots(PER_SHOT_SHOTS)
                    .expect("shots")
            })
        };
        let single = shots(1);
        let wide = shots(THREADS_HI);
        assert_eq!(single.metadata.backend, ResolvedBackend::Statevector);
        assert_eq!(single.shots, wide.shots, "{n}q branched shots differ");
        assert_eq!(single.shots, shots(1).shots, "{n}q not seed stable");
    }
}

// P(1) of the qubit measured after each H is 1/2 up to rounding, where the last bit of the
// sum decides which outcome a binomial split hands the larger share.
const NEAR_HALF_THREADS: [usize; 5] = [1, 2, 3, 8, 24];

fn near_half_rounds(n: usize) -> Circuit {
    let mut c = Circuit::new(n, n + 3);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.37 + 0.11 * q as f64), &[q]);
    }
    for q in 0..n {
        c.add_gate(Gate::Cx, &[q, (q + 1) % n]);
    }
    c.add_measure(0, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 1);
    c.add_reset(0);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 2);
    c.add_gate(Gate::Cx, &[0, 1]);
    c
}

#[test]
#[cfg_attr(miri, ignore)]
fn near_half_splits_identical_across_thread_counts() {
    for (n, seeds) in [(15, 3), (16, 1), (18, 1)] {
        let mut circuit = near_half_rounds(n);
        measure_every_qubit(&mut circuit, 3);
        let run = |threads: usize, seed: u64| {
            in_pool(threads, || {
                let sim = || simulate(&circuit).seed(seed);
                let shots = sim().shots(12).expect("shots");
                assert_eq!(shots.metadata.backend, ResolvedBackend::Statevector);
                (
                    shots.shots,
                    sim().sample_counts(12).expect("counts").into_counts(),
                )
            })
        };
        for seed in SEED..SEED + seeds {
            let base = run(1, seed);
            for threads in NEAR_HALF_THREADS {
                assert_eq!(
                    base,
                    run(threads, seed),
                    "{n}q, seed {seed}, {threads} threads"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn near_half_program_splits_identical_across_thread_counts() {
    let n = 15;
    let mut b = DynamicProgramBuilder::new(n, n + 3);
    b.append(&near_half_rounds(n));
    let condition = b.expr("c[0] != c[1]").unwrap();
    b.begin_if(condition);
    b.add_gate(Gate::H, &[1]);
    b.end().unwrap();
    for q in 0..n {
        b.add_measure(q, 3 + q);
    }
    let program = b.build().unwrap();
    for seed in SEED..SEED + 3 {
        let run = |threads: usize| {
            in_pool(threads, || {
                let result = simulate_program(&program).seed(seed).shots(12);
                result.expect("shots").shots
            })
        };
        let base = run(1);
        for threads in NEAR_HALF_THREADS {
            assert_eq!(base, run(threads), "seed {seed}, {threads} threads");
        }
    }
}

// A dynamic program on the host statevector branches the same way: the walk
// follows the graph per branch, its splits seeded by the outcome path, so a
// repeat-until-success loop over 12 qubits draws the same rows at any pool width.
#[test]
#[cfg_attr(miri, ignore)]
fn program_shots_identical_across_thread_counts() {
    let n = 12;
    let mut b = DynamicProgramBuilder::new(n, n);
    let mut prefix = Circuit::new(n, n);
    add_mid_circuit_block(&mut prefix, &(0..n).collect::<Vec<_>>(), 0);
    b.append(&prefix);
    let tries = b.declare("tries", ClassicalType::Uint { width: 8 }, 0i64.into());
    let condition = b.expr("c[0] && tries < 20").unwrap();
    b.begin_while("retry", condition);
    b.add_reset(0)
        .add_gate(Gate::Ry(1.3), &[0])
        .add_gate(Gate::Cx, &[0, 1])
        .add_measure(0, 0);
    let next = b.expr("tries + 1").unwrap();
    b.assign(tries, next);
    b.end().unwrap();
    for q in 1..n {
        b.add_measure(q, q);
    }
    let program = b.build().unwrap();

    let shots = |threads: usize| {
        in_pool(threads, || {
            simulate_program(&program)
                .seed(SEED)
                .shots(PER_SHOT_SHOTS)
                .expect("shots")
        })
    };
    let single = shots(1);
    let wide = shots(THREADS_HI);
    assert_eq!(single.metadata.backend, ResolvedBackend::Statevector);
    assert_eq!(single.shots, wide.shots, "branched program shots differ");
    assert_eq!(single.shots, shots(1).shots, "not seed stable");
}

#[test]
#[cfg_attr(miri, ignore)]
fn decomposed_mid_circuit_shots_identical_across_thread_counts() {
    let n = 8;
    let mut circuit = Circuit::new(n, n + 2);
    add_mid_circuit_block(&mut circuit, &[0, 1, 2, 3], 0);
    add_mid_circuit_block(&mut circuit, &[4, 5, 6, 7], 1);
    measure_every_qubit(&mut circuit, 2);
    assert_per_shot_matches_serial(&circuit, ResolvedBackend::Decomposed);
}

// H and S layers over brick CX, then a measurement of qubit 0 that conditions
// `guarded` on qubit 1 and a reset of qubit 0. A guarded H has no
// controlled-Pauli form, so that circuit stays off the compiled sampler and every
// shot replays on a tableau; a guarded X compiles.
fn dynamic_clifford_circuit(n: usize, guarded: Gate) -> Circuit {
    let layer = |c: &mut Circuit, depth: usize| {
        for q in 0..n {
            let gate = if (q + depth).is_multiple_of(3) {
                Gate::S
            } else {
                Gate::H
            };
            c.add_gate(gate, &[q]);
        }
        for q in ((depth % 2)..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    };
    let mut circuit = Circuit::new(n, n);
    for depth in 0..3 {
        layer(&mut circuit, depth);
    }
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: guarded,
        targets: SmallVec::from_slice(&[1]),
    });
    circuit.add_reset(0);
    for depth in 3..6 {
        layer(&mut circuit, depth);
    }
    measure_every_qubit(&mut circuit, 0);
    circuit
}

#[test]
#[cfg_attr(miri, ignore)]
fn stabilizer_mid_circuit_shots_identical_across_thread_counts() {
    let circuit = dynamic_clifford_circuit(20, Gate::H);
    assert_per_shot_matches_serial(&circuit, ResolvedBackend::Stabilizer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn product_state_mid_circuit_shots_identical_across_thread_counts() {
    let n = 14;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.31 + 0.07 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_measure(q, q);
        circuit.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(q),
            gate: Gate::H,
            targets: SmallVec::from_slice(&[q + 1]),
        });
    }
    circuit.add_measure(n - 1, n - 1);
    assert_per_shot_matches_serial(&circuit, ResolvedBackend::ProductState);
}

// Pauli noise on a non-Clifford circuit with terminal measurements simulates
// each distinct error pattern once, with the patterns split across workers.
// Every draw hangs off its own shot's seed, so neither the pool width nor the
// shot count moves a record.
#[test]
#[cfg_attr(miri, ignore)]
fn grouped_pauli_trajectories_identical_across_thread_counts() {
    let n = 10;
    let mut circuit = Circuit::new(n, n);
    for layer in 0..3 {
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::Rz(0.05 * (layer + q + 1) as f64), &[q]);
        }
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit.measure_all();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 1e-3);
    noise.with_readout_error(0.01, 0.02);

    let shots = |threads: usize, num_shots: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .noise(&noise)
                .seed(SEED)
                .shots(num_shots)
                .expect("noisy shots")
        })
    };
    let single = shots(1, 1000);
    let wide = shots(THREADS_HI, 1000);
    assert_eq!(single.metadata.backend, ResolvedBackend::Statevector);
    assert_eq!(single.shots, wide.shots, "grouped trajectory bits differ");
    assert_eq!(
        format!("{:?}", single.metadata),
        format!("{:?}", wide.metadata),
        "grouped trajectory metadata differs"
    );
    assert_eq!(
        shots(THREADS_HI, 50).shots,
        single.shots[..50],
        "a shorter run draws different records for the same shots"
    );
}

// Damping weighs each branch by P(1), so no error pattern can be drawn ahead of the
// state, and the no-jump branch leaves its normalization deferred in the backend.
// The records still hang off the shot seeds alone.
#[test]
#[cfg_attr(miri, ignore)]
fn damping_trajectories_identical_across_thread_counts() {
    let mut circuit = prism_q::circuits::hardware_efficient_ansatz(10, 2, SEED);
    circuit.measure_all();
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.02);
    let shots = |threads: usize, num_shots: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .noise(&noise)
                .seed(SEED)
                .shots(num_shots)
                .expect("noisy shots")
        })
    };
    let single = shots(1, 200);
    let wide = shots(THREADS_HI, 200);
    assert_eq!(single.metadata.backend, ResolvedBackend::Statevector);
    assert_eq!(single.shots, wide.shots, "damping trajectory bits differ");
    assert_eq!(
        shots(THREADS_HI, 3).shots,
        single.shots[..3],
        "serial trajectories differ from split ones"
    );
}

// Damping shots walk their shared no-jump state once and each copies it where its
// own draws leave, so how the walk and the shots split across workers moves no
// record or count. Phase damping at a rate where most shots leave early, and
// amplitude damping at one where most never do.
#[test]
#[cfg_attr(miri, ignore)]
fn shared_damping_prefix_identical_across_thread_counts() {
    let mut circuit = prism_q::circuits::hardware_efficient_ansatz(10, 2, SEED);
    circuit.measure_all();
    let phase = prism_q::NoiseBuilder::new()
        .after_gates(
            prism_q::GateFilter::all(),
            prism_q::NoiseChannel::PhaseDamping { gamma: 0.2 },
        )
        .build(&circuit)
        .expect("phase damping model");
    let amplitude = NoiseModel::with_amplitude_damping(&circuit, 1e-3);
    for noise in [&phase, &amplitude] {
        let run = |threads: usize| {
            in_pool(threads, || {
                let shots = simulate(&circuit)
                    .noise(noise)
                    .seed(SEED)
                    .shots(300)
                    .expect("noisy shots");
                let counts = simulate(&circuit)
                    .noise(noise)
                    .seed(SEED)
                    .sample_counts(300)
                    .expect("noisy counts");
                (shots, counts)
            })
        };
        let (single, single_counts) = run(1);
        let (wide, wide_counts) = run(THREADS_HI);
        assert_eq!(single.shots, wide.shots, "damping prefix bits differ");
        assert_eq!(single_counts.counts, wide_counts.counts);
        assert_eq!(single_counts.counts, single.counts());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn noisy_stabilizer_trajectories_identical_across_thread_counts() {
    let circuit = dynamic_clifford_circuit(20, Gate::H);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let shots = |threads: usize| {
        in_pool(threads, || {
            simulate(&circuit)
                .noise(&noise)
                .seed(SEED)
                .shots(PER_SHOT_SHOTS)
                .expect("noisy shots")
        })
    };
    let single = shots(1);
    let wide = shots(THREADS_HI);
    assert_eq!(
        single.metadata.backend,
        ResolvedBackend::Stabilizer,
        "unexpected trajectory route"
    );
    assert_eq!(single.shots, wide.shots, "trajectory bits differ");
    assert_eq!(
        format!("{:?}", single.metadata),
        format!("{:?}", wide.metadata),
        "trajectory metadata differs"
    );

    // Three shots stay on the serial loop, which must draw the same shot seeds.
    let serial = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .shots(3)
        .expect("serial noisy shots");
    assert_eq!(
        serial.shots,
        single.shots[..3],
        "serial trajectories differ from split ones"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn noisy_guarded_pauli_shots_identical_across_thread_counts() {
    let guarded = dynamic_clifford_circuit(20, Gate::X);
    let mut active_reset = guarded.clone();
    for inst in &mut active_reset.instructions {
        if matches!(inst, Instruction::Reset { qubit: 0 }) {
            *inst = Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(0),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[0]),
            };
        }
    }
    let mut lookup = guarded.clone();
    let reset = lookup
        .instructions
        .iter()
        .position(|inst| matches!(inst, Instruction::Reset { qubit: 0 }))
        .unwrap();
    lookup.instructions.insert(
        reset,
        Instruction::Measure {
            qubit: 1,
            classical_bit: 1,
        },
    );
    lookup.instructions.insert(
        reset + 1,
        Instruction::Conditional {
            condition: ClassicalCondition::RegisterEquals {
                offset: 0,
                size: 2,
                value: 0b11,
            },
            gate: Gate::X,
            targets: SmallVec::from_slice(&[2]),
        },
    );
    for (label, circuit, asymmetric) in [
        ("guarded", &guarded, false),
        ("active reset", &active_reset, false),
        ("lookup", &lookup, false),
        ("asymmetric readout", &lookup, true),
    ] {
        let mut noise = NoiseModel::uniform_depolarizing(circuit, 0.01);
        if asymmetric {
            noise.set_bit_readout_error(0, 0.02, 0.05);
            noise.set_bit_readout_error(1, 0.30, 0.05);
        }
        let shots = |threads: usize| {
            in_pool(threads, || {
                simulate(circuit)
                    .noise(&noise)
                    .seed(SEED)
                    .shots(PER_SHOT_SHOTS)
                    .expect("noisy shots")
            })
        };
        let single = shots(1);
        let wide = shots(THREADS_HI);
        assert_eq!(
            single.metadata.backend,
            ResolvedBackend::CompiledStabilizer,
            "{label}: unexpected route"
        );
        assert_eq!(single.shots, wide.shots, "{label}: record bits differ");
        assert_eq!(
            format!("{:?}", single.metadata),
            format!("{:?}", wide.metadata),
            "{label}: metadata differs"
        );
    }
}

/// Parity checks over `2k` rotated data qubits onto `k` ancillas (`n = 3k`), each
/// measured, fed back onto its first data qubit and reset, then a data readout. With
/// `declined` an `H` lands on each ancilla inside its span, which keeps the ancillas.
fn parity_rounds(n: usize, rounds: usize, declined: bool) -> Circuit {
    let anc = n / 3;
    let data = 2 * anc;
    let mut c = Circuit::new(n, rounds * anc + data);
    for r in 0..rounds {
        for q in 0..data {
            c.add_gate(Gate::Ry(0.31 + 0.23 * (q + 3 * r) as f64), &[q]);
        }
        for q in ((r % 2)..data - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for j in 0..anc {
            let (a, bit) = (data + j, r * anc + j);
            c.add_gate(Gate::Cx, &[2 * j, a]);
            if declined {
                c.add_gate(Gate::H, &[a]);
            }
            c.add_gate(Gate::Cx, &[2 * j + 1, a]);
            c.add_measure(a, bit);
            c.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(bit),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[2 * j]),
            });
            c.add_reset(a);
        }
    }
    for q in 0..data {
        c.add_measure(q, rounds * anc + q);
    }
    c
}

// The 18-qubit circuit drops to 12 qubits, where splits run on separate workers.
#[test]
#[cfg_attr(miri, ignore)]
fn parity_ancilla_shots_identical_across_thread_counts() {
    for (n, declined) in [(18, false), (12, true)] {
        let circuit = parity_rounds(n, 3, declined);
        let shots = |threads: usize| {
            in_pool(threads, || {
                simulate(&circuit)
                    .seed(SEED)
                    .shots(PER_SHOT_SHOTS)
                    .expect("parity shots")
                    .shots
            })
        };
        assert_eq!(
            shots(1),
            shots(THREADS_HI),
            "{n} qubits, declined {declined}"
        );
    }
}

// Interleaved independent blocks give a non-identity `natural_to_global` permutation,
// hitting the parallel scatter in `sim::decomposed::combine_block_probabilities` at
// both native (14 qubits) and miri (8 qubits, `MIN_DECOMPOSITION_QUBITS`) thresholds.
#[test]
fn decomposed_permuted_probabilities_identical_across_thread_counts() {
    #[cfg(not(miri))]
    const N: usize = 14;
    #[cfg(miri)]
    const N: usize = 8;

    let mut circuit = Circuit::new(N, 0);
    for q in 0..N {
        circuit.add_gate(Gate::Ry(0.25 + 0.09 * q as f64), &[q]);
    }
    for q in (0..N - 2).step_by(2) {
        circuit.add_gate(Gate::Cx, &[q, q + 2]);
        circuit.add_gate(Gate::Cx, &[q + 1, q + 3]);
    }
    let run = |threads: usize| {
        in_pool(threads, || {
            let outcome = simulate(&circuit)
                .backend(BackendKind::Auto)
                .seed(SEED)
                .run()
                .expect("decomposed run");
            assert_eq!(outcome.metadata.backend, ResolvedBackend::Decomposed);
            outcome.probabilities.expect("dense probabilities").to_vec()
        })
    };
    let single = run(1);
    let wide = run(THREADS_HI);
    assert_eq!(single.len(), 1 << N);
    for (idx, (a, b)) in single.iter().zip(&wide).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "decomposed permuted probability {idx} differs: {a} vs {b}"
        );
    }
}

// Disjoint Bell pairs with all qubits measured partition into independent parity blocks
// with `direct_scatter = true`, exercising `sample_bulk_packed_bts` under Rayon and Miri.
#[test]
fn compiled_bts_direct_scatter_identical_across_thread_counts() {
    #[cfg(not(miri))]
    const PAIRS: usize = 8;
    #[cfg(miri)]
    const PAIRS: usize = 4;

    let n = PAIRS * 2;
    let mut circuit = Circuit::new(n, n);
    for p in 0..PAIRS {
        let a = 2 * p;
        let b = a + 1;
        circuit.add_gate(Gate::H, &[a]);
        circuit.add_gate(Gate::Cx, &[a, b]);
    }
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    let shots = |threads: usize| {
        in_pool(threads, || {
            run_shots_compiled(&circuit, SAMPLING_SHOTS, SEED).expect("compiled BTS shots")
        })
    };
    let single = shots(1);
    let wide = shots(THREADS_HI);
    assert_eq!(single.shots, wide.shots);
}

// Deterministic noiseless Clifford circuit (rank == 0) with 1q and 2q depolarizing noise:
// scalar and pair noise passes draw in fixed 512-shot units, so shots match across pool
// widths even past the parallel floor and with a partial tail unit.
#[test]
#[cfg_attr(miri, ignore)]
fn noisy_compiled_fixed_units_identical_across_thread_counts() {
    let mut circuit = Circuit::new(12, 0);
    for q in 0..12 {
        circuit.add_gate(Gate::X, &[q]);
    }
    for _ in 0..4 {
        for q in 0..11 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);

    let run = |threads: usize| {
        in_pool(threads, || {
            let mut sampler = prism_q::compile_noisy(&circuit, &noise, SEED).expect("compile");
            sampler.sample_bulk_packed(5000).into_data()
        })
    };

    let single = run(1);
    for threads in [3, THREADS_HI] {
        assert_eq!(
            single,
            run(threads),
            "noisy compiled shots differed at {threads} threads"
        );
    }
}

#[cfg(not(miri))]
const REAL_DENSE_SIZES: &[usize] = &[10, 16];
#[cfg(miri)]
const REAL_DENSE_SIZES: &[usize] = &[10];

fn ry_matrix(theta: f64) -> [[Complex64; 2]; 2] {
    let (s, c) = (theta / 2.0).sin_cos();
    [
        [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
        [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
    ]
}

fn representative_real_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Ry(0.29 + 0.06 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
        c.add_gate(Gate::Ry(0.17 + 0.04 * q as f64), &[q + 1]);
    }
    for q in (0..n - 1).step_by(2) {
        c.add_gate(Gate::Cz, &[q, q + 1]);
    }
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Z, &[n - 1]);
    c.add_pauli_rotation(0.23, &[PauliTerm::y(0), PauliTerm::x(2), PauliTerm::z(4)]);
    c.add_pauli_rotation(0.31, &[PauliTerm::z(1), PauliTerm::y(n - 1)]);
    c.add_gate(Gate::Swap, &[0, n - 1]);
    c.add_gate(Gate::Cu(Box::new(ry_matrix(0.45))), &[1, n - 2]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData::new(ry_matrix(0.65), 2))),
        &[0, 2, n - 3],
    );
    c.add_gate(Gate::Ry(0.37), &[n - 3]);
    c.add_gate(Gate::H, &[n - 3]);
    c
}

#[test]
fn real_statevector_amplitudes_bitwise_equal_across_thread_counts() {
    for &n in REAL_DENSE_SIZES {
        let circuit = representative_real_circuit(n);
        let run_real = |threads: usize| {
            in_pool(threads, || {
                let mut backend = RealStatevectorBackend::new(SEED);
                run_on(&mut backend, &circuit).expect("real statevector run");
                backend.real_state_vector().to_vec()
            })
        };
        let single = run_real(1);
        let wide = run_real(THREADS_HI);
        assert_eq!(single.len(), wide.len());
        for (idx, (a, b)) in single.iter().zip(&wide).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "real {n}q amplitude {idx} differs bitwise: {a} vs {b}"
            );
        }

        let complex = amplitudes_with_threads(&circuit, 1);
        for (idx, (&r, &z)) in single.iter().zip(&complex).enumerate() {
            assert!(
                z.im.abs() <= 1e-11 && (r - z.re).abs() <= 1e-11,
                "real {n}q amplitude {idx} disagrees with statevector: {r} vs {z}"
            );
        }
    }
}

#[test]
fn hyper_tableau_dynamic_clifford_shots_identical_across_thread_counts() {
    #[cfg(not(miri))]
    const N: usize = 8;
    #[cfg(not(miri))]
    const SHOTS: usize = 140;
    #[cfg(miri)]
    const N: usize = 4;
    #[cfg(miri)]
    const SHOTS: usize = 70;

    let mut circuit = Circuit::new(N, N);
    circuit.add_gate(Gate::Id, &[0]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::S, &[0]);
    for q in 0..N - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::SX, &[2]);
    circuit.add_gate(Gate::Cz, &[1, 2]);
    circuit.add_gate(Gate::Sdg, &[2]);
    circuit.add_gate(Gate::SXdg, &[3]);
    circuit.add_gate(Gate::Swap, &[0, N - 1]);
    circuit.add_gate(Gate::Y, &[1]);
    circuit.add_gate(Gate::Z, &[2]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::H,
        targets: SmallVec::from_slice(&[2]),
    });
    circuit.instructions.push(
        guarded(
            ClassicalCondition::Parity {
                bits: vec![0, 1].into_boxed_slice(),
                expected: true,
            },
            vec![
                Instruction::Gate {
                    gate: Gate::Cx,
                    targets: SmallVec::from_slice(&[2, 3]),
                },
                Instruction::Reset { qubit: 0 },
                Instruction::Gate {
                    gate: Gate::X,
                    targets: SmallVec::from_slice(&[0]),
                },
            ],
        )
        .expect("guarded body"),
    );
    for q in 2..N {
        circuit.add_measure(q, q);
    }

    let run_circuit = |threads: usize| {
        in_pool(threads, || {
            let res = simulate(&circuit)
                .backend(BackendKind::Stabilizer)
                .seed(SEED)
                .shots(SHOTS)
                .expect("hyper tableau circuit shots");
            assert_eq!(res.metadata.backend, ResolvedBackend::Stabilizer);
            res.shots
        })
    };
    let single = run_circuit(1);
    let wide = run_circuit(THREADS_HI);
    assert_eq!(
        single, wide,
        "hyper tableau circuit shots differ across threads"
    );

    for (shot_idx, got) in single.iter().take(4).enumerate() {
        let mut stab = StabilizerBackend::new(mix_seed(SEED, shot_idx));
        stab.init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        stab.apply_instructions(&circuit.instructions).unwrap();
        assert_eq!(
            got.as_slice(),
            stab.classical_results(),
            "hyper tableau circuit shot {shot_idx} disagrees with StabilizerBackend"
        );
    }

    let mut builder = DynamicProgramBuilder::new(N, 3);
    let count = builder.declare(
        "count",
        ClassicalType::Int { width: 32 },
        ClassicalValue::Int(0),
    );
    builder.add_gate(Gate::H, &[0]);
    for q in 0..N - 1 {
        builder.add_gate(Gate::Cx, &[q, q + 1]);
    }
    builder.add_measure(0, 0);
    builder.begin_if(ClassicalExpr::Bit(0));
    builder.add_gate(Gate::S, &[1]);
    builder.add_gate(Gate::H, &[2]);
    builder.end().unwrap();
    builder.begin_else().unwrap();
    builder.add_gate(Gate::X, &[2]);
    builder.add_gate(Gate::Cz, &[1, 2]);
    builder.end().unwrap();
    builder.begin_while(
        "count_loop",
        ClassicalExpr::binary(
            BinaryOp::Lt,
            ClassicalExpr::Var(count),
            ClassicalExpr::Const(ClassicalValue::Int(2)),
        ),
    );
    builder.add_gate(Gate::H, &[3]);
    builder.add_measure(3, 1);
    builder.add_reset(3);
    builder.assign(
        count,
        ClassicalExpr::binary(
            BinaryOp::Add,
            ClassicalExpr::Var(count),
            ClassicalExpr::Const(ClassicalValue::Int(1)),
        ),
    );
    builder.end().unwrap();
    builder.add_measure(2, 2);
    let program = builder.build().unwrap();

    let run_program = |threads: usize| {
        in_pool(threads, || {
            let res = simulate_program(&program)
                .backend(BackendKind::Stabilizer)
                .seed(SEED)
                .shots(SHOTS)
                .expect("hyper tableau program shots");
            assert_eq!(res.metadata.backend, ResolvedBackend::Stabilizer);
            res.shots
        })
    };
    let prog_single = run_program(1);
    let prog_wide = run_program(THREADS_HI);
    assert_eq!(
        prog_single, prog_wide,
        "hyper tableau program shots differ across threads"
    );
}
