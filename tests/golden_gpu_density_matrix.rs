//! Device against host for the density matrix: every channel, terminal, and
//! gate shape runs on both, and the full `4^n` buffer must agree within 1e-12.
//! A diagonal sandwich leaves every diagonal entry of rho alone, so a
//! probabilities comparison would pass on a broken arm; the buffer is what is
//! compared. A missing device fails every test unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod common;
mod gpu_device;

use std::sync::Arc;

use common::gate_fixtures::{g, pauli_rot_sample, sample_2x2, sample_4x4};
use common::{SEED, all_pauli_masks, amplitude_damping, assert_probs_close, count_gates};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::circuit::fusion::fuse_circuit_for_width;
use prism_q::circuit::{Circuit, ClassicalCondition, Instruction, smallvec};
use prism_q::gates::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Gate, McuData, Multi2qData,
    MultiFusedData,
};
use prism_q::gpu::GpuContext;
use prism_q::{
    BackendKind, NoiseChannel, NoiseEvent, NoiseModel, Parameters, PauliTerm, Placement,
    PreparedCircuit, SaveSpec, SavedValue, circuits, sim,
};

const EPS: f64 = 1e-12;

struct Fixture {
    ctx: Arc<GpuContext>,
}

impl Fixture {
    fn try_new() -> Option<Self> {
        gpu_device::context().map(|ctx| Self { ctx })
    }

    fn kind(&self) -> BackendKind {
        BackendKind::DensityMatrixGpu {
            context: self.ctx.clone(),
        }
    }

    fn device_backend(&self) -> DensityMatrixBackend {
        DensityMatrixBackend::new(SEED).with_gpu(self.ctx.clone())
    }

    /// Host and device backends holding the same mixed `n`-qubit state: a random
    /// circuit followed by amplitude damping, so every entry class of rho is
    /// populated and the off-diagonals are not a pure state's.
    fn prepared_pair(&self, n: usize) -> (DensityMatrixBackend, DensityMatrixBackend) {
        let circuit = circuits::random_circuit(n, 4, SEED);
        let mut cpu = DensityMatrixBackend::new(SEED);
        let mut gpu = self.device_backend();
        for backend in [&mut cpu, &mut gpu] {
            backend.init(n, n).unwrap();
            backend.apply_instructions(&circuit.instructions).unwrap();
            backend.apply_1q_kraus(n - 2, &amplitude_damping(0.3));
        }
        (cpu, gpu)
    }
}

fn assert_same_mixture(cpu: &DensityMatrixBackend, gpu: &DensityMatrixBackend, label: &str) {
    assert_eq!(
        cpu.classical_results(),
        gpu.classical_results(),
        "{label}: classical bits mismatch"
    );
    let want = cpu.density_matrix().unwrap();
    let got = gpu.density_matrix().unwrap();
    assert_eq!(want.len(), got.len(), "{label}: buffer length mismatch");
    for (i, (c, g)) in want.iter().zip(&got).enumerate() {
        let diff = (c - g).norm();
        assert!(
            diff < EPS,
            "{label}: entry {i} cpu={c:?} gpu={g:?} |diff|={diff}"
        );
    }
}

fn c(re: f64) -> Complex64 {
    Complex64::new(re, 0.0)
}

fn depolarizing_1q(p: f64) -> Vec<[[Complex64; 2]; 2]> {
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

/// Correlated `ZZ` dephasing: compiles to a diagonal superoperator.
fn correlated_zz(p: f64) -> Vec<[[Complex64; 4]; 4]> {
    let zero = c(0.0);
    let diag = |scale: f64, signs: [f64; 4]| {
        let mut m = [[zero; 4]; 4];
        for (t, sign) in signs.iter().enumerate() {
            m[t][t] = c(scale * sign);
        }
        m
    };
    vec![
        diag((1.0 - p).sqrt(), [1.0, 1.0, 1.0, 1.0]),
        diag(p.sqrt(), [1.0, -1.0, -1.0, 1.0]),
    ]
}

/// `{sqrt(1-p) I, sqrt(p) X(x)Z}`: fills the 16x16 superoperator.
fn h_conjugated_zz(p: f64) -> Vec<[[Complex64; 4]; 4]> {
    let zero = c(0.0);
    let mut k0 = [[zero; 4]; 4];
    let mut k1 = [[zero; 4]; 4];
    for t in 0..4 {
        k0[t][t] = c((1.0 - p).sqrt());
        let sign = if t & 1 == 0 { 1.0 } else { -1.0 };
        k1[t][t ^ 2] = c(p.sqrt() * sign);
    }
    vec![k0, k1]
}

/// One instruction per `Gate` variant on a six-qubit register.
fn gate_instructions() -> Vec<Instruction> {
    let m2 = sample_2x2();
    let m4 = sample_4x4();
    vec![
        g(Gate::Id, &[0]),
        g(Gate::X, &[1]),
        g(Gate::Y, &[2]),
        g(Gate::Z, &[3]),
        g(Gate::H, &[4]),
        g(Gate::S, &[5]),
        g(Gate::Sdg, &[0]),
        g(Gate::T, &[1]),
        g(Gate::Tdg, &[2]),
        g(Gate::SX, &[3]),
        g(Gate::SXdg, &[4]),
        g(Gate::Rx(0.37), &[5]),
        g(Gate::Ry(1.11), &[0]),
        g(Gate::Rz(-0.62), &[1]),
        g(Gate::P(0.44), &[2]),
        g(Gate::Fused(Box::new(m2)), &[3]),
        g(Gate::Rzz(0.3), &[0, 5]),
        g(Gate::Cx, &[1, 4]),
        g(Gate::Cz, &[2, 3]),
        g(Gate::Swap, &[0, 3]),
        g(Gate::Cu(Box::new(m2)), &[4, 1]),
        g(Gate::Mcu(Box::new(McuData::new(m2, 2))), &[0, 2, 5]),
        g(
            Gate::BatchPhase(Box::new(BatchPhaseData::new(vec![
                (2usize, Complex64::from_polar(1.0, 0.5)),
                (4usize, Complex64::from_polar(1.0, -1.3)),
            ]))),
            &[1],
        ),
        g(
            Gate::BatchRzz(Box::new(BatchRzzData::new(vec![
                (0, 1, 0.3),
                (2, 5, 0.5),
                (3, 4, -0.9),
            ]))),
            &[0, 1, 2, 3, 4, 5],
        ),
        g(
            Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
                DiagEntry::Phase1q {
                    qubit: 0,
                    d0: Complex64::from_polar(1.0, 0.2),
                    d1: Complex64::from_polar(1.0, -0.3),
                },
                DiagEntry::Phase2q {
                    q0: 1,
                    q1: 2,
                    phase: Complex64::from_polar(1.0, 0.5),
                },
                DiagEntry::Parity2q {
                    q0: 3,
                    q1: 5,
                    same: Complex64::from_polar(1.0, 0.1),
                    diff: Complex64::from_polar(1.0, -0.4),
                },
            ]))),
            &[0, 1, 2, 3, 5],
        ),
        g(
            Gate::MultiFused(Box::new(MultiFusedData::new(vec![
                (0, m2),
                (3, m2),
                (5, m2),
            ]))),
            &[0, 1, 2, 3, 4, 5],
        ),
        g(Gate::Fused2q(Box::new(m4)), &[2, 4]),
        g(
            Gate::Multi2q(Box::new(Multi2qData::new(vec![(0, 1, m4), (3, 5, m4)]))),
            &[0, 1, 3, 5],
        ),
        g(
            Gate::QftBlock {
                start: 1,
                num: 4,
                inverse: false,
                swaps: true,
                big_endian: false,
            },
            &[1, 2, 3, 4],
        ),
        g(pauli_rot_sample(), &[0, 2, 5]),
    ]
}

#[test]
fn dm_gpu_every_gate_variant_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let (mut cpu, mut gpu) = f.prepared_pair(6);
    for inst in gate_instructions() {
        cpu.apply(&inst).unwrap();
        gpu.apply(&inst).unwrap();
        assert_same_mixture(&cpu, &gpu, &format!("after {inst:?}"));
    }
}

type Step = Box<dyn Fn(&mut DensityMatrixBackend)>;

#[test]
fn dm_gpu_channel_kernels_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    for n in [8usize, 10] {
        let (mut cpu, mut gpu) = f.prepared_pair(n);
        let steps: Vec<(&str, Step)> = vec![
            (
                "amp damp q0",
                Box::new(|b| b.apply_1q_kraus(0, &amplitude_damping(0.05))),
            ),
            (
                "depolarizing 1q qtop",
                Box::new(move |b| b.apply_1q_kraus(n - 1, &depolarizing_1q(0.02))),
            ),
            (
                "depolarizing 2q (0, qtop)",
                Box::new(move |b| b.apply_2q_depolarizing(0, n - 1, 0.02)),
            ),
            (
                "depolarizing 2q (3, 1)",
                Box::new(|b| b.apply_2q_depolarizing(3, 1, 0.07)),
            ),
            (
                "diagonal 2q kraus (2, 3)",
                Box::new(|b| b.apply_2q_kraus(2, 3, &correlated_zz(0.02))),
            ),
            (
                "diagonal 2q kraus (0, qtop)",
                Box::new(move |b| b.apply_2q_kraus(0, n - 1, &correlated_zz(0.02))),
            ),
            (
                "dense 2q kraus (2, 3)",
                Box::new(|b| b.apply_2q_kraus(2, 3, &h_conjugated_zz(0.02))),
            ),
            (
                "dense 2q kraus (0, qtop)",
                Box::new(move |b| b.apply_2q_kraus(0, n - 1, &h_conjugated_zz(0.02))),
            ),
            (
                "dense 2q kraus (qtop, 1)",
                Box::new(move |b| b.apply_2q_kraus(n - 1, 1, &h_conjugated_zz(0.05))),
            ),
        ];
        for (label, step) in steps {
            step(&mut cpu);
            step(&mut gpu);
            assert_same_mixture(&cpu, &gpu, &format!("{n}q {label}"));
        }
    }
}

/// A model that fires every `NoiseChannel` variant, one after each of the
/// first eight gates, with a two-qubit channel wherever the gate has a pair.
fn every_channel_model(circuit: &Circuit) -> NoiseModel {
    let kinds: Vec<NoiseChannel> = vec![
        NoiseChannel::Pauli {
            px: 0.01,
            py: 0.02,
            pz: 0.03,
        },
        NoiseChannel::Depolarizing { p: 0.04 },
        NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        NoiseChannel::PhaseDamping { gamma: 0.06 },
        NoiseChannel::ThermalRelaxation {
            t1: 50.0,
            t2: 30.0,
            gate_time: 1.0,
            excited_population: 0.0,
        },
        NoiseChannel::Custom {
            kraus: amplitude_damping(0.07),
        },
        NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        NoiseChannel::Kraus2q {
            kraus: h_conjugated_zz(0.04),
        },
    ];
    let mut next = 0usize;
    let after_gate = circuit
        .instructions
        .iter()
        .map(|inst| {
            let Instruction::Gate { targets, .. } = inst else {
                return Vec::new();
            };
            let mut events = Vec::new();
            if let Some(channel) = kinds.get(next).cloned() {
                if channel.num_qubits() == 1 {
                    next += 1;
                    events.push(NoiseEvent {
                        channel,
                        qubits: [targets[0]].into_iter().collect(),
                    });
                } else if targets.len() == 2 {
                    next += 1;
                    events.push(NoiseEvent {
                        channel,
                        qubits: [targets[0], targets[1]].into_iter().collect(),
                    });
                }
            }
            events
        })
        .collect();
    assert_eq!(
        next,
        kinds.len(),
        "the fixture must place every channel kind"
    );
    NoiseModel {
        after_gate,
        readout: vec![None; circuit.num_classical_bits],
    }
}

fn single_qubit_observables(n: usize) -> Vec<Vec<PauliTerm>> {
    let mut observables = Vec::new();
    for q in 0..n {
        observables.push(vec![PauliTerm::x(q)]);
        observables.push(vec![PauliTerm::y(q)]);
        observables.push(vec![PauliTerm::z(q)]);
    }
    observables.push(vec![PauliTerm::x(0), PauliTerm::y(n - 1)]);
    observables.push(vec![PauliTerm::y(1), PauliTerm::z(2), PauliTerm::x(3)]);
    observables
}

#[test]
fn dm_gpu_every_noise_channel_kind_matches_cpu_through_simulate() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 8;
    let unitary = circuits::random_circuit(n, 3, SEED);
    let unitary_noise = every_channel_model(&unitary);
    let mut circuit = unitary.clone();
    circuit.measure_all();
    let mut noise = every_channel_model(&unitary);
    noise
        .after_gate
        .resize(circuit.instructions.len(), Vec::new());
    noise.readout = vec![None; circuit.num_classical_bits];

    let host = sim::simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap();
    let device = sim::simulate(&circuit)
        .backend(f.kind())
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(device.metadata.placement, Placement::Device);
    assert_probs_close(
        &device.probabilities.unwrap().to_vec(),
        &host.probabilities.unwrap().to_vec(),
        EPS,
        "every channel kind, probabilities",
    );

    let observables = single_qubit_observables(n);
    let host = sim::simulate(&unitary)
        .backend(BackendKind::DensityMatrix)
        .noise(&unitary_noise)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();
    let device = sim::simulate(&unitary)
        .backend(f.kind())
        .noise(&unitary_noise)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();
    for (k, (h, d)) in host.iter().zip(&device).enumerate() {
        assert!(
            (h - d).abs() < EPS,
            "every channel kind, observable {k}: host {h} device {d}"
        );
    }
}

#[test]
fn dm_gpu_measure_reset_and_conditional_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 8;
    let (mut cpu, mut gpu) = f.prepared_pair(n);
    let steps = [
        Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        },
        Instruction::Reset { qubit: 1 },
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::X,
            targets: smallvec![2],
        },
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsZero(0),
            gate: Gate::H,
            targets: smallvec![3],
        },
        g(Gate::H, &[n - 1]),
        Instruction::Measure {
            qubit: n - 1,
            classical_bit: 1,
        },
        Instruction::Measure {
            qubit: 4,
            classical_bit: 2,
        },
        Instruction::Reset { qubit: n - 1 },
        Instruction::Reset { qubit: 0 },
        g(Gate::Rx(0.7), &[0]),
        Instruction::Measure {
            qubit: 0,
            classical_bit: 3,
        },
    ];
    for inst in steps {
        cpu.apply(&inst).unwrap();
        gpu.apply(&inst).unwrap();
        assert_same_mixture(&cpu, &gpu, &format!("after {inst:?}"));
    }
    assert!(
        cpu.classical_results().iter().any(|&b| b),
        "the fixture must record at least one 1 outcome"
    );
}

// A trailing 1q layer folds back into the last Fused2q on each qubit, so the
// rotation tail sits behind a SWAP layer to stay a MultiFused.
fn random_with_rotation_tail(n: usize) -> Circuit {
    let mut c = circuits::random_circuit(n, 4, SEED);
    for q in (0..n - 1).step_by(2) {
        c.add_gate(Gate::Swap, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rx(0.3 + 0.1 * q as f64), &[q]);
    }
    c
}

#[test]
fn dm_gpu_fused_stream_matches_unfused_cpu() {
    // The device path serves the same fused payloads the host accepts, and the
    // payloads are asserted so a fusion change cannot quietly drain the test.
    let Some(f) = Fixture::try_new() else { return };
    const N: usize = 8;
    for (label, circuit, want) in [
        (
            "qaoa",
            circuits::qaoa_circuit(N, 3, SEED),
            &[("BatchRzz", 1usize), ("DiagonalBatch", 0)][..],
        ),
        (
            "diagonal mixed",
            circuits::diagonal_mixed_circuit(N, 3, SEED),
            &[("DiagonalBatch", 1)][..],
        ),
        (
            "random",
            random_with_rotation_tail(N),
            &[("Multi2q", 1), ("MultiFused", 1)][..],
        ),
    ] {
        let fused = fuse_circuit_for_width(&circuit, true, 2 * N).into_owned();
        for &(form, count) in want {
            let got = count_gates(&fused, |gate| match form {
                "BatchRzz" => matches!(gate, Gate::BatchRzz(_)),
                "DiagonalBatch" => matches!(gate, Gate::DiagonalBatch(_)),
                "Multi2q" => matches!(gate, Gate::Multi2q(_)),
                "MultiFused" => matches!(gate, Gate::MultiFused(_)),
                _ => unreachable!(),
            });
            assert!(got >= count, "{label}: expected {count} {form}, got {got}");
        }
        let mut cpu = DensityMatrixBackend::new(SEED);
        cpu.init(N, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();
        let mut gpu = f.device_backend();
        gpu.init(N, 0).unwrap();
        gpu.apply_instructions(&fused.instructions).unwrap();
        assert_same_mixture(
            &cpu,
            &gpu,
            &format!("{label} fused on device vs unfused on host"),
        );

        let outcome = sim::simulate(&circuit)
            .backend(f.kind())
            .seed(SEED)
            .run()
            .unwrap();
        assert_eq!(outcome.metadata.placement, Placement::Device);
        assert_probs_close(
            &outcome.probabilities.unwrap().to_vec(),
            &cpu.probabilities().unwrap(),
            EPS,
            &format!("{label} dispatched device run"),
        );
    }
}

#[test]
fn dm_gpu_prepared_runs_match_a_direct_cpu_run() {
    // The held device backend applies a stream fused at the 2n buffer width,
    // replayed per binding; the all-zero binding falls back off the plan.
    let Some(f) = Fixture::try_new() else { return };
    for (label, mut template) in [
        ("qaoa/6", circuits::qaoa_circuit(6, 3, SEED)),
        ("qaoa/8", circuits::qaoa_circuit(8, 3, SEED)),
        ("hea/8", circuits::hardware_efficient_ansatz(8, 2, SEED)),
    ] {
        let params = Parameters::all_rotations(&template);
        template.add_save(SaveSpec::DensityMatrix, "rho");
        let mut prepared =
            PreparedCircuit::with_backend(template.clone(), params.clone(), f.kind()).unwrap();
        for point in 0..3 {
            let values: Vec<f64> = (0..params.num_slots())
                .map(|k| match point {
                    2 => 0.0,
                    _ => 0.3 + 0.71 * (k + 5 * point) as f64,
                })
                .collect();
            let what = format!("{label} point {point}");
            let bound = params.bind(&template, &values).unwrap();
            let host = sim::simulate(&bound)
                .backend(BackendKind::DensityMatrix)
                .seed(SEED)
                .run()
                .unwrap();
            let device = prepared.run(&values, SEED).unwrap();
            assert_eq!(device.metadata.placement, Placement::Device, "{what}");
            let (SavedValue::DensityMatrix(want), SavedValue::DensityMatrix(got)) =
                (&host.saves[0].value, &device.saves[0].value)
            else {
                panic!("{what}: expected density matrix saves");
            };
            assert_eq!(want.len(), got.len(), "{what}");
            for (i, (c, g)) in want.iter().zip(got).enumerate() {
                assert!(
                    (c - g).norm() < EPS,
                    "{what}: entry {i} cpu={c:?} gpu={g:?}"
                );
            }
        }
    }
}

#[test]
fn dm_gpu_terminals_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 5;
    let (cpu, gpu) = f.prepared_pair(n);

    assert_probs_close(
        &gpu.probabilities().unwrap(),
        &cpu.probabilities().unwrap(),
        EPS,
        "probabilities",
    );
    assert!(
        (cpu.purity() - gpu.purity()).abs() < EPS,
        "purity: cpu {} gpu {}",
        cpu.purity(),
        gpu.purity()
    );
    assert!(cpu.purity() < 0.999, "the fixture must be mixed");

    let masks = all_pauli_masks(n);
    let want = cpu.expectations_pauli(&masks);
    let got = gpu.expectations_pauli(&masks);
    for (k, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!((w - g).abs() < EPS, "pauli {:?}: cpu {w} gpu {g}", masks[k]);
    }
    let observables = single_qubit_observables(n);
    let want = cpu.pauli_expectations(&observables).unwrap();
    let got = gpu.pauli_expectations(&observables).unwrap();
    for (k, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!((w - g).abs() < EPS, "observable {k}: cpu {w} gpu {g}");
    }

    for q in 0..n {
        let want = cpu.reduced_density_matrix_1q(q).unwrap();
        let got = gpu.reduced_density_matrix_1q(q).unwrap();
        for r in 0..2 {
            for col in 0..2 {
                assert!(
                    (want[r][col] - got[r][col]).norm() < EPS,
                    "rdm q{q} [{r}][{col}]: cpu {:?} gpu {:?}",
                    want[r][col],
                    got[r][col]
                );
            }
        }
        let want = cpu.qubit_probability(q).unwrap();
        let got = gpu.qubit_probability(q).unwrap();
        assert!(
            (want - got).abs() < EPS,
            "qubit_probability q{q}: cpu {want} gpu {got}"
        );
    }
}

// All 4^8 = 65,536 Paulis on eight qubits: one mask past the 65,535 limit on
// gridDim.y that a mask-per-row launch would need.
#[test]
fn dm_gpu_expectations_pauli_past_the_grid_y_limit_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 8;
    let (cpu, gpu) = f.prepared_pair(n);
    let masks = all_pauli_masks(n);
    let want = cpu.expectations_pauli(&masks);
    let got = gpu.expectations_pauli(&masks);
    assert_eq!(got.len(), masks.len());
    for (k, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!((w - g).abs() < EPS, "pauli {:?}: cpu {w} gpu {g}", masks[k]);
    }
}

#[test]
fn dm_gpu_init_from_amplitudes_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 6;
    let mut amps: Vec<Complex64> = (0..1usize << n)
        .map(|i| Complex64::new(0.3 + 0.01 * i as f64, -0.2 + 0.02 * (i % 7) as f64))
        .collect();
    let norm = amps.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    for a in &mut amps {
        *a /= norm;
    }
    let mut cpu = DensityMatrixBackend::new(SEED);
    let mut gpu = f.device_backend();
    cpu.init_from_amplitudes(amps.clone(), 0).unwrap();
    gpu.init_from_amplitudes(amps, 0).unwrap();
    assert_same_mixture(&cpu, &gpu, "outer product");
    for inst in [
        g(Gate::H, &[2]),
        g(Gate::Cx, &[2, 5]),
        g(Gate::Rzz(0.4), &[0, 4]),
    ] {
        cpu.apply(&inst).unwrap();
        gpu.apply(&inst).unwrap();
    }
    assert_same_mixture(&cpu, &gpu, "gates after a start state");
}

#[test]
fn dm_gpu_over_budget_init_names_the_mixture() {
    let Some(f) = Fixture::try_new() else { return };
    let over = f.ctx.max_qubits_for_statevector().unwrap() / 2 + 1;
    let mut backend = f.device_backend();
    match backend.init(over, 0).unwrap_err() {
        prism_q::PrismError::ResourceLimit(data) => {
            let prism_q::ResourceLimit {
                backend,
                operation,
                resource,
                required,
                limit,
                ..
            } = prism_q::ResourceLimit::clone(&data);
            assert_eq!(backend, "density_matrix-gpu");
            assert_eq!(resource, prism_q::ResourceKind::DeviceBytes);
            assert!(required > limit);
            assert!(operation.contains(&format!("{over}-qubit")), "{operation}");
        }
        other => panic!("expected the device budget error, got {other:?}"),
    }
}

#[test]
fn dm_gpu_kind_is_explicit_only() {
    // The noisy terminals accept only the two mixture kinds, so an AutoGpu run
    // under noise is rejected rather than routed to the device mixture.
    let Some(f) = Fixture::try_new() else { return };
    let mut circuit = circuits::random_circuit(6, 2, SEED);
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let err = sim::simulate(&circuit)
        .backend(BackendKind::AutoGpu {
            context: f.ctx.clone(),
        })
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        err.to_string().contains("density-matrix backend"),
        "unexpected rejection: {err}"
    );

    let device = sim::simulate(&circuit)
        .backend(f.kind())
        .noise(&noise)
        .seed(SEED)
        .shots(64)
        .unwrap();
    assert_eq!(device.metadata.placement, Placement::Device);
    let host = sim::simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .shots(64)
        .unwrap();
    assert_eq!(
        device.counts(),
        host.counts(),
        "shots drawn from the same distribution"
    );
}

#[test]
fn dm_gpu_noisy_shift_gradient_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let circuit = circuits::hardware_efficient_ansatz(8, 1, 7);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    let params = Parameters::all_rotations(&circuit);
    let hamiltonian = prism_q::PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.3, vec![PauliTerm::x(2)]),
        (0.5, vec![PauliTerm::y(3), PauliTerm::z(4)]),
        (0.2, vec![PauliTerm::z(7)]),
    ])
    .unwrap();
    let gradient = |kind: BackendKind| {
        sim::simulate(&circuit)
            .backend(kind)
            .noise(&noise)
            .seed(42)
            .expectation_gradient_shift(&hamiltonian, &params)
            .unwrap()
    };
    let device = gradient(f.kind());
    let host = gradient(BackendKind::DensityMatrix);

    assert!((device.value - host.value).abs() < 1e-10);
    assert_eq!(device.gradient.len(), host.gradient.len());
    for (slot, (d, h)) in device.gradient.iter().zip(&host.gradient).enumerate() {
        assert!((d - h).abs() < 1e-10, "slot {slot}: device {d} vs host {h}");
    }
    assert!(host.gradient.iter().any(|g| g.abs() > 1e-3));
}

#[test]
fn dm_gpu_imports_an_exported_mixture_and_continues() {
    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let n = 4;
    let (mut cpu, mut gpu) = fx.prepared_pair(n);
    let exported = gpu.density_matrix().unwrap();

    let mut resumed_gpu = fx.device_backend();
    assert!(resumed_gpu.supports_initial_density_matrix());
    resumed_gpu
        .init_from_density_matrix(exported.clone(), n)
        .unwrap();
    assert_eq!(resumed_gpu.placement(), Placement::Device);
    let mut resumed_cpu = DensityMatrixBackend::new(SEED);
    resumed_cpu.init_from_density_matrix(exported, n).unwrap();
    assert_same_mixture(&cpu, &resumed_gpu, "device import of the device export");

    let tail = circuits::random_circuit(n, 3, SEED + 1);
    for backend in [&mut cpu, &mut gpu, &mut resumed_gpu, &mut resumed_cpu] {
        backend.apply_instructions(&tail.instructions).unwrap();
        backend.apply_1q_kraus(1, &depolarizing_1q(0.05));
        backend.apply_2q_depolarizing(0, n - 1, 0.03);
    }
    assert_same_mixture(
        &cpu,
        &resumed_gpu,
        "device continuation against the uninterrupted host run",
    );
    assert_same_mixture(
        &resumed_cpu,
        &gpu,
        "host continuation against the uninterrupted device run",
    );
}

#[test]
fn dm_gpu_simulate_continues_a_noisy_run_from_an_imported_mixture() {
    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let n = 4;
    let p = 0.02;
    let first = circuits::random_circuit(n, 2, SEED);
    let second = circuits::random_circuit(n, 2, SEED + 1);
    let mut whole = first.clone();
    whole
        .instructions
        .extend(second.instructions.iter().cloned());
    let all: Vec<usize> = (0..n).collect();
    let noise_first = NoiseModel::uniform_depolarizing(&first, p);
    let noise_second = NoiseModel::uniform_depolarizing(&second, p);
    let noise_whole = NoiseModel::uniform_depolarizing(&whole, p);

    let rho = sim::simulate(&first)
        .backend(fx.kind())
        .noise(&noise_first)
        .seed(SEED)
        .reduced_density_matrix(&all)
        .unwrap()
        .data;
    let resumed = sim::simulate(&second)
        .backend(fx.kind())
        .noise(&noise_second)
        .initial_density_matrix(&rho)
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(resumed.metadata.placement, Placement::Device);
    let host = sim::simulate(&whole)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise_whole)
        .seed(SEED)
        .run()
        .unwrap();
    assert_probs_close(
        &resumed.probabilities.unwrap().to_vec(),
        &host.probabilities.unwrap().to_vec(),
        EPS,
        "device resume against the uninterrupted host run",
    );
}

#[test]
fn dm_gpu_import_rejects_a_bad_mixture_before_uploading() {
    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let not_hermitian = vec![
        c(0.5),
        Complex64::new(0.25, 0.1),
        Complex64::new(0.25, 0.1),
        c(0.5),
    ];
    let off_trace = vec![c(0.6), c(0.0), c(0.0), c(0.6)];
    for (rho, check) in [(not_hermitian, "Hermitian"), (off_trace, "trace")] {
        match fx.device_backend().init_from_density_matrix(rho, 0) {
            Err(prism_q::PrismError::InvalidParameter { message }) => {
                assert!(message.contains(check), "{message}");
            }
            other => panic!("expected InvalidParameter naming {check}, got {other:?}"),
        }
    }
}

#[test]
fn dm_gpu_dense_3q_and_4q_unitary_matches_cpu() {
    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let dft = |k: usize| {
        let dim = 1usize << k;
        let scale = 1.0 / (dim as f64).sqrt();
        let mut mat = Vec::with_capacity(dim * dim);
        for r in 0..dim {
            for col in 0..dim {
                let angle = 2.0 * std::f64::consts::PI * ((r * col) as f64) / (dim as f64);
                mat.push(Complex64::from_polar(scale, angle));
            }
        }
        Gate::unitary(mat, k).unwrap()
    };
    let n = 5;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.25 + 0.1 * q as f64), &[q]);
    }
    circuit.add_gate(dft(3), &[4, 1, 2]);
    circuit.add_gate(dft(4), &[3, 0, 4, 1]);

    let host = sim::simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .seed(SEED)
        .run()
        .unwrap();
    let device = sim::simulate(&circuit)
        .backend(fx.kind())
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(device.metadata.placement, Placement::Device);
    assert_probs_close(
        &device.probabilities.unwrap().to_vec(),
        &host.probabilities.unwrap().to_vec(),
        EPS,
        "dense 3q/4q unitary on density matrix GPU",
    );
}

#[test]
fn dm_gpu_9q_tiled_unitary_spans_match_cpu() {
    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let n = 9;
    for (label, circuit) in [
        ("qaoa_9q", prism_q::circuits::qaoa_circuit(n, 3, SEED)),
        (
            "hea_9q",
            prism_q::circuits::hardware_efficient_ansatz(n, 3, SEED),
        ),
        ("random_9q", prism_q::circuits::random_circuit(n, 5, SEED)),
    ] {
        let host = sim::simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .seed(SEED)
            .run()
            .unwrap();
        let device = sim::simulate(&circuit)
            .backend(fx.kind())
            .seed(SEED)
            .run()
            .unwrap();
        assert_eq!(device.metadata.placement, Placement::Device);
        assert_probs_close(
            &device.probabilities.unwrap().to_vec(),
            &host.probabilities.unwrap().to_vec(),
            EPS,
            label,
        );
    }
}

#[test]
fn dm_gpu_kraus_2q_dense_small_widths_and_ring_wraparound_match_cpu() {
    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let dense_kraus = |gamma: f64| {
        let g = (1.0 - gamma).sqrt();
        let s = gamma.sqrt();
        let z = Complex64::new(0.0, 0.0);
        let o = Complex64::new(1.0, 0.0);
        // Non-diagonal 2q Kraus (entangled amplitude damping + coherent swap mixing).
        let k0 = [
            [o, z, z, z],
            [z, Complex64::new(g, 0.0), z, z],
            [z, z, Complex64::new(g, 0.0), z],
            [z, z, z, Complex64::new(1.0 - gamma, 0.0)],
        ];
        let k1 = [
            [z, Complex64::new(s, 0.0), z, z],
            [z, z, z, z],
            [z, z, z, Complex64::new(s * g, 0.0)],
            [z, z, z, z],
        ];
        let k2 = [
            [z, z, Complex64::new(s, 0.0), z],
            [z, z, z, Complex64::new(s * g, 0.0)],
            [z, z, z, z],
            [z, z, z, z],
        ];
        let k3 = [
            [z, z, z, Complex64::new(gamma, 0.0)],
            [z, z, z, z],
            [z, z, z, z],
            [z, z, z, z],
        ];
        vec![k0, k1, k2, k3]
    };

    // Cover n = 2 (groups = 1, partial warp) and n = 3 (groups = 4, partial warp)
    // plus n = 6 with >64 back-to-back launches so the 64-slot pinned ring wraps.
    for n in [2usize, 3, 6] {
        let circuit = prism_q::circuits::random_circuit(n, 4, SEED + n as u64);
        let mut cpu = DensityMatrixBackend::new(SEED);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();

        let mut gpu = DensityMatrixBackend::new(SEED).with_gpu(fx.ctx.clone());
        gpu.init(n, 0).unwrap();
        gpu.apply_instructions(&circuit.instructions).unwrap();

        let rounds = if n == 6 { 72 } else { 4 };
        for r in 0..rounds {
            let q0 = r % n;
            let q1 = (q0 + 1) % n;
            let k = dense_kraus(0.05 + 0.01 * (r % 5) as f64);
            cpu.apply_2q_kraus(q0, q1, &k);
            gpu.apply_2q_kraus(q0, q1, &k);
        }

        let want = cpu
            .reduced_density_matrix(&(0..n).collect::<Vec<_>>())
            .unwrap();
        let got = gpu
            .reduced_density_matrix(&(0..n).collect::<Vec<_>>())
            .unwrap();
        let max_err = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-11,
            "n={n}: GPU dm_kraus_2q_dense diverged (max_err={max_err:.3e})"
        );
    }
}

#[test]
fn dm_gpu_partial_trace_and_rdm_2q_match_cpu_and_bypass_full_export_cap() {
    use prism_q::Limits;

    let Some(fx) = Fixture::try_new() else {
        return;
    };
    let n = 8usize;
    let circuit = prism_q::circuits::random_circuit(n, 4, SEED + 77);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.03);

    let mut cpu = DensityMatrixBackend::new(SEED);
    cpu.init(n, 0).unwrap();
    cpu.apply_instructions(&circuit.instructions).unwrap();
    cpu.apply_1q_kraus(0, &amplitude_damping(0.15));
    cpu.apply_2q_depolarizing(2, 5, 0.12);

    let mut gpu = DensityMatrixBackend::new(SEED).with_gpu(fx.ctx.clone());
    gpu.init(n, 0).unwrap();
    gpu.apply_instructions(&circuit.instructions).unwrap();
    gpu.apply_1q_kraus(0, &amplitude_damping(0.15));
    gpu.apply_2q_depolarizing(2, 5, 0.12);

    // Check 2q RDM on non-adjacent and reversed pairs.
    for (q0, q1) in [(0, 1), (5, 2), (7, 0)] {
        let want = cpu.reduced_density_matrix_2q(q0, q1).unwrap();
        let got = gpu.reduced_density_matrix_2q(q0, q1).unwrap();
        let max_err = want
            .as_flattened()
            .iter()
            .zip(got.as_flattened())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-11,
            "rdm_2q({q0},{q1}) diverged (max_err={max_err:.3e})"
        );
    }

    // Check general partial trace across both regimes (groups >= 16 and groups < 16).
    for sub in [
        vec![3],
        vec![6, 1],
        vec![7, 2, 0],
        vec![4, 1, 6, 0],
        vec![0, 2, 4, 6, 7],
        vec![7, 6, 5, 4, 3, 2, 1, 0],
    ] {
        let want = cpu.reduced_density_matrix(&sub).unwrap();
        let got = gpu.reduced_density_matrix(&sub).unwrap();
        let max_err = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-11,
            "partial_trace({sub:?}) diverged (max_err={max_err:.3e})"
        );
    }

    // Verify small-subsystem query succeeds even when export_cap < 2 * n (previously failed).
    let tight = Limits::new().max_export_qubits(6);
    let cpu_tight = sim::simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .limits(tight)
        .seed(SEED)
        .reduced_density_matrix(&[5, 2, 0])
        .unwrap();
    let gpu_tight = sim::simulate(&circuit)
        .backend(fx.kind())
        .noise(&noise)
        .limits(tight)
        .seed(SEED)
        .reduced_density_matrix(&[5, 2, 0])
        .unwrap();
    let max_err = cpu_tight
        .data
        .iter()
        .zip(&gpu_tight.data)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-11,
        "tight-cap GPU DM RDM diverged (max_err={max_err:.3e})"
    );
}

#[test]
fn dm_gpu_sparse_real_kraus_and_tiled_noisy_spans_match_cpu() {
    use prism_q::{NoiseChannel, NoiseEvent};

    let Some(fx) = Fixture::try_new() else {
        return;
    };

    // Exercise CSR real (<= 128 real nonzeros, including empty rows), CSR complex,
    // dense real (> 128 real nonzeros), and dense complex (> 128 complex nonzeros)
    // across n = 2 (groups = 1), 3, and 5, plus 72-round 64-slot ring wraparound on both
    // dense real (`upload_real_slot`) and dense complex (`upload_slot`).
    let cnot: [[Complex64; 4]; 4] = Gate::Cx.matrix_4x4();
    let mut k_cx_0 = [[Complex64::new(0.0, 0.0); 4]; 4];
    let mut k_cx_1 = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            k_cx_0[r][c] = cnot[r][c] * (0.85_f64).sqrt();
            k_cx_1[r][c] = Complex64::new(if r == c { (0.15_f64).sqrt() } else { 0.0 }, 0.0);
        }
    }
    let mut k_sparse_cplx = k_cx_0;
    k_sparse_cplx[3][2] *= Complex64::new(0.0, 1.0);
    // Projector onto |00><00| produces empty rows in the 16x16 CSR superoperator.
    let mut k_empty_row = [[Complex64::new(0.0, 0.0); 4]; 4];
    k_empty_row[0][0] = Complex64::new(1.0, 0.0);
    k_empty_row[0][1] = Complex64::new(0.5, 0.0);
    let make_dense_real = |phase: f64| -> [[Complex64; 4]; 4] {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let angle = phase + 0.37 * (r * 4 + c + 1) as f64;
                Complex64::new(angle.cos() * 0.25, 0.0)
            })
        })
    };
    let make_dense_complex = |phase: f64| -> [[Complex64; 4]; 4] {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let angle = phase + 0.41 * (r * 4 + c + 1) as f64;
                Complex64::new(angle.cos() * 0.2, angle.sin() * 0.15)
            })
        })
    };

    for n in [2usize, 3, 5] {
        let circuit = circuits::random_circuit(n, 3, SEED + n as u64);
        let mut cpu = DensityMatrixBackend::new(SEED);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();
        let mut gpu = fx.device_backend();
        gpu.init(n, 0).unwrap();
        gpu.apply_instructions(&circuit.instructions).unwrap();

        for (label, kraus) in [
            ("csr_real", vec![k_cx_0, k_cx_1]),
            ("csr_complex", vec![k_sparse_cplx, k_cx_1]),
            ("csr_empty_row", vec![k_empty_row]),
            ("dense_real", vec![make_dense_real(0.0)]),
            ("dense_complex", vec![make_dense_complex(0.0)]),
        ] {
            cpu.apply_2q_kraus(0, n - 1, &kraus);
            gpu.apply_2q_kraus(0, n - 1, &kraus);
            assert_same_mixture(&cpu, &gpu, &format!("{label} n={n}"));
        }
    }

    // 72 back-to-back launches (> 64 ring slots) exercising DmSuperopRing wraparound
    // on both `dm_kraus_2q_dense` (`upload_slot`) and `dm_kraus_2q_real` (`upload_real_slot`).
    {
        let n = 4usize;
        let circuit = circuits::random_circuit(n, 3, SEED + 55);
        let mut cpu = DensityMatrixBackend::new(SEED);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();
        let mut gpu = fx.device_backend();
        gpu.init(n, 0).unwrap();
        gpu.apply_instructions(&circuit.instructions).unwrap();

        for r in 0..72 {
            let q0 = r % n;
            let q1 = (q0 + 1) % n;
            let k = if r % 2 == 0 {
                vec![make_dense_complex(0.03 * r as f64)]
            } else {
                vec![make_dense_real(0.03 * r as f64)]
            };
            cpu.apply_2q_kraus(q0, q1, &k);
            gpu.apply_2q_kraus(q0, q1, &k);
        }
        assert_same_mixture(&cpu, &gpu, "ring wraparound dense complex + dense real");
    }

    // Exercise GPU noisy DM deferred 1q flush tiling + CSR/real Kraus (n = 8, 9) with
    // 1q amplitude damping and an asserted mid-circuit 2q depolarizing barrier.
    for n in [8usize, 9] {
        let circuit = circuits::random_circuit(n, 4, SEED + 100 + n as u64);
        let mut model = NoiseModel::with_amplitude_damping(&circuit, 0.04);
        let mid = circuit.instructions.len() / 2;
        let barrier_idx = circuit.instructions[mid..]
            .iter()
            .position(|inst| {
                matches!(inst, prism_q::Instruction::Gate { targets, .. } if targets.len() == 2)
            })
            .map(|off| mid + off)
            .expect("random circuit has a 2q gate past midpoint");
        if let prism_q::Instruction::Gate { targets, .. } = &circuit.instructions[barrier_idx] {
            model.after_gate[barrier_idx].push(NoiseEvent {
                qubits: targets.iter().copied().collect(),
                channel: NoiseChannel::TwoQubitDepolarizing { p: 0.05 },
            });
        }
        if n == 8 {
            let all_qubits: Vec<usize> = (0..n).collect();
            let cpu = sim::simulate(&circuit)
                .backend(BackendKind::DensityMatrix)
                .noise(&model)
                .seed(SEED)
                .reduced_density_matrix(&all_qubits)
                .unwrap();
            let gpu = sim::simulate(&circuit)
                .backend(fx.kind())
                .noise(&model)
                .seed(SEED)
                .reduced_density_matrix(&all_qubits)
                .unwrap();
            for (i, (w, g)) in cpu.data.iter().zip(&gpu.data).enumerate() {
                assert!(
                    (w - g).norm() < EPS,
                    "noisy gpu dm n=8 rho[{i}]: cpu={w:?} gpu={g:?}"
                );
            }
        } else {
            let cpu = sim::simulate(&circuit)
                .backend(BackendKind::DensityMatrix)
                .noise(&model)
                .seed(SEED)
                .run()
                .unwrap()
                .probabilities
                .unwrap()
                .to_vec();
            let gpu = sim::simulate(&circuit)
                .backend(fx.kind())
                .noise(&model)
                .seed(SEED)
                .run()
                .unwrap()
                .probabilities
                .unwrap()
                .to_vec();
            assert_probs_close(&gpu, &cpu, EPS, "noisy gpu dm n=9");
        }
    }
}
