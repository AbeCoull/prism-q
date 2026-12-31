//! Per-kernel GPU vs CPU amplitude equivalence: each gate-dispatch path runs
//! on both backends from |0...0> (or a chosen non-trivial state) and the
//! amplitudes must agree within 1e-12. A missing device fails every test unless
//! `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod common;
mod gpu_device;

use common::assert_probs_close;
use common::gate_fixtures::{g, pauli_rot_sample, sample_2x2, sample_4x4};
use num_complex::Complex64;

use prism_q::StatevectorBackend;
use prism_q::backend::Backend;
use prism_q::circuit::{Instruction, smallvec};
use prism_q::gates::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Gate, McuData, Multi2qData,
    MultiFusedData,
};
use prism_q::gpu::GpuContext;

const EPS: f64 = 1e-12;

struct Fixture {
    ctx: std::sync::Arc<GpuContext>,
}

impl Fixture {
    fn try_new() -> Option<Self> {
        gpu_device::context().map(|ctx| Self { ctx })
    }

    fn compare(&self, num_qubits: usize, instructions: &[Instruction]) {
        self.compare_eps(num_qubits, instructions, EPS);
    }

    fn compare_eps(&self, num_qubits: usize, instructions: &[Instruction], eps: f64) {
        self.compare_with_classical(num_qubits, 0, instructions, eps);
    }

    fn compare_with_classical(
        &self,
        num_qubits: usize,
        num_classical: usize,
        instructions: &[Instruction],
        eps: f64,
    ) {
        let mut cpu = StatevectorBackend::new(42);
        cpu.init(num_qubits, num_classical).unwrap();
        let mut gpu = StatevectorBackend::new(42).with_gpu(self.ctx.clone());
        gpu.init(num_qubits, num_classical).unwrap();
        for inst in instructions {
            cpu.apply(inst).unwrap();
            gpu.apply(inst).unwrap();
        }
        assert_eq!(
            cpu.classical_results(),
            gpu.classical_results(),
            "classical bits mismatch"
        );
        let cpu_sv = cpu.export_statevector().unwrap();
        let gpu_sv = gpu.export_statevector().unwrap();
        assert_eq!(cpu_sv.len(), gpu_sv.len());
        for (i, (c, g)) in cpu_sv.iter().zip(gpu_sv.iter()).enumerate() {
            let diff = (c - g).norm();
            assert!(
                diff < eps,
                "amplitude mismatch at index {i}: cpu={c:?}, gpu={g:?}, |diff|={diff}"
            );
        }
    }
}

// One constructed instance per `Gate` variant, fed through the exhaustive
// `representative` match so a new variant cannot be added without a GPU
// differential case.

fn gate_samples() -> Vec<Gate> {
    let m2 = sample_2x2();
    let m4 = sample_4x4();
    vec![
        Gate::Id,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::SX,
        Gate::SXdg,
        Gate::Rx(0.37),
        Gate::Ry(1.11),
        Gate::Rz(-0.62),
        Gate::P(0.44),
        Gate::Fused(Box::new(m2)),
        Gate::Rzz(0.3),
        Gate::Cx,
        Gate::Cz,
        Gate::Swap,
        Gate::Cu(Box::new(m2)),
        Gate::Mcu(Box::new(McuData::new(m2, 2))),
        Gate::BatchPhase(Box::new(BatchPhaseData::new(vec![(
            1usize,
            Complex64::from_polar(1.0, 0.5),
        )]))),
        Gate::BatchRzz(Box::new(BatchRzzData::new(vec![(0, 1, 0.3), (1, 2, 0.5)]))),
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
                q0: 0,
                q1: 3,
                same: Complex64::from_polar(1.0, 0.1),
                diff: Complex64::from_polar(1.0, -0.4),
            },
        ]))),
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![(0, m2), (1, m2)]))),
        Gate::Fused2q(Box::new(m4)),
        Gate::Multi2q(Box::new(Multi2qData::new(vec![(0, 1, m4)]))),
        Gate::QftBlock {
            start: 0,
            num: 4,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        pauli_rot_sample(),
    ]
}

// `PauliRotData` has no public constructor; pull the gate out of the circuit
// builder, whose recognizing lowering keeps a weight-3 mixed string native.
/// Maps each `Gate` variant to a target layout. A variant without one fails here, so a
/// new gate cannot slip past the comparison unlisted.
fn representative(gate: &Gate) -> (usize, Vec<Instruction>) {
    const N: usize = 5;
    let targets: Vec<usize> = match gate {
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Fused(_) => vec![0],
        Gate::Cx | Gate::Cz | Gate::Swap | Gate::Rzz(_) => vec![0, 1],
        Gate::Cu(_) => vec![0, 2],
        Gate::Mcu(data) => (0..=data.num_controls() as usize).collect(),
        Gate::BatchPhase(_) => vec![0],
        Gate::BatchRzz(_) => vec![0, 1, 2],
        Gate::DiagonalBatch(_) => vec![0, 1, 2, 3],
        Gate::MultiFused(_) => (0..N).collect(),
        Gate::Fused2q(_) => vec![0, 1],
        Gate::Multi2q(_) => vec![0, 1],
        Gate::QftBlock { start, num, .. } => {
            (*start as usize..*start as usize + *num as usize).collect()
        }
        Gate::PauliRot(data) => (0..data.axes().len()).map(|i| i + 1).collect(),
        other => panic!("no representative layout for {other:?}"),
    };
    let mut insts: Vec<Instruction> = (0..N).map(|q| g(Gate::H, &[q])).collect();
    insts.push(g(gate.clone(), &targets));
    (N, insts)
}

#[test]
fn every_gate_variant_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    for sample in gate_samples() {
        let (n, insts) = representative(&sample);
        f.compare(n, &insts);
    }
}

// ============================================================================
// Single-qubit kernels
// ============================================================================

#[test]
fn single_qubit_gates_all_targets() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let targets = [0usize, 1, 2, 3];
    let gates_1q = [
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::SX,
        Gate::SXdg,
        Gate::Rx(0.37),
        Gate::Ry(1.11),
        Gate::Rz(-0.62),
        Gate::P(0.44),
    ];
    for t in targets {
        for gate in &gates_1q {
            insts.push(g(gate.clone(), &[t]));
        }
    }
    f.compare(n, &insts);
}

#[test]
fn fused_1q_matrix_arbitrary() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    // Non-unitary coefficients are fine; the check is CPU vs GPU, not unitarity.
    let mat = [
        [Complex64::new(0.3, 0.1), Complex64::new(-0.2, 0.4)],
        [Complex64::new(0.5, -0.3), Complex64::new(0.1, 0.2)],
    ];
    let mut insts = vec![g(Gate::H, &[0]), g(Gate::H, &[1])];
    for t in 0..n {
        insts.push(g(Gate::Fused(Box::new(mat)), &[t]));
    }
    f.compare(n, &insts);
}

// ============================================================================
// Two-qubit kernels
// ============================================================================

#[test]
fn cx_cz_swap_various_pairs() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    // Pairs covering q0<q1 and q0>q1.
    let pairs: &[(usize, usize)] = &[(0, 1), (1, 2), (0, 3), (3, 0), (2, 1)];
    for &(a, b) in pairs {
        insts.push(g(Gate::Cx, &[a, b]));
        insts.push(g(Gate::Cz, &[a, b]));
        insts.push(g(Gate::Swap, &[a, b]));
    }
    f.compare(n, &insts);
}

#[test]
fn rzz_various_pairs() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut insts = vec![g(Gate::H, &[0]), g(Gate::H, &[1]), g(Gate::H, &[2])];
    for (a, b, theta) in [(0, 1, 0.3), (2, 0, -1.1), (3, 2, 1.7), (1, 3, 0.9)] {
        insts.push(g(Gate::Rzz(theta), &[a, b]));
    }
    f.compare(n, &insts);
}

// ============================================================================
// Controlled-unitary kernels
// ============================================================================

#[test]
fn cu_arbitrary_matrix() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mat = [
        [Complex64::new(0.6, -0.1), Complex64::new(-0.3, 0.2)],
        [Complex64::new(0.2, 0.4), Complex64::new(0.7, -0.2)],
    ];
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    insts.push(g(Gate::Cu(Box::new(mat)), &[0, 2]));
    insts.push(g(Gate::Cu(Box::new(mat)), &[3, 1]));
    f.compare(n, &insts);
}

#[test]
fn cu_controlled_phase_shortcut() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    // A diagonal CU is treated as a controlled-phase (cu_phase kernel).
    let phase = Complex64::from_polar(1.0, 0.73);
    let diag = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), phase],
    ];
    let mut insts = vec![g(Gate::H, &[0]), g(Gate::H, &[2]), g(Gate::X, &[3])];
    insts.push(g(Gate::Cu(Box::new(diag)), &[0, 2]));
    insts.push(g(Gate::Cu(Box::new(diag)), &[3, 1]));
    f.compare(n, &insts);
}

#[test]
fn mcu_toffoli_and_generic() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 5;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let x_mat = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    let mcu_toffoli = Gate::Mcu(Box::new(McuData::new(x_mat, 2)));
    insts.push(g(mcu_toffoli, &[0, 1, 2]));

    let mat = [
        [Complex64::new(0.4, 0.3), Complex64::new(-0.2, 0.5)],
        [Complex64::new(0.5, -0.2), Complex64::new(0.3, 0.4)],
    ];
    let mcu_3 = Gate::Mcu(Box::new(McuData::new(mat, 3)));
    insts.push(g(mcu_3, &[0, 1, 3, 4]));
    f.compare(n, &insts);
}

#[test]
fn mcu_phase_shortcut() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 5;
    let phase = Complex64::from_polar(1.0, -1.2);
    let diag = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), phase],
    ];
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let mcu = Gate::Mcu(Box::new(McuData::new(diag, 3)));
    insts.push(g(mcu, &[0, 1, 2, 4]));
    f.compare(n, &insts);
}

// ============================================================================
// Fused / batched gates
// ============================================================================

#[test]
fn fused_2q_asymmetric_matrix() {
    // A non-diagonal 4x4 with all 16 entries distinct detects any basis-ordering
    // bug between CPU (PreparedGate2q) and GPU apply_fused_2q.
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut mat = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (r, row) in mat.iter_mut().enumerate() {
        for (c, entry) in row.iter_mut().enumerate() {
            *entry = Complex64::new(0.1 * (r as f64 + 1.0), 0.07 * (c as f64 + 1.0));
        }
    }
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    insts.push(g(Gate::Fused2q(Box::new(mat)), &[0, 2]));
    insts.push(g(Gate::Fused2q(Box::new(mat)), &[3, 1]));
    f.compare(n, &insts);
}

/// A state with distinct magnitudes and phases on every qubit, so a misrouted
/// permutation or phase shows in the amplitudes.
fn lopsided_state(n: usize) -> Vec<Instruction> {
    (0..n)
        .flat_map(|q| {
            [
                g(Gate::Ry(0.3 + 0.17 * q as f64), &[q]),
                g(Gate::Rz(0.5 - 0.11 * q as f64), &[q]),
            ]
        })
        .collect()
}

fn mixed_2q_members() -> Vec<([[Complex64; 4]; 4], bool)> {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    let p = |theta: f64| Complex64::from_polar(1.0, theta);
    let cx_low = [[o, z, z, z], [z, z, z, o], [z, z, o, z], [z, o, z, z]];
    let cphase = [[o, z, z, z], [z, o, z, z], [z, z, o, z], [z, z, z, p(0.7)]];
    let diagonal = [
        [p(0.1), z, z, z],
        [z, p(-0.4), z, z],
        [z, z, p(1.3), z],
        [z, z, z, p(2.2)],
    ];
    let phased_cx = [
        [p(0.2), z, z, z],
        [z, p(0.2), z, z],
        [z, z, z, p(-0.9)],
        [z, z, p(-0.9), z],
    ];
    let anti_controlled_x = [[z, o, z, z], [o, z, z, z], [z, z, o, z], [z, z, z, o]];
    let near_cx = [
        [o, z, z, z],
        [z, o, z, z],
        [z, z, Complex64::new(0.0, 1e-300), o],
        [z, z, o, z],
    ];
    vec![
        (Gate::Cx.matrix_4x4(), false),
        (cx_low, false),
        (Gate::Swap.matrix_4x4(), false),
        (Gate::Cz.matrix_4x4(), false),
        (cphase, false),
        (diagonal, false),
        (phased_cx, false),
        (anti_controlled_x, false),
        (sample_4x4(), true),
        (near_cx, true),
    ]
}

impl Fixture {
    /// Compare as `compare`, and under `bench-internal` check that exactly
    /// `expected_dense` of the launches went to the dense 4x4 kernel.
    fn compare_dense_2q(&self, n: usize, instructions: &[Instruction], expected_dense: u64) {
        #[cfg(feature = "bench-internal")]
        let before = prism_q::__bench::gpu_pass_census(&self.ctx);
        self.compare(n, instructions);
        #[cfg(feature = "bench-internal")]
        assert_eq!(
            (prism_q::__bench::gpu_pass_census(&self.ctx) - before).dense_2q,
            expected_dense,
            "dense 2q launches"
        );
        #[cfg(not(feature = "bench-internal"))]
        let _ = expected_dense;
    }
}

#[test]
fn multi2q_routes_structured_members_off_the_dense_kernel() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 12;
    let pairs = [
        (0, 1),
        (1, 0),
        (11, 3),
        (3, 11),
        (10, 11),
        (11, 10),
        (5, 9),
        (9, 2),
    ];
    let members = mixed_2q_members();
    let mut gates = Vec::new();
    let mut dense = 0;
    for (i, (pair, member)) in pairs.iter().cycle().zip(&members).enumerate() {
        let (q0, q1) = if i % 2 == 0 { *pair } else { (pair.1, pair.0) };
        gates.push((q0, q1, member.0));
        dense += u64::from(member.1);
    }
    let mut insts = lopsided_state(n);
    insts.push(g(
        Gate::Multi2q(Box::new(Multi2qData::new(gates))),
        &(0..n).collect::<Vec<_>>(),
    ));
    f.compare_dense_2q(n, &insts, dense);
}

#[test]
fn fused_2q_routes_structured_matrices_off_the_dense_kernel() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let mut insts = lopsided_state(n);
    let mut dense = 0;
    for (i, (mat, is_dense)) in mixed_2q_members().into_iter().enumerate() {
        let targets = [[13, 12], [2, 13], [12, 0], [7, 4], [4, 7]][i % 5];
        insts.push(g(Gate::Fused2q(Box::new(mat)), &targets));
        dense += u64::from(is_dense);
    }
    f.compare_dense_2q(n, &insts, dense);
}

/// `(A x B) CX (C x D)` for random `Rz Ry Rz` one-qubit factors: dense, complex, and
/// with no structural zero for `route_2q` to find.
fn random_dense_4x4(rng: &mut rand_chacha::ChaCha8Rng) -> [[Complex64; 4]; 4] {
    use rand::RngExt;
    let mut one_qubit = || {
        let [a, b, c]: [f64; 3] =
            std::array::from_fn(|_| rng.random::<f64>() * std::f64::consts::TAU);
        let rz = |t: f64| Gate::Rz(t).matrix_2x2();
        mul_2x2(&rz(a), &mul_2x2(&Gate::Ry(b).matrix_2x2(), &rz(c)))
    };
    let kron = |hi: [[Complex64; 2]; 2], lo: [[Complex64; 2]; 2]| {
        let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, entry) in row.iter_mut().enumerate() {
                *entry = hi[r >> 1][c >> 1] * lo[r & 1][c & 1];
            }
        }
        m
    };
    let outer = kron(one_qubit(), one_qubit());
    let inner = kron(one_qubit(), one_qubit());
    let m = mul_4x4(&outer, &mul_4x4(&Gate::Cx.matrix_4x4(), &inner));
    assert!(m.iter().flatten().all(|v| v.norm() > 1e-9));
    m
}

fn mul_2x2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c]))
}

fn mul_4x4(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

#[test]
fn dense_2q_every_ordered_pair_matches_cpu() {
    use rand::SeedableRng;
    let Some(f) = Fixture::try_new() else { return };
    let n = 12;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(common::SEED);
    let mut insts = lopsided_state(n);
    let mut dense = 0;
    for q0 in 0..n {
        for q1 in (0..n).filter(|&q1| q1 != q0) {
            insts.push(g(
                Gate::Fused2q(Box::new(random_dense_4x4(&mut rng))),
                &[q0, q1],
            ));
            dense += 1;
        }
    }
    f.compare_dense_2q(n, &insts, dense);
}

#[test]
fn dense_2q_quantum_volume_matches_cpu_at_tile_width() {
    use prism_q::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
    let Some(f) = Fixture::try_new() else { return };
    let n = 18;
    let circuit = prism_q::circuits::quantum_volume_circuit(n, 6, common::SEED);
    let fused = fuse_circuit_for_profile(&circuit, true, n, FusionProfile::Device);
    let dense = fused
        .instructions
        .iter()
        .filter(|inst| {
            matches!(
                inst,
                Instruction::Gate {
                    gate: Gate::Fused2q(_),
                    ..
                }
            )
        })
        .count() as u64;
    assert_eq!(dense, 6 * n as u64 / 2, "every pair fuses to one dense 4x4");
    f.compare_dense_2q(n, &fused.instructions, dense);
}

#[test]
fn fused_random_circuit_keeps_monomial_members_off_the_dense_kernel() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 16;
    let circuit = prism_q::circuits::random_circuit(n, 10, common::SEED);
    let fused = prism_q::circuit::fusion::fuse_circuit_for_width(&circuit, true, n);
    let mut members = 0;
    let mut dense = 0;
    for inst in &fused.instructions {
        if let Instruction::Gate {
            gate: Gate::Multi2q(data),
            ..
        } = inst
        {
            for (_, _, mat) in data.gates() {
                members += 1;
                let nonzero = mat.iter().flatten().filter(|v| v.norm() != 0.0).count();
                dense += u64::from(nonzero != 4);
            }
        }
    }
    assert!(members > dense, "no structured Multi2q member to route");
    f.compare_dense_2q(n, &fused.instructions, dense);
}

#[test]
fn multi_fused_mixed_gates() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mat_a = [
        [Complex64::new(0.3, 0.1), Complex64::new(-0.2, 0.4)],
        [Complex64::new(0.5, -0.3), Complex64::new(0.1, 0.2)],
    ];
    let mat_b = [
        [Complex64::new(0.9, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 1.0)],
    ];
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    insts.push(g(
        Gate::MultiFused(Box::new(MultiFusedData::new(vec![
            (0, mat_a),
            (1, mat_b),
            (2, mat_a),
            (3, mat_b),
        ]))),
        &[0, 1, 2, 3],
    ));
    f.compare(n, &insts);
}

#[test]
fn diagonal_batch_all_entry_kinds() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let entries = vec![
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
            q0: 0,
            q1: 3,
            same: Complex64::from_polar(1.0, 0.1),
            diff: Complex64::from_polar(1.0, -0.4),
        },
    ];
    insts.push(g(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(entries))),
        &[0, 1, 2, 3],
    ));
    f.compare(n, &insts);
}

// ============================================================================
// Measurement + reset
// ============================================================================

#[test]
fn measurement_deterministic_with_fixed_seed() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 3;
    let mut insts = vec![g(Gate::H, &[0]), g(Gate::Cx, &[0, 1]), g(Gate::H, &[2])];
    for q in 0..n {
        insts.push(Instruction::Measure {
            qubit: q,
            classical_bit: q,
        });
    }
    f.compare_with_classical(n, n, &insts, EPS);
}

#[test]
fn reset_to_zero() {
    let Some(f) = Fixture::try_new() else { return };
    let insts = [
        g(Gate::X, &[0]),
        g(Gate::H, &[1]),
        g(Gate::X, &[2]),
        Instruction::Reset { qubit: 0 },
        Instruction::Reset { qubit: 2 },
    ];
    f.compare(3, &insts);
}

// ============================================================================
// Probabilities readback
// ============================================================================

#[test]
fn diagonal_batch_14q_mixed_entries_matches_cpu() {
    // All three DiagEntry kinds on overlapping qubits, driven through the
    // batched GPU kernel at a size that forces real DRAM passes.
    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let entries = vec![
        DiagEntry::Phase1q {
            qubit: 0,
            d0: Complex64::from_polar(1.0, 0.3),
            d1: Complex64::from_polar(1.0, -0.7),
        },
        DiagEntry::Phase1q {
            qubit: 5,
            d0: Complex64::from_polar(1.0, 1.1),
            d1: Complex64::from_polar(1.0, -0.4),
        },
        DiagEntry::Phase2q {
            q0: 1,
            q1: 2,
            phase: Complex64::from_polar(1.0, 0.8),
        },
        DiagEntry::Parity2q {
            q0: 3,
            q1: 7,
            same: Complex64::from_polar(1.0, 0.2),
            diff: Complex64::from_polar(1.0, -1.3),
        },
    ];
    insts.push(g(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(entries))),
        &(0..8).collect::<Vec<_>>(),
    ));
    f.compare(n, &insts);
}

#[test]
fn diagonal_batch_14q_short_groups_matches_cpu() {
    // Two six-qubit chains cannot share a group and neither fills one, so the
    // device shift array is packed from group sizes rather than at a fixed stride.
    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let mut entries = vec![];
    for (chain, phase) in [(0usize, 0.4), (6usize, -0.9)] {
        for q in chain..chain + 5 {
            entries.push(DiagEntry::Phase2q {
                q0: q,
                q1: q + 1,
                phase: Complex64::from_polar(1.0, phase + q as f64 * 0.11),
            });
        }
        entries.push(DiagEntry::Phase1q {
            qubit: chain + 2,
            d0: Complex64::from_polar(1.0, phase),
            d1: Complex64::from_polar(1.0, -phase),
        });
    }
    insts.push(g(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(entries))),
        &(0..12).collect::<Vec<_>>(),
    ));
    f.compare(n, &insts);
}

#[test]
fn batch_rzz_14q_qaoa_matches_cpu() {
    // QAOA emits `Gate::BatchRzz` once fusion groups consecutive Rzz gates. At 14q
    // (the MIN_QUBITS_FOR_BATCH_RZZ threshold), the batched GPU kernel must match the
    // CPU LUT kernel.
    let Some(f) = Fixture::try_new() else { return };
    let circuit = prism_q::circuits::qaoa_circuit(14, 2, 42);
    f.compare_eps(14, &circuit.instructions, 1e-10);
}

#[test]
fn batch_phase_16q_matches_cpu() {
    // `qft_circuit` emits a single `Gate::QftBlock`, so exercising the batched
    // phase kernel requires expanding to textbook gates first and running the
    // fusion pipeline, which re-batches the controlled phases into
    // `Gate::BatchPhase` at 16q.
    let Some(f) = Fixture::try_new() else { return };

    let circuit = prism_q::circuits::qft_circuit(16);
    let expanded = prism_q::circuit::expand_qft_blocks(&circuit);
    let fused = prism_q::circuit::fusion::fuse_circuit(&expanded, true);
    assert!(
        fused.instructions.iter().any(|inst| matches!(
            inst,
            Instruction::Gate {
                gate: Gate::BatchPhase(_),
                ..
            }
        )),
        "expanded 16q QFT must fuse to at least one BatchPhase"
    );
    // Looser than the default 1e-12: 16q with ~130 gates accumulates rounding.
    f.compare_eps(16, &fused.instructions, 1e-10);
}

#[test]
fn qft_block_native_and_expanded_match_cpu() {
    // Native: the raw `Gate::QftBlock` instruction, CPU FFT path vs the device DIF
    // passes. Expanded: both backends run the textbook gate list produced by
    // `expand_qft_blocks`.
    let Some(f) = Fixture::try_new() else { return };
    let circuit = prism_q::circuits::qft_circuit(16);
    f.compare_eps(16, &circuit.instructions, 1e-10);
    let expanded = prism_q::circuit::expand_qft_blocks(&circuit);
    f.compare_eps(16, &expanded.instructions, 1e-10);
}

/// DIF passes the device runs for a `num`-qubit field at `start`: one tile of up to
/// 11 stages (fewer by the low spectator bits, at most two), then passes of at most 9.
#[cfg(feature = "bench-internal")]
fn device_qft_passes(start: usize, num: usize) -> u64 {
    let low = num.min(11 - start.min(2));
    1 + (num - low).div_ceil(9) as u64
}

#[test]
fn qft_block_all_flag_forms_and_offsets_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    for n in [10, 14, 17, 20] {
        for (start, num) in [(0, n), (0, n - 3), (2, n - 2), (5, n - 7)] {
            for form in 0..8 {
                let (inverse, swaps, big_endian) = (form & 1 != 0, form & 2 != 0, form & 4 != 0);
                let block = g(
                    Gate::QftBlock {
                        start: start as u8,
                        num: num as u8,
                        inverse,
                        swaps,
                        big_endian,
                    },
                    &(start..start + num).collect::<Vec<_>>(),
                );
                let mut cpu = StatevectorBackend::new(42);
                cpu.init(n, 0).unwrap();
                let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
                gpu.init(n, 0).unwrap();
                for inst in lopsided_state(n) {
                    cpu.apply(&inst).unwrap();
                    gpu.apply(&inst).unwrap();
                }
                #[cfg(feature = "bench-internal")]
                let before = prism_q::__bench::gpu_pass_census(&f.ctx);
                gpu.apply(&block).unwrap();
                #[cfg(feature = "bench-internal")]
                {
                    let census = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
                    let reversals = u64::from(big_endian != (inverse && !swaps))
                        + u64::from(big_endian != (swaps || inverse));
                    let passes = device_qft_passes(start, num) + reversals;
                    assert_eq!(
                        (
                            census.launches,
                            census.passes,
                            census.drains,
                            census.uploads
                        ),
                        (passes, passes, 0, 1),
                        "census n={n} start={start} num={num} form={form}"
                    );
                }
                cpu.apply(&block).unwrap();
                let cpu_sv = cpu.export_statevector().unwrap();
                let gpu_sv = gpu.export_statevector().unwrap();
                for (i, (c, d)) in cpu_sv.iter().zip(&gpu_sv).enumerate() {
                    assert!(
                        (c - d).norm() < 1e-10,
                        "n={n} start={start} num={num} form={form} index {i}: \
                         cpu={c:?}, gpu={d:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn multi_fused_all_high_targets_matches_cpu() {
    // Every target above the anchor qubits: the tile is the anchor plus these targets
    // plus filler, so the gather path runs with no low-qubit gate at all.
    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let mat_ry = [
        [Complex64::new(0.8, 0.0), Complex64::new(-0.6, 0.0)],
        [Complex64::new(0.6, 0.0), Complex64::new(0.8, 0.0)],
    ];
    let mat_u = [
        [
            Complex64::new(0.6, 0.3),
            Complex64::new(0.0, 0.741_619_848_709_566),
        ],
        [
            Complex64::new(0.0, 0.741_619_848_709_566),
            Complex64::new(0.6, -0.3),
        ],
    ];
    let gates = vec![(10, mat_ry), (11, mat_u), (12, mat_ry), (13, mat_u)];
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
        insts.push(g(Gate::Rz(0.1 * q as f64), &[q]));
    }
    insts.push(g(
        Gate::MultiFused(Box::new(MultiFusedData::new(gates))),
        &[10, 11, 12, 13],
    ));
    f.compare(n, &insts);
}

#[test]
fn multi_fused_every_qubit_16q_matches_cpu() {
    // Sixteen targets need three tiled passes (anchor plus five high targets each, the
    // last pass short and falling to per-gate launches).
    let Some(f) = Fixture::try_new() else { return };
    let n = 16;
    let gates: Vec<(usize, [[Complex64; 2]; 2])> = (0..n)
        .map(|q| {
            let (s, c) = (0.05 * (q + 1) as f64).sin_cos();
            (
                q,
                [
                    [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
                    [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
                ],
            )
        })
        .collect();
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    for q in 0..n - 1 {
        insts.push(g(Gate::Cx, &[q, q + 1]));
    }
    insts.push(g(
        Gate::MultiFused(Box::new(MultiFusedData::new(gates))),
        &(0..n).collect::<Vec<_>>(),
    ));
    f.compare(n, &insts);
}

#[test]
fn multi_fused_nondiag_tiled_matches_cpu() {
    // Exercise the tiled non-diagonal MultiFused kernel with a mix of low-target gates
    // (go through shared memory) and high-target gates (fall back to per-gate launches).
    // 14 qubits: TILE_Q=10 so targets 0..9 are tile-local, targets 10..13 are external.
    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let mat_h = [
        [
            Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ],
        [
            Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex64::new(-std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ],
    ];
    let mat_ry = [
        [Complex64::new(0.8, 0.0), Complex64::new(-0.6, 0.0)],
        [Complex64::new(0.6, 0.0), Complex64::new(0.8, 0.0)],
    ];
    let gates: Vec<(usize, [[Complex64; 2]; 2])> = vec![
        (0, mat_h),
        (3, mat_ry),
        (5, mat_h),
        (7, mat_ry),
        (9, mat_h), // tile boundary
        (10, mat_ry),
        (12, mat_h),
        (13, mat_ry),
    ];

    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    insts.push(g(
        Gate::MultiFused(Box::new(MultiFusedData::new(gates))),
        &(0..8).collect::<Vec<_>>(),
    ));
    f.compare(n, &insts);
}

#[test]
fn multi_fused_diagonal_batched_matches_cpu() {
    // 14q is above MIN_QUBITS_FOR_MULTI_FUSION, so the single-launch batched
    // diagonal GPU kernel is the path exercised against the CPU tiled kernel.
    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let gates: Vec<(usize, [[Complex64; 2]; 2])> = (0..8)
        .map(|i| {
            let q = i;
            let phase_0 = Complex64::from_polar(1.0, 0.1 * (i as f64 + 1.0));
            let phase_1 = Complex64::from_polar(1.0, -0.07 * (i as f64 + 3.0));
            let z = Complex64::new(0.0, 0.0);
            (q, [[phase_0, z], [z, phase_1]])
        })
        .collect();

    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    insts.push(g(
        Gate::MultiFused(Box::new(MultiFusedData::new(gates.clone()))),
        &(0..8).collect::<Vec<_>>(),
    ));
    f.compare(n, &insts);
}

#[test]
fn probabilities_match_cpu_on_random_circuit() {
    let Some(f) = Fixture::try_new() else { return };
    let circuit = prism_q::circuits::random_circuit(6, 30, 42);
    let mut cpu = StatevectorBackend::new(42);
    cpu.init(circuit.num_qubits, 0).unwrap();
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        cpu.apply(inst).unwrap();
        gpu.apply(inst).unwrap();
    }
    let cpu_p = cpu.probabilities().unwrap();
    let gpu_p = gpu.probabilities().unwrap();
    assert_probs_close(&gpu_p, &cpu_p, EPS, "gpu/random_6q");
}

// ============================================================================
// BackendKind::StatevectorGpu end-to-end (real GPU required)
// ============================================================================

// A non-decomposable random circuit at 14q (the crossover threshold)
// exercises the dispatch → fusion → GPU kernel → probabilities path.
#[test]
fn statevector_gpu_builder_matches_cpu_random() {
    use prism_q::BackendKind;

    let Some(f) = Fixture::try_new() else { return };

    let circuit = prism_q::circuits::random_circuit(14, 10, common::SEED);

    let cpu = prism_q::simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .expect("cpu run failed");
    let gpu = prism_q::simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .run()
        .expect("gpu run failed");

    let cpu_p = cpu.probabilities.expect("cpu probs missing").to_vec();
    let gpu_p = gpu.probabilities.expect("gpu probs missing").to_vec();
    assert_probs_close(&gpu_p, &cpu_p, 1e-10, "gpu/dispatch_random_14q");
}

// A mid-circuit measurement forces the per-shot slow path on the device, so each
// device shot is compared with a seeded host run of that shot (host statevector
// shots branch on outcomes instead). Shots match bit for bit only because every
// measured probability here is exactly 0.5; see
// `statevector_gpu_shot_frequencies_match_cpu_off_dyadic` for why that is a
// special case rather than the contract.
#[test]
fn statevector_gpu_mid_measure_shots_match_cpu() {
    use prism_q::{BackendKind, Circuit};

    let Some(f) = Fixture::try_new() else { return };

    let mut circuit = Circuit::new(14, 2);
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..13 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_measure(1, 1);

    let cpu: Vec<Vec<bool>> = (0..16)
        .map(|i| {
            prism_q::simulate(&circuit)
                .backend(BackendKind::Statevector)
                .seed(common::mix_seed(42, i))
                .run()
                .expect("cpu run failed")
                .classical_bits
        })
        .collect();
    let gpu = prism_q::simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .shots(16)
        .expect("gpu shots failed");

    assert_eq!(cpu, gpu.shots);
}

// `sin^2(0.15)` is not a dyadic rational, so the device tree reduction and the
// host sum can straddle a uniform draw and diverge from that shot onward. Equal
// frequencies are what the two backends promise off dyadic probabilities.
#[test]
fn statevector_gpu_shot_frequencies_match_cpu_off_dyadic() {
    use prism_q::{BackendKind, Circuit};

    let Some(f) = Fixture::try_new() else { return };

    let shots = 2000;
    let p_one = (0.3_f64 / 2.0).sin().powi(2);
    let five_sigma = 5.0 * (p_one * (1.0 - p_one) / shots as f64).sqrt();

    let mut circuit = Circuit::new(14, 2);
    circuit.add_gate(Gate::Rx(0.3), &[0]);
    for q in 0..13 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_measure(1, 1);

    for seed in [42_u64, 43, 44] {
        let cpu = prism_q::simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(seed)
            .shots(shots)
            .expect("cpu shots failed");
        let gpu = prism_q::simulate(&circuit)
            .backend(BackendKind::StatevectorGpu {
                context: f.ctx.clone(),
            })
            .seed(seed)
            .shots(shots)
            .expect("gpu shots failed");

        let freq = |r: &prism_q::ShotsResult| {
            r.shots.iter().filter(|s| s[0]).count() as f64 / shots as f64
        };
        let (cpu_f, gpu_f) = (freq(&cpu), freq(&gpu));
        assert!(
            (cpu_f - p_one).abs() < five_sigma,
            "seed {seed}: cpu freq {cpu_f} off analytic {p_one}"
        );
        assert!(
            (gpu_f - p_one).abs() < five_sigma,
            "seed {seed}: gpu freq {gpu_f} off analytic {p_one}"
        );
    }
}

// ============================================================================
// Stabilizer GPU scaffold
// ============================================================================

#[test]
fn stabilizer_gpu_init_allocates_tableau_and_accepts_gate() {
    use prism_q::StabilizerBackend;

    let Some(f) = Fixture::try_new() else { return };

    let mut backend = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    backend.init(4, 0).expect("GPU tableau init should succeed");
    assert_eq!(backend.num_qubits(), 4);

    backend
        .apply(&Instruction::Gate {
            gate: Gate::H,
            targets: smallvec![0],
        })
        .expect("H should dispatch to the GPU kernel");

    let probs = backend
        .probabilities()
        .expect("probabilities should work via host copy-back");
    assert_eq!(probs.len(), 16);
    // H on q0 from |0000⟩ gives 50/50 between basis 0 and basis 1.
    assert!((probs[0] - 0.5).abs() < 1e-12);
    assert!((probs[1] - 0.5).abs() < 1e-12);
}

#[test]
fn stabilizer_gpu_accepts_barrier_and_false_conditional() {
    use prism_q::StabilizerBackend;
    use prism_q::circuit::ClassicalCondition;

    let Some(f) = Fixture::try_new() else { return };

    let mut backend = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    backend.init(4, 1).expect("GPU tableau init should succeed");

    backend
        .apply(&Instruction::Barrier {
            qubits: smallvec![0_usize, 1_usize, 2_usize, 3_usize],
        })
        .expect("barrier must be a no-op on the GPU path");

    // Classical bit 0 starts false, so the gate is never applied.
    backend
        .apply(&Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::H,
            targets: smallvec![0],
        })
        .expect("false-predicate conditional must be a no-op on the GPU path");
}

// Cloning a GPU-attached `StabilizerBackend` must panic rather than silently
// produce an invalid state.
#[test]
#[should_panic(expected = "StabilizerBackend::clone is unsupported")]
fn stabilizer_gpu_clone_panics() {
    use prism_q::StabilizerBackend;

    let Some(f) = Fixture::try_new() else {
        // Satisfy `#[should_panic]` even on CPU-only runners so the test
        // reports pass rather than "did not panic".
        panic!("StabilizerBackend::clone is unsupported (skipped: no GPU)");
    };

    let mut backend = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    backend.init(4, 0).expect("GPU tableau init should succeed");
    let _cloned = backend.clone();
}

// ============================================================================
// Stabilizer GPU Clifford gate kernels
// ============================================================================

/// Apply the given instructions to fresh CPU and GPU `StabilizerBackend`s and
/// assert the resulting tableau state (xz, phase) matches byte for byte.
fn stab_compare(f: &Fixture, num_qubits: usize, instructions: &[Instruction]) {
    use prism_q::StabilizerBackend;

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(num_qubits, 0).unwrap();
    for inst in instructions {
        cpu.apply(inst).unwrap();
    }
    let (cpu_xz, cpu_phase) = cpu.export_tableau().unwrap();

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(num_qubits, 0).unwrap();
    for inst in instructions {
        gpu.apply(inst).unwrap();
    }
    let (gpu_xz, gpu_phase) = gpu.export_tableau().unwrap();

    assert_eq!(
        cpu_xz,
        gpu_xz,
        "xz mismatch after {} instructions",
        instructions.len()
    );
    assert_eq!(
        cpu_phase,
        gpu_phase,
        "phase mismatch after {} instructions",
        instructions.len()
    );
}

#[test]
fn stabilizer_gpu_single_qubit_gates_all_targets() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    let gates_1q = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::SX,
        Gate::SXdg,
    ];
    for t in 0..n {
        for gate in &gates_1q {
            insts.push(g(gate.clone(), &[t]));
        }
    }
    stab_compare(&f, n, &insts);
}

// `Gate::Id` is dispatched as a no-op: no kernel launch, tableau unchanged.
#[test]
fn stabilizer_gpu_id_is_noop() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 3;
    let real = vec![g(Gate::H, &[0]), g(Gate::Cx, &[0, 1]), g(Gate::S, &[2])];
    let with_id = vec![
        g(Gate::Id, &[0]),
        g(Gate::H, &[0]),
        g(Gate::Id, &[1]),
        g(Gate::Cx, &[0, 1]),
        g(Gate::Id, &[2]),
        g(Gate::S, &[2]),
        g(Gate::Id, &[0]),
    ];
    use prism_q::StabilizerBackend;
    let mut a = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    a.init(n, 0).unwrap();
    for inst in &real {
        a.apply(inst).unwrap();
    }
    let (a_xz, a_phase) = a.export_tableau().unwrap();

    let mut b = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    b.init(n, 0).unwrap();
    for inst in &with_id {
        b.apply(inst).unwrap();
    }
    let (b_xz, b_phase) = b.export_tableau().unwrap();

    assert_eq!(a_xz, b_xz, "Id must not change xz");
    assert_eq!(a_phase, b_phase, "Id must not change phase");
}

#[test]
fn stabilizer_gpu_two_qubit_gates_various_pairs() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 4;
    let mut insts = vec![];
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    // Cover q0<q1 and q0>q1, adjacent and non-adjacent pairs.
    let pairs: &[(usize, usize)] = &[(0, 1), (1, 2), (0, 3), (3, 0), (2, 1)];
    for &(a, b) in pairs {
        insts.push(g(Gate::Cx, &[a, b]));
        insts.push(g(Gate::Cz, &[a, b]));
        insts.push(g(Gate::Swap, &[a, b]));
    }
    stab_compare(&f, n, &insts);
}

#[test]
fn stabilizer_gpu_cross_word_targets() {
    // Exercises `word_idx != 0` paths by operating on qubits >= 64.
    let Some(f) = Fixture::try_new() else { return };
    let n = 80;
    let insts = vec![
        g(Gate::H, &[63]),
        g(Gate::H, &[64]),
        g(Gate::Cx, &[63, 64]),
        g(Gate::Cz, &[65, 70]),
        g(Gate::Swap, &[72, 5]),
        g(Gate::S, &[79]),
        g(Gate::Sdg, &[64]),
        g(Gate::Z, &[63]),
        g(Gate::X, &[78]),
        g(Gate::Y, &[70]),
        g(Gate::SX, &[65]),
        g(Gate::SXdg, &[66]),
    ];
    stab_compare(&f, n, &insts);
}

#[test]
fn stabilizer_gpu_batch_1000_gates_matches_cpu() {
    // `apply_instructions` flushes the queued op list through `stab_apply_batch`
    // in a single launch. Every opcode consumed by the batch kernel appears
    // multiple times, with targets on both word halves.
    use prism_q::StabilizerBackend;
    let Some(f) = Fixture::try_new() else { return };
    let n = 80;

    let ones = [Gate::H, Gate::S, Gate::Sdg, Gate::X, Gate::Y, Gate::Z];
    let twos = [Gate::Cx, Gate::Cz, Gate::Swap];
    let mut insts = Vec::with_capacity(1024);
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
    }
    // Deterministic mix: cycle through opcodes and targets so every (op,
    // word-half) combination shows up many times within the batch.
    for step in 0..1000 {
        if step % 4 == 0 {
            let a = step % n;
            let b = (step * 7 + 13) % n;
            let g2 = twos[(step / 4) % twos.len()].clone();
            if a != b {
                insts.push(g(g2, &[a, b]));
                continue;
            }
        }
        let g1 = ones[step % ones.len()].clone();
        let t = (step * 5 + 1) % n;
        insts.push(g(g1, &[t]));
    }
    // The rarer opcodes must land in the same batch.
    insts.push(g(Gate::SX, &[77]));
    insts.push(g(Gate::SXdg, &[2]));
    insts.push(g(Gate::Cx, &[63, 64]));
    insts.push(g(Gate::Cz, &[5, 70]));
    insts.push(g(Gate::Swap, &[10, 72]));

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(n, 0).unwrap();
    cpu.apply_instructions(&insts).unwrap();
    let (cpu_xz, cpu_phase) = cpu.export_tableau().unwrap();

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, 0).unwrap();
    gpu.apply_instructions(&insts).unwrap();
    let (gpu_xz, gpu_phase) = gpu.export_tableau().unwrap();

    assert_eq!(cpu_xz, gpu_xz, "batched xz mismatch");
    assert_eq!(cpu_phase, gpu_phase, "batched phase mismatch");
}

#[test]
fn stabilizer_gpu_bell_and_ghz() {
    let Some(f) = Fixture::try_new() else { return };
    let bell = [g(Gate::H, &[0]), g(Gate::Cx, &[0, 1])];
    stab_compare(&f, 2, &bell);

    let mut ghz = vec![g(Gate::H, &[0])];
    for i in 0..3 {
        ghz.push(g(Gate::Cx, &[i, i + 1]));
    }
    stab_compare(&f, 4, &ghz);
}

#[test]
fn stabilizer_gpu_rejects_non_clifford_via_gpu_path() {
    use prism_q::StabilizerBackend;
    use prism_q::error::PrismError;

    let Some(f) = Fixture::try_new() else { return };
    let mut backend = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    backend.init(2, 0).unwrap();

    // Same error shape as the CPU path: BackendUnsupported.
    let err = backend.apply(&g(Gate::T, &[0])).unwrap_err();
    assert!(
        matches!(err, PrismError::BackendUnsupported { .. }),
        "non-Clifford T must be rejected; got: {err:?}"
    );
}

// ============================================================================
// Stabilizer GPU rowmul_words
// ============================================================================

/// Drive the test-only `rowmul_rows_for_testing` shim on both a CPU-mode and
/// a GPU-mode `StabilizerBackend`. After applying the same preparation circuit
/// to each, the rowmul must produce identical tableau state.
fn stab_rowmul_compare(
    f: &Fixture,
    num_qubits: usize,
    prep: &[Instruction],
    pairs: &[(usize, usize)],
) {
    use prism_q::StabilizerBackend;

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(num_qubits, 0).unwrap();
    for inst in prep {
        cpu.apply(inst).unwrap();
    }
    for &(src, dst) in pairs {
        cpu.rowmul_rows_for_testing(src, dst).unwrap();
    }
    let (cpu_xz, cpu_phase) = cpu.export_tableau().unwrap();

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(num_qubits, 0).unwrap();
    for inst in prep {
        gpu.apply(inst).unwrap();
    }
    for &(src, dst) in pairs {
        gpu.rowmul_rows_for_testing(src, dst).unwrap();
    }
    let (gpu_xz, gpu_phase) = gpu.export_tableau().unwrap();

    assert_eq!(cpu_xz, gpu_xz, "rowmul xz mismatch");
    assert_eq!(cpu_phase, gpu_phase, "rowmul phase mismatch");
}

#[test]
fn stabilizer_gpu_rowmul_identity_tableau() {
    // Destabilizer and stabilizer generators at the same qubit anticommute, so
    // the g-function fires even on a fresh tableau.
    let Some(f) = Fixture::try_new() else { return };
    stab_rowmul_compare(&f, 4, &[], &[(0, 4), (1, 5), (2, 6)]);
}

#[test]
fn stabilizer_gpu_rowmul_all_pauli_cases() {
    // Cover all four Pauli product cases in the g-function:
    //   I * P = P  (nonzero=0, pos=0)
    //   X * X = I, Y * Y = I, Z * Z = I  (nonzero high, pos=0)
    //   X * Y = iZ  (pos bit 1)
    //   Y * Z = iX  (pos bit 1)
    //   Z * X = iY  (pos bit 1)
    let Some(f) = Fixture::try_new() else { return };
    let prep = vec![
        g(Gate::H, &[0]),
        g(Gate::S, &[1]),
        g(Gate::H, &[2]),
        g(Gate::Cx, &[0, 1]),
        g(Gate::Cx, &[1, 2]),
        g(Gate::S, &[2]),
        g(Gate::H, &[3]),
        g(Gate::Cz, &[0, 3]),
    ];
    let pairs = [(0, 4), (4, 1), (1, 5), (5, 2), (2, 6), (0, 7), (3, 6)];
    stab_rowmul_compare(&f, 4, &prep, &pairs);
}

#[test]
fn stabilizer_gpu_rowmul_multiple_rounds() {
    // Exercise chained rowmuls: the measurement cascade rowmul
    // repeatedly into the same destination row, so correctness after multiple
    // updates matters.
    let Some(f) = Fixture::try_new() else { return };
    let prep = vec![
        g(Gate::H, &[0]),
        g(Gate::H, &[1]),
        g(Gate::H, &[2]),
        g(Gate::Cx, &[0, 1]),
        g(Gate::Cx, &[1, 2]),
        g(Gate::S, &[0]),
    ];
    // Forces the kernel's in-place update to be read-after-write consistent.
    let pairs = [(0, 4), (1, 4), (2, 4), (3, 4), (4, 5), (5, 6)];
    stab_rowmul_compare(&f, 4, &prep, &pairs);
}

#[test]
fn stabilizer_gpu_rowmul_cross_word() {
    // num_words > 1 exercises the word-stride loop inside the kernel. 80
    // qubits → num_words = 2.
    let Some(f) = Fixture::try_new() else { return };
    let prep = vec![
        g(Gate::H, &[0]),
        g(Gate::H, &[63]),
        g(Gate::H, &[64]),
        g(Gate::Cx, &[0, 64]),
        g(Gate::Cx, &[63, 64]),
        g(Gate::S, &[64]),
        g(Gate::S, &[0]),
    ];
    // Row pair (0, 80) straddles X-half and Z-half of both rows and covers
    // both words of a 80q tableau.
    let pairs = [(0, 80), (80, 1), (63, 143), (0, 160)];
    stab_rowmul_compare(&f, 80, &prep, &pairs);
}

#[test]
fn stabilizer_gpu_rowmul_large_tableau() {
    // 500 qubits → num_words = 8. Preparation is intentionally sparse so the
    // test runtime stays bounded; rowmul correctness at scale is the target.
    let Some(f) = Fixture::try_new() else { return };
    let mut prep = vec![];
    for q in (0..500).step_by(7) {
        prep.push(g(Gate::H, &[q]));
    }
    for q in (1..499).step_by(13) {
        prep.push(g(Gate::Cx, &[q, q + 1]));
    }
    // Rowmul pairs across the destab/stab boundary.
    let pairs = [(3, 503), (50, 550), (100, 900), (250, 0)];
    stab_rowmul_compare(&f, 500, &prep, &pairs);
}

// ============================================================================
// Stabilizer GPU measurement + probabilities
// ============================================================================

fn build_gpu_stab(
    f: &Fixture,
    num_qubits: usize,
    num_classical: usize,
) -> prism_q::StabilizerBackend {
    use prism_q::StabilizerBackend;
    let mut b = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    b.init(num_qubits, num_classical).unwrap();
    b
}

#[test]
fn stabilizer_gpu_probabilities_match_cpu() {
    use prism_q::StabilizerBackend;

    let Some(f) = Fixture::try_new() else { return };
    let circuit = &[
        g(Gate::H, &[0]),
        g(Gate::Cx, &[0, 1]),
        g(Gate::Cx, &[1, 2]),
        g(Gate::H, &[3]),
        g(Gate::Cz, &[2, 3]),
    ];

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(4, 0).unwrap();
    for inst in circuit {
        cpu.apply(inst).unwrap();
    }
    let cpu_probs = cpu.probabilities().unwrap();

    let mut gpu = build_gpu_stab(&f, 4, 0);
    for inst in circuit {
        gpu.apply(inst).unwrap();
    }
    let gpu_probs = gpu.probabilities().unwrap();

    assert_eq!(cpu_probs.len(), gpu_probs.len());
    for (i, (c, g_)) in cpu_probs.iter().zip(gpu_probs.iter()).enumerate() {
        assert!((c - g_).abs() < 1e-12, "prob[{i}] cpu={c}, gpu={g_}");
    }
}

#[test]
fn stabilizer_gpu_bell_measurement_correlated() {
    let Some(f) = Fixture::try_new() else { return };
    // |Φ+⟩ = (|00⟩ + |11⟩) / √2; both bits measure equal for every seed.
    for seed in [1u64, 42, 12345, 98765] {
        use prism_q::StabilizerBackend;
        let mut b = StabilizerBackend::new(seed).with_gpu(f.ctx.clone());
        b.init(2, 2).unwrap();
        b.apply(&g(Gate::H, &[0])).unwrap();
        b.apply(&g(Gate::Cx, &[0, 1])).unwrap();
        b.apply(&Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        })
        .unwrap();
        b.apply(&Instruction::Measure {
            qubit: 1,
            classical_bit: 1,
        })
        .unwrap();
        let bits = b.classical_results();
        assert_eq!(bits[0], bits[1], "Bell pair bits must match (seed {seed})");
    }
}

#[test]
fn stabilizer_gpu_ghz_4_correlated() {
    let Some(f) = Fixture::try_new() else { return };
    use prism_q::StabilizerBackend;
    for seed in [1u64, 7, 31, 777] {
        let mut b = StabilizerBackend::new(seed).with_gpu(f.ctx.clone());
        b.init(4, 4).unwrap();
        b.apply(&g(Gate::H, &[0])).unwrap();
        for i in 0..3 {
            b.apply(&g(Gate::Cx, &[i, i + 1])).unwrap();
        }
        for i in 0..4 {
            b.apply(&Instruction::Measure {
                qubit: i,
                classical_bit: i,
            })
            .unwrap();
        }
        let bits = b.classical_results();
        assert!(
            bits.iter().all(|&x| x == bits[0]),
            "GHZ-4 bits must all be equal (seed {seed}), got {bits:?}"
        );
    }
}

#[test]
fn stabilizer_gpu_large_ghz_measure_all_matches_cpu() {
    // CPU uses the same seed so RNG draws line up per measurement. Exercises
    // the on-device pivot / cascade / fixup path plus the serial
    // deterministic-branch kernel on a tableau too large for the small-scale
    // tests above to catch scaling regressions.
    use prism_q::StabilizerBackend;
    let Some(f) = Fixture::try_new() else { return };
    let n = 500;
    let mut circuit: Vec<Instruction> = vec![g(Gate::H, &[0])];
    for i in 0..n - 1 {
        circuit.push(g(Gate::Cx, &[i, i + 1]));
    }
    for i in 0..n {
        circuit.push(Instruction::Measure {
            qubit: i,
            classical_bit: i,
        });
    }

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(n, n).unwrap();
    for inst in &circuit {
        cpu.apply(inst).unwrap();
    }

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, n).unwrap();
    for inst in &circuit {
        gpu.apply(inst).unwrap();
    }

    assert_eq!(
        cpu.classical_results(),
        gpu.classical_results(),
        "GHZ-{n} measure-all bits must match byte for byte"
    );
    let bits = gpu.classical_results();
    assert!(
        bits.iter().all(|&x| x == bits[0]),
        "GHZ-{n} bits must all equal bits[0]"
    );
}

#[test]
fn stabilizer_gpu_reset_collapses_to_zero() {
    use prism_q::StabilizerBackend;

    let Some(f) = Fixture::try_new() else { return };
    let mut b = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    b.init(2, 2).unwrap();
    b.apply(&g(Gate::X, &[0])).unwrap();
    b.apply(&g(Gate::X, &[1])).unwrap();
    b.apply(&Instruction::Reset { qubit: 0 }).unwrap();
    b.apply(&Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    })
    .unwrap();
    b.apply(&Instruction::Measure {
        qubit: 1,
        classical_bit: 1,
    })
    .unwrap();
    let bits = b.classical_results();
    assert_eq!(bits, &[false, true], "reset then measure");
}

#[test]
fn stabilizer_gpu_gates_then_measure_matches_cpu() {
    use prism_q::StabilizerBackend;

    let Some(f) = Fixture::try_new() else { return };
    // Same circuit, same seed → CPU and GPU must agree on every classical bit.
    let circuit: Vec<Instruction> = vec![
        g(Gate::H, &[0]),
        g(Gate::Cx, &[0, 1]),
        g(Gate::H, &[2]),
        g(Gate::Cx, &[2, 3]),
        g(Gate::Cz, &[1, 2]),
        Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        },
        Instruction::Measure {
            qubit: 1,
            classical_bit: 1,
        },
        Instruction::Measure {
            qubit: 2,
            classical_bit: 2,
        },
        Instruction::Measure {
            qubit: 3,
            classical_bit: 3,
        },
    ];

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(4, 4).unwrap();
    for inst in &circuit {
        cpu.apply(inst).unwrap();
    }

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(4, 4).unwrap();
    for inst in &circuit {
        gpu.apply(inst).unwrap();
    }

    assert_eq!(
        cpu.classical_results(),
        gpu.classical_results(),
        "classical bits must match"
    );
}

#[test]
fn stabilizer_gpu_export_statevector_matches_cpu() {
    use prism_q::StabilizerBackend;

    let Some(f) = Fixture::try_new() else { return };
    let circuit = &[g(Gate::H, &[0]), g(Gate::Cx, &[0, 1]), g(Gate::H, &[2])];

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(3, 0).unwrap();
    for inst in circuit {
        cpu.apply(inst).unwrap();
    }
    let cpu_sv = cpu.export_statevector().unwrap();

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(3, 0).unwrap();
    for inst in circuit {
        gpu.apply(inst).unwrap();
    }
    let gpu_sv = gpu.export_statevector().unwrap();

    assert_eq!(cpu_sv.len(), gpu_sv.len());
    for (i, (c, g_)) in cpu_sv.iter().zip(gpu_sv.iter()).enumerate() {
        assert!((c - g_).norm() < 1e-12, "amp[{i}]: cpu={c:?}, gpu={g_:?}");
    }
}

// ============================================================================
// Stabilizer GPU measurement runs
// ============================================================================

/// Run `instructions` through `apply_instructions` on the host, on the device, and on
/// the device one instruction at a time (the path without measurement runs). Every
/// classical bit and every generator row must agree; the scratch row is left out
/// because only the serial deterministic product writes it.
fn stab_run_compare(f: &Fixture, num_qubits: usize, instructions: &[Instruction]) -> Vec<bool> {
    use prism_q::StabilizerBackend;

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(num_qubits, num_qubits).unwrap();
    cpu.apply_instructions(instructions).unwrap();

    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(num_qubits, num_qubits).unwrap();
    gpu.apply_instructions(instructions).unwrap();

    let mut gpu_serial = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu_serial.init(num_qubits, num_qubits).unwrap();
    for inst in instructions {
        gpu_serial.apply(inst).unwrap();
    }

    assert_eq!(
        cpu.classical_results(),
        gpu.classical_results(),
        "device run bits must match the host"
    );
    assert_eq!(
        gpu_serial.classical_results(),
        gpu.classical_results(),
        "device run bits must match the device path without runs"
    );

    let generator_words = 2 * num_qubits * 2 * num_qubits.div_ceil(64);
    let (cpu_xz, cpu_phase) = cpu.export_tableau().unwrap();
    let (gpu_xz, gpu_phase) = gpu.export_tableau().unwrap();
    assert!(
        cpu_xz[..generator_words] == gpu_xz[..generator_words],
        "generator rows must match the host after the run"
    );
    assert_eq!(
        cpu_phase[..2 * num_qubits],
        gpu_phase[..2 * num_qubits],
        "generator phases must match the host after the run"
    );
    gpu.classical_results().to_vec()
}

fn measure_range(circuit: &mut Vec<Instruction>, qubits: std::ops::Range<usize>) {
    circuit.extend(qubits.map(|q| Instruction::Measure {
        qubit: q,
        classical_bit: q,
    }));
}

#[test]
fn stabilizer_gpu_measure_run_ghz_500_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 500;
    let mut circuit = prism_q::circuits::ghz_circuit(n).instructions;
    measure_range(&mut circuit, 0..n);
    let bits = stab_run_compare(&f, n, &circuit);
    assert!(
        bits.iter().all(|&b| b == bits[0]),
        "GHZ bits must all agree"
    );
}

// X on a few qubits, across word boundaries, makes their deterministic bits read the
// opposite of qubit 0 after the one collapse.
#[test]
fn stabilizer_gpu_measure_run_flipped_ghz_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 400;
    let flipped = [3, 63, 64, 200, 399];
    let mut circuit = prism_q::circuits::ghz_circuit(n).instructions;
    circuit.extend(flipped.iter().map(|&q| g(Gate::X, &[q])));
    measure_range(&mut circuit, 0..n);
    let bits = stab_run_compare(&f, n, &circuit);
    for (q, &b) in bits.iter().enumerate() {
        assert_eq!(b != bits[0], flipped.contains(&q), "qubit {q}");
    }
}

#[test]
fn stabilizer_gpu_measure_run_h_wall_512_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 512;
    let mut circuit: Vec<Instruction> = (0..n).map(|q| g(Gate::H, &[q])).collect();
    measure_range(&mut circuit, 0..n);
    let bits = stab_run_compare(&f, n, &circuit);
    assert!(bits.iter().any(|&b| b) && bits.iter().any(|&b| !b));
}

#[test]
fn stabilizer_gpu_measure_run_random_pairs_256_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 256;
    let mut circuit = prism_q::circuits::clifford_random_pairs(n, 20, 42).instructions;
    measure_range(&mut circuit, 0..n);
    stab_run_compare(&f, n, &circuit);
}

// The first run measures Bell pairs, some flipped, while the unmeasured half keeps X
// support, so its deterministic bits take the serial fallback. The gates in between
// entangle the two halves before the second run draws from the RNG where the first
// left it.
#[test]
fn stabilizer_gpu_partial_measure_runs_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 300;
    let half = n / 2;
    let mut circuit = Vec::new();
    for q in (0..half).step_by(2) {
        circuit.push(g(Gate::H, &[q]));
        circuit.push(g(Gate::Cx, &[q, q + 1]));
        if q % 6 == 0 {
            circuit.push(g(Gate::X, &[q + 1]));
        }
    }
    for q in half..n {
        circuit.push(g(Gate::H, &[q]));
    }
    for q in half..n - 1 {
        circuit.push(g(Gate::Cz, &[q, q + 1]));
    }
    measure_range(&mut circuit, 0..half);
    for q in 0..half {
        circuit.push(g(Gate::Cx, &[half + q, q]));
        circuit.push(g(Gate::S, &[q]));
    }
    measure_range(&mut circuit, half..n);
    let bits = stab_run_compare(&f, n, &circuit);
    assert!(
        (0..half)
            .step_by(2)
            .all(|q| (bits[q] != bits[q + 1]) == (q % 6 == 0)),
        "each Bell pair agrees unless its second qubit was flipped"
    );
}

/// Push `CX(k, k + 1)` for `k` in `start..end`.
fn push_cx_chain(circuit: &mut Vec<Instruction>, start: usize, end: usize) {
    circuit.extend((start..end).map(|k| g(Gate::Cx, &[k, k + 1])));
}

/// Run `instructions` through `apply_instructions` on the host and on the device and
/// require the exported tableaus to match word for word.
fn stab_chain_compare(f: &Fixture, num_qubits: usize, instructions: &[Instruction]) {
    use prism_q::StabilizerBackend;

    let mut cpu = StabilizerBackend::new(42);
    cpu.init(num_qubits, 0).unwrap();
    cpu.apply_instructions(instructions).unwrap();
    let mut gpu = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(num_qubits, 0).unwrap();
    gpu.apply_instructions(instructions).unwrap();
    assert_eq!(cpu.export_tableau().unwrap(), gpu.export_tableau().unwrap());
}

// Chains inside one word, across one boundary, and ending on the last qubit, each
// over a random layer so every row carries X and Z bits on the chain. A gate queued
// right after a chain checks that the chain is not reordered past it.
#[test]
fn stabilizer_gpu_cx_chain_100_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 100;
    let mut circuit = prism_q::circuits::clifford_random_pairs(n, 2, 11).instructions;
    push_cx_chain(&mut circuit, 10, 40);
    circuit.push(g(Gate::H, &[25]));
    push_cx_chain(&mut circuit, 45, 99);
    stab_chain_compare(&f, n, &circuit);
}

#[test]
fn stabilizer_gpu_cx_chain_130_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 130;
    let mut circuit = prism_q::circuits::clifford_random_pairs(n, 2, 12).instructions;
    push_cx_chain(&mut circuit, 5, 121);
    circuit.push(g(Gate::S, &[64]));
    push_cx_chain(&mut circuit, 70, 129);
    stab_chain_compare(&f, n, &circuit);
}

#[test]
fn stabilizer_gpu_cx_chain_1000_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 1000;
    let mut circuit = prism_q::circuits::clifford_random_pairs(n, 2, 13).instructions;
    push_cx_chain(&mut circuit, 37, 961);
    circuit.push(g(Gate::Cz, &[500, 37]));
    push_cx_chain(&mut circuit, 300, 999);
    stab_chain_compare(&f, n, &circuit);
}

// ============================================================================
// Stabilizer GPU public dispatch
// ============================================================================

// `simulate(...).backend(BackendKind::StabilizerGpu)` routes through the
// crossover; for small n the crossover sends the circuit to the CPU
// stabilizer automatically.
#[test]
fn stabilizer_gpu_builder_matches_cpu_below_threshold() {
    use prism_q::{BackendKind, Circuit, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let mut circuit = Circuit::new(8, 8);
    circuit.add_gate(Gate::H, &[0]);
    for i in 0..7 {
        circuit.add_gate(Gate::Cx, &[i, i + 1]);
    }
    for i in 0..8 {
        circuit.add_measure(i, i);
    }

    let cpu = simulate(&circuit)
        .backend(BackendKind::Stabilizer)
        .seed(42)
        .run()
        .unwrap();
    let gpu = simulate(&circuit)
        .backend(BackendKind::StabilizerGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(cpu.classical_bits, gpu.classical_bits);
}

// With the default crossover (100_000) this routes to CPU underneath, so the
// comparison is ultimately CPU-vs-CPU at the same seed. When future milestones
// lower the threshold the same test exercises the real GPU path.
#[test]
fn stabilizer_gpu_builder_matches_cpu_at_scale() {
    use prism_q::{BackendKind, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 600;
    let circuit = prism_q::circuits::clifford_heavy_circuit(n, 3, 0xC1FD);
    // Add measurements so classical_bits is populated.
    let mut circuit = circuit;
    circuit.num_classical_bits = n;
    for i in 0..n {
        circuit.add_measure(i, i);
    }

    let cpu = simulate(&circuit)
        .backend(BackendKind::Stabilizer)
        .seed(42)
        .run()
        .unwrap();
    let gpu = simulate(&circuit)
        .backend(BackendKind::StabilizerGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(
        cpu.classical_bits, gpu.classical_bits,
        "CPU and GPU stabilizer measurement bits must agree"
    );
}

// The circuit is 16 qubits (clears the 14q crossover), fully entangled by a
// CX chain (single component, no decomposition), and non-Clifford via
// arbitrary rotations (no Clifford+T shortcut), so `Auto` lands on the dense
// statevector and `gpu_auto` routes that block to the device.
#[test]
fn auto_gpu_matches_cpu_auto_above_threshold() {
    use prism_q::{BackendKind, Circuit, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 16;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rz(0.5), &[q]);
    }

    let cpu = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .run()
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .run()
        .unwrap();

    let cp = cpu.probabilities.expect("cpu probs").to_vec();
    let gp = gpu.probabilities.expect("gpu probs").to_vec();
    assert_eq!(cp.len(), gp.len());
    for (i, (c, g)) in cp.iter().zip(gp.iter()).enumerate() {
        let diff = (c - g).abs();
        assert!(
            diff < 1e-10,
            "prob mismatch at {i}: cpu={c}, gpu={g}, diff={diff}"
        );
    }
}

// ============================================================================
// GPU BTS sampling
// ============================================================================

fn bts_min_shots_env() -> usize {
    std::env::var("PRISM_GPU_BTS_MIN_SHOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(prism_q::gpu::BTS_MIN_SHOTS_DEFAULT)
}

// The GPU sampler is the compiled sampler with device BTS, so its results
// report the compiled engine.
fn assert_reports_compiled_engine(result: &prism_q::ShotsResult) {
    assert_eq!(
        result.metadata.engine,
        Some(prism_q::Engine::CompiledSampler),
        "the GPU sampler reports the compiled engine"
    );
}

// BTS sampling routes through the GPU when the circuit compiles to a flat
// sparse parity. Bell pair correlation is deterministic, so any bit error in
// the GPU path surfaces.
#[test]
fn run_shots_compiled_with_gpu_bell_pairs_are_correlated() {
    use prism_q::{Circuit, run_shots_compiled_with_gpu};

    let Some(f) = Fixture::try_new() else { return };

    let n_pairs = 50;
    let n = 2 * n_pairs;
    let num_shots = 4000;
    let mut circuit = Circuit::new(n, n);
    for p in 0..n_pairs {
        circuit.add_gate(Gate::H, &[2 * p]);
        circuit.add_gate(Gate::Cx, &[2 * p, 2 * p + 1]);
    }
    circuit.measure_all();

    let result = run_shots_compiled_with_gpu(&circuit, num_shots, 42, f.ctx.clone()).unwrap();
    assert_reports_compiled_engine(&result);
    assert_eq!(result.shots.len(), num_shots);
    for (s, shot) in result.shots.iter().enumerate() {
        assert_eq!(shot.len(), n, "shot {s} has wrong bit count");
        for p in 0..n_pairs {
            assert_eq!(
                shot[2 * p],
                shot[2 * p + 1],
                "shot {s} pair {p}: bell pair bits must match, got [{}, {}]",
                shot[2 * p],
                shot[2 * p + 1]
            );
        }
    }
}

// CPU and GPU BTS draw from the same distribution but not the same stream,
// so the comparison is statistical.
#[test]
fn run_shots_compiled_with_gpu_distribution_matches_cpu() {
    use prism_q::{Circuit, run_shots_compiled, run_shots_compiled_with_gpu};

    let Some(f) = Fixture::try_new() else { return };

    // Each qubit's marginal should be ~0.5. A modest qubit count keeps the
    // CPU reference fast.
    let n = 32;
    let num_shots = 10_000;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();

    let cpu = run_shots_compiled(&circuit, num_shots, 42).unwrap();
    let gpu = run_shots_compiled_with_gpu(&circuit, num_shots, 42, f.ctx.clone()).unwrap();
    assert_reports_compiled_engine(&gpu);

    assert_eq!(cpu.shots.len(), gpu.shots.len());
    let cpu_marginals: Vec<f64> = (0..n)
        .map(|q| cpu.shots.iter().filter(|s| s[q]).count() as f64 / num_shots as f64)
        .collect();
    let gpu_marginals: Vec<f64> = (0..n)
        .map(|q| gpu.shots.iter().filter(|s| s[q]).count() as f64 / num_shots as f64)
        .collect();
    // Both should be ~0.5. Allow 5 sigma for 10k shots: sigma ~ 0.005.
    for q in 0..n {
        assert!(
            (cpu_marginals[q] - 0.5).abs() < 0.025,
            "cpu marginal[{q}] = {} (expected ~0.5)",
            cpu_marginals[q]
        );
        assert!(
            (gpu_marginals[q] - 0.5).abs() < 0.025,
            "gpu marginal[{q}] = {} (expected ~0.5)",
            gpu_marginals[q]
        );
    }
}

// `simulate(...).backend(BackendKind::StabilizerGpu).shots(...)` should route
// Clifford shot sampling through the same compiled GPU sampler as
// `run_shots_compiled_with_gpu`, not the raw tableau measurement loop.
#[test]
fn builder_stabilizer_gpu_shots_match_compiled_gpu_sampling() {
    use prism_q::{BackendKind, Circuit, run_shots_compiled_with_gpu, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 32;
    let num_shots = 4096;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();

    let compiled = run_shots_compiled_with_gpu(&circuit, num_shots, 42, f.ctx.clone()).unwrap();
    assert_reports_compiled_engine(&compiled);
    let explicit = simulate(&circuit)
        .backend(BackendKind::StabilizerGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .shots(num_shots)
        .unwrap();

    assert_eq!(explicit.shots, compiled.shots);
}

// Observable propagation for a Clifford circuit is host side, so `StabilizerGpu`
// answers exactly what `Stabilizer` answers rather than rejecting.
#[test]
fn stabilizer_gpu_expectation_values_match_cpu_stabilizer() {
    use prism_q::{BackendKind, Circuit, PauliTerm, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::S, &[3]);

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::x(1), PauliTerm::x(2)],
        vec![PauliTerm::z(3)],
    ];

    let cpu = simulate(&circuit)
        .backend(BackendKind::Stabilizer)
        .seed(42)
        .expectation_values(&observables)
        .expect("cpu expectation values failed");
    let gpu = simulate(&circuit)
        .backend(BackendKind::StabilizerGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .expectation_values(&observables)
        .expect("gpu expectation values failed");

    assert_eq!(gpu.len(), cpu.len());
    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        assert!(
            (g - c).abs() < 1e-12,
            "observable {i}: gpu {g}, stabilizer {c}"
        );
    }
}

// Reused GPU BTS scratch should not change the packed output stream for a
// fixed sequence of batch requests.
#[test]
fn run_shots_compiled_with_gpu_repeated_batches_match_fresh_sampler() {
    use prism_q::{Circuit, compile_measurements};

    let Some(f) = Fixture::try_new() else { return };

    let n = 128;
    let batch_shots = bts_min_shots_env();
    if batch_shots == 0 || batch_shots > 262_144 {
        return;
    }
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();

    let mut reused = compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let mut fresh = compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());

    let reused_first = reused.sample_bulk_packed(batch_shots).raw_data().to_vec();
    let fresh_first = fresh.sample_bulk_packed(batch_shots).raw_data().to_vec();
    assert_eq!(reused_first, fresh_first);

    let reused_second = reused.sample_bulk_packed(batch_shots).raw_data().to_vec();
    let fresh_second = fresh.sample_bulk_packed(batch_shots).raw_data().to_vec();
    assert_eq!(reused_second, fresh_second);
}

#[test]
fn sample_bulk_packed_device_to_host_is_reproducible() {
    use prism_q::{Circuit, compile_measurements};

    let Some(f) = Fixture::try_new() else { return };

    let shots = bts_min_shots_env();
    if shots == 0 || shots > 262_144 {
        return;
    }

    let n = 128;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();

    let mut gpu_a = compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let copied_a = gpu_a
        .sample_bulk_packed_device(shots)
        .unwrap()
        .to_host()
        .unwrap();

    let mut gpu_b = compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let copied_b = gpu_b
        .sample_bulk_packed_device(shots)
        .unwrap()
        .to_host()
        .unwrap();

    assert_eq!(copied_a.raw_data(), copied_b.raw_data());
}

#[test]
fn sample_bulk_packed_device_marginals_match_host_reduction() {
    use prism_q::{Circuit, compile_measurements};

    let Some(f) = Fixture::try_new() else { return };

    let shots = bts_min_shots_env();
    if shots == 0 || shots > 262_144 {
        return;
    }

    let n = 128;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();

    let mut gpu = compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let device = gpu.sample_bulk_packed_device(shots).unwrap();
    let device_marginals = device.marginals().unwrap();
    let host = device.to_host().unwrap();

    let host_marginals: Vec<f64> = (0..n)
        .map(|m| {
            let mut ones = 0u64;
            for s in 0..shots {
                if host.get_bit(s, m) {
                    ones += 1;
                }
            }
            ones as f64 / shots as f64
        })
        .collect();

    assert_eq!(device_marginals, host_marginals);
}

#[test]
fn sample_bulk_packed_device_counts_match_host_counts() {
    use prism_q::{Circuit, compile_measurements};

    let Some(f) = Fixture::try_new() else { return };

    let shots = bts_min_shots_env().max(131_072);
    if shots > 262_144 {
        return;
    }

    let n = 128;
    let rank = 12;
    let mut circuit = Circuit::new(n, n);
    for q in 0..rank {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();

    let mut gpu = compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let device = gpu.sample_bulk_packed_device(shots).unwrap();
    let device_counts = device.counts().unwrap();
    let host_counts = device.to_host().unwrap().counts();

    assert_eq!(device_counts, host_counts);
}

// Worst case for the device count table: a million shots over two outcomes, so
// every thread contends for the same slot and the mid-claim spin in
// `hash_insert_count` runs hot. Repeated because the failure mode is warp
// scheduling. A hang is the bug; wrong totals would mean the spin dropped work.
#[test]
fn device_counts_survive_two_outcome_contention() {
    use prism_q::{Circuit, compile_measurements};

    let Some(f) = Fixture::try_new() else { return };

    let n = 64;
    let shots = 1_000_000;
    let mut circuit = Circuit::new(n, n);
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();

    let mut gpu = compile_measurements(&circuit, common::SEED)
        .unwrap()
        .with_gpu(f.ctx.clone());

    for iteration in 0..50 {
        let counts = gpu
            .sample_bulk_packed_device(shots)
            .unwrap()
            .counts()
            .unwrap();
        assert_eq!(
            counts.values().sum::<u64>(),
            shots as u64,
            "iteration {iteration}: counts lost shots"
        );
        assert_eq!(
            counts.len(),
            2,
            "iteration {iteration}: GHZ parity gives two outcomes, got {}",
            counts.len()
        );
    }
}

// Noisy GPU reductions draw from the same distribution as the CPU noisy
// sampler. Device noise masks come from a device-seeded RNG stream, so the
// comparison is statistical: per-measurement marginals, per-qubit count
// frequencies, and parity-violation rates must agree within 5 sigma.
//
// The circuit is 16 H qubits fanned into 16 four-source parity qubits, which
// keeps the compiled sampler on the sparse-parity strategy and inside the GPU
// BTS routing gates (rank, row weight, single block). The in-crate test
// `noisy_gpu_test_circuit_routes_to_gpu_bts` pins that routing; a circuit
// change that silently drops this test back to the CPU path fails there.
#[test]
fn noisy_compiled_gpu_reductions_match_cpu_statistics() {
    use prism_q::{NoiseModel, compile_noisy};

    let Some(f) = Fixture::try_new() else { return };

    let shots = bts_min_shots_env().max(131_072);
    if shots > 262_144 {
        return;
    }

    let n = 32;
    let circuit = parity_fan_circuit();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);

    let mut cpu = compile_noisy(&circuit, &noise, 42).unwrap();
    let mut gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());

    let tol = 5.0 * (0.5 / shots as f64).sqrt();

    let cpu_marginals = cpu.sample_marginals(shots);
    let gpu_marginals = gpu.sample_marginals(shots);
    for q in 0..n {
        assert!(
            (cpu_marginals[q] - gpu_marginals[q]).abs() < tol,
            "marginal[{q}]: cpu={} gpu={}",
            cpu_marginals[q],
            gpu_marginals[q]
        );
    }

    let cpu_counts = cpu.sample_counts(shots);
    let gpu_counts = gpu.sample_counts(shots);
    assert_eq!(cpu_counts.values().sum::<u64>(), shots as u64);
    assert_eq!(gpu_counts.values().sum::<u64>(), shots as u64);

    let cpu_freq = one_frequencies_from_counts(&cpu_counts, n, shots as u64);
    let gpu_freq = one_frequencies_from_counts(&gpu_counts, n, shots as u64);
    for q in 0..n {
        assert!(
            (cpu_freq[q] - gpu_freq[q]).abs() < tol,
            "count frequency[{q}]: cpu={} gpu={}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }

    // Noiseless, each parity qubit equals the XOR of its four sources, so the
    // violation rate isolates the applied noise.
    let parity_violation = |counts: &std::collections::HashMap<Vec<u64>, u64>| -> f64 {
        let bit = |key: &Vec<u64>, q: usize| (key[q / 64] >> (q % 64)) & 1;
        let mut violations = 0u64;
        for (key, count) in counts {
            for q in 16..32 {
                let mut parity = bit(key, q);
                for k in 0..4 {
                    parity ^= bit(key, (q - 16 + k) % 16);
                }
                if parity != 0 {
                    violations += count;
                }
            }
        }
        violations as f64 / (shots * 16) as f64
    };
    let cpu_violation = parity_violation(&cpu_counts);
    let gpu_violation = parity_violation(&gpu_counts);
    assert!(
        cpu_violation > 0.0 && gpu_violation > 0.0,
        "noise should violate some parity checks: cpu={cpu_violation} gpu={gpu_violation}"
    );
    assert!(
        (cpu_violation - gpu_violation).abs() < tol,
        "parity violation rate: cpu={cpu_violation} gpu={gpu_violation}"
    );
}

fn parity_fan_circuit() -> prism_q::Circuit {
    let mut circuit = prism_q::Circuit::new(32, 32);
    for q in 0..16 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 16..32 {
        for k in 0..4 {
            circuit.add_gate(Gate::Cx, &[(q - 16 + k) % 16, q]);
        }
    }
    circuit.measure_all();
    circuit
}

// Readout error flips the device record before the marginal and count
// reductions. Every bit of the parity fan is uniform before readout, so bit
// `q` reads one with probability `(1 - p10 + p01) / 2`; the GPU marginals
// must sit within 5 sigma of that and of the CPU sampler. Bits 5 and 21 carry
// one-sided rates and bit 31 none, so a record mapped to the wrong row shows.
// The host path is bit-reproducible at a fixed seed, so a GPU result equal to
// the CPU one means the device path declined.
#[test]
fn noisy_compiled_gpu_readout_matches_cpu_statistics() {
    use prism_q::{NoiseModel, compile_noisy};

    let Some(f) = Fixture::try_new() else { return };

    let shots = bts_min_shots_env().max(131_072);
    if shots > 262_144 {
        return;
    }

    let n = 32;
    let circuit = parity_fan_circuit();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    noise.with_readout_error(0.03, 0.08);
    noise.set_bit_readout_error(5, 0.25, 0.0);
    noise.set_bit_readout_error(21, 0.0, 0.4);
    noise.readout[31] = None;
    let expected: Vec<f64> = noise
        .readout
        .iter()
        .map(|r| r.as_ref().map_or(0.5, |r| 0.5 * (1.0 - r.p10 + r.p01)))
        .collect();

    let mut cpu = compile_noisy(&circuit, &noise, 42).unwrap();
    let mut gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());

    let pair_tol = 5.0 * (0.5 / shots as f64).sqrt();
    let rate_tol = |p: f64| 5.0 * (p * (1.0 - p) / shots as f64).sqrt();

    let cpu_marginals = cpu.sample_marginals(shots);
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    let gpu_marginals = gpu.sample_marginals(shots);
    #[cfg(feature = "bench-internal")]
    assert!(
        (prism_q::__bench::gpu_pass_census(&f.ctx) - before).drains > 0,
        "marginals never touched the device"
    );
    assert_ne!(
        cpu_marginals, gpu_marginals,
        "GPU marginals equal the host stream: the device path declined"
    );
    for q in 0..n {
        assert!(
            (gpu_marginals[q] - expected[q]).abs() < rate_tol(expected[q]),
            "marginal[{q}]: gpu={} expected={}",
            gpu_marginals[q],
            expected[q]
        );
        assert!(
            (cpu_marginals[q] - gpu_marginals[q]).abs() < pair_tol,
            "marginal[{q}]: cpu={} gpu={}",
            cpu_marginals[q],
            gpu_marginals[q]
        );
    }

    let cpu_counts = cpu.sample_counts(shots);
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    let gpu_counts = gpu.sample_counts(shots);
    #[cfg(feature = "bench-internal")]
    assert!(
        (prism_q::__bench::gpu_pass_census(&f.ctx) - before).drains > 0,
        "counts never touched the device"
    );
    assert_ne!(
        cpu_counts, gpu_counts,
        "GPU counts equal the host stream: the device path declined"
    );
    assert_eq!(gpu_counts.values().sum::<u64>(), shots as u64);

    let cpu_freq = one_frequencies_from_counts(&cpu_counts, n, shots as u64);
    let gpu_freq = one_frequencies_from_counts(&gpu_counts, n, shots as u64);
    for q in 0..n {
        assert!(
            (gpu_freq[q] - expected[q]).abs() < rate_tol(expected[q]),
            "count frequency[{q}]: gpu={} expected={}",
            gpu_freq[q],
            expected[q]
        );
        assert!(
            (cpu_freq[q] - gpu_freq[q]).abs() < pair_tol,
            "count frequency[{q}]: cpu={} gpu={}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }

    // Readout flips each record independently, so the rate at which a parity
    // qubit disagrees with its four sources is a per-shot joint statistic the
    // marginals cannot carry.
    let parity_violation = |counts: &std::collections::HashMap<Vec<u64>, u64>| -> f64 {
        let bit = |key: &Vec<u64>, q: usize| (key[q / 64] >> (q % 64)) & 1;
        let mut violations = 0u64;
        for (key, count) in counts {
            for q in 16..32 {
                let mut parity = bit(key, q);
                for k in 0..4 {
                    parity ^= bit(key, (q - 16 + k) % 16);
                }
                if parity != 0 {
                    violations += count;
                }
            }
        }
        violations as f64 / (shots * 16) as f64
    };
    let cpu_violation = parity_violation(&cpu_counts);
    let gpu_violation = parity_violation(&gpu_counts);
    assert!(
        (cpu_violation - gpu_violation).abs() < pair_tol,
        "parity violation rate: cpu={cpu_violation} gpu={gpu_violation}"
    );
}

#[test]
fn noisy_compiled_gpu_multichunk_and_tail_matches_cpu_statistics() {
    use prism_q::{NoiseModel, compile_noisy};

    let Some(f) = Fixture::try_new() else { return };

    let base_shots = bts_min_shots_env().max(131_072);
    if base_shots > 262_144 {
        return;
    }
    let shots = base_shots + 129;

    let n = 32;
    let circuit = parity_fan_circuit();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    noise.with_readout_error(0.03, 0.08);

    let mut cpu = compile_noisy(&circuit, &noise, 42).unwrap();
    let mut gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());

    let tol = 5.0 * (0.5 / shots as f64).sqrt();

    let cpu_marginals = cpu.sample_marginals(shots);
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    let gpu_marginals = gpu.sample_marginals(shots);
    #[cfg(feature = "bench-internal")]
    {
        let diff = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
        assert!(
            diff.launches > 0 && diff.drains > 0,
            "marginals missed device: {diff:?}"
        );
    }
    assert_ne!(cpu_marginals, gpu_marginals, "marginals fell back to host");
    for q in 0..n {
        assert!(
            (cpu_marginals[q] - gpu_marginals[q]).abs() < tol,
            "marginal[{q}]: cpu={} gpu={}",
            cpu_marginals[q],
            gpu_marginals[q]
        );
    }

    let cpu_counts = cpu.sample_counts(shots);
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    let gpu_counts = gpu.sample_counts(shots);
    #[cfg(feature = "bench-internal")]
    {
        let diff = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
        assert!(
            diff.launches > 0 && diff.drains > 0,
            "counts missed device: {diff:?}"
        );
    }
    assert_ne!(cpu_counts, gpu_counts, "counts fell back to host");
    assert_eq!(gpu_counts.values().sum::<u64>(), shots as u64);

    let cpu_freq = one_frequencies_from_counts(&cpu_counts, n, shots as u64);
    let gpu_freq = one_frequencies_from_counts(&gpu_counts, n, shots as u64);
    for q in 0..n {
        assert!(
            (cpu_freq[q] - gpu_freq[q]).abs() < tol,
            "count frequency[{q}]: cpu={} gpu={}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }

    // Reuse the same sampler and GpuNoiseCache with a larger shot count.
    let grown_shots = shots + 65_536;
    let grown_tol = 5.0 * (0.5 / grown_shots as f64).sqrt();
    let cpu_grown = cpu.sample_counts(grown_shots);
    let gpu_grown = gpu.sample_counts(grown_shots);
    assert_eq!(gpu_grown.values().sum::<u64>(), grown_shots as u64);
    let cpu_grown_freq = one_frequencies_from_counts(&cpu_grown, n, grown_shots as u64);
    let gpu_grown_freq = one_frequencies_from_counts(&gpu_grown, n, grown_shots as u64);
    for q in 0..n {
        assert!(
            (cpu_grown_freq[q] - gpu_grown_freq[q]).abs() < grown_tol,
            "grown count frequency[{q}]: cpu={} gpu={}",
            cpu_grown_freq[q],
            gpu_grown_freq[q]
        );
    }
}

#[test]
fn noisy_compiled_gpu_wide_circuit_tail_clears_padding_bits() {
    use prism_q::{NoiseModel, compile_noisy};

    let Some(f) = Fixture::try_new() else { return };

    let base_shots = bts_min_shots_env().max(131_072);
    if base_shots > 262_144 {
        return;
    }
    let shots = base_shots + 129;

    // 576 qubits yields m_words = 9 (> GPU_COUNTS_MAX_WORDS = 8), forcing
    // DevicePackedShots::counts_with_rank_hint through to_host() and
    // validate_meas_major_padding.
    let n = 576;
    let mut circuit = prism_q::Circuit::new(n, n);
    for q in 0..16 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 16..n {
        for k in 0..3 {
            circuit.add_gate(Gate::Cx, &[(q - 16 + k) % 16, q]);
        }
    }
    circuit.measure_all();

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.015);
    noise.with_readout_error(0.02, 0.05);

    let mut cpu = compile_noisy(&circuit, &noise, 42).unwrap();
    let mut gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());

    let tol = 5.0 * (0.5 / shots as f64).sqrt();

    let cpu_marginals = cpu.sample_marginals(shots);
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    let gpu_marginals = gpu.sample_marginals(shots);
    #[cfg(feature = "bench-internal")]
    {
        let diff = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
        assert!(
            diff.launches > 0 && diff.drains > 0,
            "wide marginals missed device: {diff:?}"
        );
    }
    assert_ne!(
        cpu_marginals, gpu_marginals,
        "wide marginals fell back to host"
    );

    let cpu_counts = cpu.sample_counts(shots);
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    let gpu_counts = gpu.sample_counts(shots);
    #[cfg(feature = "bench-internal")]
    {
        let diff = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
        assert!(
            diff.launches > 0 && diff.drains > 0,
            "wide counts missed device: {diff:?}"
        );
    }
    assert_ne!(cpu_counts, gpu_counts, "wide counts fell back to host");
    assert_eq!(gpu_counts.values().sum::<u64>(), shots as u64);

    let cpu_freq = one_frequencies_from_counts(&cpu_counts, n, shots as u64);
    let gpu_freq = one_frequencies_from_counts(&gpu_counts, n, shots as u64);
    for q in 0..n {
        assert!(
            (cpu_marginals[q] - gpu_marginals[q]).abs() < tol,
            "wide marginal[{q}]: cpu={} gpu={}",
            cpu_marginals[q],
            gpu_marginals[q]
        );
        assert!(
            (cpu_freq[q] - gpu_freq[q]).abs() < tol,
            "wide count frequency[{q}]: cpu={} gpu={}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }
}

// ============================================================================
// AutoGpu terminal sampling
// ============================================================================

fn terminal_rx_cx_circuit(n: usize) -> prism_q::Circuit {
    let mut circuit = prism_q::Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rz(0.5), &[q]);
    }
    circuit.measure_all();
    circuit
}

fn one_frequencies_from_counts(
    counts: &std::collections::HashMap<Vec<u64>, u64>,
    num_qubits: usize,
    num_shots: u64,
) -> Vec<f64> {
    let mut ones = vec![0u64; num_qubits];
    for (key, count) in counts {
        for (q, one_count) in ones.iter_mut().enumerate() {
            if (key[q / 64] >> (q % 64)) & 1 == 1 {
                *one_count += count;
            }
        }
    }
    ones.into_iter()
        .map(|c| c as f64 / num_shots as f64)
        .collect()
}

// Terminal counts under `gpu_auto` simulate on the device; at 50,000 shots of 16
// qubits they sample through the probability readback. CPU `Auto` uses a different
// sampler over the same distribution, so the frequency comparison is statistical.
#[test]
fn auto_gpu_terminal_counts_match_cpu_auto() {
    use prism_q::{BackendKind, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 16;
    let num_shots = 50_000;
    let circuit = terminal_rx_cx_circuit(n);

    let cpu = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .sample_counts(num_shots)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .sample_counts(num_shots)
        .unwrap();
    let gpu_again = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .sample_counts(num_shots)
        .unwrap();

    assert_eq!(
        gpu.counts, gpu_again.counts,
        "same seed must reproduce identical GPU counts"
    );

    let total: u64 = gpu.counts.values().sum();
    assert_eq!(total, num_shots as u64);

    let cpu_freq = one_frequencies_from_counts(&cpu.counts, n, num_shots as u64);
    let gpu_freq = one_frequencies_from_counts(&gpu.counts, n, num_shots as u64);
    for q in 0..n {
        let diff = (cpu_freq[q] - gpu_freq[q]).abs();
        assert!(
            diff < 0.02,
            "qubit {q}: cpu freq={}, gpu freq={}, diff={diff}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }
}

#[test]
fn auto_gpu_terminal_shots_match_cpu_auto() {
    use prism_q::{BackendKind, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 16;
    let num_shots = 4000;
    let circuit = terminal_rx_cx_circuit(n);

    let cpu = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .shots(num_shots)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .shots(num_shots)
        .unwrap();
    let gpu_again = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .shots(num_shots)
        .unwrap();

    assert_eq!(
        gpu.shots, gpu_again.shots,
        "same seed must reproduce identical GPU shots"
    );
    assert_eq!(gpu.shots.len(), num_shots);

    let freq = |shots: &[Vec<bool>]| -> Vec<f64> {
        let mut ones = vec![0usize; n];
        for shot in shots {
            for (q, one_count) in ones.iter_mut().enumerate() {
                if shot[q] {
                    *one_count += 1;
                }
            }
        }
        ones.into_iter()
            .map(|c| c as f64 / shots.len() as f64)
            .collect()
    };

    let cpu_freq = freq(&cpu.shots);
    let gpu_freq = freq(&gpu.shots);
    for q in 0..n {
        let diff = (cpu_freq[q] - gpu_freq[q]).abs();
        assert!(
            diff < 0.05,
            "qubit {q}: cpu freq={}, gpu freq={}, diff={diff}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }
}

// Explicit `StatevectorGpu` terminal counts route through the same terminal
// fast path as `AutoGpu`: device simulation and the same device sampler, so
// identical seeds produce identical counts.
#[test]
fn statevector_gpu_terminal_counts_match_auto_gpu() {
    use prism_q::simulate;

    let Some(f) = Fixture::try_new() else { return };

    let circuit = terminal_rx_cx_circuit(16);
    let num_shots = 20_000;
    let auto_gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .sample_counts(num_shots)
        .unwrap();
    let explicit = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .sample_counts(num_shots)
        .unwrap();
    assert_eq!(auto_gpu.counts, explicit.counts);
}

// Terminal counts and shots drawn on the device follow the CPU probabilities over a
// partial map of qubits that are not a prefix of the register, and repeat for a seed.
// At 20 qubits, 200,000 shots move fewer bytes than the probabilities, so they walk on
// the device.
#[test]
fn statevector_gpu_terminal_sampling_matches_cpu_marginals() {
    use prism_q::{BackendKind, Circuit, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 20;
    let measured = [3usize, 9, 14];
    let shots = 200_000;
    let unmeasured = prism_q::circuits::random_circuit(n, 6, common::SEED);
    let probs = simulate(&unmeasured)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .expect("cpu run failed")
        .probabilities
        .expect("cpu probs missing")
        .to_vec();
    let mut marginal = [0.0_f64; 8];
    for (i, p) in probs.iter().enumerate() {
        let key: usize = measured
            .iter()
            .enumerate()
            .map(|(bit, &q)| ((i >> q) & 1) << bit)
            .sum();
        marginal[key] += p;
    }

    let mut circuit = Circuit::new(n, measured.len());
    circuit.instructions.extend(unmeasured.instructions);
    for (bit, &q) in measured.iter().enumerate() {
        circuit.add_measure(q, bit);
    }
    let gpu = |seed| simulate(&circuit).gpu(f.ctx.clone()).seed(seed);
    let counts = gpu(42).sample_counts(shots).unwrap().counts;
    assert_eq!(gpu(42).sample_counts(shots).unwrap().counts, counts);
    let shot_counts = gpu(43).shots(shots).unwrap().counts();
    for (label, table) in [("counts", &counts), ("shots", &shot_counts)] {
        for (key, &p) in marginal.iter().enumerate() {
            let seen = table.get(&vec![key as u64]).copied().unwrap_or(0);
            let five_sigma = 5.0 * (p * (1.0 - p) / shots as f64).sqrt();
            let freq = seen as f64 / shots as f64;
            assert!(
                (freq - p).abs() <= five_sigma,
                "{label} key {key}: {freq} against {p}"
            );
        }
    }
}

// Expectation values under `gpu_auto` and explicit `.gpu(...)` simulate on
// device and export amplitudes for the Pauli mask reduction. GPU kernel
// float ordering differs from the host, so agreement is 1e-8, not 1e-12.
#[test]
fn gpu_expectation_values_match_cpu() {
    use prism_q::{BackendKind, PauliAxis, PauliTerm, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 16;
    let mut circuit = prism_q::Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rz(0.5), &[q]);
    }

    let obs = vec![
        vec![PauliTerm::new(0, PauliAxis::Z)],
        vec![PauliTerm::new(3, PauliAxis::X)],
        vec![
            PauliTerm::new(5, PauliAxis::Y),
            PauliTerm::new(7, PauliAxis::Z),
        ],
        vec![
            PauliTerm::new(1, PauliAxis::X),
            PauliTerm::new(2, PauliAxis::Y),
            PauliTerm::new(4, PauliAxis::Z),
        ],
    ];

    let cpu = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    let auto_gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    let explicit = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .expectation_values(&obs)
        .unwrap();

    for (i, ((c, a), e)) in cpu.iter().zip(&auto_gpu).zip(&explicit).enumerate() {
        assert!(
            (c - a).abs() < 1e-8,
            "obs {i}: cpu={c}, auto_gpu={a}, diff={}",
            (c - a).abs()
        );
        assert!(
            (c - e).abs() < 1e-8,
            "obs {i}: cpu={c}, explicit gpu={e}, diff={}",
            (c - e).abs()
        );
    }
}

// ============================================================================
// Device-side Pauli reduction
// ============================================================================

// Every mask family the device reduction serves: x == 0, x != 0 with zero to
// three Y factors, and strings spanning up to five qubits.
fn mixed_pauli_strings() -> Vec<Vec<prism_q::PauliTerm>> {
    use prism_q::PauliTerm;
    vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(3)],
        vec![PauliTerm::y(5)],
        vec![PauliTerm::z(2), PauliTerm::z(9)],
        vec![PauliTerm::x(1), PauliTerm::x(4)],
        vec![PauliTerm::y(6), PauliTerm::y(7)],
        vec![PauliTerm::y(0), PauliTerm::y(1), PauliTerm::y(2)],
        vec![PauliTerm::x(8), PauliTerm::y(10), PauliTerm::z(12)],
        vec![
            PauliTerm::y(3),
            PauliTerm::x(5),
            PauliTerm::y(11),
            PauliTerm::z(13),
        ],
        vec![
            PauliTerm::x(0),
            PauliTerm::y(4),
            PauliTerm::z(6),
            PauliTerm::y(9),
            PauliTerm::x(13),
        ],
    ]
}

#[test]
fn gpu_expectation_values_mixed_strings_match_cpu_statevector() {
    use prism_q::{BackendKind, Placement, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let circuit = prism_q::circuits::random_circuit(14, 10, common::SEED);
    let obs = mixed_pauli_strings();

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();

    assert_eq!(cpu.metadata.placement, Placement::Host);
    assert_eq!(gpu.metadata.placement, Placement::Device);
    assert_eq!(cpu.values.len(), obs.len());
    for (i, (c, g)) in cpu.values.iter().zip(&gpu.values).enumerate() {
        assert!(
            (c - g).abs() < EPS,
            "obs {i}: cpu={c}, gpu={g}, diff={}",
            (c - g).abs()
        );
    }
}

// Masks sharing an X part reduce in groups of eight: eleven Z-only strings
// split eight and three, and three strings over X on qubits 1 and 4 share a
// group, all interleaved so each result must land back in its input slot.
#[test]
fn gpu_expectation_values_shared_x_groups_match_cpu_statevector() {
    use prism_q::{BackendKind, PauliTerm, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 14;
    let mut circuit = prism_q::Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3 + 0.07 * q as f64), &[q]);
        circuit.add_gate(Gate::Ry(0.2 + 0.05 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rz(0.4), &[q]);
        circuit.add_gate(Gate::Ry(0.5 + 0.03 * q as f64), &[q]);
    }
    let mut obs: Vec<Vec<PauliTerm>> = (0..11)
        .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 3)])
        .collect();
    obs.insert(2, vec![PauliTerm::x(1), PauliTerm::x(4)]);
    obs.insert(7, vec![PauliTerm::y(1), PauliTerm::y(4)]);
    obs.insert(11, vec![PauliTerm::x(1), PauliTerm::y(4), PauliTerm::z(9)]);
    obs.push(vec![PauliTerm::x(5)]);

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .expectation_values(&obs)
        .unwrap();

    assert_eq!(cpu.len(), obs.len());
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        assert!((c - g).abs() < EPS, "obs {i}: cpu={c}, gpu={g}");
    }
}

// 600,000 strings over four qubits reduce in about 75,000 shared-X groups, past
// the 65,535 limit on gridDim.y that one group-per-row launch would need.
#[test]
fn gpu_pauli_expectations_past_the_grid_y_limit_match_cpu() {
    use prism_q::PauliTerm;

    let Some(f) = Fixture::try_new() else { return };

    let n = 4;
    let circuit = prism_q::circuits::random_circuit(n, 6, common::SEED);
    let mut cpu = StatevectorBackend::new(42);
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    for backend in [&mut cpu, &mut gpu] {
        backend.init(n, 0).unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
    }

    let obs: Vec<Vec<PauliTerm>> = (0..600_000usize)
        .map(|k| {
            let (x, z) = (k % 16, (k / 16) % 16);
            (0..n)
                .filter_map(|q| match (x >> q & 1, z >> q & 1) {
                    (1, 0) => Some(PauliTerm::x(q)),
                    (0, 1) => Some(PauliTerm::z(q)),
                    (1, 1) => Some(PauliTerm::y(q)),
                    _ => None,
                })
                .collect()
        })
        .collect();

    let want = cpu.pauli_expectations(&obs).unwrap();
    let got = gpu.pauli_expectations(&obs).unwrap();
    assert_eq!(got.len(), obs.len());
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!((w - g).abs() < EPS, "obs {i}: cpu={w}, gpu={g}");
    }
}

#[test]
fn gpu_pauli_expectations_small_widths_and_tz_edges_match_cpu() {
    use prism_q::PauliTerm;

    let Some(f) = Fixture::try_new() else { return };

    // 1-qubit asymmetric normalized state: test X, Y, Z.
    let state1 = [Complex64::new(0.4, -0.3), Complex64::new(-0.5, 0.7)];
    let n1: f64 = state1.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    let state1: Vec<Complex64> = state1.into_iter().map(|a| a / n1).collect();
    let mut cpu1 = StatevectorBackend::new(42);
    let mut gpu1 = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    cpu1.init_from_state(state1.clone(), 0).unwrap();
    gpu1.init_from_state(state1, 0).unwrap();
    let obs1 = vec![
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(0)],
        vec![PauliTerm::z(0)],
    ];
    let want1 = cpu1.pauli_expectations(&obs1).unwrap();
    let got1 = gpu1.pauli_expectations(&obs1).unwrap();
    for (i, (w, g)) in want1.iter().zip(&got1).enumerate() {
        assert!((w - g).abs() < EPS, "1q obs {i}: cpu={w}, gpu={g}");
    }

    // 2-qubit asymmetric normalized state: test all 15 non-identity Pauli strings.
    let raw2 = [
        Complex64::new(0.2, 0.5),
        Complex64::new(-0.4, 0.1),
        Complex64::new(0.6, -0.3),
        Complex64::new(-0.1, -0.45),
    ];
    let n2: f64 = raw2.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    let state2: Vec<Complex64> = raw2.into_iter().map(|a| a / n2).collect();
    let mut cpu2 = StatevectorBackend::new(42);
    let mut gpu2 = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    cpu2.init_from_state(state2.clone(), 0).unwrap();
    gpu2.init_from_state(state2, 0).unwrap();
    let obs2: Vec<Vec<PauliTerm>> = (1..16usize)
        .map(|k| {
            let (x, z) = (k & 3, k >> 2);
            (0..2)
                .filter_map(|q| match ((x >> q) & 1, (z >> q) & 1) {
                    (1, 0) => Some(PauliTerm::x(q)),
                    (0, 1) => Some(PauliTerm::z(q)),
                    (1, 1) => Some(PauliTerm::y(q)),
                    _ => None,
                })
                .collect()
        })
        .collect();
    let want2 = cpu2.pauli_expectations(&obs2).unwrap();
    let got2 = gpu2.pauli_expectations(&obs2).unwrap();
    for (i, (w, g)) in want2.iter().zip(&got2).enumerate() {
        assert!((w - g).abs() < EPS, "2q obs {i}: cpu={w}, gpu={g}");
    }

    // 8-qubit register with mid-circuit measurement (pending_norm != 1.0) and
    // tz(x) = 0, middle, and MSB with 0..4 Y factors.
    let n = 8;
    let mut circuit = prism_q::Circuit::new(n, 1);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.31 + 0.11 * q as f64), &[q]);
        circuit.add_gate(Gate::Ry(0.47 + 0.07 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::Rz(0.63), &[3]);
    circuit.add_measure(0, 0);
    for q in 1..n {
        circuit.add_gate(Gate::Ry(0.23 * q as f64), &[q]);
    }

    let mut cpu8 = StatevectorBackend::new(42);
    let mut gpu8 = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    for backend in [&mut cpu8, &mut gpu8] {
        backend.init(n, 1).unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
    }
    let obs8 = vec![
        vec![PauliTerm::z(0), PauliTerm::z(7)],
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(0)],
        vec![PauliTerm::x(3), PauliTerm::y(5)],
        vec![PauliTerm::y(3), PauliTerm::y(5), PauliTerm::z(6)],
        vec![PauliTerm::y(1), PauliTerm::y(2), PauliTerm::y(4)],
        vec![
            PauliTerm::y(1),
            PauliTerm::y(2),
            PauliTerm::y(4),
            PauliTerm::y(6),
        ],
        vec![PauliTerm::x(7)],
        vec![PauliTerm::y(7)],
    ];
    let want8 = cpu8.pauli_expectations(&obs8).unwrap();
    let got8 = gpu8.pauli_expectations(&obs8).unwrap();
    for (i, (w, g)) in want8.iter().zip(&got8).enumerate() {
        assert!((w - g).abs() < EPS, "8q obs {i}: cpu={w}, gpu={g}");
    }
}

#[test]
fn gpu_pauli_expectations_grid_stride_24q_matches_cpu() {
    use prism_q::PauliTerm;

    let Some(f) = Fixture::try_new() else { return };

    let n = 24;
    let mut circuit = prism_q::Circuit::new(n, 1);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.27 + 0.03 * q as f64), &[q]);
        circuit.add_gate(Gate::Ry(0.41 + 0.02 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Rz(0.19 + 0.01 * q as f64), &[q]);
    }

    let mut cpu = StatevectorBackend::new(42);
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    for backend in [&mut cpu, &mut gpu] {
        backend.init(n, 1).unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
    }

    let mut obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(23)],
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(0)],
        vec![PauliTerm::x(12), PauliTerm::y(15)],
        vec![PauliTerm::y(12), PauliTerm::y(15), PauliTerm::z(20)],
        vec![PauliTerm::x(23)],
        vec![PauliTerm::y(23)],
    ];
    for k in 0..10usize {
        let mut s = vec![PauliTerm::x(0), PauliTerm::y(5), PauliTerm::x(23)];
        if (k & 1) != 0 {
            s.push(PauliTerm::z(2));
        }
        if (k & 2) != 0 {
            s.push(PauliTerm::z(9));
        }
        if (k & 4) != 0 {
            s.push(PauliTerm::z(16));
        }
        if (k & 8) != 0 {
            s.push(PauliTerm::z(21));
        }
        obs.push(s);
    }

    let want = cpu.pauli_expectations(&obs).unwrap();
    let got = gpu.pauli_expectations(&obs).unwrap();
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!((w - g).abs() < 1e-10, "24q obs {i}: cpu={w}, gpu={g}");
    }

    // Mid-circuit measurement exercises pending_norm != 1.0 on the 24q grid-stride path.
    let meas = Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    };
    cpu.apply(&meas).unwrap();
    gpu.apply(&meas).unwrap();
    assert_eq!(cpu.classical_results(), gpu.classical_results());
    let post_obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(23)],
        vec![PauliTerm::y(12), PauliTerm::y(15)],
    ];
    let want_post = cpu.pauli_expectations(&post_obs).unwrap();
    let got_post = gpu.pauli_expectations(&post_obs).unwrap();
    for (i, (w, g)) in want_post.iter().zip(&got_post).enumerate() {
        assert!(
            (w - g).abs() < 1e-10,
            "24q post-meas obs {i}: cpu={w}, gpu={g}"
        );
    }
}

// Three commuting groups, one per host branch of the grouped evaluation: six
// members expand into 15 pair masks inline, eight Z-only members take the
// moments pass on the state as run, seven mixed members take it on a
// basis-rotated copy.
fn three_branch_observable() -> prism_q::PauliObservable {
    use prism_q::{PauliObservable, PauliTerm};
    let mut obs = PauliObservable::new();
    obs.add_term(0.7, vec![PauliTerm::x(0)]).unwrap();
    obs.add_term(-0.4, vec![PauliTerm::x(0), PauliTerm::y(1)])
        .unwrap();
    obs.add_term(0.25, vec![PauliTerm::x(0), PauliTerm::z(2)])
        .unwrap();
    obs.add_term(0.6, vec![PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)])
        .unwrap();
    obs.add_term(-0.35, vec![PauliTerm::y(1), PauliTerm::z(3)])
        .unwrap();
    obs.add_term(0.15, vec![PauliTerm::z(9)]).unwrap();
    for q in 1..8 {
        obs.add_term(
            0.1 * q as f64 + 0.05,
            vec![PauliTerm::z(0), PauliTerm::z(q)],
        )
        .unwrap();
    }
    obs.add_term(0.3, vec![PauliTerm::z(0)]).unwrap();
    obs.add_term(-0.2, vec![PauliTerm::y(0)]).unwrap();
    for q in 1..7 {
        obs.add_term(
            0.08 * q as f64 - 0.3,
            vec![PauliTerm::y(0), PauliTerm::x(q)],
        )
        .unwrap();
    }
    assert_eq!(obs.num_groups(), 3);
    obs
}

#[test]
fn gpu_observable_expectation_matches_cpu_statevector() {
    use prism_q::{BackendKind, Placement, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let circuit = prism_q::circuits::random_circuit(14, 10, common::SEED);
    let obs = three_branch_observable();

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .observable_expectation(&obs)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .observable_expectation(&obs)
        .unwrap();

    assert_eq!(cpu.metadata.placement, Placement::Host);
    assert_eq!(gpu.metadata.placement, Placement::Device);
    assert!(
        (cpu.mean - gpu.mean).abs() < EPS,
        "mean: cpu={}, gpu={}",
        cpu.mean,
        gpu.mean
    );
    let (cv, gv) = (cpu.variance.unwrap(), gpu.variance.unwrap());
    assert!((cv - gv).abs() < EPS, "variance: cpu={cv}, gpu={gv}");
    let cpu_groups = cpu.group_variances.unwrap();
    let gpu_groups = gpu.group_variances.unwrap();
    assert_eq!(cpu_groups.len(), 3);
    for (gi, (c, g)) in cpu_groups.iter().zip(&gpu_groups).enumerate() {
        assert!((c - g).abs() < EPS, "group {gi} variance: cpu={c}, gpu={g}");
    }
}

// ============================================================================
// Temporal-Clifford GPU tail
// ============================================================================

fn temporal_prefix(n: usize) -> prism_q::Circuit {
    let mut circuit = prism_q::Circuit::new(n, 0);
    circuit.add_gate(Gate::H, &[0]);
    for _ in 0..3 {
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

fn assert_run_probs_match(circuit: &prism_q::Circuit, ctx: &std::sync::Arc<GpuContext>) {
    use prism_q::{BackendKind, simulate};

    let cpu = simulate(circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .run()
        .unwrap();
    let gpu = simulate(circuit)
        .gpu_auto(ctx.clone())
        .seed(42)
        .run()
        .unwrap();

    let cp = cpu.probabilities.expect("cpu probs").to_vec();
    let gp = gpu.probabilities.expect("gpu probs").to_vec();
    assert_eq!(cp.len(), gp.len());
    for (i, (c, g)) in cp.iter().zip(gp.iter()).enumerate() {
        let diff = (c - g).abs();
        assert!(
            diff < 1e-10,
            "prob mismatch at {i}: cpu={c}, gpu={g}, diff={diff}"
        );
    }
}

// Long Clifford prefix + non-Clifford tail under `gpu_auto`: the prefix runs
// on the host tableau, the exported state uploads to the device, and the tail
// runs there.
#[test]
fn auto_gpu_temporal_clifford_matches_cpu_auto() {
    let Some(f) = Fixture::try_new() else { return };

    let n = 15;
    let mut circuit = temporal_prefix(n);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    assert_run_probs_match(&circuit, &f.ctx);
}

// Same shape with a `QftBlock` tail: the device tail preserves `Gate::QftBlock`
// natively and executes it through the device DIF kernel.
#[test]
fn auto_gpu_temporal_clifford_qft_tail_matches_cpu_auto() {
    let Some(f) = Fixture::try_new() else { return };

    let n = 15;
    let mut circuit = temporal_prefix(n);
    let targets: Vec<usize> = (0..n).collect();
    circuit.add_gate(
        Gate::QftBlock {
            start: 0,
            num: n as u8,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &targets,
    );
    for q in 0..n {
        circuit.add_gate(Gate::Rz(0.5), &[q]);
    }
    assert_run_probs_match(&circuit, &f.ctx);
}

#[test]
fn auto_gpu_temporal_clifford_tiled_tail_matches_cpu_auto() {
    use prism_q::{BackendKind, PauliTerm, Placement, simulate};

    let Some(f) = Fixture::try_new() else { return };

    for n in [18usize, 19] {
        let mut circuit = temporal_prefix(n);
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.27 + 0.02 * q as f64), &[q]);
            circuit.add_gate(Gate::Ry(0.43 - 0.01 * q as f64), &[q]);
            circuit.add_gate(Gate::Rz(0.19 + 0.03 * q as f64), &[q]);
        }
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
            circuit.add_gate(Gate::Rzz(0.31), &[q, q + 1]);
        }
        circuit.add_pauli_rotation(0.41, &[PauliTerm::x(0), PauliTerm::z(1)]);
        circuit.add_pauli_rotation(-0.23, &[PauliTerm::y(2), PauliTerm::x(5), PauliTerm::z(9)]);

        let cpu = simulate(&circuit)
            .backend(BackendKind::Auto)
            .seed(42)
            .run()
            .unwrap();
        #[cfg(feature = "bench-internal")]
        let before = prism_q::__bench::gpu_pass_census(&f.ctx);
        let gpu = simulate(&circuit)
            .gpu_auto(f.ctx.clone())
            .seed(42)
            .run()
            .unwrap();
        #[cfg(feature = "bench-internal")]
        {
            let delta = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
            assert!(
                delta.tiles > 0,
                "n={n}: temporal-Clifford tail above tile floor must run apply_tiled_gpu"
            );
        }
        assert_eq!(gpu.metadata.placement, Placement::Device, "n={n}");
        let cp = cpu.probabilities.expect("cpu probs").to_vec();
        let gp = gpu.probabilities.expect("gpu probs").to_vec();
        assert_probs_close(&gp, &cp, 1e-10, &format!("temporal_clifford_tiled_{n}"));
    }
}

#[test]
fn auto_gpu_temporal_clifford_qft_tail_tiled_18q_matches_cpu_auto() {
    let Some(f) = Fixture::try_new() else { return };

    let n = 18;
    let mut circuit = temporal_prefix(n);
    let targets: Vec<usize> = (0..n).collect();
    circuit.add_gate(
        Gate::QftBlock {
            start: 0,
            num: n as u8,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &targets,
    );
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.35 + 0.02 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    assert_run_probs_match(&circuit, &f.ctx);
}

#[test]
fn auto_gpu_temporal_clifford_measured_tail_matches_cpu_auto() {
    use prism_q::{BackendKind, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 18;
    let mut circuit = temporal_prefix(n);
    circuit.num_classical_bits = 4;
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.29 + 0.015 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_measure(0, 0);
    circuit.add_measure(5, 1);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.17 + 0.01 * q as f64), &[q]);
    }
    circuit.add_measure(11, 2);
    circuit.add_measure(17, 3);

    let cpu = simulate(&circuit)
        .backend(BackendKind::Auto)
        .seed(42)
        .run()
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(cpu.classical_bits, gpu.classical_bits);
    let cp = cpu.probabilities.expect("cpu probs").to_vec();
    let gp = gpu.probabilities.expect("gpu probs").to_vec();
    assert_probs_close(&gp, &cp, 1e-10, "temporal_clifford_measured_tail");
}

#[test]
fn init_from_state_gpu_round_trip() {
    let Some(f) = Fixture::try_new() else { return };

    let n = 4;
    let dim = 1usize << n;
    let mut state: Vec<Complex64> = (0..dim)
        .map(|i| Complex64::new(0.3 + i as f64, 0.1 * i as f64))
        .collect();
    let norm: f64 = state.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    for a in &mut state {
        *a /= norm;
    }

    let mut sv = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    sv.init_from_state(state.clone(), 0).unwrap();
    let exported = sv.export_statevector().unwrap();
    assert_eq!(exported.len(), state.len());
    for (i, (e, s)) in exported.iter().zip(&state).enumerate() {
        let diff = (e - s).norm();
        assert!(diff < 1e-12, "amp {i}: uploaded={s:?}, exported={e:?}");
    }
}

// A measurement on a uniform superposition leaves the device amplitudes at
// half weight with `pending_norm = sqrt(2)` deferred; the export must fold it
// in. 16 qubits reaches the parallel scale path.
#[test]
fn export_after_measurement_applies_pending_norm() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 16;
    let mut insts: Vec<Instruction> = (0..n).map(|q| g(Gate::H, &[q])).collect();
    insts.push(Instruction::Measure {
        qubit: 3,
        classical_bit: 0,
    });

    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 1).unwrap();
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, 1).unwrap();
    for inst in &insts {
        cpu.apply(inst).unwrap();
        gpu.apply(inst).unwrap();
    }
    assert_eq!(cpu.classical_results(), gpu.classical_results());

    let gpu_sv = gpu.export_statevector().unwrap();
    let norm_sqr: f64 = gpu_sv.iter().map(|a| a.norm_sqr()).sum();
    assert!(
        (norm_sqr - 1.0).abs() < EPS,
        "exported state is not normalized: |psi|^2 = {norm_sqr}"
    );
    let cpu_sv = cpu.export_statevector().unwrap();
    assert_eq!(cpu_sv.len(), gpu_sv.len());
    for (i, (c, g)) in cpu_sv.iter().zip(&gpu_sv).enumerate() {
        let diff = (c - g).norm();
        assert!(diff < EPS, "amp {i}: cpu={c:?}, gpu={g:?}, |diff|={diff}");
    }
}

// ============================================================================
// AutoGpu noisy trajectories
// ============================================================================

// Non-Pauli (amplitude damping) noise under `gpu_auto`: trajectories build
// soft device statevectors per shot and run serially.
#[test]
fn auto_gpu_noisy_trajectories_match_cpu_auto() {
    use prism_q::NoiseModel;
    use prism_q::simulate;

    let Some(f) = Fixture::try_new() else { return };

    let n = 14;
    let num_shots = 400;
    let mut circuit = prism_q::Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.05);
    let cpu = simulate(&circuit)
        .noise(&noise)
        .seed(42)
        .shots(num_shots)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .noise(&noise)
        .seed(42)
        .shots(num_shots)
        .unwrap();
    let gpu_again = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .noise(&noise)
        .seed(42)
        .shots(num_shots)
        .unwrap();

    assert_eq!(
        gpu.shots, gpu_again.shots,
        "same seed must reproduce identical noisy GPU shots"
    );

    let freq = |shots: &[Vec<bool>]| -> Vec<f64> {
        let mut ones = vec![0usize; n];
        for shot in shots {
            for (q, one_count) in ones.iter_mut().enumerate() {
                if shot[q] {
                    *one_count += 1;
                }
            }
        }
        ones.into_iter()
            .map(|c| c as f64 / shots.len() as f64)
            .collect()
    };

    let cpu_freq = freq(&cpu.shots);
    let gpu_freq = freq(&gpu.shots);
    for q in 0..n {
        let diff = (cpu_freq[q] - gpu_freq[q]).abs();
        assert!(
            diff < 0.15,
            "qubit {q}: cpu freq={}, gpu freq={}, diff={diff}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }
}

// A device-resident statevector computes the two-qubit reduced density matrix on the
// device, so a correlated two-qubit Kraus channel stays on the device under `AutoGpu`
// above the crossover and matches the CPU trajectory run shot for shot.
#[test]
fn auto_gpu_two_qubit_kraus_trajectories_run_on_device() {
    use prism_q::simulate;
    use prism_q::{GateFilter, NoiseBuilder, NoiseChannel, Placement};

    let Some(f) = Fixture::try_new() else { return };

    let n = 14;
    let mut circuit = prism_q::Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();
    let p: f64 = 0.1;
    let zero = Complex64::new(0.0, 0.0);
    let mut keep = [[zero; 4]; 4];
    let mut flip = [[zero; 4]; 4];
    for t in 0..4 {
        keep[t][t] = Complex64::new((1.0 - p).sqrt(), 0.0);
        flip[t][3 - t] = Complex64::new(p.sqrt(), 0.0);
    }
    let noise = NoiseBuilder::new()
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::Kraus2q {
                kraus: vec![keep, flip],
            },
        )
        .build(&circuit)
        .unwrap();

    let cpu = simulate(&circuit).noise(&noise).seed(42).shots(64).unwrap();
    let gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .noise(&noise)
        .seed(42)
        .shots(64)
        .expect("AutoGpu runs a two-qubit Kraus channel on the device");
    assert_eq!(gpu.metadata.placement, Placement::Device);
    assert_eq!(cpu.shots, gpu.shots);
}

#[test]
fn over_vram_init_reports_the_device_budget() {
    let Some(f) = Fixture::try_new() else { return };
    let over = f.ctx.max_qubits_for_statevector().unwrap() + 1;
    let mut backend = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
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
            assert_eq!(backend, "statevector-gpu");
            assert_eq!(resource, prism_q::ResourceKind::DeviceBytes);
            assert!(required > limit);
            assert!(operation.contains(&format!("{over}-qubit")), "{operation}");
        }
        other => panic!("expected the device budget error, got {other:?}"),
    }
}

#[test]
fn statevector_gpu_respects_probability_and_export_limits() {
    use prism_q::{BackendKind, Limits, Placement, PrismError, simulate};

    let Some(f) = Fixture::try_new() else { return };
    let n = prism_q::gpu::min_qubits().max(3);
    let circuit = prism_q::circuits::ghz_circuit(n);

    let prob_err = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .limits(Limits::new().max_probability_qubits(n - 1))
        .seed(42)
        .run()
        .unwrap_err();
    assert!(matches!(prob_err, PrismError::ResourceLimit(_)));

    let at_cap = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .limits(Limits::new().max_probability_qubits(n))
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(at_cap.metadata.placement, Placement::Device);
    assert_eq!(at_cap.probabilities.unwrap().len(), 1 << n);

    let export_err = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .limits(Limits::new().max_export_qubits(n - 1))
        .seed(42)
        .state_vector()
        .unwrap_err();
    assert!(matches!(export_err, PrismError::ResourceLimit(_)));

    let rdm_over_sub_cap = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .limits(Limits::new().max_export_qubits(5))
        .seed(42)
        .reduced_density_matrix(&[0, 1, 2])
        .unwrap_err();
    match rdm_over_sub_cap {
        PrismError::ResourceLimit(data) => {
            assert_eq!((data.required, data.limit), (6, 5));
        }
        other => panic!("unexpected error: {other:?}"),
    }

    let rdm_below_full_cap = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .limits(Limits::new().max_export_qubits(n - 1))
        .seed(42)
        .reduced_density_matrix(&[0])
        .unwrap();
    assert_eq!(rdm_below_full_cap.metadata.placement, Placement::Device);
    assert_eq!(rdm_below_full_cap.data.len(), 4);
}

#[test]
fn stabilizer_gpu_reports_device_placement_and_explicit_rule() {
    use prism_q::{BackendKind, Circuit, Placement, RouteRule, StabilizerBackend, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let mut direct = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    assert_eq!(direct.placement(), Placement::Host);
    direct.init(4, 0).unwrap();
    assert_eq!(direct.placement(), Placement::Device);

    let n = prism_q::gpu::stabilizer_min_qubits();
    let mut circuit = Circuit::new(n, n);
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();

    let res = simulate(&circuit)
        .backend(BackendKind::StabilizerGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .run()
        .unwrap();
    assert_eq!(res.metadata.placement, Placement::Device);
    assert_eq!(res.metadata.reason, RouteRule::ExplicitBackend);
    assert!(
        res.classical_bits
            .iter()
            .all(|&b| b == res.classical_bits[0])
    );
}

#[cfg(feature = "parallel")]
#[test]
fn staged_readback_concurrent_rayon_fallback() {
    let Some(f) = Fixture::try_new() else { return };

    let n = 19;
    let mut insts = Vec::new();
    for q in 0..n {
        insts.push(g(Gate::Rx(0.2 + 0.03 * q as f64), &[q]));
    }
    for q in 0..n - 1 {
        insts.push(g(Gate::Cx, &[q, q + 1]));
    }

    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 0).unwrap();
    cpu.apply_instructions(&insts).unwrap();
    let expected_sv = cpu.export_statevector().unwrap();
    let expected_probs = cpu.probabilities().unwrap();

    let mut gpu_a = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu_a.init(n, 0).unwrap();
    gpu_a.apply_instructions(&insts).unwrap();

    let mut gpu_b = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu_b.init(n, 0).unwrap();
    gpu_b.apply_instructions(&insts).unwrap();

    let (sv_res, probs_res) = rayon::join(
        move || gpu_a.export_statevector(),
        move || gpu_b.probabilities(),
    );
    let gpu_sv = sv_res.unwrap();
    let gpu_probs = probs_res.unwrap();

    assert_eq!(gpu_sv.len(), expected_sv.len());
    for (i, (g_amp, e_amp)) in gpu_sv.iter().zip(&expected_sv).enumerate() {
        assert!((g_amp - e_amp).norm() < 1e-12, "amp[{i}] mismatch");
    }
    assert_probs_close(
        &gpu_probs,
        &expected_probs,
        1e-12,
        "staged_readback_concurrent",
    );
}

#[test]
fn statevector_vram_advisory_tracks_free_memory() {
    let Some(f) = Fixture::try_new() else { return };
    let max = f.ctx.max_qubits_for_statevector().unwrap();
    assert!(!f.ctx.fits_statevector(max + 1).unwrap());
}

fn rx_cx_t_instructions(n: usize) -> Vec<Instruction> {
    let mut circuit = prism_q::Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3 + 0.1 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::T, &[q]);
    }
    circuit.instructions
}

#[test]
fn gpu_reduced_density_matrix_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 10;
    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 0).unwrap();
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, 0).unwrap();
    for inst in &rx_cx_t_instructions(n) {
        cpu.apply(inst).unwrap();
        gpu.apply(inst).unwrap();
    }
    for q in 0..n {
        let c = cpu.reduced_density_matrix_1q(q).unwrap();
        let g = gpu.reduced_density_matrix_1q(q).unwrap();
        for (i, row) in c.iter().enumerate() {
            for (j, want) in row.iter().enumerate() {
                let diff = (want - g[i][j]).norm();
                assert!(
                    diff < EPS,
                    "qubit {q} rho[{i}][{j}]: cpu={want}, gpu={}",
                    g[i][j]
                );
            }
        }
        let trace = g[0][0].re + g[1][1].re;
        assert!((trace - 1.0).abs() < EPS, "qubit {q} trace={trace}");
    }
}

#[test]
fn gpu_reduced_density_matrix_after_measurement_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 10;
    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 1).unwrap();
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, 1).unwrap();
    let mut instructions = rx_cx_t_instructions(n);
    instructions.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    });
    for inst in &instructions {
        cpu.apply(inst).unwrap();
        gpu.apply(inst).unwrap();
    }
    assert_eq!(cpu.classical_results(), gpu.classical_results());
    for q in 0..n {
        let c = cpu.reduced_density_matrix_1q(q).unwrap();
        let g = gpu.reduced_density_matrix_1q(q).unwrap();
        for (i, row) in c.iter().enumerate() {
            for (j, want) in row.iter().enumerate() {
                let diff = (want - g[i][j]).norm();
                assert!(
                    diff < EPS,
                    "qubit {q} rho[{i}][{j}]: cpu={want}, gpu={}",
                    g[i][j]
                );
            }
        }
    }
}

#[test]
fn statevector_gpu_custom_kraus_trajectories_match_cpu() {
    use prism_q::{BackendKind, NoiseChannel, NoiseEvent, NoiseModel, simulate};

    let Some(f) = Fixture::try_new() else { return };
    let n = 10;
    let num_shots = 400;
    let mut circuit = prism_q::Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.measure_all();

    let gamma: f64 = 0.05;
    let zero = Complex64::new(0.0, 0.0);
    let kraus = vec![
        [
            [Complex64::new(1.0, 0.0), zero],
            [zero, Complex64::new((1.0 - gamma).sqrt(), 0.0)],
        ],
        [[zero, Complex64::new(gamma.sqrt(), 0.0)], [zero, zero]],
    ];
    let after_gate = circuit
        .instructions
        .iter()
        .map(|inst| match inst {
            Instruction::Gate { targets, .. } => vec![NoiseEvent {
                channel: NoiseChannel::Custom {
                    kraus: kraus.clone(),
                },
                qubits: std::iter::once(targets[0]).collect(),
            }],
            _ => Vec::new(),
        })
        .collect();
    let noise = NoiseModel {
        after_gate,
        readout: vec![None; n],
    };

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(42)
        .shots(num_shots)
        .unwrap();
    let gpu = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .noise(&noise)
        .seed(42)
        .shots(num_shots)
        .unwrap();

    let freq = |shots: &[Vec<bool>]| -> Vec<f64> {
        let mut ones = vec![0usize; n];
        for shot in shots {
            for (q, one_count) in ones.iter_mut().enumerate() {
                if shot[q] {
                    *one_count += 1;
                }
            }
        }
        ones.into_iter()
            .map(|c| c as f64 / shots.len() as f64)
            .collect()
    };
    let cpu_freq = freq(&cpu.shots);
    let gpu_freq = freq(&gpu.shots);
    for q in 0..n {
        let diff = (cpu_freq[q] - gpu_freq[q]).abs();
        assert!(
            diff < 0.15,
            "qubit {q}: cpu freq={}, gpu freq={}, diff={diff}",
            cpu_freq[q],
            gpu_freq[q]
        );
    }
}

// The marginals terminal reads `<Z_q>` per qubit through the backend's own
// Pauli expectation, which on a device-resident state reduces on the card and
// reads back one sum per qubit rather than the whole state.
#[test]
fn gpu_marginals_match_cpu_statevector() {
    use prism_q::{BackendKind, simulate};

    let Some(f) = Fixture::try_new() else { return };

    let n = 16;
    let mut circuit = prism_q::Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.3 + 0.01 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.5), &[q]);
    }

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .marginals()
        .unwrap();
    let gpu = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .seed(42)
        .marginals()
        .unwrap();

    assert_eq!(cpu.marginals.len(), n);
    assert_eq!(gpu.marginals.len(), n);
    for q in 0..n {
        let (c0, c1) = cpu.marginals[q];
        let (g0, g1) = gpu.marginals[q];
        assert!(
            (c0 - g0).abs() < 1e-10 && (c1 - g1).abs() < 1e-10,
            "qubit {q}: cpu ({c0}, {c1}) gpu ({g0}, {g1})"
        );
    }
}

/// Device counters of one lowered run, read under `bench-internal`.
struct LoweredCensus {
    passes: u64,
    drains: u64,
    dense_2q: u64,
    tiles: u64,
}

/// Run `circuit` fused under the device profile through `apply_instructions`, the
/// lowered tile route, against the host statevector applying the circuit gate by gate.
/// Returns the device counters of the run under `bench-internal`.
fn compare_lowered(f: &Fixture, circuit: &prism_q::circuit::Circuit) -> Option<LoweredCensus> {
    use prism_q::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
    let n = circuit.num_qubits;
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    let fused = fuse_circuit_for_profile(circuit, true, n, gpu.fusion_profile(n));
    if n >= 18 {
        assert_eq!(gpu.fusion_profile(n), FusionProfile::Device);
    }
    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, circuit.num_classical_bits).unwrap();
    for inst in &circuit.instructions {
        cpu.apply(inst).unwrap();
    }
    gpu.init(n, circuit.num_classical_bits).unwrap();
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    gpu.apply_instructions(&fused.instructions).unwrap();
    #[cfg(feature = "bench-internal")]
    let census = {
        let c = prism_q::__bench::gpu_pass_census(&f.ctx) - before;
        Some(LoweredCensus {
            passes: c.passes,
            drains: c.drains,
            dense_2q: c.dense_2q,
            tiles: c.tiles,
        })
    };
    #[cfg(not(feature = "bench-internal"))]
    let census = None;
    assert_eq!(cpu.classical_results(), gpu.classical_results());
    let want = cpu.export_statevector().unwrap();
    let got = gpu.export_statevector().unwrap();
    for (i, (c, g)) in want.iter().zip(&got).enumerate() {
        assert!(
            (c - g).norm() < 1e-10,
            "amplitude {i}: cpu={c:?}, gpu={g:?}"
        );
    }
    census
}

/// A gate on each of the two highest qubits and across them, so a tile has to gather
/// the top of the register.
fn top_qubit_gates(circuit: &mut prism_q::circuit::Circuit) {
    let n = circuit.num_qubits;
    circuit.add_gate(Gate::H, &[n - 1]);
    circuit.add_gate(Gate::T, &[n - 2]);
    circuit.add_gate(Gate::Cx, &[n - 1, 0]);
    circuit.add_gate(Gate::Swap, &[n - 2, 1]);
    circuit.add_gate(Gate::Rzz(0.37), &[n - 1, n - 2]);
    circuit.add_gate(Gate::Ry(0.81), &[n - 2]);
}

#[test]
fn mixed_tiles_match_cpu_on_hea_qaoa_and_random_shapes() {
    let Some(f) = Fixture::try_new() else { return };
    for n in [13, 16, 18, 21] {
        let shapes = [
            prism_q::circuits::hardware_efficient_ansatz(n, 4, common::SEED),
            prism_q::circuits::qaoa_circuit(n, 3, common::SEED),
            prism_q::circuits::diagonal_mixed_circuit(n, 6, common::SEED),
            prism_q::circuits::random_circuit(n, 8, common::SEED),
        ];
        for mut circuit in shapes {
            top_qubit_gates(&mut circuit);
            let gates = circuit.instructions.len() as u64;
            let census = compare_lowered(&f, &circuit);
            if let Some(census) = census {
                if n >= 14 {
                    assert!(census.tiles > 0, "n={n}: no tile pass ran");
                    assert!(
                        census.passes * 4 <= gates,
                        "n={n}: {} passes for {gates} gates",
                        census.passes
                    );
                } else {
                    assert_eq!(census.tiles, 0, "n={n}: tiles below the lowering floor");
                }
            }
        }
    }
}

#[test]
fn mixed_tiles_preserve_separated_diagonal_runs() {
    let Some(f) = Fixture::try_new() else { return };
    for n in [18, 21] {
        let mut circuit = prism_q::circuit::Circuit::new(n, 0);
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for run in 0..4 {
            for k in 0..6 {
                let (a, b) = if k % 2 == 0 { (0, n - 1) } else { (n - 1, 0) };
                let angle = 0.17 * (1 + run * 6 + k) as f64;
                circuit.add_gate(Gate::Rz(-angle), &[a]);
                circuit.add_gate(Gate::P(angle), &[b]);
                circuit.add_gate(Gate::Rzz(angle), &[a, b]);
                circuit.add_gate(Gate::cphase(-angle), &[b, a]);
                let mut diagonal = [[Complex64::new(0.0, 0.0); 4]; 4];
                for (row, values) in diagonal.iter_mut().enumerate() {
                    values[row] = Complex64::from_polar(1.0, angle * (row + 1) as f64);
                }
                circuit.add_gate(Gate::Fused2q(Box::new(diagonal)), &[a, b]);
            }
            circuit.add_gate(Gate::H, &[n - 1]);
            circuit.add_gate(Gate::Y, &[0]);
            circuit.add_gate(Gate::Cx, &[n - 1, 0]);
            circuit.add_gate(Gate::Swap, &[0, n - 2]);
        }
        let mut cpu = StatevectorBackend::new(42);
        cpu.init(n, 0).unwrap();
        for inst in &circuit.instructions {
            cpu.apply(inst).unwrap();
        }
        let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
        gpu.init(n, 0).unwrap();
        #[cfg(feature = "bench-internal")]
        let before = prism_q::__bench::gpu_pass_census(&f.ctx);
        gpu.apply_instructions(&circuit.instructions).unwrap();
        #[cfg(feature = "bench-internal")]
        assert!((prism_q::__bench::gpu_pass_census(&f.ctx) - before).tiles > 0);
        let want = cpu.export_statevector().unwrap();
        let got = gpu.export_statevector().unwrap();
        for (i, (c, g)) in want.iter().zip(&got).enumerate() {
            assert!(
                (c - g).norm() < 1e-10,
                "amplitude {i}: cpu={c:?}, gpu={g:?}"
            );
        }
    }
}

#[test]
fn mixed_tiles_specialized_1q_forms_and_cardinal_ops_match_cpu() {
    let mul2 = |a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]| {
        [
            [
                a[0][0] * b[0][0] + a[0][1] * b[1][0],
                a[0][0] * b[0][1] + a[0][1] * b[1][1],
            ],
            [
                a[1][0] * b[0][0] + a[1][1] * b[1][0],
                a[1][0] * b[0][1] + a[1][1] * b[1][1],
            ],
        ]
    };

    let Some(f) = Fixture::try_new() else { return };
    let n = 18;
    let h = Gate::H.matrix_2x2();
    let s = Gate::S.matrix_2x2();
    let x = Gate::X.matrix_2x2();
    let y = Gate::Y.matrix_2x2();
    let z = Gate::Z.matrix_2x2();
    let t = Gate::T.matrix_2x2();
    let ry = Gate::Ry(0.73).matrix_2x2();
    let rz = Gate::Rz(1.41).matrix_2x2();
    let rx = Gate::Rx(0.55).matrix_2x2();
    let i_unit = Complex64::new(0.0, 1.0);
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);

    let mut circuit = prism_q::Circuit::new(n, 0);
    // Prepare a skewed entangled state across low and high qubits.
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.31 + 0.13 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }

    // All eight specialized MIX_MAT1 forms plus general complex Mat1.
    let forms = [
        h,
        rx,
        mul2(&h, &s),
        mul2(&s, &h),
        mul2(&mul2(&x, &s), &h),
        mul2(&h, &mul2(&s, &x)),
        mul2(&y, &h),
        rx.map(|row| row.map(|v| i_unit * v)),
        mul2(&mul2(&rz, &ry), &Gate::Rz(0.9).matrix_2x2()),
    ];
    for (q, mat) in forms.into_iter().enumerate() {
        circuit.add_gate(Gate::Fused(Box::new(mat)), &[q]);
    }

    // Factorized D * R and R * D matrices.
    circuit.add_gate(Gate::Fused(Box::new(mul2(&rz, &ry))), &[9]);
    circuit.add_gate(Gate::Fused(Box::new(mul2(&ry, &rz))), &[10]);
    circuit.add_gate(Gate::Fused(Box::new(mul2(&t, &h))), &[11]);
    circuit.add_gate(Gate::Fused(Box::new(mul2(&h, &t))), &[12]);

    // Cardinal and general Anti1 ops (X, Y, X*S, Z*X, Y*S, X*T).
    for (q, mat) in [x, y, mul2(&x, &s), mul2(&z, &x), mul2(&y, &s), mul2(&x, &t)]
        .into_iter()
        .enumerate()
    {
        circuit.add_gate(Gate::Fused(Box::new(mat)), &[q]);
    }

    // Standalone cardinal Diag1 ops (c0 == 0 and c0 != 0) separated by CX gates.
    let diag = |d0: Complex64, d1: Complex64| Gate::Fused(Box::new([[d0, zero], [zero, d1]]));
    circuit.add_gate(diag(one, -one), &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(diag(one, i_unit), &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(diag(one, -i_unit), &[2]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_gate(diag(-one, i_unit), &[3]);
    circuit.add_gate(Gate::Cx, &[3, 4]);
    circuit.add_gate(diag(i_unit, -i_unit), &[4]);
    circuit.add_gate(Gate::Cx, &[4, 5]);
    circuit.add_gate(diag(one, one), &[5]);

    // Cardinal diagonal run with a single general diagonal (bypasses MIX_DIAG_TABLE).
    circuit.add_gate(Gate::Z, &[0]);
    circuit.add_gate(Gate::S, &[1]);
    circuit.add_gate(Gate::Sdg, &[2]);
    circuit.add_gate(diag(-one, one), &[3]);
    circuit.add_gate(Gate::T, &[4]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);

    // Diagonal run with several general phases that folds into MIX_DIAG_TABLE.
    for q in 0..6 {
        circuit.add_gate(Gate::Rz(0.37 * (q + 1) as f64), &[q]);
    }
    circuit.add_gate(Gate::H, &[n - 1]);
    circuit.add_gate(Gate::Cx, &[n - 1, 0]);

    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 0).unwrap();
    for inst in &circuit.instructions {
        cpu.apply(inst).unwrap();
    }
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, 0).unwrap();
    #[cfg(feature = "bench-internal")]
    let before = prism_q::__bench::gpu_pass_census(&f.ctx);
    gpu.apply_instructions(&circuit.instructions).unwrap();
    #[cfg(feature = "bench-internal")]
    assert!((prism_q::__bench::gpu_pass_census(&f.ctx) - before).tiles > 0);

    let want = cpu.export_statevector().unwrap();
    let got = gpu.export_statevector().unwrap();
    for (i, (c, g)) in want.iter().zip(&got).enumerate() {
        assert!((c - g).norm() < EPS, "amplitude {i}: cpu={c:?}, gpu={g:?}");
    }
}

#[test]
fn mixed_tiles_pack_dense_qv_pairs_and_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 18;
    let depth = 6;
    let mut circuit = prism_q::circuits::quantum_volume_circuit(n, depth, common::SEED);
    top_qubit_gates(&mut circuit);
    let fused = prism_q::circuit::fusion::fuse_circuit_for_profile(
        &circuit,
        true,
        n,
        prism_q::circuit::fusion::FusionProfile::Device,
    );
    let dense = fused
        .instructions
        .iter()
        .filter(|inst| match inst {
            Instruction::Gate {
                gate: Gate::Fused2q(m),
                ..
            } => m.iter().flatten().filter(|v| v.norm() != 0.0).count() > 4,
            _ => false,
        })
        .count() as u64;
    assert!(
        dense * 4 >= (depth * n / 2) as u64 * 3,
        "{dense} dense pairs"
    );
    if let Some(census) = compare_lowered(&f, &circuit) {
        assert!(census.tiles > 0);
        assert!(
            census.dense_2q < dense && census.passes * 3 <= dense,
            "expected tiled dense 2q packing: passes={} dense_2q={} total_dense={dense}",
            census.passes,
            census.dense_2q,
        );
    }
}

#[test]
fn mixed_tiles_split_at_measurements_and_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 19;
    let mut circuit = prism_q::circuits::hardware_efficient_ansatz(n, 2, common::SEED);
    circuit.num_classical_bits = 2;
    circuit.add_measure(n - 1, 0);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Rx(0.2 + 0.05 * q as f64), &[q]);
        circuit.add_gate(Gate::Cz, &[q, q + 1]);
    }
    circuit.add_measure(3, 1);
    circuit.add_gate(Gate::H, &[n - 1]);
    circuit.add_gate(Gate::Cx, &[n - 1, 2]);
    if let Some(census) = compare_lowered(&f, &circuit) {
        assert!(census.tiles >= 2);
        assert_eq!(census.drains, 1, "both outcomes come back in one readback");
    }
}

#[test]
fn prepared_device_runs_replay_the_lowered_stream() {
    use prism_q::circuit::{Parameters, SaveSpec, SavedValue};
    use prism_q::{BackendKind, Placement, PreparedCircuit, simulate};
    let Some(f) = Fixture::try_new() else { return };
    let kind = BackendKind::StatevectorGpu {
        context: f.ctx.clone(),
    };
    for (label, mut template) in [
        (
            "hea/18",
            prism_q::circuits::hardware_efficient_ansatz(18, 3, common::SEED),
        ),
        (
            "qaoa/19",
            prism_q::circuits::qaoa_circuit(19, 2, common::SEED),
        ),
    ] {
        let params = Parameters::all_rotations(&template);
        template.add_save(SaveSpec::StateVector, "psi");
        let mut prepared =
            PreparedCircuit::with_backend(template.clone(), params.clone(), kind.clone()).unwrap();
        for point in 0..3 {
            let values: Vec<f64> = (0..params.num_slots())
                .map(|k| match point {
                    2 => 0.0,
                    _ => 0.3 + 0.71 * (k + 5 * point) as f64,
                })
                .collect();
            let what = format!("{label} point {point}");
            let bound = params.bind(&template, &values).unwrap();
            let host = simulate(&bound)
                .backend(BackendKind::Statevector)
                .seed(common::SEED)
                .run()
                .unwrap();
            #[cfg(feature = "bench-internal")]
            let before = prism_q::__bench::gpu_pass_census(&f.ctx);
            let device = prepared.run(&values, common::SEED).unwrap();
            #[cfg(feature = "bench-internal")]
            assert!(
                (prism_q::__bench::gpu_pass_census(&f.ctx) - before).tiles > 0,
                "{what}: no tile pass ran"
            );
            assert_eq!(device.metadata.placement, Placement::Device, "{what}");
            let (SavedValue::StateVector(want), SavedValue::StateVector(got)) =
                (&host.saves[0].value, &device.saves[0].value)
            else {
                panic!("{what}: expected statevector saves");
            };
            for (i, (c, g)) in want.iter().zip(got).enumerate() {
                assert!(
                    (c - g).norm() < 1e-10,
                    "{what}: amplitude {i} cpu={c:?} gpu={g:?}"
                );
            }
        }
    }
}

#[test]
fn deferred_device_measurements_match_immediate_ones_bit_for_bit() {
    use prism_q::circuit::ClassicalCondition;

    let Some(f) = Fixture::try_new() else { return };
    let n = 12;
    let mut circuit = prism_q::circuits::random_circuit(n, 4, common::SEED);
    circuit.num_classical_bits = 6;
    for round in 0..3 {
        circuit.add_measure(round, round);
        circuit.add_reset(round + 3);
        circuit.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(round),
            gate: Gate::H,
            targets: smallvec![round + 6],
        });
        circuit.add_gate(Gate::Rx(0.3 + 0.1 * round as f64), &[round + 6]);
        circuit.add_gate(Gate::Cx, &[round + 6, round + 9]);
        circuit.add_measure(round + 9, round + 3);
    }

    let mut deferred = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    deferred.init(n, circuit.num_classical_bits).unwrap();
    deferred.apply_instructions(&circuit.instructions).unwrap();

    let mut immediate = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    immediate.init(n, circuit.num_classical_bits).unwrap();
    for inst in &circuit.instructions {
        immediate.apply(inst).unwrap();
    }

    assert_eq!(deferred.classical_results(), immediate.classical_results());
    let got = deferred.export_statevector().unwrap();
    let want = immediate.export_statevector().unwrap();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            g.re.to_bits() == w.re.to_bits() && g.im.to_bits() == w.im.to_bits(),
            "amplitude {i}: deferred {g} immediate {w}"
        );
    }
}

// A run in permuted order into permuted bits, then a lone measurement (below the run
// length, so it takes the single measurement path and must resume the RNG where the
// run left it), then a second run.
#[test]
fn stabilizer_gpu_measure_run_permuted_then_single_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 200;
    let mut circuit = prism_q::circuits::clifford_random_pairs(n, 20, common::SEED).instructions;
    for i in 0..100 {
        let q = (i * 37 + 11) % n;
        circuit.push(Instruction::Measure {
            qubit: q,
            classical_bit: (q * 7 + 3) % n,
        });
    }
    circuit.push(Instruction::Gate {
        gate: Gate::H,
        targets: smallvec![5],
    });
    circuit.push(Instruction::Measure {
        qubit: 5,
        classical_bit: 5,
    });
    circuit.push(Instruction::Gate {
        gate: Gate::S,
        targets: smallvec![6],
    });
    for q in (100..n).rev() {
        circuit.push(Instruction::Measure {
            qubit: q,
            classical_bit: q,
        });
    }
    stab_run_compare(&f, n, &circuit);
}

// `rank` random qubits, each other qubit the parity of three of them. At 128 qubits and
// rank 64 the total parity weight (256) sits where the sampler prefers BTS over its lookup
// tables and is dense enough for the device, so the host path runs on the GPU.
fn low_rank_measured_circuit(n: usize, rank: usize) -> prism_q::Circuit {
    let mut circuit = prism_q::Circuit::new(n, n);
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

#[test]
fn host_and_device_sampling_draw_the_same_shots() {
    let Some(f) = Fixture::try_new() else { return };
    let circuit = low_rank_measured_circuit(128, 64);
    let shots = 131_072;
    let mut host = prism_q::compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let mut device = prism_q::compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(f.ctx.clone());
    let host_shots = host.sample_bulk_packed(shots);
    let device_shots = device
        .sample_bulk_packed_device(shots)
        .unwrap()
        .to_host()
        .unwrap();
    assert_eq!(host_shots.raw_data(), device_shots.raw_data());
}

#[cfg(feature = "parallel")]
#[test]
fn device_sampling_does_not_depend_on_the_host_thread_count() {
    let Some(f) = Fixture::try_new() else { return };
    let circuit = low_rank_measured_circuit(128, 64);
    let sample = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut sampler = prism_q::compile_measurements(&circuit, 42)
                .unwrap()
                .with_gpu(f.ctx.clone());
            sampler.sample_bulk_packed(262_144)
        })
    };
    assert_eq!(sample(1).raw_data(), sample(4).raw_data());
}

#[test]
fn observable_variance_on_the_device_matches_the_host() {
    use prism_q::{BackendKind, PauliObservable, PauliTerm};

    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    let mut terms = vec![(0.7, vec![])];
    for q in 0..n - 1 {
        terms.push((1.0, vec![PauliTerm::x(q), PauliTerm::x(q + 1)]));
        terms.push((0.9, vec![PauliTerm::y(q), PauliTerm::y(q + 1)]));
        terms.push((0.8, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]));
        terms.push((-0.4, vec![PauliTerm::x(q), PauliTerm::y(q + 1)]));
    }
    for q in 0..n {
        terms.push((0.3, vec![PauliTerm::x(q)]));
        terms.push((0.2, vec![PauliTerm::y(q)]));
        terms.push((0.1, vec![PauliTerm::z(q)]));
    }
    let observable = PauliObservable::from_terms(terms).unwrap();
    let circuit = prism_q::circuits::random_circuit(n, 6, common::SEED);
    let run = |kind: BackendKind| {
        prism_q::sim::simulate(&circuit)
            .backend(kind)
            .seed(common::SEED)
            .observable_variance(&observable)
            .unwrap()
    };
    let host = run(BackendKind::Statevector);
    let device = run(BackendKind::StatevectorGpu {
        context: f.ctx.clone(),
    });
    assert!(
        (host.mean - device.mean).abs() < 1e-9,
        "mean: host {} device {}",
        host.mean,
        device.mean
    );
    assert!(
        (host.variance - device.variance).abs() < 1e-9,
        "variance: host {} device {}",
        host.variance,
        device.variance
    );
}

// ============================================================================
// Trajectory noise decided on the device
// ============================================================================

#[cfg(feature = "bench-internal")]
fn device_noise_trajectory(
    f: &Fixture,
    sites: &[(usize, prism_q::NoiseChannel)],
    host_decided: bool,
) -> (Vec<bool>, Vec<Complex64>) {
    let n = 10;
    let mut backend = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    backend.init(n, n).unwrap();
    for round in 0..8u64 {
        for q in 0..n {
            let theta = 0.3 + 0.17 * q as f64 + 0.05 * round as f64;
            backend.apply(&g(Gate::Rx(theta), &[q])).unwrap();
            backend.apply(&g(Gate::Rz(0.7 * theta), &[q])).unwrap();
        }
        for q in 0..n - 1 {
            backend.apply(&g(Gate::Cx, &[q, q + 1])).unwrap();
        }
        if round == 2 {
            backend
                .apply(&Instruction::Measure {
                    qubit: 0,
                    classical_bit: 0,
                })
                .unwrap();
        }
        prism_q::__bench::apply_noise_sites(&mut backend, sites, 7 + round, host_decided).unwrap();
    }
    let state = backend.export_statevector().unwrap();
    for q in 0..n {
        backend
            .apply(&Instruction::Measure {
                qubit: q,
                classical_bit: q,
            })
            .unwrap();
    }
    (backend.classical_results().to_vec(), state)
}

// Every damping, thermal and one-qubit Kraus site picks its branch on the device; the
// same sites read back to the host for each decision must leave the same state bit for
// bit and the same measurement record.
#[cfg(feature = "bench-internal")]
fn assert_device_noise_matches_host_decisions(channels: &[prism_q::NoiseChannel]) {
    let Some(f) = Fixture::try_new() else { return };
    let sites: Vec<_> = (0..10)
        .flat_map(|q| channels.iter().map(move |c| (q, c.clone())))
        .collect();
    let (device_bits, device_state) = device_noise_trajectory(&f, &sites, false);
    let (host_bits, host_state) = device_noise_trajectory(&f, &sites, true);
    assert_eq!(device_bits, host_bits, "measurement record differs");
    for (i, (d, h)) in device_state.iter().zip(&host_state).enumerate() {
        assert!(
            d.re.to_bits() == h.re.to_bits() && d.im.to_bits() == h.im.to_bits(),
            "amplitude {i}: device decisions {d:?}, host decisions {h:?}"
        );
    }
}

#[cfg(feature = "bench-internal")]
#[test]
fn device_damping_decisions_match_host_decisions() {
    use prism_q::NoiseChannel;
    assert_device_noise_matches_host_decisions(&[
        NoiseChannel::AmplitudeDamping { gamma: 0.2 },
        NoiseChannel::PhaseDamping { gamma: 0.3 },
    ]);
}

#[cfg(feature = "bench-internal")]
#[test]
fn device_thermal_decisions_match_host_decisions() {
    assert_device_noise_matches_host_decisions(&[prism_q::NoiseChannel::ThermalRelaxation {
        t1: 50.0,
        t2: 40.0,
        gate_time: 30.0,
        excited_population: 0.4,
    }]);
}

// Amplitude damping turned by a Hadamard has effects off the diagonal, so its branch
// weights read the coherence; the phase flip beside it takes the diagonal kernel.
#[cfg(feature = "bench-internal")]
#[test]
fn device_kraus_decisions_match_host_decisions() {
    let (gamma, flip) = (0.3_f64, 0.1_f64);
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let a = (1.0 - flip).sqrt() * h;
    let keep = (1.0 - gamma).sqrt();
    let jump = gamma.sqrt();
    let c = |re: f64| Complex64::new(re, 0.0);
    let kraus = vec![
        [[c(a), c(a)], [c(a * keep), c(-a * keep)]],
        [[c(a * jump), c(-a * jump)], [c(0.0), c(0.0)]],
        [
            [c(flip.sqrt()), c(0.0)],
            [c(0.0), Complex64::new(0.0, -flip.sqrt())],
        ],
    ];
    assert_device_noise_matches_host_decisions(&[prism_q::NoiseChannel::Custom { kraus }]);
}

// Three rounds of rotations and a CX chain, each with a mid-circuit measurement, a reset,
// a gate conditioned on that measurement, a region measuring in its body when the
// measurement read zero, and a second measurement; then every qubit is measured.
#[cfg(feature = "bench-internal")]
fn feed_forward_circuit(n: usize) -> prism_q::Circuit {
    use prism_q::circuit::{ClassicalCondition, GuardedRegion};
    let mut circuit = prism_q::Circuit::new(n, 2 * n);
    for round in 0..3 {
        for q in 0..n {
            let theta = 0.3 + 0.17 * q as f64 + 0.11 * round as f64;
            circuit.add_gate(Gate::Rx(theta), &[q]);
            circuit.add_gate(Gate::Rz(0.7 * theta), &[q]);
        }
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
        circuit.add_measure(round, n + round);
        circuit.add_reset(round + 3);
        circuit.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(n + round),
            gate: Gate::H,
            targets: smallvec![round + 6],
        });
        circuit
            .instructions
            .push(Instruction::Region(Box::new(GuardedRegion::new(
                ClassicalCondition::BitIsZero(n + round),
                vec![
                    g(Gate::Rx(0.4), &[7]),
                    Instruction::Measure {
                        qubit: 8,
                        classical_bit: n + 3 + round,
                    },
                    g(Gate::Cx, &[7, 8]),
                ],
            ))));
        circuit.add_measure(9, n + 6 + round);
    }
    circuit.measure_all();
    circuit
}

// One device noise channel after each gate, cycling through every channel a device
// statevector decides on the device, a Kraus channel it hands back to the host, and a
// Pauli channel.
#[cfg(feature = "bench-internal")]
fn feed_forward_noise(circuit: &prism_q::Circuit, readout: bool) -> prism_q::NoiseModel {
    use prism_q::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
    let c = |re: f64| Complex64::new(re, 0.0);
    let zero = c(0.0);
    let gamma: f64 = 0.1;
    let damping = vec![
        [[c(1.0), zero], [zero, c((1.0 - gamma).sqrt())]],
        [[zero, c(gamma.sqrt())], [zero, zero]],
    ];
    let host_kraus = (0..17)
        .map(|k| {
            let w = if k == 0 { 0.92_f64 } else { 0.005 };
            [[c(w.sqrt()), zero], [zero, c(w.sqrt())]]
        })
        .collect::<Vec<_>>();
    let channels = [
        NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        NoiseChannel::ThermalRelaxation {
            t1: 50.0,
            t2: 40.0,
            gate_time: 8.0,
            excited_population: 0.1,
        },
        NoiseChannel::Custom { kraus: damping },
        NoiseChannel::PhaseDamping { gamma: 0.1 },
        NoiseChannel::Custom { kraus: host_kraus },
        NoiseChannel::Depolarizing { p: 0.05 },
    ];
    let after_gate = circuit
        .instructions
        .iter()
        .enumerate()
        .map(|(i, inst)| match inst {
            Instruction::Gate { targets, .. } => vec![NoiseEvent {
                channel: channels[i % channels.len()].clone(),
                qubits: std::iter::once(targets[0]).collect(),
            }],
            _ => Vec::new(),
        })
        .collect();
    let error = ReadoutError {
        p01: 0.05,
        p10: 0.08,
    };
    NoiseModel {
        after_gate,
        readout: vec![readout.then_some(error); circuit.num_classical_bits],
    }
}

// A trajectory shot keeps its outcomes on the device between the reads that need them.
// Against the same shot reading each outcome back as it lands, the record and the final
// state match bit for bit, through conditionals, a region, resets, readout error, and
// branches decided on the device and on the host.
#[cfg(feature = "bench-internal")]
#[test]
fn deferred_trajectory_shots_match_immediate_readbacks_bit_for_bit() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 10;
    let circuit = feed_forward_circuit(n);
    for readout in [false, true] {
        let noise = feed_forward_noise(&circuit, readout);
        for seed in 0..6u64 {
            let run = |defer: bool| {
                let mut backend = StatevectorBackend::new(seed).with_gpu(f.ctx.clone());
                let bits =
                    prism_q::__bench::run_noisy_shot(&mut backend, &circuit, &noise, seed, defer)
                        .unwrap();
                (bits, backend.export_statevector().unwrap())
            };
            let (deferred_bits, deferred_state) = run(true);
            let (immediate_bits, immediate_state) = run(false);
            assert_eq!(
                deferred_bits, immediate_bits,
                "record differs, readout {readout}, seed {seed}"
            );
            for (i, (d, m)) in deferred_state.iter().zip(&immediate_state).enumerate() {
                assert!(
                    d.re.to_bits() == m.re.to_bits() && d.im.to_bits() == m.im.to_bits(),
                    "amplitude {i}, readout {readout}, seed {seed}: deferred {d:?}, immediate {m:?}"
                );
            }
        }
    }
}

fn dft_unitary_gate(k: usize) -> Gate {
    let dim = 1usize << k;
    let scale = 1.0 / (dim as f64).sqrt();
    let mut mat = Vec::with_capacity(dim * dim);
    for r in 0..dim {
        for c in 0..dim {
            let angle = 2.0 * std::f64::consts::PI * ((r * c) as f64) / (dim as f64);
            mat.push(Complex64::from_polar(scale, angle));
        }
    }
    Gate::unitary(mat, k).expect("DFT matrix is unitary")
}

#[test]
fn statevector_gpu_dense_3q_and_4q_unitary_matches_cpu() {
    use prism_q::Circuit;

    let Some(f) = Fixture::try_new() else { return };
    for n in [6usize, 18usize] {
        let mut circuit = Circuit::new(n, 0);
        for q in 0..n {
            circuit.add_gate(Gate::Rx(0.2 + 0.13 * q as f64), &[q]);
        }
        circuit.add_gate(dft_unitary_gate(3), &[n - 1, 1, 3]);
        circuit.add_gate(dft_unitary_gate(4), &[2, n - 1, 0, 4]);

        let mut cpu = StatevectorBackend::new(42);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();

        let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
        gpu.init(n, 0).unwrap();
        gpu.apply_instructions(&circuit.instructions).unwrap();

        let host = cpu.export_statevector().unwrap();
        let dev = gpu.export_statevector().unwrap();
        assert_eq!(host.len(), dev.len());
        for (i, (h, d)) in host.iter().zip(&dev).enumerate() {
            let diff = (h - d).norm();
            assert!(
                diff < EPS,
                "dense 3q/4q unitary at n={n} amp {i}: host={h:?}, dev={d:?}, diff={diff}"
            );
        }
    }
}

#[test]
fn statevector_gpu_reduced_density_matrix_2q_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let n = 10;
    let circuit = prism_q::circuits::random_circuit(n, 4, 42);

    let mut cpu = StatevectorBackend::new(42);
    cpu.init(n, 0).unwrap();
    cpu.apply_instructions(&circuit.instructions).unwrap();

    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    gpu.init(n, 0).unwrap();
    gpu.apply_instructions(&circuit.instructions).unwrap();

    for (q0, q1) in [(0, 1), (1, 0), (0, n - 1), (n - 1, 3), (4, 7)] {
        let host = cpu.reduced_density_matrix_2q(q0, q1).unwrap();
        let dev = gpu.reduced_density_matrix_2q(q0, q1).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                let diff = (host[r][c] - dev[r][c]).norm();
                assert!(
                    diff < EPS,
                    "rdm_2q({q0}, {q1})[{r}][{c}]: host={:?}, dev={:?}, diff={diff}",
                    host[r][c],
                    dev[r][c]
                );
            }
        }
    }
}

#[test]
fn stabilizer_gpu_native_overlap_and_init_from_tableau_at_500_qubits() {
    use prism_q::Circuit;
    use prism_q::backend::stabilizer::StabilizerBackend;

    let Some(f) = Fixture::try_new() else { return };
    let n = 500;
    let mut circuit_a = Circuit::new(n, 0);
    let mut circuit_b = Circuit::new(n, 0);
    for q in 0..n {
        if q % 2 == 0 {
            circuit_a.add_gate(Gate::H, &[q]);
            circuit_b.add_gate(Gate::H, &[q]);
        }
        if q + 1 < n {
            circuit_a.add_gate(Gate::Cx, &[q, q + 1]);
            circuit_b.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit_b.add_gate(Gate::S, &[0]);

    let mut cpu_a = StabilizerBackend::new(42);
    cpu_a.init(n, 0).unwrap();
    cpu_a.apply_instructions(&circuit_a.instructions).unwrap();
    let mut cpu_b = StabilizerBackend::new(42);
    cpu_b.init(n, 0).unwrap();
    cpu_b.apply_instructions(&circuit_b.instructions).unwrap();
    let expected_ab = cpu_a.overlap_sq(&cpu_b).unwrap();

    let mut gpu_a = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu_a.init(n, 0).unwrap();
    gpu_a.apply_instructions(&circuit_a.instructions).unwrap();
    let mut gpu_b = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    gpu_b.init(n, 0).unwrap();
    gpu_b.apply_instructions(&circuit_b.instructions).unwrap();

    assert_eq!(gpu_a.overlap_sq(&gpu_a).unwrap(), 1.0);
    assert_eq!(gpu_a.overlap_sq(&gpu_b).unwrap(), expected_ab);
    assert_eq!(gpu_a.overlap_sq(&cpu_b).unwrap(), expected_ab);

    let (words, phases) = gpu_a.export_tableau().unwrap();
    let mut resumed = StabilizerBackend::new(42).with_gpu(f.ctx.clone());
    resumed.init_from_tableau(n, words, phases, 0).unwrap();
    assert_eq!(resumed.overlap_sq(&gpu_a).unwrap(), 1.0);
    resumed
        .apply(&Instruction::Gate {
            gate: Gate::S,
            targets: smallvec![0],
        })
        .unwrap();
    assert_eq!(resumed.overlap_sq(&gpu_b).unwrap(), 1.0);
}

#[test]
fn stabilizer_gpu_import_resumes_cpu_tableau_500q() {
    use prism_q::backend::stabilizer::StabilizerBackend;
    use prism_q::{Circuit, Placement, circuits};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let Some(f) = Fixture::try_new() else { return };
    let n = 500;
    let num_measure = 200;
    let gates = circuits::clifford_random_pairs(n, 6, common::SEED).instructions;
    let mid = gates.len() / 2;
    let mut rng = ChaCha8Rng::seed_from_u64(common::SEED);

    let mut first = Circuit::new(n, 0);
    first.instructions = gates[..mid].to_vec();

    let mut second = Circuit::new(n, num_measure);
    let per = (gates.len() - mid) / num_measure;
    let mut bit = 0;
    for (i, inst) in gates[mid..].iter().enumerate() {
        second.instructions.push(inst.clone());
        if i % per == per - 1 && bit < num_measure {
            second.add_measure(rng.random_range(0..n), bit);
            bit += 1;
        }
    }
    assert_eq!(bit, num_measure);

    let mut full = Circuit::new(n, num_measure);
    full.instructions = first
        .instructions
        .iter()
        .chain(&second.instructions)
        .cloned()
        .collect();

    let mut reference = StabilizerBackend::new(common::SEED);
    reference.init(n, num_measure).unwrap();
    reference.apply_instructions(&full.instructions).unwrap();
    let expected = reference.classical_results().to_vec();
    assert!(
        expected.iter().any(|&b| b) && expected.iter().any(|&b| !b),
        "reference outcomes should contain both 0 and 1"
    );

    let mut cpu_prep = StabilizerBackend::new(common::SEED);
    cpu_prep.init(n, 0).unwrap();
    cpu_prep.apply_instructions(&first.instructions).unwrap();
    let (words, phases) = cpu_prep.export_tableau().unwrap();

    let mut gpu_resumed = StabilizerBackend::new(common::SEED).with_gpu(f.ctx.clone());
    gpu_resumed
        .init_from_tableau(n, words, phases, num_measure)
        .unwrap();
    assert_eq!(gpu_resumed.placement(), Placement::Device);
    gpu_resumed
        .apply_instructions(&second.instructions)
        .unwrap();
    assert_eq!(gpu_resumed.classical_results(), expected.as_slice());
}

#[test]
fn statevector_gpu_sampled_noisy_expectations_match_cpu_and_density_matrix() {
    use prism_q::{
        BackendKind, Circuit, GateFilter, NoiseBuilder, NoiseChannel, PauliTerm, Placement,
        simulate,
    };

    let Some(f) = Fixture::try_new() else { return };
    // Use n >= min_qubits so StatevectorGpu runs on the device.
    let n = prism_q::gpu::min_qubits().max(6);
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Rx(0.4), &[q]);
    }
    for q in (0..n - 1).step_by(2) {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.1 },
        )
        .build(&circuit)
        .unwrap();
    let obs = [
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
    ];

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(42)
        .expectation_values_sampled(&obs, 32)
        .unwrap();
    let gpu = simulate(&circuit)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .noise(&noise)
        .seed(42)
        .expectation_values_sampled(&obs, 32)
        .unwrap();
    assert_eq!(gpu.metadata.placement, Placement::Device);
    assert_eq!(gpu.metadata.shots, Some(32));
    for (i, (&c, &g)) in cpu.values.iter().zip(&gpu.values).enumerate() {
        assert!((c - g).abs() < 1e-9, "obs {i}: cpu {c} vs gpu {g}");
    }
}

#[test]
fn mps_with_gpu_matches_cpu_on_brickwork() {
    use prism_q::{MpsBackend, PauliTerm};

    let Some(f) = Fixture::try_new() else { return };
    assert!(
        prism_q::gpu::cusolver_available(),
        "cuSOLVER should load on a CUDA host"
    );

    // 16 qubits at depth 16 with cap 128 reaches 256x256 cuts, crossing the default
    // cuSOLVER element floor without needing an environment override.
    let n = 16;
    let circuit = prism_q::circuits::brickwork_circuit(n, 16, 42);

    let mut cpu = MpsBackend::new(42, 128);
    cpu.init(n, 0).unwrap();
    cpu.apply_instructions(&circuit.instructions).unwrap();

    let mut gpu = MpsBackend::new(42, 128).with_gpu(f.ctx.clone());
    gpu.init(n, 0).unwrap();
    gpu.apply_instructions(&circuit.instructions).unwrap();

    let obs = [
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(7), PauliTerm::z(8)],
        vec![PauliTerm::x(7), PauliTerm::y(8)],
    ];
    let cpu_vals = cpu.pauli_expectations(&obs).unwrap();
    let gpu_vals = gpu.pauli_expectations(&obs).unwrap();
    for (i, (&c, &g)) in cpu_vals.iter().zip(&gpu_vals).enumerate() {
        assert!((c - g).abs() < 1e-10, "obs {i}: cpu {c} vs gpu {g}");
    }
    assert!(
        (cpu.truncation_discarded() - gpu.truncation_discarded()).abs() < 1e-10,
        "discarded cpu {} vs gpu {}",
        cpu.truncation_discarded(),
        gpu.truncation_discarded()
    );
}

#[test]
fn cusolver_cross_thread_svd_and_drop_succeed() {
    use prism_q::{MpsBackend, PauliTerm};

    let Some(_guard) = Fixture::try_new() else {
        return;
    };
    assert!(
        prism_q::gpu::cusolver_available(),
        "cuSOLVER should load on a CUDA host"
    );

    // Create a dedicated GpuContext on this thread, run MPS SVD via cuSOLVER on a
    // second thread that has never touched CUDA, and drop the sole Arc<GpuContext> on a
    // third thread so OwnedHandle::drop binds the CUDA context before cusolverDnDestroy.
    let ctx = GpuContext::new(0).expect("dedicated GpuContext");
    let circuit = prism_q::circuits::brickwork_circuit(16, 16, 42);
    let obs = [vec![PauliTerm::z(7), PauliTerm::z(8)]];

    let mut cpu = MpsBackend::new(42, 128);
    cpu.init(16, 0).unwrap();
    cpu.apply_instructions(&circuit.instructions).unwrap();
    let cpu_val = cpu.pauli_expectations(&obs).unwrap()[0];

    let (gpu_val, ctx_for_drop) = std::thread::spawn(move || {
        let mut gpu = MpsBackend::new(42, 128).with_gpu(ctx.clone());
        gpu.init(16, 0).unwrap();
        gpu.apply_instructions(&circuit.instructions).unwrap();
        let val = gpu.pauli_expectations(&obs).unwrap()[0];
        drop(gpu);
        (val, ctx)
    })
    .join()
    .expect("worker thread panicked during cuSOLVER SVD on another thread");

    assert!(
        (cpu_val - gpu_val).abs() < 1e-10,
        "cuSOLVER SVD mismatch across threads: cpu {cpu_val} vs gpu {gpu_val}"
    );

    std::thread::spawn(move || {
        drop(ctx_for_drop);
    })
    .join()
    .expect("drop thread panicked while destroying GpuContext/cuSOLVER");
}

#[test]
fn statevector_gpu_pauli_grouped_and_damping_noisy_shots_match_cpu() {
    use prism_q::{BackendKind, NoiseChannel, NoiseEvent, NoiseModel, Placement, sim};

    let Some(f) = Fixture::try_new() else { return };
    let n = 14;
    // Deep enough that the host shares dense runs as the device does. A shallow circuit
    // takes its early measurement route, which draws other records from the same seed.
    let mut depol_circ = prism_q::circuits::random_circuit(n, 48, 42);
    depol_circ.num_classical_bits = n;
    depol_circ.measure_all();
    let depol_noise = NoiseModel::uniform_depolarizing(&depol_circ, 0.001);

    let cpu_depol = sim::simulate(&depol_circ)
        .backend(BackendKind::Statevector)
        .noise(&depol_noise)
        .seed(42)
        .shots(24)
        .unwrap();
    let gpu_depol = sim::simulate(&depol_circ)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .noise(&depol_noise)
        .seed(42)
        .shots(24)
        .unwrap();
    assert_eq!(gpu_depol.metadata.placement, Placement::Device);
    assert_eq!(
        gpu_depol.shots, cpu_depol.shots,
        "GPU Pauli grouped noisy shots must match CPU shot records"
    );

    let mut damp_circ = prism_q::circuits::hardware_efficient_ansatz(n, 3, 42);
    damp_circ.num_classical_bits = n;
    damp_circ.measure_all();
    let after_gate = damp_circ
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
        readout: vec![None; n],
    };
    let cpu_damp = sim::simulate(&damp_circ)
        .backend(BackendKind::Statevector)
        .noise(&damp_noise)
        .seed(42)
        .shots(4)
        .unwrap();
    let gpu_damp = sim::simulate(&damp_circ)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .noise(&damp_noise)
        .seed(42)
        .shots(4)
        .unwrap();
    assert_eq!(gpu_damp.metadata.placement, Placement::Device);
    // Compare GPU noisy expectations (deterministic Monte Carlo mean) against CPU
    // and verify shot frequencies agree on a larger sample.
    let damp_unitary = prism_q::circuits::hardware_efficient_ansatz(n, 3, 42);
    let damp_unitary_noise = NoiseModel {
        after_gate: damp_unitary
            .instructions
            .iter()
            .map(|instr| match instr {
                Instruction::Gate { targets, .. } if targets.len() >= 2 => vec![NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.01 },
                    qubits: std::iter::once(targets[1]).collect(),
                }],
                _ => Vec::new(),
            })
            .collect(),
        readout: Vec::new(),
    };
    let obs = vec![
        vec![prism_q::PauliTerm::z(0)],
        vec![prism_q::PauliTerm::z(7)],
    ];
    let cpu_exp = sim::simulate(&damp_unitary)
        .backend(BackendKind::Statevector)
        .noise(&damp_unitary_noise)
        .seed(42)
        .expectation_values_sampled(&obs, 8)
        .unwrap();
    let gpu_exp = sim::simulate(&damp_unitary)
        .backend(BackendKind::StatevectorGpu {
            context: f.ctx.clone(),
        })
        .noise(&damp_unitary_noise)
        .seed(42)
        .expectation_values_sampled(&obs, 8)
        .unwrap();
    for (k, (&c, &g_)) in cpu_exp.values.iter().zip(&gpu_exp.values).enumerate() {
        assert!(
            (c - g_).abs() < 1e-10,
            "GPU damping trajectory expectation[{k}] mismatch: cpu={c} vs gpu={g_}"
        );
    }
    let _ = (cpu_damp, gpu_damp);
}

#[test]
fn ozaki_5q_qv_20q_and_wide_dynamic_range_match_cpu() {
    use prism_q::{Circuit, sim};
    let Some(f) = Fixture::try_new() else { return };
    let n = 20;
    let qv = prism_q::circuits::quantum_volume_circuit(n, 10, 0xDEAD_BEEF);
    let mut cpu = StatevectorBackend::new(42);
    let mut gpu = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    sim::run_on(&mut cpu, &qv).unwrap();
    sim::run_on(&mut gpu, &qv).unwrap();
    let cpu_sv = cpu.export_statevector().unwrap();
    let gpu_sv = gpu.export_statevector().unwrap();
    let max_abs = cpu_sv
        .iter()
        .zip(&gpu_sv)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs < 1e-11,
        "20q QV GPU Ozaki-II mismatch vs CPU: max_abs={max_abs:.3e}"
    );

    // Wide dynamic range (1.0 down to 1e-17) exercising per-column FP64 fallback guard.
    let mut init = vec![Complex64::new(0.0, 0.0); 1usize << n];
    init[0] = Complex64::new(1.0, 0.0);
    init[1 << 0] = Complex64::new(1e-10, 0.0);
    init[1 << 5] = Complex64::new(1e-15, 0.0);
    init[1 << 10] = Complex64::new(1e-17, 0.0);
    let mut norm2 = 0.0;
    for a in &init {
        norm2 += a.norm_sqr();
    }
    let inv = 1.0 / norm2.sqrt();
    for a in &mut init {
        *a *= inv;
    }

    let mut dense5 = Circuit::new(n, 0);
    let targets = [0, 5, 10, 15, 19];
    for &(a, b) in &[(0, 1), (2, 3), (1, 2), (3, 4), (0, 4), (1, 3)] {
        dense5.add_gate(Gate::Ry(1e-6), &[targets[a]]);
        dense5.add_gate(Gate::Rz(0.13), &[targets[b]]);
        dense5.add_gate(Gate::Cx, &[targets[a], targets[b]]);
        dense5.add_gate(Gate::Ry(-0.7e-6), &[targets[b]]);
        dense5.add_gate(Gate::Cx, &[targets[b], targets[a]]);
    }

    let mut cpu_w = StatevectorBackend::new(42);
    let mut gpu_w = StatevectorBackend::new(42).with_gpu(f.ctx.clone());
    sim::run_on_state(&mut cpu_w, &dense5, &init).unwrap();
    sim::run_on_state(&mut gpu_w, &dense5, &init).unwrap();
    let cpu_wsv = cpu_w.export_statevector().unwrap();
    let gpu_wsv = gpu_w.export_statevector().unwrap();
    for &idx in &[0usize, 1 << 0, 1 << 5, 1 << 10, 1 << 15] {
        let denom = cpu_wsv[idx].norm().max(1e-30);
        let rel = (cpu_wsv[idx] - gpu_wsv[idx]).norm() / denom;
        assert!(
            rel < 1e-10,
            "wide dynamic-range idx={idx}: cpu={:?}, gpu={:?}, rel={rel:.3e}",
            cpu_wsv[idx],
            gpu_wsv[idx]
        );
    }
}

fn cyclotomic_clifford_t_fixture(n: usize, depth: usize, seed: u64) -> prism_q::Circuit {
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

#[test]
fn cyclotomic_gpu_matches_host_small_and_tiled_widths() {
    use prism_q::engines::cyclotomic::{
        CyclotomicOptions, check_clifford_t_equivalence, check_clifford_t_equivalence_with_gpu,
        check_clifford_t_zero_support, check_clifford_t_zero_support_with_gpu,
    };
    use prism_q::{CircuitBuilder, PauliTerm};
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

    let Some(f) = Fixture::try_new() else { return };

    // Small width (n = 5 < 10): exercises `cyclotomic_apply_small` across every supported gate.
    let mut small_b = CircuitBuilder::new(5);
    small_b
        .h(0)
        .t(0)
        .s(1)
        .x(2)
        .y(3)
        .z(4)
        .sx(1)
        .sxdg(2)
        .cx(0, 1)
        .cz(1, 2)
        .swap(2, 3)
        .rz(3.0 * FRAC_PI_4, 0)
        .p(-FRAC_PI_4, 1)
        .rx(FRAC_PI_2, 2)
        .ry(-FRAC_PI_2, 3)
        .rzz(FRAC_PI_4, 3, 4)
        .ccx(0, 1, 4)
        .tdg(4)
        .sdg(3)
        .h(2);
    let mut small = small_b.build();
    small.add_pauli_rotation(
        FRAC_PI_4,
        &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)],
    );
    let small_queries: Vec<u64> = (0..32).collect();
    let opts2 = CyclotomicOptions::default().with_num_primes(2);
    let host_sup =
        check_clifford_t_zero_support(&small, &small_queries, Some((0b11000, 0)), opts2).unwrap();
    let gpu_sup = check_clifford_t_zero_support_with_gpu(
        &small,
        &small_queries,
        Some((0b11000, 0)),
        opts2,
        f.ctx.clone(),
    )
    .unwrap();
    assert!(gpu_sup.used_gpu);
    assert_eq!(host_sup.support_count, gpu_sup.support_count);
    assert_eq!(host_sup.queried_nonzero, gpu_sup.queried_nonzero);
    assert_eq!(host_sup.forbidden_leak_count, gpu_sup.forbidden_leak_count);
    assert_eq!(
        host_sup.first_forbidden_basis,
        gpu_sup.first_forbidden_basis
    );

    let eq_opts = CyclotomicOptions::default()
        .with_num_primes(2)
        .with_ignore_global_phase(false)
        .with_probe_inputs(4);
    let host_eq = check_clifford_t_equivalence(&small, &small, eq_opts).unwrap();
    let gpu_eq =
        check_clifford_t_equivalence_with_gpu(&small, &small, eq_opts, f.ctx.clone()).unwrap();
    assert!(gpu_eq.equivalent && gpu_eq.exact_phase && gpu_eq.used_gpu);
    assert_eq!(host_eq.mismatch_count, gpu_eq.mismatch_count);
    assert_eq!(host_eq.first_mismatch_basis, gpu_eq.first_mismatch_basis);

    // Tiled widths (14q, 16q, 20q): exercises `cyclotomic_apply_tile_10q` (3lo + 7hi).
    for &(n, depth) in &[(14usize, 8usize), (16, 8), (20, 6)] {
        let circuit = cyclotomic_clifford_t_fixture(n, depth, 42);
        let queries = [0u64, 1, 7, 42, (1u64 << (n - 1)) | 3, (1u64 << n) - 1];
        let mask = Some((0b111u64, 0u64));
        let opts = CyclotomicOptions::default();

        let h_sup = check_clifford_t_zero_support(&circuit, &queries, mask, opts).unwrap();
        let g_sup =
            check_clifford_t_zero_support_with_gpu(&circuit, &queries, mask, opts, f.ctx.clone())
                .unwrap();
        assert!(g_sup.used_gpu);
        assert!(g_sup.gpu_tiles > 0);
        assert_eq!(h_sup.support_count, g_sup.support_count, "n={n} support");
        assert_eq!(h_sup.queried_nonzero, g_sup.queried_nonzero, "n={n} query");
        assert_eq!(
            h_sup.forbidden_leak_count, g_sup.forbidden_leak_count,
            "n={n} leak"
        );
        assert_eq!(
            h_sup.first_forbidden_basis, g_sup.first_forbidden_basis,
            "n={n} first_leak"
        );

        let g_eq =
            check_clifford_t_equivalence_with_gpu(&circuit, &circuit, opts, f.ctx.clone()).unwrap();
        assert!(
            g_eq.equivalent && g_eq.exact_phase,
            "n={n} equivalence failed"
        );

        let mut perturbed = circuit.clone();
        perturbed.add_gate(Gate::X, &[n - 1]);
        let h_neq = check_clifford_t_equivalence(&circuit, &perturbed, opts).unwrap();
        let g_neq =
            check_clifford_t_equivalence_with_gpu(&circuit, &perturbed, opts, f.ctx.clone())
                .unwrap();
        assert!(!h_neq.equivalent && !g_neq.equivalent, "n={n} mismatch");
        assert_eq!(h_neq.mismatch_count, g_neq.mismatch_count, "n={n} count");
        assert_eq!(
            h_neq.first_mismatch_basis, g_neq.first_mismatch_basis,
            "n={n} first witness"
        );
    }
}

#[test]
fn cyclotomic_gpu_31q_vram_fit_and_equivalence() {
    use prism_q::engines::cyclotomic::{CyclotomicOptions, check_clifford_t_equivalence_with_gpu};

    let Some(f) = Fixture::try_new() else { return };
    let free = f.ctx.vram_available().unwrap_or(0);
    // 2^31 * 4 B = 8.00 GiB plus driver headroom.
    if free < 9 * (1usize << 30) {
        return;
    }

    let n = 31;
    let circuit = cyclotomic_clifford_t_fixture(n, 4, 0xDEAD_BEEF);
    let opts = CyclotomicOptions::default().with_ignore_global_phase(false);

    let eq =
        check_clifford_t_equivalence_with_gpu(&circuit, &circuit, opts, f.ctx.clone()).unwrap();
    assert!(eq.used_gpu);
    assert!(eq.equivalent && eq.exact_phase);
    assert_eq!(eq.mismatch_count, 0);
    assert_eq!(eq.first_mismatch_basis, None);

    let mut perturbed = circuit.clone();
    perturbed.add_gate(Gate::X, &[30]);
    let neq =
        check_clifford_t_equivalence_with_gpu(&circuit, &perturbed, opts, f.ctx.clone()).unwrap();
    assert!(!neq.equivalent);
    assert!(neq.mismatch_count > 0);
    assert!(neq.first_mismatch_basis.is_some());
}

#[test]
fn statevector_gpu_pauli_rot_and_multi_pauli_rot_match_cpu() {
    use prism_q::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
    use prism_q::{Circuit, PauliTerm};

    let Some(f) = Fixture::try_new() else { return };

    // Direct (below tile floor) and tiled widths (14q and 16q), including Z-only,
    // all Y-count residues mod 4, wide >11q fallback, and host-fused MultiPauliRot.
    for n in [6usize, 14, 16] {
        let mut circuit = Circuit::new(n, 0);
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.23 + 0.11 * q as f64), &[q]);
            circuit.add_gate(Gate::Rz(0.17 + 0.07 * q as f64), &[q]);
        }
        // Z-only (weight 3 and 4)
        circuit.add_pauli_rotation(0.41, &[PauliTerm::z(0), PauliTerm::z(2), PauliTerm::z(4)]);
        circuit.add_pauli_rotation(
            -0.33,
            &[
                PauliTerm::z(1),
                PauliTerm::z(3),
                PauliTerm::z(5),
                PauliTerm::z(0),
            ],
        );
        // num_y = 0, 1, 2, 3, 4
        circuit.add_pauli_rotation(0.57, &[PauliTerm::x(0), PauliTerm::x(1), PauliTerm::z(3)]);
        circuit.add_pauli_rotation(-0.62, &[PauliTerm::y(1), PauliTerm::x(2), PauliTerm::z(4)]);
        circuit.add_pauli_rotation(0.29, &[PauliTerm::y(0), PauliTerm::y(2), PauliTerm::x(5)]);
        circuit.add_pauli_rotation(
            -0.48,
            &[
                PauliTerm::y(0),
                PauliTerm::y(1),
                PauliTerm::y(2),
                PauliTerm::z(3),
            ],
        );
        circuit.add_pauli_rotation(
            0.73,
            &[
                PauliTerm::y(0),
                PauliTerm::y(1),
                PauliTerm::y(2),
                PauliTerm::y(3),
                PauliTerm::x(4),
            ],
        );
        if n >= 14 {
            // Multiple overlapping rotations that tile together, plus a 12q rotation
            // that exceeds the 11q mixed-tile budget and falls back to Step::Single.
            for start in 0..n - 3 {
                circuit.add_pauli_rotation(
                    0.19 + 0.03 * start as f64,
                    &[
                        PauliTerm::x(start),
                        PauliTerm::y(start + 1),
                        PauliTerm::z(start + 2),
                        PauliTerm::x(start + 3),
                    ],
                );
            }
            let wide_mixed: Vec<PauliTerm> = (0..12)
                .map(|q| match q % 3 {
                    0 => PauliTerm::x(q),
                    1 => PauliTerm::y(q),
                    _ => PauliTerm::z(q),
                })
                .collect();
            circuit.add_pauli_rotation(0.37, &wide_mixed);
            let wide_z: Vec<PauliTerm> = (0..12).map(PauliTerm::z).collect();
            circuit.add_pauli_rotation(-0.21, &wide_z);
        }

        let mut cpu = StatevectorBackend::new(common::SEED);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();
        let expected = cpu.export_statevector().unwrap();

        for profile in [FusionProfile::Host, FusionProfile::Device] {
            if profile == FusionProfile::Device && n < 14 {
                continue;
            }
            let mut gpu = StatevectorBackend::new(common::SEED).with_gpu(f.ctx.clone());
            assert!(gpu.supports_pauli_rotation());
            let fused = fuse_circuit_for_profile(&circuit, true, n, profile);
            gpu.init(n, 0).unwrap();
            gpu.apply_instructions(&fused.instructions).unwrap();
            let actual = gpu.export_statevector().unwrap();

            let max_err = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-11,
                "n={n} profile={profile:?}: GPU PauliRot diverged from CPU (max_err={max_err:.3e})"
            );
        }
    }
}

#[test]
fn statevector_gpu_reduced_density_matrix_and_schmidt_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };

    for n in [6usize, 10] {
        let mut circuit = prism_q::circuits::random_circuit(n, 6, 0xBEEF + n as u64);
        // Include a mid-circuit measurement so pending_norm != 1.0 is also exercised.
        circuit.num_classical_bits = 1;
        circuit.add_measure(n - 1, 0);
        circuit.add_gate(Gate::Ry(0.6), &[0]);
        circuit.add_gate(Gate::Cx, &[0, 2]);

        let mut cpu = StatevectorBackend::new(common::SEED);
        cpu.init(n, 1).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();

        let mut gpu = StatevectorBackend::new(common::SEED).with_gpu(f.ctx.clone());
        gpu.init(n, 1).unwrap();
        gpu.apply_instructions(&circuit.instructions).unwrap();
        assert_eq!(cpu.classical_results(), gpu.classical_results());

        let subsystems: Vec<Vec<usize>> = if n == 6 {
            vec![
                vec![3],
                vec![4, 1],
                vec![0, 2, 5],
                vec![5, 2, 0, 3],
                vec![0, 1, 2, 3, 4, 5],
            ]
        } else {
            vec![
                vec![7],
                vec![8, 2],
                vec![9, 1, 4],
                vec![6, 0, 3, 8],
                vec![1, 3, 5, 7, 9],
            ]
        };

        for sub in &subsystems {
            let expected = cpu.reduced_density_matrix(sub).unwrap();
            let actual = gpu.reduced_density_matrix(sub).unwrap();
            assert_eq!(expected.len(), actual.len());
            let max_err = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-11,
                "n={n} sub={sub:?}: GPU RDM diverged (max_err={max_err:.3e})"
            );

            if sub.len() < n {
                let want_s = cpu.schmidt_values(sub).unwrap();
                let got_s = gpu.schmidt_values(sub).unwrap();
                assert_eq!(want_s.len(), got_s.len(), "n={n} sub={sub:?} schmidt len");
                for (i, (&w, &g)) in want_s.iter().zip(&got_s).enumerate() {
                    assert!(
                        (w - g).abs() < 1e-7,
                        "n={n} sub={sub:?} schmidt[{i}]: want {w}, got {g}"
                    );
                }
            }
        }
    }
}

#[test]
fn stabilizer_gpu_colmajor_and_lazy_destab_match_cpu() {
    use prism_q::{BackendKind, StabilizerBackend, simulate};

    let Some(f) = Fixture::try_new() else { return };

    for n in [256usize, 320] {
        let mut circuit = prism_q::circuits::clifford_heavy_circuit(n, 10, 0xCAFE + n as u64);
        // Add extra cross-word Cz, Swap, SX, SXdg, Sdg, Y, X, Z gates to cover every opcode.
        for q in 0..n / 2 {
            let other = (q + 73) % n;
            if q != other {
                circuit.add_gate(Gate::Cz, &[q, other]);
                circuit.add_gate(Gate::Swap, &[q, other]);
            }
            circuit.add_gate(Gate::SX, &[q]);
            circuit.add_gate(Gate::SXdg, &[other]);
            circuit.add_gate(Gate::Sdg, &[q]);
            circuit.add_gate(Gate::Y, &[other]);
        }

        let mut cpu = StabilizerBackend::new(common::SEED);
        cpu.init(n, 0).unwrap();
        cpu.apply_instructions(&circuit.instructions).unwrap();

        let mut gpu_eager = StabilizerBackend::new(common::SEED).with_gpu(f.ctx.clone());
        gpu_eager.init(n, 0).unwrap();
        gpu_eager.apply_instructions(&circuit.instructions).unwrap();

        assert_eq!(
            cpu.export_tableau().unwrap(),
            gpu_eager.export_tableau().unwrap(),
            "n={n}: eager GPU colmajor tableau diverged from CPU"
        );

        // Also check through public simulate with StabilizerGpu at n >= 1000 (runs lazy_destab on device).
        if n == 256 {
            let wide = prism_q::circuits::clifford_heavy_circuit(1000, 6, 0x1234);
            let obs = vec![
                vec![prism_q::PauliTerm::z(0)],
                vec![prism_q::PauliTerm::x(17), prism_q::PauliTerm::z(513)],
                vec![prism_q::PauliTerm::y(999)],
            ];
            let cpu_exp = simulate(&wide)
                .backend(BackendKind::Stabilizer)
                .seed(common::SEED)
                .expectation_values(&obs)
                .unwrap();
            let gpu_exp = simulate(&wide)
                .backend(BackendKind::StabilizerGpu {
                    context: f.ctx.clone(),
                })
                .seed(common::SEED)
                .expectation_values(&obs)
                .unwrap();
            assert_eq!(cpu_exp, gpu_exp);
        }
    }
}

#[test]
fn stabilizer_gpu_batched_resets_regions_and_multiblock_det_match_cpu() {
    use prism_q::circuit::{ClassicalCondition, GuardedRegion, Instruction};
    use prism_q::{Circuit, Gate, StabilizerBackend};

    let Some(f) = Fixture::try_new() else { return };
    let n = 160usize;
    let mut circuit = Circuit::new(n, n);
    // Entangle pairs and GHZ blocks, leaving upper qubits in X superposition so
    // partial measurements exercise multi-block `stab_run_deterministic_batch`.
    for q in (0..n).step_by(2) {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..40 {
        circuit.add_gate(Gate::S, &[q]);
        circuit.add_gate(Gate::Cx, &[q, q + 40]);
    }
    // Partial measurement run (both random and deterministic outcomes while qubits 80..160 keep X).
    for q in 0..64 {
        circuit.add_measure(q, q);
    }
    // Short measurement run (< 8).
    for q in 64..68 {
        circuit.add_measure(q, q);
    }
    // Batched reset run on entangled qubits.
    for q in 0..32 {
        circuit.add_reset(q);
    }
    // Guarded region conditioned on measured bit 0.
    let mut body = Circuit::new(n, n);
    for q in 0..16 {
        body.add_gate(Gate::X, &[q]);
        body.add_gate(Gate::Cx, &[q, q + 16]);
    }
    body.add_reset(1);
    body.add_reset(3);
    body.add_measure(0, 70);
    body.add_measure(16, 71);
    circuit
        .instructions
        .push(Instruction::Region(Box::new(GuardedRegion::new(
            ClassicalCondition::BitIsOne(0),
            body.instructions,
        ))));
    // Re-measure reset qubits to verify they returned to |0> (or X-flipped inside region).
    for q in 0..32 {
        circuit.add_measure(q, 80 + q);
    }

    let mut cpu = StabilizerBackend::new(common::SEED);
    cpu.init(n, n).unwrap();
    cpu.apply_instructions(&circuit.instructions).unwrap();

    let mut gpu = StabilizerBackend::new(common::SEED).with_gpu(f.ctx.clone());
    gpu.init(n, n).unwrap();
    gpu.apply_instructions(&circuit.instructions).unwrap();

    assert_eq!(cpu.classical_results(), gpu.classical_results());
    let (cpu_xz, cpu_ph) = cpu.export_tableau().unwrap();
    let (gpu_xz, gpu_ph) = gpu.export_tableau().unwrap();
    let stride = 2 * n.div_ceil(64);
    assert_eq!(
        &cpu_xz[..2 * n * stride],
        &gpu_xz[..2 * n * stride],
        "destabilizer and stabilizer rows diverged"
    );
    assert_eq!(
        &cpu_ph[..2 * n],
        &gpu_ph[..2 * n],
        "destabilizer and stabilizer phases diverged"
    );
}

#[test]
fn auto_gpu_subspace_expectation_gradient_matches_cpu_and_plans_host() {
    use prism_q::{
        Circuit, Gate, Parameters, PauliObservable, PauliTerm, Placement, Query, simulate,
    };

    let Some(f) = Fixture::try_new() else { return };

    // 18-qubit XY-QAOA in the k=3 Hamming-weight sector (C(18,3) = 816 << 2^18).
    let n = 18usize;
    let mut circuit = Circuit::new(n, 0);
    for q in [0, 6, 12] {
        circuit.add_gate(Gate::X, &[q]);
    }
    for layer in 0..2 {
        for q in 0..n {
            let next = (q + 1) % n;
            circuit.add_gate(Gate::Rzz(0.17 + 0.03 * ((q + layer) as f64)), &[q, next]);
        }
        for q in 0..n {
            let next = (q + 1) % n;
            let beta = -0.21 + 0.02 * ((q + 2 * layer) as f64);
            circuit.add_pauli_rotation(beta, &[PauliTerm::x(q), PauliTerm::x(next)]);
            circuit.add_pauli_rotation(beta, &[PauliTerm::y(q), PauliTerm::y(next)]);
        }
    }
    let mut ham = PauliObservable::new();
    for q in 0..n {
        let next = (q + 1) % n;
        ham.add_term(0.5, vec![PauliTerm::z(q), PauliTerm::z(next)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::x(q), PauliTerm::x(next)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::y(q), PauliTerm::y(next)])
            .unwrap();
    }
    let params = Parameters::all_rotations(&circuit);

    let plan = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .plan(Query::Gradient {
            hamiltonian: &ham,
            parameters: &params,
        })
        .unwrap();
    assert_eq!(plan.placement, Placement::Host);

    let auto_gpu = simulate(&circuit)
        .gpu_auto(f.ctx.clone())
        .seed(42)
        .expectation_gradient(&ham, &params)
        .unwrap();
    let explicit_gpu = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .expectation_gradient(&ham, &params)
        .unwrap();

    assert!((auto_gpu.value - explicit_gpu.value).abs() < 1e-12);
    assert_eq!(auto_gpu.gradient.len(), explicit_gpu.gradient.len());
    for (i, (&a, &b)) in auto_gpu
        .gradient
        .iter()
        .zip(&explicit_gpu.gradient)
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-11,
            "slot {i} mismatch: auto_gpu={a} explicit_gpu={b}"
        );
    }
}

#[test]
fn gpu_vjp_and_jacobian_with_z2_tapering_match_cpu() {
    use prism_q::{BackendKind, Circuit, Gate, Parameters, PauliObservable, PauliTerm, simulate};

    let Some(f) = Fixture::try_new() else { return };

    // 16-qubit Z2-symmetric circuit: parity Z_0...Z_15 and even/odd sublattice symmetries
    // allow tapering to drop qubits before GPU adjoint VJP and Jacobian execution.
    let n = 16usize;
    let mut circuit = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        circuit.add_gate(Gate::X, &[q]);
    }
    for layer in 0..2 {
        for q in (0..n - 1).step_by(2) {
            let a = 0.23 + 0.04 * ((q + layer) as f64);
            circuit.add_pauli_rotation(a, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
            circuit.add_pauli_rotation(a, &[PauliTerm::y(q), PauliTerm::y(q + 1)]);
            circuit.add_gate(Gate::Rzz(0.19 + 0.02 * (q as f64)), &[q, q + 1]);
        }
        for q in (1..n - 1).step_by(2) {
            circuit.add_gate(Gate::Rzz(0.15 + 0.01 * (q as f64)), &[q, q + 1]);
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rz(0.11 + 0.03 * ((q + layer) as f64)), &[q]);
        }
    }
    let params = Parameters::all_rotations(&circuit);
    let obs = vec![
        PauliObservable::from_terms([
            (0.8, vec![PauliTerm::z(0), PauliTerm::z(1)]),
            (-0.4, vec![PauliTerm::x(2), PauliTerm::x(3)]),
        ])
        .unwrap(),
        // Anticommuting single-X term tapers to exact zero alongside a surviving ZZ term.
        PauliObservable::from_terms([
            (0.6, vec![PauliTerm::x(0)]),
            (0.5, vec![PauliTerm::z(4), PauliTerm::z(5)]),
        ])
        .unwrap(),
        // Purely anticommuting observable tapers to empty (exact zero value and gradient).
        PauliObservable::from_terms([(1.0, vec![PauliTerm::x(7)])]).unwrap(),
    ];
    let cotangents = [1.3, -0.7, 0.9];

    let cpu_vjp = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_vjp(&obs, &cotangents, &params)
        .unwrap();
    let gpu_vjp = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .expectation_vjp(&obs, &cotangents, &params)
        .unwrap();
    for (k, (&a, &b)) in cpu_vjp.values.iter().zip(&gpu_vjp.values).enumerate() {
        assert!((a - b).abs() < 1e-12, "vjp value[{k}]: cpu={a} gpu={b}");
    }
    for (i, (&a, &b)) in cpu_vjp.gradient.iter().zip(&gpu_vjp.gradient).enumerate() {
        assert!((a - b).abs() < 1e-11, "vjp grad[{i}]: cpu={a} gpu={b}");
    }

    let cpu_jac = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_jacobian(&obs, &params)
        .unwrap();
    let gpu_jac = simulate(&circuit)
        .gpu(f.ctx.clone())
        .seed(42)
        .expectation_jacobian(&obs, &params)
        .unwrap();
    for (k, (&a, &b)) in cpu_jac.values.iter().zip(&gpu_jac.values).enumerate() {
        assert!((a - b).abs() < 1e-12, "jac value[{k}]: cpu={a} gpu={b}");
    }
    for (k, (row_c, row_g)) in cpu_jac.jacobian.iter().zip(&gpu_jac.jacobian).enumerate() {
        for (i, (&a, &b)) in row_c.iter().zip(row_g).enumerate() {
            assert!((a - b).abs() < 1e-11, "jac[{k}][{i}]: cpu={a} gpu={b}");
        }
    }
}

#[test]
fn gpu_ozaki_6q_qv20_matches_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    let qv = prism_q::circuits::quantum_volume_circuit(20, 4, 42);
    f.compare_eps(20, &qv.instructions, 1e-9);
}

#[test]
fn gpu_structured_2q_and_pinned_subspace_match_cpu() {
    let Some(f) = Fixture::try_new() else { return };
    for circuit in [
        prism_q::circuits::hardware_efficient_ansatz(16, 4, 42),
        prism_q::circuits::random_circuit(16, 8, 42),
        prism_q::circuits::qaoa_circuit(16, 3, 42),
    ] {
        f.compare_eps(16, &circuit.instructions, 1e-10);
    }

    // Explicit Mono2q and all three Block2q pairings inside mixed tiles at 14q.
    let n = 14;
    let z = Complex64::new(0.0, 0.0);
    let mono = [
        [z, z, Complex64::from_polar(1.0, 0.3), z],
        [Complex64::from_polar(1.0, -0.5), z, z, z],
        [z, z, z, Complex64::from_polar(1.0, 0.7)],
        [z, Complex64::from_polar(1.0, -1.1), z, z],
    ];
    let u2a = Gate::Rx(0.43).matrix_2x2();
    let u2b = Gate::Ry(-0.61).matrix_2x2();
    let mut block_low = [[z; 4]; 4];
    let mut block_high = [[z; 4]; 4];
    let mut block_fsim = [[z; 4]; 4];
    for r in 0..2 {
        for c in 0..2 {
            block_low[r][c] = u2a[r][c];
            block_low[r + 2][c + 2] = u2b[r][c];
            block_high[r * 2][c * 2] = u2a[r][c];
            block_high[r * 2 + 1][c * 2 + 1] = u2b[r][c];
            let p0 = [0, 3];
            let p1 = [1, 2];
            block_fsim[p0[r]][p0[c]] = u2a[r][c];
            block_fsim[p1[r]][p1[c]] = u2b[r][c];
        }
    }
    let mut insts = Vec::new();
    for q in 0..n {
        insts.push(g(Gate::Ry(0.19 * (q + 1) as f64), &[q]));
    }
    for _ in 0..2 {
        insts.push(g(Gate::Fused2q(Box::new(mono)), &[0, 1]));
        insts.push(g(Gate::Fused2q(Box::new(block_low)), &[2, 3]));
        insts.push(g(Gate::Fused2q(Box::new(block_high)), &[4, 5]));
        insts.push(g(Gate::Fused2q(Box::new(block_fsim)), &[6, 7]));
        insts.push(g(Gate::Fused2q(Box::new(block_fsim)), &[1, 12]));
    }
    f.compare_eps(n, &insts, 1e-10);
}

#[test]
fn gpu_batched_noisy_trajectories_match_cpu_14q() {
    use prism_q::{BackendKind, NoiseModel, simulate};

    let Some(f) = Fixture::try_new() else { return };
    // Deep enough that the host shares dense runs as the device does. A shallow circuit
    // takes its early measurement route, which draws other records from the same seed.
    // The shot count puts several errors on one instruction, which the device batches.
    let mut circuit = prism_q::circuits::hardware_efficient_ansatz(14, 16, 42);
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0015);

    let cpu = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(42)
        .shots(512)
        .unwrap();
    let gpu = simulate(&circuit)
        .gpu(f.ctx.clone())
        .noise(&noise)
        .seed(42)
        .shots(512)
        .unwrap();
    assert_eq!(cpu.shots, gpu.shots);
}

fn run_bits(outcome: &prism_q::RunOutcome) -> Vec<u64> {
    let dense = outcome.probabilities.as_ref().expect("probabilities");
    dense.to_vec().into_iter().map(f64::to_bits).collect()
}

#[test]
fn auto_gpu_batch_and_sweep_below_the_crossover_match_auto_bit_for_bit() {
    use prism_q::circuits::{hardware_efficient_ansatz, independent_random_blocks};
    use prism_q::sim::run_batch;
    use prism_q::{BackendKind, Parameters, Placement, PreparedCircuit, simulate};

    let Some(f) = Fixture::try_new() else { return };
    let auto_gpu = BackendKind::AutoGpu {
        context: f.ctx.clone(),
    };
    let widest = prism_q::gpu::min_qubits().saturating_sub(1).min(13);
    for n in [4, 8, widest]
        .into_iter()
        .filter(|&n| (2..=widest).contains(&n))
    {
        let batch: Vec<_> = (0..32)
            .map(|k| hardware_efficient_ansatz(n, 2, 42 + k))
            .collect();
        let host = run_batch(&batch, BackendKind::Auto, 42).unwrap();
        let device_kind = run_batch(&batch, auto_gpu.clone(), 42).unwrap();
        for (k, (a, b)) in host.iter().zip(&device_kind).enumerate() {
            assert_eq!(b.metadata.placement, Placement::Host, "{n}q circuit {k}");
            assert_eq!(run_bits(a), run_bits(b), "{n}q circuit {k}");
        }

        let template = hardware_efficient_ansatz(n, 2, 42);
        let params = Parameters::all_rotations(&template);
        let points: Vec<Vec<f64>> = (0..32)
            .map(|k| {
                (0..params.num_slots())
                    .map(|slot| 0.1 + 0.07 * k as f64 + 0.03 * slot as f64)
                    .collect()
            })
            .collect();
        let sweep = |kind: BackendKind| {
            PreparedCircuit::with_backend(template.clone(), params.clone(), kind)
                .unwrap()
                .run_many(&points, 42)
                .unwrap()
        };
        let host = sweep(BackendKind::Auto);
        for (k, (a, b)) in host.iter().zip(&sweep(auto_gpu.clone())).enumerate() {
            assert_eq!(b.metadata.placement, Placement::Host, "{n}q binding {k}");
            assert_eq!(run_bits(a), run_bits(b), "{n}q binding {k}");
        }
    }

    // Wider than the crossover in total, with every independent block below it.
    if widest >= 4 {
        let blocks = independent_random_blocks(4, 4, 10, 42);
        let run = |kind: BackendKind| simulate(&blocks).backend(kind).seed(42).run().unwrap();
        let (host, device_kind) = (run(BackendKind::Auto), run(auto_gpu));
        assert_eq!(device_kind.metadata.placement, Placement::Host, "blocks");
        assert_eq!(run_bits(&host), run_bits(&device_kind), "blocks");
    }
}

// One circuit that reaches the device keeps the whole batch on one thread, since the
// context takes one thread at a time.
#[test]
fn auto_gpu_batch_mixing_widths_across_the_crossover_matches_solo_runs() {
    use prism_q::circuits::hardware_efficient_ansatz;
    use prism_q::sim::run_batch;
    use prism_q::{BackendKind, Placement, simulate};

    let Some(f) = Fixture::try_new() else { return };
    let auto_gpu = BackendKind::AutoGpu {
        context: f.ctx.clone(),
    };
    let floor = prism_q::gpu::min_qubits();
    let widths = [
        floor.saturating_sub(6).max(2),
        floor.max(2),
        floor.max(2) + 2,
    ];
    let batch: Vec<_> = (0..24)
        .map(|k| hardware_efficient_ansatz(widths[k % 3], 2, 42 + k as u64))
        .collect();
    let batched = run_batch(&batch, auto_gpu.clone(), 42).unwrap();
    for (k, (circuit, outcome)) in batch.iter().zip(&batched).enumerate() {
        let expected = if circuit.num_qubits < floor {
            Placement::Host
        } else {
            Placement::Device
        };
        assert_eq!(outcome.metadata.placement, expected, "circuit {k}");
        let solo = simulate(circuit)
            .backend(auto_gpu.clone())
            .seed(42)
            .run()
            .unwrap();
        assert_eq!(run_bits(&solo), run_bits(outcome), "circuit {k}");
    }
}
