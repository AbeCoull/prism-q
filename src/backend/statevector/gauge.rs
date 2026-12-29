//! Local unitaries inserted on the wires between dense two-qubit gates, so that the AVX2
//! sweep of each 4x4 skips the entries they zero.

use std::borrow::Cow;

use num_complex::Complex64;

use crate::backend::simd;
use crate::circuit::Instruction;
use crate::gates::{
    Gate, Matrix4Structure, adjoint_2x2, classify_4x4_structure, kron_2x2, mat_mul_4x4,
};

/// Floor for [`gauge_dense_2q`]. At 14 qubits the shorter kernel only repays the matrix
/// products, and at 15 the gain on quantum volume does not repeat.
/// Bracketed by `statevector/qv` (`15` against `17` and `20` rows).
const MIN_QUBITS_FOR_WIRE_GAUGE: usize = 16;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

type Mat2 = [[Complex64; 2]; 2];
type Mat4 = [[Complex64; 4]; 4];

fn is_dense(m: &Mat4) -> bool {
    matches!(classify_4x4_structure(m), Matrix4Structure::Dense)
}

/// Unitaries `(a, b)` for which column 0 of `(a ⊗ b) m` is `(r, 0, 0, s)` with `r` and `s`
/// real, and entry `[1][1]` is real. `None` when the column is zero.
///
/// Column 0 read as a 2x2 matrix `c` goes to `a c bᵀ`, which its singular vectors make
/// diagonal. The phase pair `diag(p, 1) ⊗ diag(p*, 1)` leaves that diagonal alone and turns
/// row 1, which fixes the last entry.
fn column_gauge(m: &Mat4) -> Option<(Mat2, Mat2)> {
    let c = [[m[0][0], m[1][0]], [m[2][0], m[3][0]]];
    let col = |k: usize| [c[0][k], c[1][k]];
    let dot = |x: [Complex64; 2], y: [Complex64; 2]| x[0].conj() * y[0] + x[1].conj() * y[1];
    let half = (dot(col(0), col(0)).re - dot(col(1), col(1)).re) / 2.0;
    let off = dot(col(0), col(1));
    let radius = half.hypot(off.norm());
    if m.iter().all(|row| row[0].norm_sqr() == 0.0) {
        return None;
    }
    let real = |x: f64| Complex64::new(x, 0.0);
    let v = if radius == 0.0 {
        [real(1.0), ZERO]
    } else if half >= 0.0 {
        [real(half + radius), off.conj()]
    } else {
        [off, real(radius - half)]
    };
    let unit = |x: [Complex64; 2]| {
        let n = (x[0].norm_sqr() + x[1].norm_sqr()).sqrt();
        [x[0] / n, x[1] / n]
    };
    let apply = |x: [Complex64; 2]| {
        [
            c[0][0] * x[0] + c[0][1] * x[1],
            c[1][0] * x[0] + c[1][1] * x[1],
        ]
    };
    let across = |x: [Complex64; 2]| [-x[1].conj(), x[0].conj()];
    let v0 = unit(v);
    let v1 = across(v0);
    let u0 = unit(apply(v0));
    let mut u1 = across(u0);
    let small = dot(u1, apply(v1));
    if small.norm() > 0.0 {
        let phase = small / small.norm();
        u1 = [u1[0] * phase, u1[1] * phase];
    }
    let mut a = [[u0[0].conj(), u0[1].conj()], [u1[0].conj(), u1[1].conj()]];
    let mut b = [v0, v1];

    let turned = mat_mul_4x4(&kron_2x2(&a, &b), m)[1][1];
    if turned.norm() > 0.0 {
        let p = turned.conj() / turned.norm();
        a[0] = [a[0][0] * p, a[0][1] * p];
        b[0] = [b[0][0] * p.conj(), b[0][1] * p.conj()];
    }
    Some((a, b))
}

/// Per 2q matrix of `instructions` in reverse order, whether it is dense and the next gate
/// on each of its wires is a dense 2q gate too.
fn gauged_flags(instructions: &[Instruction], n: usize) -> Vec<bool> {
    let mut flags = Vec::with_capacity(instructions.len());
    let mut feeds_dense = vec![false; n];
    for inst in instructions.iter().rev() {
        let Instruction::Gate { gate, targets } = inst else {
            feeds_dense.fill(false);
            continue;
        };
        let mut visit = |q0: usize, q1: usize, m: &Mat4| {
            let dense = is_dense(m);
            flags.push(dense && feeds_dense[q0] && feeds_dense[q1]);
            feeds_dense[q0] = dense;
            feeds_dense[q1] = dense;
        };
        if let Gate::Fused2q(m) = gate {
            visit(targets[0], targets[1], m);
        } else if let Gate::Multi2q(data) = gate {
            for (q0, q1, m) in data.gates.iter().rev() {
                visit(*q0, *q1, m);
            }
        } else if matches!(gate, Gate::BatchPhase(_)) {
            // Its targets list the control alone.
            feeds_dense.fill(false);
        } else {
            for &q in targets {
                feeds_dense[q] = false;
            }
        }
    }
    flags
}

/// Rewrite the dense 2q gates whose two output wires both feed another dense 2q gate.
///
/// Such a gate `m` becomes `(a ⊗ b) m` in the shape [`simd::gauged_2q_enabled`] kernels
/// read, and the next gate on each wire absorbs the inverse. Every wire is back in its own
/// frame by the end of `instructions` and at any measurement, reset or classical control.
pub(super) fn gauge_dense_2q(instructions: &[Instruction], n: usize) -> Cow<'_, [Instruction]> {
    let mut flags = gauged_flags(instructions, n);
    if !flags.contains(&true) {
        return Cow::Borrowed(instructions);
    }
    let mut out = instructions.to_vec();
    let identity = Gate::Id.matrix_2x2();
    let mut undo: Vec<Option<Mat2>> = vec![None; n];
    let mut visit = |q0: usize, q1: usize, m: &mut Mat4| {
        if undo[q0].is_some() || undo[q1].is_some() {
            let a = undo[q0].take().unwrap_or(identity);
            let b = undo[q1].take().unwrap_or(identity);
            *m = mat_mul_4x4(m, &kron_2x2(&a, &b));
        }
        let gauged = flags.pop().expect("one flag for each 2q matrix");
        if !gauged || !is_dense(m) {
            return;
        }
        let Some((a, b)) = column_gauge(m) else {
            return;
        };
        *m = mat_mul_4x4(&kron_2x2(&a, &b), m);
        m[1][0] = ZERO;
        m[2][0] = ZERO;
        m[0][0].im = 0.0;
        m[3][0].im = 0.0;
        m[1][1].im = 0.0;
        undo[q0] = Some(adjoint_2x2(&a));
        undo[q1] = Some(adjoint_2x2(&b));
    };
    for inst in &mut out {
        let Instruction::Gate { gate, targets } = inst else {
            continue;
        };
        if let Gate::Fused2q(m) = gate {
            visit(targets[0], targets[1], m);
        } else if let Gate::Multi2q(data) = gate {
            for (q0, q1, m) in &mut data.gates {
                visit(*q0, *q1, m);
            }
        }
    }
    Cow::Owned(out)
}

/// Whether [`gauge_dense_2q`] pays for itself on this host at `n` qubits.
pub(super) fn enabled(n: usize) -> bool {
    n >= MIN_QUBITS_FOR_WIRE_GAUGE && simd::gauged_2q_enabled()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;
    use crate::circuit::Circuit;
    use crate::circuit::fusion::fuse_circuit;

    fn run(circuit: &Circuit, instructions: &[Instruction]) -> Vec<Complex64> {
        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        for instruction in instructions {
            sv.apply(instruction).unwrap();
        }
        sv.export_statevector().unwrap()
    }

    fn matrices(instructions: &[Instruction]) -> Vec<Mat4> {
        let mut out = Vec::new();
        for inst in instructions {
            match inst {
                Instruction::Gate {
                    gate: Gate::Fused2q(m),
                    ..
                } => out.push(**m),
                Instruction::Gate {
                    gate: Gate::Multi2q(data),
                    ..
                } => out.extend(data.gates.iter().map(|g| g.2)),
                _ => {}
            }
        }
        out
    }

    fn shaped(instructions: &[Instruction]) -> usize {
        matrices(instructions)
            .iter()
            .filter(|m| m[1][0] == ZERO && m[2][0] == ZERO && is_dense(m))
            .count()
    }

    fn assert_close(got: &[Complex64], want: &[Complex64], what: &str) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).norm() < 1e-12, "{what}, amplitude {i}: {g} != {w}");
        }
    }

    #[test]
    fn gauged_streams_keep_every_amplitude() {
        for n in [12usize, 14, 17] {
            for (what, circuit, least) in [
                ("qv", crate::circuits::quantum_volume_circuit(n, n, 42), 80),
                ("random", crate::circuits::random_circuit(n, 10, 42), 1),
                (
                    "hea",
                    crate::circuits::hardware_efficient_ansatz(n, 4, 42),
                    0,
                ),
                (
                    "brickwork",
                    crate::circuits::brickwork_circuit(n, 10, 42),
                    0,
                ),
                (
                    "diagonal mixed",
                    crate::circuits::diagonal_mixed_circuit(n, 6, 42),
                    0,
                ),
                (
                    "controlled rotation",
                    crate::circuits::controlled_rotation_circuit(n, 5, 42),
                    0,
                ),
            ] {
                let fused = fuse_circuit(&circuit, true);
                let gauged = gauge_dense_2q(&fused.instructions, n);
                let share = 100 * shaped(&gauged) / matrices(&gauged).len().max(1);
                assert!(share >= least, "{what} at {n}: {share}%");
                assert_close(
                    &run(&circuit, &gauged),
                    &run(&circuit, &circuit.instructions),
                    what,
                );
            }
        }
    }

    fn dense_pair(k: usize) -> Instruction {
        let t = 0.3 + k as f64 * 0.41;
        let local = |s: f64| {
            crate::gates::mat_mul_2x2(&Gate::Ry(t * s).matrix_2x2(), &Gate::Rz(t + s).matrix_2x2())
        };
        let m = mat_mul_4x4(
            &kron_2x2(&local(1.0), &local(1.7)),
            &mat_mul_4x4(&Gate::Cx.matrix_4x4(), &kron_2x2(&local(0.6), &local(2.3))),
        );
        Instruction::Gate {
            gate: Gate::Fused2q(Box::new(m)),
            targets: crate::circuit::smallvec![0, 1],
        }
    }

    #[test]
    fn frames_close_before_anything_that_reads_a_wire() {
        let gate = |gate: Gate, targets: &[usize]| Instruction::Gate {
            gate,
            targets: targets.iter().copied().collect(),
        };
        let phase_on_wire_1 = Gate::BatchPhase(Box::new(crate::gates::BatchPhaseData::new([(
            1,
            Complex64::new(0.0, 1.0),
        )])));
        for (what, between, gauges) in [
            ("nothing", None, true),
            ("a gate elsewhere", Some(gate(Gate::H, &[2])), true),
            ("a gate on a wire", Some(gate(Gate::H, &[1])), false),
            ("a structured pair", Some(gate(Gate::Cx, &[1, 2])), false),
            ("a batched phase", Some(gate(phase_on_wire_1, &[2])), false),
            (
                "a measurement",
                Some(Instruction::Measure {
                    qubit: 0,
                    classical_bit: 0,
                }),
                false,
            ),
            ("a reset", Some(Instruction::Reset { qubit: 1 }), false),
        ] {
            let mut circuit = Circuit::new(3, 1);
            circuit.instructions = vec![gate(Gate::H, &[2]), dense_pair(0)];
            circuit.instructions.extend(between);
            circuit.instructions.push(dense_pair(1));
            let gauged = gauge_dense_2q(&circuit.instructions, 3);
            assert_eq!(matches!(gauged, Cow::Owned(_)), gauges, "{what}");
            assert_close(
                &run(&circuit, &gauged),
                &run(&circuit, &circuit.instructions),
                what,
            );
        }
    }

    #[test]
    fn degenerate_columns_still_gauge() {
        let h = Gate::H.matrix_2x2();
        for m in [
            kron_2x2(&h, &h),
            mat_mul_4x4(&Gate::Cx.matrix_4x4(), &kron_2x2(&h, &h)),
            mat_mul_4x4(&kron_2x2(&h, &h), &Gate::Cx.matrix_4x4()),
            Gate::Swap.matrix_4x4(),
        ] {
            let (a, b) = column_gauge(&m).unwrap();
            let out = mat_mul_4x4(&kron_2x2(&a, &b), &m);
            assert!(out[1][0].norm() < 1e-15 && out[2][0].norm() < 1e-15);
            for z in [out[0][0], out[3][0], out[1][1]] {
                assert!(z.im.abs() < 1e-15, "{z}");
            }
        }
        let mut projector = kron_2x2(&h, &h);
        for row in &mut projector {
            row[0] = ZERO;
        }
        assert!(column_gauge(&projector).is_none());
    }
}
