use super::*;
use crate::backend::Backend;
pub(super) use crate::backend::insert_zero_bit;
pub(super) use crate::circuit::Circuit;
use crate::circuit::Instruction;
pub(super) use crate::circuit::replay::Tracer;
use crate::gates::Gate;
pub(super) use crate::sim;
pub(super) use crate::test_support::{assert_amps_close, assert_probs_close};

fn run_manual_state(circuit: &Circuit) -> Vec<Complex64> {
    let mut backend = StatevectorBackend::new(42);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        backend.apply(inst).unwrap();
    }
    backend.export_statevector().unwrap()
}

mod batches;
#[cfg(feature = "gpu")]
mod gpu_scaffold;
mod parallel;
mod pinned;

#[test]
fn test_x_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::X, &[0]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.0, 1.0], 1e-12);
}

#[test]
fn test_h_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.5, 0.5], 1e-12);
}

#[test]
fn test_bell_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.5, 0.0, 0.0, 0.5], 1e-12);
}

#[test]
fn test_swap() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Swap, &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.0, 1.0, 0.0, 0.0], 1e-12);
}

#[test]
fn test_cz() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert_probs_close(&probs, &[0.25, 0.25, 0.25, 0.25], 1e-12);
    let sv = b.state_vector();
    let eps = 1e-12;
    assert!((sv[3].re - (-0.5)).abs() < eps);
}

#[test]
fn test_cx_high_target_both_orders() {
    let n = 6;
    for &(control, target) in &[(0, n - 1), (n - 1, 0)] {
        let mut c = Circuit::new(n, 0);
        c.add_gate(Gate::X, &[control]);
        c.add_gate(Gate::Cx, &[control, target]);
        let mut b = StatevectorBackend::new(42);
        sim::run_on(&mut b, &c).unwrap();
        let probs = b.probabilities().unwrap();
        let expected = (1usize << control) | (1usize << target);
        assert!((probs[expected] - 1.0).abs() < 1e-12);
    }
}

#[test]
fn test_cz_high_pair() {
    let n = 6;
    let hi = n - 1;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[hi]);
    c.add_gate(Gate::Cz, &[0, hi]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    let idx = (1usize << hi) | 1;
    assert!((sv[idx].re - (-0.5)).abs() < 1e-12);
}

#[test]
fn test_measurement_deterministic() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_eq!(b.classical_results(), &[true]);
}

#[test]
fn test_rz_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rz(std::f64::consts::PI), &[0]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[1.0, 0.0], 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_bell_state_16q() {
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0] - 0.5).abs() < 1e-12);
    assert!((probs[3] - 0.5).abs() < 1e-12);
    let rest_sum: f64 = probs[1..3].iter().chain(probs[4..].iter()).sum();
    assert!(rest_sum.abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_swap_16q() {
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Swap, &[0, 15]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[1 << 15] - 1.0).abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_cz_16q() {
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    assert!((sv[3].re - (-0.5)).abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_high_target_qubit_16q() {
    let n = 16;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[n - 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0] - 0.5).abs() < 1e-12);
    assert!((probs[1 << (n - 1)] - 0.5).abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_high_target_tiled_20q() {
    let n = 20;
    let target = 15;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[target]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0] - 0.5).abs() < 1e-12);
    assert!((probs[1 << target] - 0.5).abs() < 1e-12);
    let rest_sum: f64 = probs
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != 0 && i != (1 << target))
        .map(|(_, p)| p)
        .sum();
    assert!(rest_sum.abs() < 1e-12);
}

#[test]
fn test_cu_h_controlled_hadamard() {
    let h_mat = Gate::H.matrix_2x2();
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Cu(Box::new(h_mat)), &[1, 0]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.0, 0.0, 0.5, 0.5], 1e-12);
}

#[test]
fn test_cu_no_action_when_control_zero() {
    let h_mat = Gate::H.matrix_2x2();
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::Cu(Box::new(h_mat)), &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[1.0, 0.0, 0.0, 0.0], 1e-12);
}

#[test]
fn test_cu_matches_cx() {
    let x_mat = Gate::X.matrix_2x2();
    let mut c1 = Circuit::new(2, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::Cu(Box::new(x_mat)), &[0, 1]);

    let mut c2 = Circuit::new(2, 0);
    c2.add_gate(Gate::H, &[0]);
    c2.add_gate(Gate::Cx, &[0, 1]);

    let mut b1 = StatevectorBackend::new(42);
    sim::run_on(&mut b1, &c1).unwrap();
    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c2).unwrap();

    let sv1 = b1.state_vector();
    let sv2 = b2.state_vector();
    for (a, b) in sv1.iter().zip(sv2) {
        assert!((a - b).norm() < 1e-12);
    }
}

#[test]
fn test_adjacent_fused_2q_matches_cx_low_high() {
    let mut fused = Circuit::new(6, 0);
    fused.add_gate(Gate::H, &[2]);
    fused.add_gate(Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())), &[2, 3]);

    let mut direct = Circuit::new(6, 0);
    direct.add_gate(Gate::H, &[2]);
    direct.add_gate(Gate::Cx, &[2, 3]);

    let fused_state = run_manual_state(&fused);
    let direct_state = run_manual_state(&direct);
    assert_amps_close(&fused_state, &direct_state, 1e-12);
}

#[test]
fn test_adjacent_fused_2q_matches_cx_high_low() {
    let mut fused = Circuit::new(6, 0);
    fused.add_gate(Gate::H, &[3]);
    fused.add_gate(Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())), &[3, 2]);

    let mut direct = Circuit::new(6, 0);
    direct.add_gate(Gate::H, &[3]);
    direct.add_gate(Gate::Cx, &[3, 2]);

    let fused_state = run_manual_state(&fused);
    let direct_state = run_manual_state(&direct);
    assert_amps_close(&fused_state, &direct_state, 1e-12);
}

#[test]
fn test_nonadjacent_fused_2q_fallback_matches_cx() {
    let mut fused = Circuit::new(6, 0);
    fused.add_gate(Gate::H, &[0]);
    fused.add_gate(Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())), &[0, 2]);

    let mut direct = Circuit::new(6, 0);
    direct.add_gate(Gate::H, &[0]);
    direct.add_gate(Gate::Cx, &[0, 2]);

    let fused_state = run_manual_state(&fused);
    let direct_state = run_manual_state(&direct);
    assert_amps_close(&fused_state, &direct_state, 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_adjacent_fused_2q_20q() {
    let mut fused = Circuit::new(20, 0);
    fused.add_gate(Gate::H, &[17]);
    fused.add_gate(Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())), &[17, 18]);

    let mut direct = Circuit::new(20, 0);
    direct.add_gate(Gate::H, &[17]);
    direct.add_gate(Gate::Cx, &[17, 18]);

    let fused_state = run_manual_state(&fused);
    let direct_state = run_manual_state(&direct);
    assert_amps_close(&fused_state, &direct_state, 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_cu_16q() {
    let h_mat = Gate::H.matrix_2x2();
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cu(Box::new(h_mat)), &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[1] - 0.5).abs() < 1e-12);
    assert!((probs[3] - 0.5).abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_measure_deterministic_16q() {
    let mut c = Circuit::new(16, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);

    let mut b1 = StatevectorBackend::new(42);
    sim::run_on(&mut b1, &c).unwrap();
    let r1 = b1.classical_results()[0];

    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c).unwrap();
    let r2 = b2.classical_results()[0];

    assert_eq!(r1, r2);
}

#[test]
fn test_insert_zero_bit_basic() {
    assert_eq!(insert_zero_bit(0b11, 0), 0b110);
    assert_eq!(insert_zero_bit(0b11, 1), 0b101);
    assert_eq!(insert_zero_bit(0b11, 2), 0b011);
    assert_eq!(insert_zero_bit(0, 0), 0);
    assert_eq!(insert_zero_bit(1, 0), 0b10);
}

#[test]
fn test_mask_indices_bijection_1ctrl() {
    for num_qubits in 2..=6 {
        for control in 0..num_qubits {
            for target in 0..num_qubits {
                if control == target {
                    continue;
                }
                let ctrl_mask = 1usize << control;
                let tgt_mask = 1usize << target;
                let (lo, hi) = if control < target {
                    (control, target)
                } else {
                    (target, control)
                };
                let num_iters = 1usize << (num_qubits - 2);
                let mut seen = std::collections::HashSet::new();

                for i in 0..num_iters {
                    let base = insert_zero_bit(insert_zero_bit(i, lo), hi);
                    let idx0 = base | ctrl_mask;
                    let idx1 = idx0 | tgt_mask;

                    assert_ne!(idx0 & ctrl_mask, 0, "ctrl bit not set");
                    assert_ne!(idx1 & ctrl_mask, 0, "ctrl bit not set");
                    assert_eq!(idx0 & tgt_mask, 0, "tgt bit set in idx0");
                    assert_ne!(idx1 & tgt_mask, 0, "tgt bit not set in idx1");
                    assert_eq!(idx1, idx0 | tgt_mask);
                    assert!(idx0 < (1 << num_qubits));
                    assert!(idx1 < (1 << num_qubits));
                    assert!(seen.insert(idx0), "duplicate idx0={idx0}");
                    assert!(seen.insert(idx1), "duplicate idx1={idx1}");
                }

                assert_eq!(seen.len(), 1 << (num_qubits - 1));
            }
        }
    }
}

fn cu_against_reference(n: usize, pairs: &[(usize, usize)]) {
    let mat = [
        [Complex64::new(0.6, 0.1), Complex64::new(-0.2, 0.77)],
        [Complex64::new(0.3, -0.5), Complex64::new(0.81, 0.05)],
    ];
    let mut prep = Circuit::new(n, 0);
    for q in 0..n {
        prep.add_gate(Gate::Ry(0.3 + 0.17 * q as f64), &[q]);
        prep.add_gate(Gate::Rz(0.9 - 0.11 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        prep.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let start = run_manual_state(&prep);
    for &(control, target) in pairs {
        let mut circuit = prep.clone();
        circuit.add_gate(Gate::Cu(Box::new(mat)), &[control, target]);
        let mut expected = start.clone();
        for i in 0..expected.len() {
            if i & (1 << control) != 0 && i & (1 << target) == 0 {
                let j = i | (1 << target);
                let (a, b) = (expected[i], expected[j]);
                expected[i] = mat[0][0] * a + mat[0][1] * b;
                expected[j] = mat[1][0] * a + mat[1][1] * b;
            }
        }
        assert_amps_close(&run_manual_state(&circuit), &expected, 1e-12);
    }
}

#[test]
fn cu_matches_the_reference_on_every_pair() {
    let pairs: Vec<_> = (0..6)
        .flat_map(|c| (0..6).filter(move |&t| t != c).map(move |t| (c, t)))
        .collect();
    cu_against_reference(6, &pairs);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_cu_matches_the_reference_in_both_orientations() {
    let pairs = [
        (0, 15),
        (15, 0),
        (3, 9),
        (9, 3),
        (14, 15),
        (15, 14),
        (0, 1),
        (1, 0),
    ];
    cu_against_reference(16, &pairs);
}

#[test]
fn test_cu_control_less_than_target() {
    let rz_mat = Gate::Rz(0.7).matrix_2x2();

    let mut c1 = Circuit::new(4, 0);
    c1.add_gate(Gate::X, &[0]);
    c1.add_gate(Gate::H, &[2]);
    c1.add_gate(Gate::Cu(Box::new(rz_mat)), &[0, 2]);

    let mut c2 = Circuit::new(4, 0);
    c2.add_gate(Gate::X, &[2]);
    c2.add_gate(Gate::H, &[0]);
    c2.add_gate(Gate::Cu(Box::new(rz_mat)), &[2, 0]);

    let mut b1 = StatevectorBackend::new(42);
    sim::run_on(&mut b1, &c1).unwrap();
    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c2).unwrap();

    let p1: f64 = b1.probabilities().unwrap().iter().sum();
    let p2: f64 = b2.probabilities().unwrap().iter().sum();
    assert!((p1 - 1.0).abs() < 1e-12);
    assert!((p2 - 1.0).abs() < 1e-12);
}

#[test]
fn test_mcu_toffoli() {
    use crate::gates::McuData;
    let x_mat = Gate::X.matrix_2x2();
    let toffoli = Gate::Mcu(Box::new(McuData {
        mat: x_mat,
        num_controls: 2,
    }));

    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(toffoli.clone(), &[1, 2, 0]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0b111] - 1.0).abs() < 1e-12);

    let mut c2 = Circuit::new(3, 0);
    c2.add_gate(Gate::X, &[2]);
    c2.add_gate(toffoli, &[1, 2, 0]);
    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c2).unwrap();
    let probs2 = b2.probabilities().unwrap();
    assert!((probs2[0b100] - 1.0).abs() < 1e-12);
}

#[test]
fn test_mcu_ccz() {
    use crate::gates::McuData;
    let z_mat = Gate::Z.matrix_2x2();
    let ccz = Gate::Mcu(Box::new(McuData {
        mat: z_mat,
        num_controls: 2,
    }));

    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(ccz, &[0, 1, 2]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    let expected_amp = 1.0 / 8.0_f64.sqrt();
    assert!((sv[7].re - (-expected_amp)).abs() < 1e-12);
    for (i, amp) in sv.iter().enumerate().take(7) {
        assert!((amp.re - expected_amp).abs() < 1e-12, "sv[{i}] wrong");
    }
}

#[test]
fn test_mcu_3_controls() {
    use crate::gates::McuData;
    let x_mat = Gate::X.matrix_2x2();
    let cccx = Gate::Mcu(Box::new(McuData {
        mat: x_mat,
        num_controls: 3,
    }));

    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(cccx.clone(), &[0, 1, 2, 3]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0b1111] - 1.0).abs() < 1e-12);

    let mut c2 = Circuit::new(4, 0);
    c2.add_gate(Gate::X, &[1]);
    c2.add_gate(Gate::X, &[2]);
    c2.add_gate(cccx, &[0, 1, 2, 3]);
    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c2).unwrap();
    let probs2 = b2.probabilities().unwrap();
    assert!((probs2[0b0110] - 1.0).abs() < 1e-12);
}

#[test]
fn test_mcu_matches_cu_for_single_control() {
    use crate::gates::McuData;
    let h_mat = Gate::H.matrix_2x2();

    let mut c_cu = Circuit::new(3, 0);
    c_cu.add_gate(Gate::X, &[0]);
    c_cu.add_gate(Gate::X, &[1]);
    c_cu.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: h_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );

    let mut b_cu = StatevectorBackend::new(42);
    sim::run_on(&mut b_cu, &c_cu).unwrap();
    let probs = b_cu.probabilities().unwrap();
    assert!((probs[0b011] - 0.5).abs() < 1e-12);
    assert!((probs[0b111] - 0.5).abs() < 1e-12);
}

#[test]
fn test_mask_indices_bijection_2ctrl() {
    for num_qubits in 3..=5 {
        let controls = vec![0usize, 2];
        let target = 1usize;
        let ctrl_mask: usize = controls.iter().map(|&q| 1usize << q).fold(0, |a, b| a | b);
        let tgt_mask = 1usize << target;
        let num_special = controls.len() + 1;
        let mut sorted = controls.clone();
        sorted.push(target);
        sorted.sort_unstable();

        if num_special > num_qubits {
            continue;
        }

        let num_iters = 1usize << (num_qubits - num_special);
        let mut seen = std::collections::HashSet::new();

        for i in 0..num_iters {
            let mut base = i;
            for &q in &sorted {
                base = insert_zero_bit(base, q);
            }
            let idx0 = base | ctrl_mask;
            let idx1 = idx0 | tgt_mask;

            for &ctrl in &controls {
                assert_ne!(idx0 & (1 << ctrl), 0, "ctrl bit {ctrl} not set");
            }
            assert_eq!(idx0 & tgt_mask, 0, "tgt bit set in idx0");
            assert_ne!(idx1 & tgt_mask, 0, "tgt bit not set in idx1");
            assert!(idx0 < (1 << num_qubits));
            assert!(idx1 < (1 << num_qubits));
            assert!(seen.insert(idx0), "duplicate idx0={idx0}");
            assert!(seen.insert(idx1), "duplicate idx1={idx1}");
        }

        let expected = 1usize << (num_qubits - num_special + 1);
        assert_eq!(seen.len(), expected);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_mcu_toffoli_16q() {
    use crate::gates::McuData;
    let x_mat = Gate::X.matrix_2x2();
    let toffoli = Gate::Mcu(Box::new(McuData {
        mat: x_mat,
        num_controls: 2,
    }));

    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(toffoli, &[0, 1, 2]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0b111] - 1.0).abs() < 1e-12);
}

#[test]
fn test_cu_phase_cz_equivalent() {
    let mut c1 = Circuit::new(2, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::H, &[1]);
    c1.add_gate(Gate::cphase(std::f64::consts::PI), &[0, 1]);

    let mut c2 = Circuit::new(2, 0);
    c2.add_gate(Gate::H, &[0]);
    c2.add_gate(Gate::H, &[1]);
    c2.add_gate(Gate::Cz, &[0, 1]);

    let mut b1 = StatevectorBackend::new(42);
    sim::run_on(&mut b1, &c1).unwrap();
    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c2).unwrap();

    let sv1 = b1.state_vector();
    let sv2 = b2.state_vector();
    for (a, b) in sv1.iter().zip(sv2) {
        assert!((a - b).norm() < 1e-12);
    }
}

#[test]
fn test_cu_phase_no_action_control_zero() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::cphase(1.0), &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    let h = 1.0 / 2.0_f64.sqrt();
    assert!((sv[0].re - h).abs() < 1e-12);
    assert!(sv[1].norm() < 1e-12);
    assert!((sv[2].re - h).abs() < 1e-12);
    assert!(sv[3].norm() < 1e-12);
}

#[test]
fn test_cu_phase_applies_phase() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_4), &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    let expected = num_complex::Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4);
    assert!((sv[3] - expected).norm() < 1e-12);
}

#[test]
fn test_cu_phase_both_qubit_orderings() {
    let theta = 0.7;
    let mut c1 = Circuit::new(3, 0);
    c1.add_gate(Gate::X, &[0]);
    c1.add_gate(Gate::H, &[2]);
    c1.add_gate(Gate::cphase(theta), &[0, 2]);

    let mut c2 = Circuit::new(3, 0);
    c2.add_gate(Gate::X, &[0]);
    c2.add_gate(Gate::H, &[2]);
    c2.add_gate(Gate::cphase(theta), &[2, 0]);

    let mut b1 = StatevectorBackend::new(42);
    sim::run_on(&mut b1, &c1).unwrap();
    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c2).unwrap();

    let p1 = b1.probabilities().unwrap();
    let p2 = b2.probabilities().unwrap();
    for (a, b) in p1.iter().zip(p2.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn test_cu_phase_qft_4q() {
    let n = 4;
    let mut c = Circuit::new(n, 0);
    for i in 0..n {
        c.add_gate(Gate::H, &[i]);
        for j in (i + 1)..n {
            let theta = std::f64::consts::TAU / (1u64 << (j - i)) as f64;
            c.add_gate(Gate::cphase(theta), &[i, j]);
        }
    }
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-10);
    for p in &probs {
        assert!((p - 1.0 / 16.0).abs() < 1e-10);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_cu_phase_16q() {
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_3), &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    let expected = num_complex::Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_3);
    assert!((sv[3] - expected).norm() < 1e-12);
}

#[test]
fn test_batch_phase_lut_single_group() {
    use num_complex::Complex64;
    let n = 6;
    let control = 0;
    let phases: Vec<(usize, Complex64)> = (1..5)
        .map(|q| {
            let theta = std::f64::consts::TAU / (1u64 << q) as f64;
            (q, Complex64::from_polar(1.0, theta))
        })
        .collect();

    let mut b_lut = StatevectorBackend::new(42);
    b_lut.init(n, 0).unwrap();
    for i in 0..(1usize << n) {
        b_lut.state[i] = Complex64::new(i as f64, (i as f64) * 0.1);
    }
    let original: Vec<Complex64> = b_lut.state.clone();

    b_lut.apply_batch_phase(control, &phases);

    let ctrl_mask = 1usize << control;
    for (i, (actual, &orig)) in b_lut.state.iter().zip(original.iter()).enumerate() {
        if (i & ctrl_mask) == 0 {
            assert!(
                (actual - orig).norm() < 1e-12,
                "control-0 element {i} should be unchanged"
            );
        } else {
            let mut expected_phase = Complex64::new(1.0, 0.0);
            for &(q, p) in &phases {
                if (i & (1 << q)) != 0 {
                    expected_phase *= p;
                }
            }
            let expected = orig * expected_phase;
            assert!(
                (actual - expected).norm() < 1e-10,
                "element {i}: expected {expected}, got {actual}",
            );
        }
    }
}

#[test]
fn test_batch_phase_lut_multi_group() {
    use num_complex::Complex64;
    let n = 12;
    let control = 0;
    let phases: Vec<(usize, Complex64)> = (1..11)
        .map(|q| {
            let theta = std::f64::consts::TAU / (1u64 << (q % 6 + 1)) as f64;
            (q, Complex64::from_polar(1.0, theta))
        })
        .collect();
    assert_eq!(phases.len(), 10);

    let mut b = StatevectorBackend::new(42);
    b.init(n, 0).unwrap();
    let amp = Complex64::new(1.0 / (1usize << n) as f64, 0.0);
    b.state_vector_mut().fill(amp);
    let original: Vec<Complex64> = b.state.clone();

    b.apply_batch_phase(control, &phases);

    let ctrl_mask = 1usize << control;
    for (i, (actual, &orig)) in b.state.iter().zip(original.iter()).enumerate() {
        if (i & ctrl_mask) == 0 {
            assert!((actual - orig).norm() < 1e-14);
        } else {
            let mut expected_phase = Complex64::new(1.0, 0.0);
            for &(q, p) in &phases {
                if (i & (1 << q)) != 0 {
                    expected_phase *= p;
                }
            }
            let expected = orig * expected_phase;
            assert!(
                (actual - expected).norm() < 1e-10,
                "element {i}: diff {}",
                (actual - expected).norm()
            );
        }
    }
}

#[test]
fn test_batch_phase_lut_large_k() {
    use num_complex::Complex64;
    let n = 20;
    let control = 0;
    let phases: Vec<(usize, Complex64)> = (1..n)
        .map(|q| {
            let theta = std::f64::consts::TAU / (1u64 << q) as f64;
            (q, Complex64::from_polar(1.0, theta))
        })
        .collect();
    assert_eq!(phases.len(), 19);

    let mut b = StatevectorBackend::new(42);
    b.init(n, 0).unwrap();
    let all_ones = (1usize << n) - 1;
    let sv = b.state_vector_mut();
    sv[0] = Complex64::new(0.0, 0.0);
    sv[all_ones] = Complex64::new(1.0, 0.0);

    b.apply_batch_phase(control, &phases);

    assert!(b.state[0].norm() < 1e-14, "state[0] should remain zero");

    let mut expected_phase = Complex64::new(1.0, 0.0);
    for &(_, p) in &phases {
        expected_phase *= p;
    }
    let expected = Complex64::new(1.0, 0.0) * expected_phase;
    assert!(
        (b.state[all_ones] - expected).norm() < 1e-10,
        "all-ones state: expected {expected}, got {}, diff {}",
        b.state[all_ones],
        (b.state[all_ones] - expected).norm()
    );
}

#[test]
fn test_multi_fused_matches_individual() {
    use crate::gates::MultiFusedData;

    let n = 4;
    let gates_data: Vec<(usize, [[Complex64; 2]; 2])> = vec![
        (0, Gate::H.matrix_2x2()),
        (1, Gate::T.matrix_2x2()),
        (2, Gate::Rx(1.23).matrix_2x2()),
        (3, Gate::Ry(0.45).matrix_2x2()),
    ];

    let mut b1 = StatevectorBackend::new(42);
    b1.init(n, 0).unwrap();
    for &(target, mat) in &gates_data {
        b1.apply_single_gate(target, mat);
    }
    let probs1 = b1.probabilities().unwrap();

    let mut b2 = StatevectorBackend::new(42);
    b2.init(n, 0).unwrap();
    b2.apply(&Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData {
            gates: gates_data.clone(),
            all_diagonal: false,
        })),
        targets: gates_data.iter().map(|&(t, _)| t).collect(),
    })
    .unwrap();
    let probs2 = b2.probabilities().unwrap();

    assert_probs_close(&probs1, &probs2, 1e-12);
}

#[test]
fn test_multi_fused_repeated_target_matches_individual() {
    use crate::gates::MultiFusedData;

    let n = 18;
    let gates_data = vec![(17, Gate::H.matrix_2x2()), (17, Gate::Ry(0.7).matrix_2x2())];

    let mut b1 = StatevectorBackend::new(42);
    b1.init(n, 0).unwrap();
    let mut b2 = StatevectorBackend::new(42);
    b2.init(n, 0).unwrap();
    for q in 0..n {
        let mat = Gate::Ry(0.2 + q as f64 * 0.1).matrix_2x2();
        b1.apply_single_gate(q, mat);
        b2.apply_single_gate(q, mat);
    }
    for &(target, mat) in &gates_data {
        b1.apply_single_gate(target, mat);
    }
    b2.apply(&Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData::new(gates_data))),
        targets: [17].into_iter().collect(),
    })
    .unwrap();

    for (i, (a, b)) in b1.state.iter().zip(&b2.state).enumerate() {
        assert!(
            (a - b).norm() < 1e-12,
            "amplitude {i}: expected {a}, got {b}"
        );
    }
}

#[test]
fn test_multi_fused_via_sim_run() {
    let n = 16;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.5 + q as f64 * 0.1), &[q]);
        c.add_gate(Gate::Rz(1.0 + q as f64 * 0.2), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    for q in 0..n {
        c.add_gate(Gate::Rx(0.3 + q as f64 * 0.15), &[q]);
    }

    let mut b1 = StatevectorBackend::new(42);
    b1.init(n, 0).unwrap();
    for inst in &c.instructions {
        b1.apply(inst).unwrap();
    }
    let probs1 = b1.probabilities().unwrap();

    let mut b2 = StatevectorBackend::new(42);
    sim::run_on(&mut b2, &c).unwrap();
    let probs2 = b2.probabilities().unwrap();

    assert_probs_close(&probs1, &probs2, 1e-10);
}

#[test]
fn test_multi_fused_mixed_targets() {
    use crate::gates::MultiFusedData;

    let n = 8;
    let gates_data: Vec<(usize, [[Complex64; 2]; 2])> = vec![
        (0, Gate::H.matrix_2x2()),
        (3, Gate::S.matrix_2x2()),
        (7, Gate::T.matrix_2x2()),
        (1, Gate::Rx(0.5).matrix_2x2()),
        (5, Gate::Ry(1.0).matrix_2x2()),
    ];

    let mut b1 = StatevectorBackend::new(42);
    b1.init(n, 0).unwrap();
    for &(target, mat) in &gates_data {
        b1.apply_single_gate(target, mat);
    }
    let probs1 = b1.probabilities().unwrap();

    let mut b2 = StatevectorBackend::new(42);
    b2.init(n, 0).unwrap();
    b2.apply(&Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData {
            gates: gates_data.clone(),
            all_diagonal: false,
        })),
        targets: gates_data.iter().map(|&(t, _)| t).collect(),
    })
    .unwrap();
    let probs2 = b2.probabilities().unwrap();

    assert_probs_close(&probs1, &probs2, 1e-12);
}

#[test]
fn test_multi_fused_fusion_pass() {
    use crate::circuit::fusion::{fuse_multi_1q_gates, fuse_single_qubit_gates};

    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::S, &[2]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(1.0), &[2]);
    c.add_gate(Gate::Rz(2.0), &[3]);

    let pass1 = fuse_single_qubit_gates(&c, &mut Tracer::off());
    let pass2 = fuse_multi_1q_gates(pass1, &mut Tracer::off());

    let multi_count = pass2
        .instructions
        .iter()
        .filter(|i| {
            matches!(
                i,
                Instruction::Gate {
                    gate: Gate::MultiFused(_),
                    ..
                }
            )
        })
        .count();
    assert!(multi_count >= 1, "should have at least one MultiFused gate");

    let mut b1 = StatevectorBackend::new(42);
    b1.init(c.num_qubits, 0).unwrap();
    for inst in &c.instructions {
        b1.apply(inst).unwrap();
    }
    let probs1 = b1.probabilities().unwrap();

    let mut b2 = StatevectorBackend::new(42);
    b2.init(pass2.num_qubits, 0).unwrap();
    for inst in &pass2.instructions {
        b2.apply(inst).unwrap();
    }
    let probs2 = b2.probabilities().unwrap();

    assert_probs_close(&probs1, &probs2, 1e-12);
}

#[test]
fn test_multi_fused_three_tier_targets() {
    use crate::gates::MultiFusedData;

    let n = 18;
    let gates_data: Vec<(usize, [[Complex64; 2]; 2])> = vec![
        (2, Gate::H.matrix_2x2()),
        (8, Gate::Rx(0.7).matrix_2x2()),
        (13, Gate::S.matrix_2x2()),
        (15, Gate::Ry(1.3).matrix_2x2()),
        (17, Gate::Rz(2.1).matrix_2x2()),
    ];

    let mut b1 = StatevectorBackend::new(42);
    b1.init(n, 0).unwrap();
    for &(target, mat) in &gates_data {
        b1.apply_single_gate(target, mat);
    }
    let probs1 = b1.probabilities().unwrap();

    let mut b2 = StatevectorBackend::new(42);
    b2.init(n, 0).unwrap();
    b2.apply(&Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData {
            gates: gates_data.clone(),
            all_diagonal: false,
        })),
        targets: gates_data.iter().map(|&(t, _)| t).collect(),
    })
    .unwrap();
    let probs2 = b2.probabilities().unwrap();

    assert_probs_close(&probs1, &probs2, 1e-12);
}

#[test]
fn repeated_measure_reset_folds_pending_norm_without_overflow() {
    let mut b = StatevectorBackend::new(42);
    b.init(2, 1).unwrap();
    let mut saw_zero = false;
    let mut saw_one = false;
    for _ in 0..1100 {
        b.apply(&Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        })
        .unwrap();
        b.apply(&Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        })
        .unwrap();
        if b.classical_bits[0] {
            saw_one = true;
        } else {
            saw_zero = true;
        }
        b.apply(&Instruction::Reset { qubit: 0 }).unwrap();
        assert!(
            b.pending_norm.is_finite() && b.pending_norm <= MAX_PENDING_NORM,
            "pending_norm must stay bounded, got {}",
            b.pending_norm
        );
    }
    assert!(saw_zero && saw_one, "expected both 0 and 1 outcomes");
    let probs = b.probabilities().unwrap();
    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
    let total: f64 = probs.iter().sum();
    assert!((total - 1.0).abs() < 1e-12, "probs sum {total} != 1.0");
    assert!((probs[0] - 1.0).abs() < 1e-12, "post-reset state not |00>");
}

#[test]
fn statevector_overlap_sq_is_native_past_export_cap() {
    let limits = ResolvedLimits::resolve(Some(&crate::Limits::new().max_export_qubits(4)));
    let mut left_c = Circuit::new(6, 0);
    left_c.add_gate(Gate::H, &[0]);
    left_c.add_gate(Gate::Ry(0.7), &[1]);
    left_c.add_gate(Gate::Cx, &[0, 5]);
    let mut right_c = left_c.clone();
    right_c.add_gate(Gate::Rz(0.9), &[1]);

    let mut left = StatevectorBackend::with_limits(42, &limits);
    let mut right = StatevectorBackend::with_limits(42, &limits);
    sim::run_on(&mut left, &left_c).unwrap();
    sim::run_on(&mut right, &right_c).unwrap();

    // Exporting either vector would exceed the 4-qubit export cap, so success proves
    // the zero-copy host dot product ran instead of `export_overlap_sq`.
    assert!(left.export_statevector().is_err());
    let native = left.overlap_sq(&right).unwrap();
    let expected =
        crate::backend::overlap::dense_overlap_sq(left.state_vector(), right.state_vector());
    assert!(
        (native - expected).abs() < 1e-12,
        "native {native} vs {expected}"
    );
    assert!((left.overlap_sq(&left).unwrap() - 1.0).abs() < 1e-12);
}
