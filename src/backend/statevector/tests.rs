use super::*;
use crate::backend::insert_zero_bit;
use crate::circuit::Circuit;
use crate::circuit::plan::Tracer;
use crate::sim;
use crate::test_support::{assert_amps_close, assert_probs_close};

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
        circuit.add_gate(Gate::cu(mat), &[control, target]);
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
    for i in 0..(1usize << n) {
        b.state[i] = Complex64::new(1.0 / (1usize << n) as f64, 0.0);
    }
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
    b.state[0] = Complex64::new(0.0, 0.0);
    let all_ones = (1usize << n) - 1;
    b.state[all_ones] = Complex64::new(1.0, 0.0);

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

// ---- High-qubit parallel correctness tests ----
//
// These tests target specific parallel code paths at and above the
// PARALLEL_THRESHOLD_QUBITS (15) boundary to validate that Rayon-parallelized
// kernels produce identical results to sequential execution.

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_threshold_boundary_15q() {
    let mut c = Circuit::new(15, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!((probs[0] - 0.5).abs() < 1e-12);
    assert!((probs[3] - 0.5).abs() < 1e-12);
    let rest_sum: f64 = probs
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != 0 && i != 3)
        .map(|(_, p)| p)
        .sum();
    assert!(rest_sum.abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_batch_phase_16q() {
    use std::f64::consts::PI;
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::H, &[0]);
    for target in 1..8 {
        let theta = PI / (1u64 << target) as f64;
        c.add_gate(Gate::cphase(theta), &[0, target]);
    }
    let mut b_par = StatevectorBackend::new(42);
    sim::run_on(&mut b_par, &c).unwrap();
    let probs_par = b_par.probabilities().unwrap();

    let mut b_seq = StatevectorBackend::new(42);
    b_seq.init(16, 0).unwrap();
    for instr in &c.instructions {
        b_seq.apply(instr).unwrap();
    }
    let probs_seq = b_seq.probabilities().unwrap();

    assert_probs_close(&probs_par, &probs_seq, 1e-10);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_diagonal_gates_16q() {
    let mut c = Circuit::new(16, 0);
    for q in 0..16 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Z, &[0]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::T, &[7]);
    c.add_gate(Gate::P(std::f64::consts::FRAC_PI_3), &[11]);
    c.add_gate(Gate::Rz(1.5), &[15]);

    let mut b_par = StatevectorBackend::new(42);
    sim::run_on(&mut b_par, &c).unwrap();
    let probs_par = b_par.probabilities().unwrap();

    let mut b_seq = StatevectorBackend::new(42);
    b_seq.init(16, 0).unwrap();
    for instr in &c.instructions {
        b_seq.apply(instr).unwrap();
    }
    let probs_seq = b_seq.probabilities().unwrap();

    assert_probs_close(&probs_par, &probs_seq, 1e-10);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_multi_fused_three_tier_20q() {
    let mut c = Circuit::new(20, 0);
    for q in 0..20 {
        c.add_gate(Gate::H, &[q]);
    }
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    let expected = 1.0 / (1u64 << 20) as f64;
    for (i, &p) in probs.iter().enumerate() {
        assert!(
            (p - expected).abs() < 1e-10,
            "prob[{i}] = {p}, expected {expected}"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_cphase_distant_16q() {
    let mut c = Circuit::new(16, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[15]);
    c.add_gate(Gate::cphase(std::f64::consts::PI), &[15, 0]);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let sv = b.state_vector();
    let idx_00 = 1 << 15;
    let idx_11 = (1 << 15) | 1;
    let h = std::f64::consts::FRAC_1_SQRT_2;
    assert!((sv[idx_00].re - h).abs() < 1e-12);
    assert!((sv[idx_11].re - (-h)).abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_multi_2q_20q() {
    let mut c = Circuit::new(20, 0);
    for q in 0..20 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in (0..19).step_by(2) {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut b_par = StatevectorBackend::new(42);
    sim::run_on(&mut b_par, &c).unwrap();
    let probs_par = b_par.probabilities().unwrap();

    let mut b_seq = StatevectorBackend::new(42);
    b_seq.init(20, 0).unwrap();
    for instr in &c.instructions {
        b_seq.apply(instr).unwrap();
    }
    let probs_seq = b_seq.probabilities().unwrap();

    assert_probs_close(&probs_par, &probs_seq, 1e-10);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_measure_deterministic_20q() {
    let mut c = Circuit::new(20, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let bits = b.classical_results();
    assert!(bits[0], "qubit 0 in |1> must measure 1");
    let probs = b.probabilities().unwrap();
    assert!((probs[1] - 1.0).abs() < 1e-12);
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_all_identity_20q() {
    let mut c = Circuit::new(20, 0);
    for q in 0..20 {
        c.add_gate(Gate::Id, &[q]);
    }
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!(
        (probs[0] - 1.0).abs() < 1e-12,
        "all-identity must stay |0...0>"
    );
    for (i, &p) in probs.iter().enumerate().skip(1) {
        assert!(p.abs() < 1e-14, "prob[{i}] should be 0, got {p}");
    }
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_self_inverse_cancel_20q() {
    let mut c = Circuit::new(20, 0);
    for q in 0..20 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..19 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in (0..19).rev() {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..20 {
        c.add_gate(Gate::H, &[q]);
    }
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!(
        (probs[0] - 1.0).abs() < 1e-10,
        "H-CX-CXinv-H must cancel to |0...0>, got prob[0]={}",
        probs[0]
    );
}

#[cfg(feature = "parallel")]
#[test]
fn test_parallel_conditional_gate_16q() {
    use crate::circuit::{ClassicalCondition, smallvec};
    let mut c = Circuit::new(16, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![15],
    });
    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let bits = b.classical_results();
    assert!(bits[0], "q[0] was |1>, must measure 1");
    let probs = b.probabilities().unwrap();
    let idx_both = 1 | (1 << 15);
    assert!(
        (probs[idx_both] - 1.0).abs() < 1e-12,
        "conditional X on q[15] should fire; expected |1...01>, got prob[{}]={}",
        idx_both,
        probs[idx_both]
    );
}

// ── Deferred measurement normalization tests ──

#[test]
fn test_deferred_norm_single_measure() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);

    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();

    assert!(
        b.pending_norm != 1.0,
        "pending_norm should be deferred after superposition measurement"
    );

    let probs = b.probabilities().unwrap();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-12,
        "probabilities must sum to 1.0, got {}",
        sum
    );
    let outcome = b.classical_results()[0];
    let expected_idx = if outcome { 1 } else { 0 };
    assert!(
        (probs[expected_idx] - 1.0).abs() < 1e-12,
        "after measure, collapsed state prob[{}]={}, expected 1.0",
        expected_idx,
        probs[expected_idx]
    );
}

#[test]
fn test_deferred_norm_multi_measure() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);

    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();

    let bits = b.classical_results();
    assert!(bits[0], "q[0] was |1>");
    assert!(bits[1], "q[1] was |1>");

    let probs = b.probabilities().unwrap();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-12,
        "probabilities must sum to 1.0 after 2 measurements, got {}",
        sum
    );
    assert!(
        (probs[3] - 1.0).abs() < 1e-12,
        "state should be |11>; prob[3]={}",
        probs[3]
    );
}

#[test]
fn test_deferred_norm_gate_after_measure() {
    let mut c = Circuit::new(3, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_gate(Gate::H, &[1]);

    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();

    assert!(b.classical_results()[0], "q[0] was |1>");

    let probs = b.probabilities().unwrap();
    let sum: f64 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-12,
        "probabilities must sum to 1.0, got {}",
        sum
    );
    // State: q0=|1>, q1=H|0>=(|0>+|1>)/sqrt2, q2=|0>
    // -> |001> and |011> each with prob 0.5
    assert!(
        (probs[0b001] - 0.5).abs() < 1e-12,
        "expected prob[001]=0.5, got {}",
        probs[0b001]
    );
    assert!(
        (probs[0b011] - 0.5).abs() < 1e-12,
        "expected prob[011]=0.5, got {}",
        probs[0b011]
    );
}

#[test]
fn test_deferred_norm_export_statevector() {
    use num_complex::Complex64;

    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);

    let mut b = StatevectorBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();

    let sv = b.export_statevector().unwrap();
    let norm: f64 = sv.iter().map(|c| c.norm_sqr()).sum();
    assert!(
        (norm - 1.0).abs() < 1e-12,
        "exported statevector must be normalized, got norm={}",
        norm
    );
    assert!(
        (sv[1] - Complex64::new(1.0, 0.0)).norm() < 1e-12,
        "state should be |1>, got sv[1]={:?}",
        sv[1]
    );
}

// `apply_batch_phase` vs an independent reference. At 6 qubits the sequential path
// runs, so a BMI2+FMA host exercises `apply_batch_phase_bmi2` and others the scalar
// fallback.
#[test]
fn batch_phase_matches_independent_reference() {
    use crate::circuit::{Instruction, SmallVec, smallvec};
    use crate::gates::{BatchPhaseData, Gate};

    let n = 6usize;
    let control = 1usize;
    let entries: [(usize, Complex64); 3] = [
        (0, Complex64::from_polar(1.0, 0.37)),
        (2, Complex64::from_polar(1.0, -0.91)),
        (4, Complex64::from_polar(1.0, 1.25)),
    ];

    let mut backend = StatevectorBackend::new(42);
    backend.init(n, 0).unwrap();
    for q in 0..n {
        let targets: SmallVec<[usize; 4]> = smallvec![q];
        backend
            .apply(&Instruction::Gate {
                gate: Gate::H,
                targets,
            })
            .unwrap();
    }
    let mut phases: SmallVec<[(usize, Complex64); 8]> = smallvec![];
    for &(tq, ph) in &entries {
        phases.push((tq, ph));
    }
    let ctrl_targets: SmallVec<[usize; 4]> = smallvec![control];
    backend
        .apply(&Instruction::Gate {
            gate: Gate::BatchPhase(Box::new(BatchPhaseData { phases })),
            targets: ctrl_targets,
        })
        .unwrap();
    let got = backend.export_statevector().unwrap();

    let amp0 = Complex64::new((1.0 / (1u64 << n) as f64).sqrt(), 0.0);
    let dim = 1usize << n;
    let mut expected = vec![amp0; dim];
    for (i, e) in expected.iter_mut().enumerate() {
        if (i >> control) & 1 == 1 {
            for &(tq, ph) in &entries {
                if (i >> tq) & 1 == 1 {
                    *e *= ph;
                }
            }
        }
    }
    assert_amps_close(&got, &expected, 1e-12);
}

// `apply_diagonal_batch` vs an independent reference at the parallel threshold, so a
// BMI2+FMA host exercises `diagonal_batch_tile_bmi2` and others
// `diagonal_batch_tile_scalar`. All three entry kinds appear, and the qubits are spread
// past `DIAG_BATCH_MAX_QUBITS_PER_GROUP` so more than one group is built.
#[test]
fn diagonal_batch_par_matches_independent_reference() {
    use crate::circuit::{Instruction, SmallVec, smallvec};
    use crate::gates::{DiagEntry, DiagonalBatchData, Gate};

    let n = 15usize;
    let entries = vec![
        DiagEntry::Phase1q {
            qubit: 0,
            d0: Complex64::from_polar(1.0, 0.21),
            d1: Complex64::from_polar(1.0, -0.64),
        },
        DiagEntry::Phase2q {
            q0: 3,
            q1: 11,
            phase: Complex64::from_polar(1.0, 1.07),
        },
        DiagEntry::Parity2q {
            q0: 5,
            q1: 13,
            same: Complex64::from_polar(1.0, -0.33),
            diff: Complex64::from_polar(1.0, 0.33),
        },
    ];

    let mut backend = StatevectorBackend::new(42);
    backend.init(n, 0).unwrap();
    for q in 0..n {
        let targets: SmallVec<[usize; 4]> = smallvec![q];
        backend
            .apply(&Instruction::Gate {
                gate: Gate::H,
                targets,
            })
            .unwrap();
    }
    let targets: SmallVec<[usize; 4]> = (0..n).collect();
    backend
        .apply(&Instruction::Gate {
            gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData {
                entries: entries.clone(),
            })),
            targets,
        })
        .unwrap();
    let got = backend.export_statevector().unwrap();

    let amp0 = Complex64::new((1.0 / (1u64 << n) as f64).sqrt(), 0.0);
    let mut expected = vec![amp0; 1usize << n];
    for (i, e) in expected.iter_mut().enumerate() {
        for entry in &entries {
            match entry {
                DiagEntry::Phase1q { qubit, d0, d1 } => {
                    *e *= if (i >> qubit) & 1 == 1 { *d1 } else { *d0 };
                }
                DiagEntry::Phase2q { q0, q1, phase } => {
                    if (i >> q0) & 1 == 1 && (i >> q1) & 1 == 1 {
                        *e *= phase;
                    }
                }
                DiagEntry::Parity2q { q0, q1, same, diff } => {
                    let parity = ((i >> q0) ^ (i >> q1)) & 1;
                    *e *= if parity == 0 { *same } else { *diff };
                }
            }
        }
    }
    assert_amps_close(&got, &expected, 1e-12);
}

// Setup shared by the high-target rows below: a state with distinct amplitudes
// on every basis index, past the parallel threshold.
#[cfg(feature = "parallel")]
fn spread_state_backend(n: usize) -> StatevectorBackend {
    use crate::circuit::{Instruction, SmallVec, smallvec};
    use crate::gates::Gate;

    let mut backend = StatevectorBackend::new(42);
    backend.init(n, 1).unwrap();
    for q in 0..n {
        let targets: SmallVec<[usize; 4]> = smallvec![q];
        backend
            .apply(&Instruction::Gate {
                gate: Gate::Ry(0.31 + 0.07 * q as f64),
                targets,
            })
            .unwrap();
    }
    for q in 0..n - 1 {
        let targets: SmallVec<[usize; 4]> = smallvec![q, q + 1];
        backend
            .apply(&Instruction::Gate {
                gate: Gate::Cx,
                targets,
            })
            .unwrap();
    }
    backend
}

// The measurement family chunks by `2^(qubit+1)`, so at n = 16 the top two
// qubits leave fewer than four chunks and take the inner split while qubit 0
// and qubit 13 keep the per-chunk path. Both must agree with a scalar sweep.
#[cfg(feature = "parallel")]
#[test]
fn measurement_reads_match_independent_reference_at_every_target() {
    let n = 16usize;
    let backend = spread_state_backend(n);
    let state = backend.export_statevector().unwrap();

    for qubit in [0usize, 13, 14, 15] {
        let bit = 1usize << qubit;
        let mut p1 = 0.0f64;
        let mut r00 = 0.0f64;
        let mut r11 = 0.0f64;
        let mut r10 = Complex64::new(0.0, 0.0);
        for (i, amp) in state.iter().enumerate() {
            if i & bit == 0 {
                r00 += amp.norm_sqr();
                r10 += state[i | bit] * amp.conj();
            } else {
                p1 += amp.norm_sqr();
                r11 += amp.norm_sqr();
            }
        }

        let got_p1 = backend.qubit_probability(qubit).unwrap();
        assert!(
            (got_p1 - p1).abs() < 1e-12,
            "prob_one[{qubit}]: expected {p1}, got {got_p1}"
        );

        let rdm = backend.reduced_density_matrix_1q(qubit).unwrap();
        let expected = [
            [Complex64::new(r00, 0.0), r10.conj()],
            [r10, Complex64::new(r11, 0.0)],
        ];
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (rdm[i][j] - expected[i][j]).norm() < 1e-12,
                    "rdm[{qubit}][{i}][{j}]: expected {}, got {}",
                    expected[i][j],
                    rdm[i][j]
                );
            }
        }
    }
}

// Collapse and reset on the same inner-split targets. The reference is built
// from the pre-measurement amplitudes and the outcome the backend recorded, so
// it does not depend on the draw.
#[cfg(feature = "parallel")]
#[test]
fn collapse_and_reset_match_independent_reference_at_every_target() {
    use crate::circuit::Instruction;

    let n = 16usize;
    for qubit in [0usize, 13, 14, 15] {
        let bit = 1usize << qubit;
        let before = spread_state_backend(n).export_statevector().unwrap();

        let mut backend = spread_state_backend(n);
        backend
            .apply(&Instruction::Measure {
                qubit,
                classical_bit: 0,
            })
            .unwrap();
        let outcome = backend.classical_results()[0];
        let after = backend.export_statevector().unwrap();

        let kept: f64 = before
            .iter()
            .enumerate()
            .filter(|(i, _)| (i & bit != 0) == outcome)
            .map(|(_, a)| a.norm_sqr())
            .sum();
        let inv = 1.0 / kept.sqrt();
        for (i, amp) in before.iter().enumerate() {
            let expected = if (i & bit != 0) == outcome {
                *amp * inv
            } else {
                Complex64::new(0.0, 0.0)
            };
            assert!(
                (after[i] - expected).norm() < 1e-12,
                "collapse q{qubit} amp[{i}]: expected {expected}, got {}",
                after[i]
            );
        }

        let mut backend = spread_state_backend(n);
        backend.reset(qubit).unwrap();
        let after = backend.export_statevector().unwrap();
        for (i, expected) in after.iter().enumerate() {
            let source = if i & bit != 0 {
                Complex64::new(0.0, 0.0)
            } else if outcome {
                before[i | bit] * inv
            } else {
                before[i] * inv
            };
            assert!(
                (*expected - source).norm() < 1e-12,
                "reset q{qubit} amp[{i}]: expected {source}, got {expected}"
            );
        }
    }
}

// `apply_diagonal_gate` tiles by `2^(target+1)`, so at n = 16 targets 14 and 15
// leave fewer than four tiles and take the sub-tile split. Rz scales both halves
// of every block, where a phase gate would leave the `|0>` half alone.
#[cfg(feature = "parallel")]
#[test]
fn diagonal_gate_matches_independent_reference_at_every_target() {
    use crate::circuit::{Instruction, SmallVec, smallvec};
    use crate::gates::Gate;

    let n = 16usize;
    let theta = 0.83f64;
    let d0 = Complex64::from_polar(1.0, -theta / 2.0);
    let d1 = Complex64::from_polar(1.0, theta / 2.0);

    for target in [0usize, 13, 14, 15] {
        let before = spread_state_backend(n).export_statevector().unwrap();
        let mut backend = spread_state_backend(n);
        let targets: SmallVec<[usize; 4]> = smallvec![target];
        backend
            .apply(&Instruction::Gate {
                gate: Gate::Rz(theta),
                targets,
            })
            .unwrap();
        let after = backend.export_statevector().unwrap();

        let bit = 1usize << target;
        for (i, amp) in before.iter().enumerate() {
            let expected = *amp * if i & bit != 0 { d1 } else { d0 };
            assert!(
                (after[i] - expected).norm() < 1e-12,
                "rz q{target} amp[{i}]: expected {expected}, got {}",
                after[i]
            );
        }
    }
}

// The individual tier of `apply_multi_1q_diagonal` (targets past
// `MULTI_GATE_MAX_L3_TARGET` = 16), where at n = 20 target 19 leaves one tile
// and takes the sub-tile split while target 17 leaves eight and stays tiled.
// Targets 2 and 15 hold the L2 and L3 tiers.
#[cfg(feature = "parallel")]
#[test]
fn multi_1q_diagonal_matches_independent_reference_across_tiers() {
    use crate::circuit::{Instruction, SmallVec};
    use crate::gates::{Gate, MultiFusedData};

    let n = 20usize;
    let gates: Vec<(usize, [[Complex64; 2]; 2])> = [2usize, 15, 17, 19]
        .into_iter()
        .enumerate()
        .map(|(k, target)| {
            let theta = 0.29 + 0.13 * k as f64;
            let zero = Complex64::new(0.0, 0.0);
            (
                target,
                [
                    [Complex64::from_polar(1.0, -theta), zero],
                    [zero, Complex64::from_polar(1.0, theta)],
                ],
            )
        })
        .collect();

    let before = spread_state_backend(n).export_statevector().unwrap();
    let mut backend = spread_state_backend(n);
    let targets: SmallVec<[usize; 4]> = gates.iter().map(|&(t, _)| t).collect();
    backend
        .apply(&Instruction::Gate {
            gate: Gate::MultiFused(Box::new(MultiFusedData {
                gates: gates.clone(),
                all_diagonal: true,
            })),
            targets,
        })
        .unwrap();
    let after = backend.export_statevector().unwrap();

    for (i, amp) in before.iter().enumerate() {
        let mut expected = *amp;
        for &(target, mat) in &gates {
            expected *= if (i >> target) & 1 == 1 {
                mat[1][1]
            } else {
                mat[0][0]
            };
        }
        assert!(
            (after[i] - expected).norm() < 1e-12,
            "multi diagonal amp[{i}]: expected {expected}, got {}",
            after[i]
        );
    }
}

#[cfg(feature = "gpu")]
mod gpu_scaffold {
    use super::*;
    use crate::error::PrismError;
    use crate::gpu::GpuContext;

    use crate::test_support::gpu_context_or_skip as device_or_skip;

    // Above the staging threshold a readback cycles through two pinned slots. The
    // lengths cover one partial chunk, an exact multiple of the slot, and full chunks
    // ending in a partial one. Each length carries its own pattern, so a slot read
    // before its copy completes returns the previous readback's words and fails, and
    // a destination longer than the buffer keeps its tail.
    #[test]
    fn staged_readback_matches_the_uploaded_buffer() {
        use crate::gpu::GpuBuffer;
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let device = ctx.device();
        const SLOT_WORDS: usize = (64 << 20) / 8;
        let cases = [
            ((5 << 20) / 8 + 3, 0),
            (2 * SLOT_WORDS, 7),
            ((160 << 20) / 8 + 5, 0),
            ((6 << 20) / 8, 1),
        ];
        for (case, &(len, spare)) in cases.iter().enumerate() {
            let salt = (case as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let host: Vec<u64> = (0..len as u64)
                .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt)
                .collect();
            let buffer = GpuBuffer::<u64>::from_host(device, &host).unwrap();
            let mut back = vec![u64::MAX; len + spare];
            #[cfg(feature = "parallel")]
            let chunks_before = device.staged_chunks();
            buffer.copy_to_host(device, &mut back).unwrap();
            #[cfg(feature = "parallel")]
            assert_eq!(
                device.staged_chunks() - chunks_before,
                (len * 8).div_ceil(64 << 20),
                "readback of {len} words skipped the staged path"
            );
            assert!(
                back[..len] == host,
                "staged readback of {len} words differs"
            );
            assert!(
                back[len..].iter().all(|&w| w == u64::MAX),
                "staged readback wrote past {len} words"
            );
        }
    }

    // An upload from pageable memory is staged and returns without waiting for the
    // stream; a readback waits for it. The pass census counts drains on that basis.
    #[test]
    fn small_uploads_return_before_queued_kernels_and_readbacks_wait() {
        use crate::gpu::GpuBuffer;
        use std::time::Instant;
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let n = 24;
        let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
        gpu.init(n, 0).unwrap();
        let gates: Vec<Instruction> = (0..200)
            .map(|i| Instruction::Gate {
                gate: Gate::H,
                targets: crate::circuit::smallvec![i % n],
            })
            .collect();
        let device = ctx.device();
        let host = [7u64; 64];
        let mut back = [0u64; 64];
        let mut buffer = GpuBuffer::<u64>::alloc_zeros(device, host.len()).unwrap();
        ctx.synchronize().unwrap();

        gpu.apply_instructions(&gates).unwrap();
        let start = Instant::now();
        buffer.copy_from_host(device, &host).unwrap();
        let upload = start.elapsed();
        ctx.synchronize().unwrap();
        let queue = start.elapsed();

        gpu.apply_instructions(&gates).unwrap();
        let start = Instant::now();
        buffer.copy_to_host(device, &mut back).unwrap();
        let readback = start.elapsed();

        assert_eq!(back, host);
        assert!(
            upload * 10 < queue,
            "upload {upload:?} waited on a queue of {queue:?}"
        );
        assert!(
            readback * 2 > queue,
            "readback {readback:?} returned ahead of a queue of {queue:?}"
        );
    }

    // Every group of one call queues its moment kernel into its own slice and the
    // partials come back in a single readback.
    #[cfg(feature = "bench-internal")]
    #[test]
    fn gpu_group_moments_read_back_once() {
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let n = 10;
        let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
        sim::run_on(&mut gpu, &crate::circuits::random_circuit(n, 4, 42)).unwrap();
        let requests: Vec<(Vec<u64>, Vec<f64>, u64, u64)> = vec![
            (vec![0b1, 0b11], vec![0.5, -0.25], 0, 0),
            (vec![0b10], vec![1.0], 0b100, 0),
            (vec![0b101, 0b1], vec![0.3, 0.7], 0, 0b1000),
            (vec![0b1111], vec![-1.0], 0, 0),
        ];
        let before = ctx.pass_census();
        gpu.group_moments_on_device(&requests).unwrap().unwrap();
        assert_eq!((ctx.pass_census() - before).drains, 1);
    }

    #[test]
    fn gpu_group_moments_match_host() {
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in [5usize, 9, 13] {
            let dim_mask = (1u64 << n) - 1;
            let mut group = |terms: usize, x_bits: u64, y_bits: u64| {
                let zmasks = (0..terms).map(|_| next() & dim_mask).collect();
                let coefficients = (0..terms)
                    .map(|_| (next() % 2001) as f64 / 1000.0 - 1.0)
                    .collect();
                (zmasks, coefficients, x_bits & dim_mask, y_bits & dim_mask)
            };
            let requests = vec![
                group(40, 0, 0),
                group(40, 0b1011, 0),
                group(12, 0b0001, 1 << (n - 1)),
                group(7, 0, dim_mask),
            ];

            let circuit = crate::circuits::random_circuit(n, 6, 42);
            let mut cpu = StatevectorBackend::new(42);
            sim::run_on(&mut cpu, &circuit).unwrap();
            let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
            sim::run_on(&mut gpu, &circuit).unwrap();
            let before = gpu.export_statevector().unwrap();

            let state = cpu.state_vector();
            let host =
                sim::host_group_moments(state, crate::backend::state_norm_sqr(state), &requests);
            let device = gpu.group_moments_on_device(&requests).unwrap().unwrap();
            for (g, (h, d)) in host.iter().zip(&device).enumerate() {
                for (label, a, b) in [("<h>", h.0, d.0), ("<h^2>", h.1, d.1)] {
                    assert!(
                        (a - b).abs() < 1e-11 * a.abs().max(1.0),
                        "n={n} group {g} {label}: host {a}, device {b}"
                    );
                }
            }
            assert_eq!(gpu.export_statevector().unwrap(), before, "n={n}");
        }
    }

    #[test]
    fn with_gpu_stores_context() {
        let ctx = GpuContext::stub_for_tests();
        let backend = StatevectorBackend::new(42).with_gpu(ctx);
        assert_eq!(backend.name(), "statevector");
    }

    #[test]
    fn init_with_gpu_returns_unsupported_until_kernels_land() {
        let ctx = GpuContext::stub_for_tests();
        let mut backend = StatevectorBackend::new(42).with_gpu(ctx);
        let err = backend.init(4, 0).unwrap_err();
        assert!(matches!(err, PrismError::BackendUnsupported { .. }));
    }

    #[test]
    fn without_gpu_init_still_works() {
        let mut backend = StatevectorBackend::new(42);
        assert!(backend.init(4, 0).is_ok());
        assert_eq!(backend.num_qubits(), 4);
    }

    // The soft GPU mode used by the Auto path degrades to the host state when
    // the device allocation fails, instead of erroring like `with_gpu`. The
    // stub context fails `GpuState::new`, so init must succeed on CPU and the
    // backend must expose a valid ground state through the host path.
    #[test]
    fn with_gpu_auto_falls_back_to_cpu_on_alloc_failure() {
        let ctx = GpuContext::stub_for_tests();
        let mut backend = StatevectorBackend::new(42).with_gpu_auto(ctx);
        backend.init(2, 0).unwrap();
        let probs = backend.probabilities().unwrap();
        assert_eq!(probs.len(), 4);
        assert!((probs[0] - 1.0).abs() < 1e-12);
        assert!(probs[1..].iter().all(|&p| p < 1e-12));
    }

    // Real-device smoke test: |0000⟩ state round-trips correctly through the GPU path.
    //
    // Fails without a usable GPU unless PRISM_ALLOW_NO_GPU is set, as the golden suites do.
    #[test]
    fn gpu_init_and_readback_zero_state() {
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let mut backend = StatevectorBackend::new(42).with_gpu(ctx);
        backend.init(4, 0).expect("GPU init failed");

        let probs = backend.probabilities().expect("GPU probabilities failed");
        assert_eq!(probs.len(), 16);
        assert!((probs[0] - 1.0).abs() < 1e-12, "p[0] = {}", probs[0]);
        for (i, &p) in probs.iter().enumerate().skip(1) {
            assert!(p.abs() < 1e-12, "p[{}] = {} should be 0", i, p);
        }

        let sv = backend.export_statevector().expect("GPU export failed");
        assert_eq!(sv.len(), 16);
        assert!((sv[0].re - 1.0).abs() < 1e-12 && sv[0].im.abs() < 1e-12);
        for amp in &sv[1..] {
            assert!(amp.norm() < 1e-12);
        }
    }

    // Bell state end-to-end on GPU, comparing against CPU. Exercises H (1q) + CX (2q)
    // kernels, host↔device transfer, and the full dispatcher.
    #[test]
    fn gpu_bell_state_matches_cpu() {
        let Some(ctx) = device_or_skip() else {
            return;
        };
        use crate::circuit::{Circuit, Instruction};
        use crate::gates::Gate;

        let mut circuit = Circuit::new(2, 0);
        circuit.instructions.push(Instruction::Gate {
            gate: Gate::H,
            targets: crate::circuit::smallvec![0],
        });
        circuit.instructions.push(Instruction::Gate {
            gate: Gate::Cx,
            targets: crate::circuit::smallvec![0, 1],
        });

        let mut cpu = StatevectorBackend::new(42);
        cpu.init(2, 0).unwrap();
        for inst in &circuit.instructions {
            cpu.apply(inst).unwrap();
        }
        let cpu_probs = cpu.probabilities().unwrap();

        let mut gpu = StatevectorBackend::new(42).with_gpu(ctx);
        gpu.init(2, 0).unwrap();
        for inst in &circuit.instructions {
            gpu.apply(inst).unwrap();
        }
        let gpu_probs = gpu.probabilities().unwrap();

        assert_eq!(cpu_probs.len(), gpu_probs.len());
        for (i, (c, g)) in cpu_probs.iter().zip(gpu_probs.iter()).enumerate() {
            assert!(
                (c - g).abs() < 1e-12,
                "p[{}]: cpu={}, gpu={}, diff={}",
                i,
                c,
                g,
                (c - g).abs()
            );
        }
        // Bell state: p[00] ≈ p[11] ≈ 0.5; p[01] = p[10] = 0.
        assert!((gpu_probs[0] - 0.5).abs() < 1e-12);
        assert!((gpu_probs[3] - 0.5).abs() < 1e-12);
        assert!(gpu_probs[1].abs() < 1e-12);
        assert!(gpu_probs[2].abs() < 1e-12);
    }

    fn entangling_layer(n: usize) -> Vec<Instruction> {
        let mut gates: Vec<Instruction> = (0..n)
            .map(|q| Instruction::Gate {
                gate: Gate::Ry(0.3 + 0.07 * q as f64),
                targets: crate::circuit::smallvec![q],
            })
            .collect();
        gates.extend((0..n - 1).map(|q| Instruction::Gate {
            gate: Gate::Cx,
            targets: crate::circuit::smallvec![q, q + 1],
        }));
        gates
    }

    // From 19 qubits the probabilities square chunk by chunk straight into the pinned
    // slots. Both lengths run the same kernel arithmetic as the scratch path, so the bits
    // must match: one partial chunk at 20 qubits and two full chunks at 24. A pending
    // norm other than 1 covers the scaling, and no 2^n scratch may appear.
    #[cfg(feature = "parallel")]
    #[test]
    fn staged_probabilities_match_the_scratch_path_bit_for_bit() {
        use crate::gpu::kernels::dense::{
            launch_compute_probabilities, probabilities_through_scratch,
        };
        let Some(ctx) = device_or_skip() else {
            return;
        };
        for n in [20usize, 24] {
            let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
            gpu.init(n, 0).unwrap();
            gpu.apply_instructions(&entangling_layer(n)).unwrap();
            gpu.gpu_state_mut().unwrap().set_pending_norm(1.0 / 1.3);
            let state = gpu.gpu_state().unwrap();
            let chunks_before = ctx.device().staged_chunks();
            let staged = launch_compute_probabilities(&ctx, state).unwrap();
            assert_eq!(
                ctx.device().staged_chunks() - chunks_before,
                (8usize << n).div_ceil(64 << 20),
                "probabilities at {n} qubits skipped the staged path"
            );
            assert!(
                state.probs_scratch().is_none(),
                "a 2^{n} scratch was allocated"
            );
            let reference = probabilities_through_scratch(&ctx, state).unwrap();
            assert_eq!(staged.len(), 1 << n);
            assert!(
                staged
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "staged probabilities at {n} qubits differ from the scratch path"
            );
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn staged_readback_falls_back_to_direct_copy_under_contention() {
        use crate::gpu::GpuBuffer;
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let device = ctx.device();
        let len = (5 << 20) / 8 + 3;
        let host_a: Vec<u64> = (0..len as u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A)
            .collect();
        let host_b: Vec<u64> = (0..len as u64)
            .map(|i| i.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x1234_5678)
            .collect();
        let buf_a = GpuBuffer::<u64>::from_host(device, &host_a).unwrap();
        let buf_b = GpuBuffer::<u64>::from_host(device, &host_b).unwrap();

        let chunks_before = device.staged_chunks();
        let held = device
            .checkout_staging()
            .unwrap()
            .expect("staging slots should be free");
        let mut back = vec![0u64; len];
        buf_a.copy_to_host(device, &mut back).unwrap();
        assert_eq!(back, host_a);
        assert_eq!(
            device.staged_chunks(),
            chunks_before,
            "contended readback must bypass staging and leave staged_chunks unchanged"
        );
        drop(held);
        assert_eq!(device.staged_chunks(), chunks_before);

        let mut back_a = vec![0u64; len];
        let mut back_b = vec![0u64; len];
        let (res_a, res_b) = rayon::join(
            || buf_a.copy_to_host(device, &mut back_a),
            || buf_b.copy_to_host(device, &mut back_b),
        );
        res_a.unwrap();
        res_b.unwrap();
        assert_eq!(back_a, host_a);
        assert_eq!(back_b, host_b);
    }

    #[test]
    fn gpu_probabilities_rejects_above_limit_without_readback() {
        use crate::limits::{Limits, ResolvedLimits};
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let limits = ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(3)));
        let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
        over.init(4, 0).unwrap();
        #[cfg(feature = "bench-internal")]
        let before = ctx.pass_census();
        let err = over.probabilities().unwrap_err();
        assert!(matches!(err, PrismError::ResourceLimit(_)));
        #[cfg(feature = "bench-internal")]
        assert_eq!(
            (ctx.pass_census() - before).drains,
            0,
            "limit check must reject before device readback"
        );

        let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
        at_cap.init(3, 0).unwrap();
        assert_eq!(at_cap.probabilities().unwrap().len(), 8);
    }

    #[test]
    fn gpu_export_statevector_rejects_above_limit_without_readback() {
        use crate::limits::{Limits, ResolvedLimits};
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let limits = ResolvedLimits::resolve(Some(&Limits::new().max_export_qubits(3)));
        let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
        over.init(4, 0).unwrap();
        #[cfg(feature = "bench-internal")]
        let before = ctx.pass_census();
        let err = over.export_statevector().unwrap_err();
        assert!(matches!(err, PrismError::ResourceLimit(_)));
        #[cfg(feature = "bench-internal")]
        assert_eq!(
            (ctx.pass_census() - before).drains,
            0,
            "limit check must reject before device readback"
        );

        let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
        at_cap.init(3, 0).unwrap();
        assert_eq!(at_cap.export_statevector().unwrap().len(), 8);
    }

    #[test]
    fn gpu_schmidt_values_rejects_above_limit_without_readback() {
        use crate::limits::{Limits, ResolvedLimits};
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let limits = ResolvedLimits::resolve(Some(&Limits::new().max_export_qubits(4)));
        let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
        over.init(4, 0).unwrap();
        #[cfg(feature = "bench-internal")]
        let before = ctx.pass_census();
        let err = over.schmidt_values(&[0]).unwrap_err();
        assert!(matches!(err, PrismError::ResourceLimit(_)));
        #[cfg(feature = "bench-internal")]
        assert_eq!(
            (ctx.pass_census() - before).drains,
            0,
            "limit check must reject before device readback"
        );

        let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
        at_cap.init(3, 0).unwrap();
        let values = at_cap.schmidt_values(&[0]).unwrap();
        assert_eq!(values.len(), 1);
        assert!((values[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn gpu_reduced_density_matrix_rejects_above_export_limit_without_readback() {
        use crate::limits::{Limits, ResolvedLimits};
        let Some(ctx) = device_or_skip() else {
            return;
        };
        let limits = ResolvedLimits::resolve(Some(&Limits::new().max_export_qubits(3)));
        let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
        over.init(4, 0).unwrap();
        #[cfg(feature = "bench-internal")]
        let before = ctx.pass_census();
        let err = over.reduced_density_matrix(&[0]).unwrap_err();
        match err {
            PrismError::ResourceLimit(data) => {
                assert_eq!((data.required, data.limit), (4, 3));
                assert_eq!(data.operation, "reduced density matrix GPU readback");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        #[cfg(feature = "bench-internal")]
        assert_eq!(
            (ctx.pass_census() - before).drains,
            0,
            "limit check must reject before device readback"
        );

        let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
        at_cap.init(3, 0).unwrap();
        let rho = at_cap.reduced_density_matrix(&[0]).unwrap();
        assert_eq!(rho.len(), 4);
        assert!((rho[0].re - 1.0).abs() < 1e-12);
    }
}

// The density-matrix registers batch only in runs of this length. On a state
// past the tile, the in-place tile takes target `t` and not `t + 1`, and a run
// that reaches past the tile ends where its high qubits outgrow the subcube.
#[test]
fn multi_2q_ordered_prefix_ends_where_order_would_break() {
    let mat = crate::gates::Gate::Cx.matrix_4x4();
    let wide = 24;
    let tile_bits = crate::gates::multi_2q_tile_bits_for(wide);
    let budget = crate::gates::multi_2q_high_budget_for(wide);
    let low = crate::gates::multi_2q_low_bits();
    let t = tile_bits - 1;
    assert_eq!(
        kernels::multi_2q_ordered_prefix(&[(0, t, mat), (t - 1, t, mat)], wide),
        2
    );

    let mut gates: Vec<_> = (0..budget - 1).map(|j| (low + j, wide - 1, mat)).collect();
    assert_eq!(kernels::multi_2q_ordered_prefix(&gates, wide), budget - 1);
    gates.push((0, low + budget - 1, mat));
    gates.push((0, 1, mat));
    assert_eq!(kernels::multi_2q_ordered_prefix(&gates, wide), budget - 1);
    assert_eq!(
        kernels::multi_2q_ordered_prefix(&gates[budget - 1..], wide),
        2
    );
}

// The density matrix batches a `MultiFused` block only when this count beats one
// pass per constituent, so it has to match the route `apply_multi_1q` takes. Up to
// the high budget of targets past the low bits gather into one subcube; a full layer
// takes the in-place tile, then one gather per budget of the targets above it.
#[test]
fn multi_1q_sweeps_counts_the_route_passes() {
    let h = crate::gates::Gate::H.matrix_2x2();
    let gates = |targets: &[usize]| targets.iter().map(|&t| (t, h)).collect::<Vec<_>>();
    let wide = 24;
    assert_eq!(kernels::multi_1q_sweeps(&[], wide), 0);
    assert_eq!(kernels::multi_1q_sweeps(&gates(&[23]), wide), 1);
    assert_eq!(kernels::multi_1q_sweeps(&gates(&[0, 1, 2, 3]), wide), 1);
    let high = gates(&[17, 18, 19, 20, 21, 22]);
    assert_eq!(kernels::multi_1q_sweeps(&high, wide), 1);
    let mut mixed = gates(&[0, 1]);
    mixed.extend(high);
    assert_eq!(kernels::multi_1q_sweeps(&mixed, wide), 1);

    let tile_bits = crate::gates::multi_2q_tile_bits_for(wide);
    let budget = crate::gates::multi_2q_high_budget_for(wide);
    let layer: Vec<usize> = (0..wide).collect();
    assert_eq!(
        kernels::multi_1q_sweeps(&gates(&layer), wide),
        1 + (wide - tile_bits).div_ceil(budget)
    );
    let taller = 26;
    let budget = crate::gates::multi_2q_high_budget_for(taller);
    for k in 1..=10 {
        let top: Vec<usize> = (taller - k..taller).collect();
        assert_eq!(
            kernels::multi_1q_sweeps(&gates(&top), taller),
            k.div_ceil(budget),
            "top {k} targets"
        );
    }
}

// Pair-aware grouping keeps every benched `diag_mixed_l6` batch on the LUT path. The
// batch counts are asserted alongside the fallback counts because a fusion change that
// stopped emitting `DiagonalBatch` would otherwise satisfy this test by emptying it.
#[test]
fn diagonal_mixed_batches_avoid_the_per_amplitude_fallback() {
    use crate::backend::statevector::kernels::build_diagonal_batch_tables;
    use crate::circuit::fusion::{fuse_circuit, fuse_unstaged};
    use crate::circuits::diagonal_mixed_circuit;

    let batches = |fused: &Circuit| -> Vec<crate::gates::DiagonalBatchData> {
        fused
            .instructions
            .iter()
            .filter_map(|inst| match inst {
                Instruction::Gate {
                    gate: Gate::DiagonalBatch(data),
                    ..
                } => Some((**data).clone()),
                _ => None,
            })
            .collect()
    };
    for (n, expected_batches) in [(16usize, 4usize), (20, 5), (22, 5), (26, 5)] {
        let circuit = diagonal_mixed_circuit(n, 6, 0xDEAD_BEEF);
        let unstaged = batches(&fuse_unstaged(&circuit, n));
        assert_eq!(
            unstaged.len(),
            expected_batches,
            "diag_mixed_l6/{n} no longer emits the batches this test counts"
        );
        for (form, list) in [
            ("unstaged", unstaged),
            ("fused", batches(&fuse_circuit(&circuit, true))),
        ] {
            let fallbacks = list
                .iter()
                .filter(|data| build_diagonal_batch_tables(&data.entries).is_none())
                .count();
            assert_eq!(
                fallbacks, 0,
                "diag_mixed_l6/{n} {form} fell back to per-amplitude"
            );
        }
    }
}

// A measurement leaves the amplitudes scaled by `pending_norm`, which
// `pauli_expectations` never applies. The ratio it returns has to be the same
// one the normalized export gives.
#[test]
fn pauli_expectations_ignore_the_deferred_measurement_norm() {
    use crate::sim::unified_pauli::{PauliAxis, PauliTerm};

    let mut backend = StatevectorBackend::new(7);
    backend.init(3, 1).unwrap();
    backend
        .apply(&Instruction::Gate {
            gate: Gate::H,
            targets: [0].into_iter().collect(),
        })
        .unwrap();
    backend
        .apply(&Instruction::Gate {
            gate: Gate::Cx,
            targets: [0, 1].into_iter().collect(),
        })
        .unwrap();
    backend
        .apply(&Instruction::Gate {
            gate: Gate::H,
            targets: [2].into_iter().collect(),
        })
        .unwrap();
    backend
        .apply(&Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        })
        .unwrap();
    assert_ne!(
        backend.pending_norm, 1.0,
        "fixture must leave a deferred norm"
    );

    let observables = vec![
        vec![PauliTerm::new(0, PauliAxis::Z)],
        vec![PauliTerm::new(1, PauliAxis::Z)],
        vec![PauliTerm::new(2, PauliAxis::X)],
        vec![
            PauliTerm::new(0, PauliAxis::Z),
            PauliTerm::new(1, PauliAxis::Z),
        ],
    ];
    let got = backend.pauli_expectations(&observables).unwrap();

    let normalized = backend.export_statevector().unwrap();
    let masks = observables
        .iter()
        .map(|o| crate::sim::pauli_masks(o, 3).unwrap())
        .collect::<Vec<_>>();
    let (want, _) = crate::sim::pauli_expectations_from_masks(&normalized, &masks);

    for (index, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-12,
            "observable {index}: got {g}, want {w}"
        );
    }
    let outcome = if backend.classical_results()[0] {
        -1.0
    } else {
        1.0
    };
    assert!((got[0] - outcome).abs() < 1e-12, "Z0 must be the outcome");
    assert!(
        (got[1] - outcome).abs() < 1e-12,
        "Z1 follows Z0 on a Bell pair"
    );
    assert!((got[2] - 1.0).abs() < 1e-12, "X2 on |+> reads 1");
    assert!((got[3] - 1.0).abs() < 1e-12, "Z0 Z1 is +1 either way");
}

mod multi_2q_subcube {
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;
    use crate::circuit::Circuit;
    use crate::gates::{Gate, Multi2qData};
    use crate::test_support::random_state;
    use num_complex::Complex64;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn dense_4x4(rng: &mut ChaCha8Rng) -> [[Complex64; 4]; 4] {
        let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
        for row in m.iter_mut() {
            for e in row.iter_mut() {
                *e = Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5);
            }
        }
        m
    }

    // The batch as one Multi2q against the same gates one at a time, from the
    // same random start state, so a wrong gather, a wrong remap, or a wrong
    // order all show.
    fn batch_matches_per_gate(n: usize, pairs: &[(usize, usize)], seed: u64) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let gates: Vec<(usize, usize, [[Complex64; 4]; 4])> = pairs
            .iter()
            .map(|&(q0, q1)| (q0, q1, dense_4x4(&mut rng)))
            .collect();
        let start = random_state(n, &mut rng);

        let mut batched = Circuit::new(n, 0);
        let mut targets: Vec<usize> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
        targets.sort_unstable();
        targets.dedup();
        batched.add_gate(
            Gate::Multi2q(Box::new(Multi2qData {
                gates: gates.clone(),
            })),
            &targets,
        );
        let mut one_by_one = Circuit::new(n, 0);
        for &(q0, q1, mat) in &gates {
            one_by_one.add_gate(Gate::Fused2q(Box::new(mat)), &[q0, q1]);
        }

        let run = |circuit: &Circuit| {
            let mut b = StatevectorBackend::new(1);
            b.init_from_amplitudes(start.clone(), 0).unwrap();
            b.apply_instructions(&circuit.instructions).unwrap();
            b.state_vector().to_vec()
        };
        let got = run(&batched);
        let want = run(&one_by_one);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).norm() < 1e-12, "amplitude {i}: {g} vs {w}");
        }
    }

    #[test]
    fn four_high_qubits_gather_into_one_tile() {
        // n = 16: high qubits 12, 13, 14, 15 fill the budget, low run is 10 bits.
        batch_matches_per_gate(
            16,
            &[
                (0, 15),
                (14, 3),
                (15, 14),
                (2, 9),
                (12, 13),
                (14, 3),
                (13, 0),
            ],
            7,
        );
    }

    #[test]
    fn a_high_qubit_inside_the_run_rides_there() {
        // n = 17: {10, 11, 16} shrinks to {16} once the run widens to 13 bits.
        batch_matches_per_gate(17, &[(10, 11), (16, 2), (11, 16), (5, 10)], 11);
    }

    #[test]
    fn a_wide_state_with_repeated_pairs_keeps_order() {
        batch_matches_per_gate(
            20,
            &[
                (19, 4),
                (4, 19),
                (17, 18),
                (1, 17),
                (19, 18),
                (0, 1),
                (18, 4),
            ],
            23,
        );
    }

    #[test]
    fn a_batch_over_the_budget_still_matches() {
        // Five distinct high qubits: no subcube plan, the tiered fallback runs.
        batch_matches_per_gate(18, &[(10, 11), (12, 13), (14, 2), (13, 10)], 5);
        batch_matches_per_gate(18, &[(10, 11), (12, 13), (14, 15), (16, 17)], 3);
    }
}

mod multi_pauli_rot {
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;
    use crate::circuit::Circuit;
    use crate::gates::{Gate, MultiPauliRotData, PauliRotData, pauli_rot_masks};
    use crate::sim::unified_pauli::PauliAxis;
    use crate::test_support::random_state;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    // Up to three X or Y letters drawn from `xy_pool`, then Z letters anywhere,
    // so a Z outside the tile has to resolve to a per-tile sign.
    fn random_string(
        n: usize,
        xy_pool: &[usize],
        rng: &mut ChaCha8Rng,
    ) -> (Vec<usize>, PauliRotData) {
        let mut targets: Vec<usize> = Vec::new();
        let mut axes = Vec::new();
        let xy = rng.random_range(0..=3usize.min(xy_pool.len()));
        while targets.len() < xy {
            let q = xy_pool[rng.random_range(0..xy_pool.len())];
            if !targets.contains(&q) {
                targets.push(q);
                axes.push(if rng.random::<bool>() {
                    PauliAxis::X
                } else {
                    PauliAxis::Y
                });
            }
        }
        let z = rng.random_range(if xy == 0 { 2..=4 } else { 0..=3 });
        while targets.len() < xy + z {
            let q = rng.random_range(0..n);
            if !targets.contains(&q) {
                targets.push(q);
                axes.push(PauliAxis::Z);
            }
        }
        let theta = rng.random::<f64>() * std::f64::consts::TAU - std::f64::consts::PI;
        (targets, PauliRotData { theta, axes })
    }

    // The batch as one MultiPauliRot against the same strings as native
    // PauliRot gates one at a time, from one random start state, so a wrong
    // gather, a wrong tile mask, a wrong outside-Z sign, or a wrong order shows.
    fn batch_matches_per_gate(n: usize, xy_pool: &[usize], count: usize, seed: u64) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let strings: Vec<(Vec<usize>, PauliRotData)> = (0..count)
            .map(|_| random_string(n, xy_pool, &mut rng))
            .collect();
        let start = random_state(n, &mut rng);

        let data = MultiPauliRotData {
            rotations: strings
                .iter()
                .map(|(targets, data)| {
                    let (xmask, zmask, _) = pauli_rot_masks(targets, &data.axes);
                    (xmask, zmask, data.theta)
                })
                .collect(),
        };
        let support = data.support();
        let targets: Vec<usize> = (0..n).filter(|&q| support >> q & 1 == 1).collect();
        let mut batched = Circuit::new(n, 0);
        batched.add_gate(Gate::MultiPauliRot(Box::new(data)), &targets);
        let mut one_by_one = Circuit::new(n, 0);
        for (targets, data) in &strings {
            one_by_one.add_gate(Gate::PauliRot(Box::new(data.clone())), targets);
        }

        let run = |circuit: &Circuit| {
            let mut b = StatevectorBackend::new(1);
            b.init_from_amplitudes(start.clone(), 0).unwrap();
            b.apply_instructions(&circuit.instructions).unwrap();
            b.state_vector().to_vec()
        };
        let got = run(&batched);
        let want = run(&one_by_one);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).norm() < 1e-12, "{n}q amplitude {i}: {g} vs {w}");
        }
        // The CNOT ladder shares no arithmetic with the pair kernel, so it pins
        // the scalar and SIMD runs both paths above lean on.
        let ladder = run(&crate::circuit::expand_pauli_rotations(&one_by_one));
        for (i, (w, l)) in want.iter().zip(&ladder).enumerate() {
            assert!(
                (w - l).norm() < 1e-11,
                "{n}q ladder amplitude {i}: {w} vs {l}"
            );
        }
    }

    #[test]
    fn one_tile_states_below_the_parallel_threshold() {
        batch_matches_per_gate(10, &(0..10).collect::<Vec<_>>(), 24, 3);
        batch_matches_per_gate(14, &(0..14).collect::<Vec<_>>(), 24, 5);
    }

    #[test]
    fn low_strings_run_in_place_with_outside_z_signs() {
        let low: Vec<usize> = (0..13).collect();
        batch_matches_per_gate(16, &low, 32, 7);
        batch_matches_per_gate(18, &low, 32, 11);
    }

    #[test]
    fn high_strings_gather_a_subcube() {
        batch_matches_per_gate(16, &[0, 3, 9, 14, 15], 32, 13);
        batch_matches_per_gate(18, &[1, 7, 12, 16, 17], 32, 17);
        batch_matches_per_gate(20, &[2, 11, 18, 19], 32, 19);
    }

    #[test]
    fn a_batch_over_the_budget_still_matches() {
        // Fourteen distinct qubits from 6 up: more than any tile's high budget.
        batch_matches_per_gate(20, &(6..20).collect::<Vec<_>>(), 40, 23);
    }
}

#[test]
fn multi_2q_tiers_take_each_gate_once_at_every_tile_width() {
    use crate::circuit::SmallVec;
    use crate::gates::{MULTI_2Q_MAX_TILE_BITS, MULTI_2Q_MIN_TILE_BITS};
    let mat = crate::gates::Gate::Cx.matrix_4x4();
    let gates: Vec<(usize, usize, [[Complex64; 4]; 4])> = (1..22).map(|q| (0, q, mat)).collect();
    for tile_bits in MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS {
        let max_small = kernels::max_target_for_tile(1 << tile_bits);
        let mut small = SmallVec::new();
        let mut medium = SmallVec::new();
        let mut large = SmallVec::new();
        kernels::split_multi_2q_tiers(&gates, max_small, &mut small, &mut medium, &mut large);
        let mut seen: Vec<usize> = small
            .iter()
            .chain(&medium)
            .map(|&(_, q1, _)| q1)
            .chain(large.iter().map(|&&(_, q1, _)| q1))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (1..22).collect::<Vec<_>>(), "tile bits {tile_bits}");
        assert!(small.iter().all(|&(_, q1, _)| q1 <= max_small));
        assert!(
            large
                .iter()
                .all(|&&(_, q1, _)| q1 > max_small.max(kernels::MULTI_GATE_MAX_L3_TARGET))
        );
    }
}

#[test]
fn multi_2q_order_check_flags_a_batch_that_descends_a_tier() {
    use super::kernels::multi_2q_keeps_order;
    let mat = crate::gates::Gate::Cx.matrix_4x4();
    let mut descending: Vec<(usize, usize, [[Complex64; 4]; 4])> =
        (6..20).step_by(2).rev().map(|q| (q, q + 1, mat)).collect();
    descending.push((0, 1, mat));
    assert!(!multi_2q_keeps_order(&descending, 20));
    let mut ascending = descending.clone();
    ascending.reverse();
    assert!(multi_2q_keeps_order(&ascending, 20));
    assert!(multi_2q_keeps_order(&descending[..1], 20));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_nonadjacent_fused_2q_matches_the_reference() {
    let n = 16;
    let mat: [[Complex64; 4]; 4] = std::array::from_fn(|r| {
        std::array::from_fn(|c| Complex64::new(0.1 + 0.07 * r as f64, 0.3 - 0.05 * c as f64))
    });
    let mut prep = Circuit::new(n, 0);
    for q in 0..n {
        prep.add_gate(Gate::Ry(0.3 + 0.17 * q as f64), &[q]);
        prep.add_gate(Gate::Rz(0.9 - 0.11 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        prep.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let start = run_manual_state(&prep);
    for (q0, q1) in [
        (0, 15),
        (15, 0),
        (3, 9),
        (9, 3),
        (0, 2),
        (13, 15),
        (1, 14),
        (14, 1),
    ] {
        let mut circuit = prep.clone();
        circuit.add_gate(Gate::Fused2q(Box::new(mat)), &[q0, q1]);
        let (m0, m1) = (1 << q0, 1 << q1);
        let mut expected = start.clone();
        for base in (0..expected.len()).filter(|i| i & (m0 | m1) == 0) {
            let i = [base, base | m1, base | m0, base | m0 | m1];
            let a = i.map(|k| start[k]);
            for (r, &k) in i.iter().enumerate() {
                expected[k] = (0..4).map(|c| mat[r][c] * a[c]).sum();
            }
        }
        assert_amps_close(&run_manual_state(&circuit), &expected, 1e-12);
    }
}
