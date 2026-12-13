use crate::backend::Backend;
use crate::backend::factored::FactoredBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, ClassicalCondition, Instruction, smallvec};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};
use crate::sim;
use crate::test_support::assert_probs_close;

fn compare_with_statevector(circuit: &Circuit, eps: f64) {
    let mut sv = StatevectorBackend::new(42);
    let sv_result = sim::run_on(&mut sv, circuit).unwrap();
    let sv_probs = sv_result.probabilities.unwrap().to_vec();

    let mut fac = FactoredBackend::new(42);
    let fac_result = sim::run_on(&mut fac, circuit).unwrap();
    let fac_probs = fac_result.probabilities.unwrap().to_vec();

    assert_probs_close(&fac_probs, &sv_probs, eps);
}

// ---- Basic single-qubit gates ----

#[test]
fn test_x_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::X, &[0]);
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.0, 1.0], 1e-12);
}

#[test]
fn test_h_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.5, 0.5], 1e-12);
}

#[test]
fn test_h_on_second_qubit() {
    // H on q[2] of a 4-qubit circuit. Other qubits are |0⟩.
    // Only states |0000⟩ (idx 0) and |0100⟩ (idx 4) have non-zero probability.
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[2]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_diagonal_gates() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Z, &[0]);
    compare_with_statevector(&c, 1e-10);
}

// ---- Two-qubit gates (trigger merge) ----

#[test]
fn test_bell_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.5, 0.0, 0.0, 0.5], 1e-12);
}

#[test]
fn test_swap() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Swap, &[0, 1]);
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert_probs_close(&b.probabilities().unwrap(), &[0.0, 1.0, 0.0, 0.0], 1e-12);
}

#[test]
fn test_cz() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    compare_with_statevector(&c, 1e-10);
}

// ---- Independent groups (factored advantage) ----

#[test]
fn test_independent_bell_pairs() {
    // Two independent Bell pairs: (0,1) and (2,3). Should stay as 2 sub-states.
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_independent_groups_stay_separate() {
    let mut c = Circuit::new(6, 0);
    // Group A: qubits 0,1
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    // Group B: qubits 2,3
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    // Group C: qubits 4,5
    c.add_gate(Gate::X, &[4]);
    c.add_gate(Gate::Cx, &[4, 5]);

    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();

    // Should have 3 active sub-states
    let active_count = b.substates.iter().filter(|s| s.is_some()).count();
    assert_eq!(active_count, 3);

    compare_with_statevector(&c, 1e-10);
}

// ---- Non-adjacent qubit merges ----

#[test]
fn test_cx_non_adjacent() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 3]); // Merge qubits 0 and 3, leave 1,2 separate
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_progressive_merge() {
    // Start with 4 separate qubits, merge progressively
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]); // merge 0,1
    c.add_gate(Gate::Cx, &[2, 3]); // merge 2,3
    c.add_gate(Gate::Cx, &[1, 2]); // merge all
    compare_with_statevector(&c, 1e-10);
}

// ---- Controlled gates ----

#[test]
fn test_cu_gate() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    let mat = Gate::H.matrix_2x2();
    c.add_gate(Gate::Cu(Box::new(mat)), &[0, 2]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_cphase() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_4), &[0, 1]);
    c.add_gate(Gate::cphase(std::f64::consts::FRAC_PI_2), &[1, 2]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_mcu_toffoli() {
    use crate::gates::McuData;
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: Gate::X.matrix_2x2(),
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    compare_with_statevector(&c, 1e-10);
}

// ---- Measurement ----

#[test]
fn test_measurement() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);

    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    assert!(b.classical_results()[0]); // q[0] was |1⟩
    assert!(!b.classical_results()[1]); // q[1] was |0⟩
}

#[test]
fn test_measurement_in_substate() {
    // Measure one qubit in a Bell pair
    let mut c = Circuit::new(4, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::X, &[2]); // independent qubit
    c.add_measure(0, 0);

    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    // q[1] collapses with q[0]; q[2] stays |1>.
    let pair = if b.classical_results()[0] { 0b011 } else { 0 };
    let mut expected = vec![0.0; 16];
    expected[pair | 0b100] = 1.0;
    assert_probs_close(&b.probabilities().unwrap(), &expected, 1e-12);
}

// ---- Golden tests: factored vs statevector on circuit builders ----

#[test]
fn test_golden_qft_8() {
    let circuit = crate::circuits::qft_circuit(8);
    compare_with_statevector(&circuit, 1e-10);
}

#[test]
fn test_golden_random_16() {
    let circuit = crate::circuits::random_circuit(16, 10, 42);
    compare_with_statevector(&circuit, 1e-10);
}

#[test]
fn test_golden_hea_8() {
    let circuit = crate::circuits::hardware_efficient_ansatz(8, 3, 42);
    compare_with_statevector(&circuit, 1e-10);
}

#[test]
fn test_golden_qpe() {
    let circuit = crate::circuits::phase_estimation_circuit(6);
    compare_with_statevector(&circuit, 1e-10);
}

// ---- Edge cases ----

#[test]
fn test_single_qubit_circuit() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_no_entanglement() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::S, &[2]);
    c.add_gate(Gate::T, &[3]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_immediate_full_merge() {
    // First instruction merges q[0] and q[n-1]
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 3]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Cx, &[0, 2]); // merges all
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_backend_kind_factored() {
    use crate::sim::BackendKind;
    let circuit = crate::circuits::independent_bell_pairs(4);
    let limits = ResolvedLimits::process_default();
    let factored = sim::run_with(BackendKind::Factored, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let sv = sim::run_with(BackendKind::Statevector, &circuit, 42, &limits)
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    crate::test_support::assert_probs_close(&factored, &sv, 1e-10);
}

// ---- Conditional gates ----

#[test]
fn test_conditional_gate() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    // Conditional X on q[1] if classical bit 0 is set
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    });

    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    // q[0] measured as 1, so conditional fires, q[1] becomes |1⟩
    let probs = b.probabilities().unwrap();
    assert!((probs[3] - 1.0).abs() < 1e-10); // |11⟩
}

// ---- Factored backend parallel dispatch tests ----
//
// These tests exercise the factored backend's Rayon-parallelized code paths
// when sub-states grow ≥ PARALLEL_THRESHOLD_QUBITS (15).

#[test]
fn test_factored_parallel_multifused_16q() {
    let mut c = Circuit::new(16, 0);
    for q in 0..16 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..15 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_parallel_cx_large_substate_16q() {
    let mut c = Circuit::new(16, 0);
    for q in 0..15 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in (0..15).step_by(2) {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_parallel_measure_16q() {
    let mut c = Circuit::new(16, 1);
    for q in 0..15 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    let mut fac = FactoredBackend::new(42);
    sim::run_on(&mut fac, &c).unwrap();
    let bits = fac.classical_results();
    assert!(bits[0]);
}

// ---- merge_substates path coverage ----
//
// These tests exercise specific branches in `merge_substates`: the dst-low
// SIMD Kronecker fast path with both arg orders (dst-low and src-low), the
// interleaved-qubit scatter fallback, and the Rayon-parallel branch under
// both balanced and imbalanced sub-state sizes.

#[test]
fn test_merge_src_low_path() {
    // Build {2,3} (the substate that will become dst because targets[0]=q[2]),
    // then build {0,1} (the substate that will become src). CX[2,0] dispatches
    // merge_substates(dst={2,3}, src={0,1}); src.qubits all below dst.qubits
    // forces the src_low branch (kron_low_high with args swapped).
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::T, &[3]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::Cx, &[2, 0]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_merge_interleaved_qubits_path() {
    // Build {0,2} and {1,3} sub-states, then merge them. Neither side's
    // qubits are wholly below the other, so merge_substates falls through
    // to kron_scatter (per-element interleaved scatter).
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cx, &[1, 3]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::S, &[2]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_merge_interleaved_three_way() {
    // Three-way interleave: {0,4} and {1,2,3}. After merging, qubits 1-3 sit
    // between dst's two qubits, exercising scatter with multiple bit hops.
    let mut c = Circuit::new(5, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 4]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::T, &[4]);
    c.add_gate(Gate::Cx, &[0, 1]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_merge_parallel_balanced_15q() {
    // Build a 7-qubit and an 8-qubit sub-state then merge: 7+8=15q hits the
    // parallel branch in kron_low_high.
    let mut c = Circuit::new(15, 0);
    for q in 0..7 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..6 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 7..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 7..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::Cx, &[0, 7]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_merge_parallel_imbalanced_15q() {
    // 14q substate merged with a singleton to 15q: high_dim=2 chunks of
    // 16384 elements. Stresses kron_low_high under-parallel high dimension.
    let mut c = Circuit::new(15, 0);
    for q in 0..14 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..13 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::X, &[14]);
    c.add_gate(Gate::Cx, &[0, 14]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_merge_parallel_interleaved_14q() {
    // Build two interleaved 7-qubit sub-states ({even} and {odd}) then merge,
    // exercising kron_scatter on a state large enough that performance matters
    // even if the scatter path is scalar.
    let mut c = Circuit::new(14, 0);
    for q in (0..14).step_by(2) {
        c.add_gate(Gate::H, &[q]);
    }
    for q in (0..12).step_by(2) {
        c.add_gate(Gate::Cx, &[q, q + 2]);
    }
    for q in (1..14).step_by(2) {
        c.add_gate(Gate::H, &[q]);
    }
    for q in (1..12).step_by(2) {
        c.add_gate(Gate::Cx, &[q, q + 2]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_par_diagonal_z_gate_15q() {
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    // Tie all qubits into one sub-state via a chain of CX
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    // Diagonal 1q gates trigger par_apply_diagonal
    for q in 0..15 {
        c.add_gate(Gate::Z, &[q]);
    }
    // Non-diagonal 1q gate triggers par_apply_1q catch-all
    for q in 0..15 {
        c.add_gate(Gate::X, &[q]);
    }
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_par_swap_15q() {
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::Swap, &[0, 14]);
    c.add_gate(Gate::Cz, &[1, 13]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_substate_larger_than_smallvec_inline() {
    // SmallVec<[usize; 8]> inline capacity; force > 8 qubits in one sub-state.
    let mut c = Circuit::new(10, 0);
    for q in 0..10 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..9 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_reduced_density_matrix_returns_ok() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let rho = b.reduced_density_matrix_1q(0).unwrap();
    let diag = rho[0][0].re + rho[1][1].re;
    assert!((diag - 1.0).abs() < 1e-10);
}

#[test]
fn test_factored_reset_after_measure() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.instructions.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    });
    c.instructions.push(Instruction::Reset { qubit: 0 });
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!(probs[0] > 0.99);
}

#[test]
fn test_factored_conditional_branches() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.instructions.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    });
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    });
    let mut b = FactoredBackend::new(42);
    sim::run_on(&mut b, &c).unwrap();
    let probs = b.probabilities().unwrap();
    assert!(probs[3] > 0.99);
}

#[test]
fn test_factored_seq_batch_rzz_direct() {
    use crate::gates::BatchRzzData;
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    let data = Box::new(BatchRzzData {
        edges: vec![(0, 1, 0.3), (1, 2, 0.5), (2, 3, 0.7)],
    });
    c.add_gate(Gate::BatchRzz(data), &[0, 1, 2, 3]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_seq_diagonal_batch_direct() {
    use crate::gates::{DiagEntry, DiagonalBatchData};
    use num_complex::Complex64;
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    let phase = Complex64::from_polar(1.0, 0.4);
    let entries = vec![
        DiagEntry::Phase1q {
            qubit: 0,
            d0: Complex64::new(1.0, 0.0),
            d1: phase,
        },
        DiagEntry::Phase2q {
            q0: 1,
            q1: 2,
            phase,
        },
        DiagEntry::Parity2q {
            q0: 2,
            q1: 3,
            same: Complex64::from_polar(1.0, 0.2),
            diff: Complex64::from_polar(1.0, -0.2),
        },
    ];
    let data = Box::new(DiagonalBatchData { entries });
    c.add_gate(Gate::DiagonalBatch(data), &[0, 1, 2, 3]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_seq_mcu_phase_3controls() {
    use crate::gates::McuData;
    use num_complex::Complex64;
    let mut c = Circuit::new(4, 0);
    for q in 0..4 {
        c.add_gate(Gate::X, &[q]);
    }
    let phase = Complex64::from_polar(1.0, 0.3);
    let mat = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), phase],
    ];
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat,
            num_controls: 3,
        })),
        &[0, 1, 2, 3],
    );
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_seq_cu_general_matrix() {
    use num_complex::Complex64;
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mat = [
        [
            Complex64::new(inv_sqrt2, 0.0),
            Complex64::new(inv_sqrt2, 0.0),
        ],
        [
            Complex64::new(inv_sqrt2, 0.0),
            Complex64::new(-inv_sqrt2, 0.0),
        ],
    ];
    c.add_gate(Gate::Cu(Box::new(mat)), &[0, 1]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_par_rzz_15q() {
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Rzz(0.1 * q as f64), &[q, q + 1]);
    }
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_par_cu_general_15q() {
    use num_complex::Complex64;
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mat = [
        [Complex64::new(0.6, 0.0), Complex64::new(0.8, 0.0)],
        [Complex64::new(0.8, 0.0), Complex64::new(-0.6, 0.0)],
    ];
    c.add_gate(Gate::Cu(Box::new(mat)), &[0, 14]);
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_par_mcu_3control_15q() {
    use crate::gates::McuData;
    use num_complex::Complex64;
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let phase = Complex64::from_polar(1.0, 0.5);
    let mat = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), phase],
    ];
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat,
            num_controls: 3,
        })),
        &[0, 1, 2, 14],
    );
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_par_diagonal_batch_15q() {
    use crate::gates::{DiagEntry, DiagonalBatchData};
    use num_complex::Complex64;
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let entries = vec![
        DiagEntry::Phase1q {
            qubit: 0,
            d0: Complex64::new(1.0, 0.0),
            d1: Complex64::from_polar(1.0, 0.2),
        },
        DiagEntry::Phase2q {
            q0: 1,
            q1: 2,
            phase: Complex64::from_polar(1.0, 0.3),
        },
        DiagEntry::Parity2q {
            q0: 3,
            q1: 5,
            same: Complex64::from_polar(1.0, 0.1),
            diff: Complex64::from_polar(1.0, -0.1),
        },
    ];
    c.add_gate(
        Gate::DiagonalBatch(Box::new(DiagonalBatchData { entries })),
        &[0, 1, 2, 3, 5],
    );
    compare_with_statevector(&c, 1e-10);
}

#[test]
fn test_factored_par_batch_rzz_15q() {
    use crate::gates::BatchRzzData;
    let mut c = Circuit::new(15, 0);
    for q in 0..15 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..14 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let edges: Vec<(usize, usize, f64)> =
        (0..14).map(|q| (q, q + 1, 0.05 * (q + 1) as f64)).collect();
    c.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData { edges })),
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    );
    compare_with_statevector(&c, 1e-10);
}

// ---- Splitting on measurement and reset ----

fn group_widths(b: &FactoredBackend) -> Vec<usize> {
    let mut widths: Vec<usize> = b
        .substates
        .iter()
        .flatten()
        .map(|sub| sub.qubits.len())
        .collect();
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths
}

fn assert_layout_consistent(b: &FactoredBackend) {
    let mut seen = vec![false; b.num_qubits];
    for (idx, sub) in b.substates.iter().enumerate() {
        let Some(sub) = sub else { continue };
        assert_eq!(sub.state.len(), 1 << sub.qubits.len());
        assert!(sub.qubits.windows(2).all(|w| w[0] < w[1]));
        for &q in &sub.qubits {
            assert!(!seen[q], "qubit {q} sits in two sub-states");
            seen[q] = true;
            assert_eq!(
                b.qubit_to_substate[q], idx,
                "qubit {q} maps to the wrong slot"
            );
        }
    }
    assert!(seen.iter().all(|&s| s), "a qubit belongs to no sub-state");
}

fn observables(n: usize) -> Vec<Vec<PauliTerm>> {
    vec![
        vec![PauliTerm::new(0, PauliAxis::Z)],
        vec![PauliTerm::new(1, PauliAxis::X)],
        vec![
            PauliTerm::new(0, PauliAxis::X),
            PauliTerm::new(n / 2, PauliAxis::Y),
        ],
        (0..n).map(|q| PauliTerm::new(q, PauliAxis::Z)).collect(),
        vec![
            PauliTerm::new(1, PauliAxis::Y),
            PauliTerm::new(n - 1, PauliAxis::X),
            PauliTerm::new(n / 3, PauliAxis::Z),
        ],
    ]
}

// One trajectory on each backend from the same seed draws the same outcomes,
// so the classical record, the amplitudes and the expectations must all agree.
fn assert_trajectory_matches(circuit: &Circuit, seed: u64) -> FactoredBackend {
    let mut sv = StatevectorBackend::new(seed);
    sim::run_on(&mut sv, circuit).unwrap();
    let mut fac = FactoredBackend::new(seed);
    sim::run_on(&mut fac, circuit).unwrap();
    assert_layout_consistent(&fac);

    assert_eq!(
        fac.classical_results(),
        sv.classical_results(),
        "seed {seed}: classical record differs"
    );
    let fac_state = fac.export_statevector().unwrap();
    let sv_state = sv.export_statevector().unwrap();
    for (i, (a, e)) in fac_state.iter().zip(&sv_state).enumerate() {
        assert!(
            (a - e).norm() < 1e-10,
            "seed {seed}: amplitude {i} is {a}, statevector has {e}"
        );
    }
    let obs = observables(circuit.num_qubits);
    let fac_exp = fac.pauli_expectations(&obs).unwrap();
    let sv_exp = sv.pauli_expectations(&obs).unwrap();
    for (k, (a, e)) in fac_exp.iter().zip(&sv_exp).enumerate() {
        assert!(
            (a - e).abs() < 1e-10,
            "seed {seed}: observable {k} is {a}, statevector has {e}"
        );
    }
    fac
}

fn entangled_chain(n: usize, num_bits: usize) -> Circuit {
    let mut c = Circuit::new(n, num_bits);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.4 + 0.3 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rz(0.2 + 0.17 * q as f64), &[q]);
    }
    c
}

#[test]
fn measure_split_fixture_leaves_the_survivors_alone() {
    for seed in 42..47 {
        let circuit = crate::circuits::measure_split_circuit(16, 4, seed);
        let fac = assert_trajectory_matches(&circuit, seed);
        let mut expected = vec![7, 2];
        expected.extend([1; 7]);
        assert_eq!(group_widths(&fac), expected, "seed {seed}");
    }
}

#[test]
fn measuring_a_wide_group_splits_the_qubit_out() {
    for (target, expected) in [
        (0usize, vec![9, 1]),
        (1, vec![8, 1, 1]),
        (2, vec![7, 2, 1]),
        (5, vec![5, 4, 1]),
        (9, vec![9, 1]),
    ] {
        let mut c = entangled_chain(10, 1);
        c.add_measure(target, 0);
        for seed in 42..46 {
            let fac = assert_trajectory_matches(&c, seed);
            assert_eq!(group_widths(&fac), expected, "target {target}");
        }
    }
}

#[test]
fn reset_splits_to_zero() {
    for (target, expected) in [(0usize, vec![9, 1]), (3, vec![6, 3, 1]), (9, vec![9, 1])] {
        let mut c = entangled_chain(10, 0);
        c.add_reset(target);
        for seed in 42..46 {
            let fac = assert_trajectory_matches(&c, seed);
            assert_eq!(group_widths(&fac), expected, "target {target}");
            let ss = fac.qubit_to_substate[target];
            let single = &fac.substates[ss].as_ref().unwrap().state;
            assert!((single[0].norm() - 1.0).abs() < 1e-12 && single[1].norm() < 1e-12);
        }
    }
}

#[test]
fn narrow_groups_collapse_in_place() {
    let width = super::MIN_SPLIT_QUBITS - 1;
    let mut c = entangled_chain(width, 1);
    c.add_measure(width / 2, 0);
    c.add_reset(0);
    for seed in 42..46 {
        let fac = assert_trajectory_matches(&c, seed);
        assert_eq!(group_widths(&fac), vec![width]);
    }
}

#[test]
fn split_qubits_merge_back_at_every_position() {
    for (target, expected) in [
        (0usize, vec![10]),
        (1, vec![9, 1]),
        (2, vec![8, 2]),
        (4, vec![6, 4]),
        (9, vec![10]),
    ] {
        let partner = if target == 0 { 9 } else { 0 };
        let mut c = entangled_chain(10, 2);
        c.add_measure(target, 0);
        c.add_gate(Gate::H, &[target]);
        c.add_gate(Gate::Cx, &[target, partner]);
        c.add_gate(Gate::Ry(0.7), &[target]);
        c.add_reset(target);
        c.add_gate(Gate::Rx(1.1), &[target]);
        c.add_gate(Gate::Cz, &[partner, target]);
        c.add_measure(target, 1);
        c.add_gate(Gate::Cx, &[(target + 3) % 10, target]);
        for seed in 42..46 {
            let fac = assert_trajectory_matches(&c, seed);
            assert_eq!(group_widths(&fac), expected, "target {target}");
        }
    }
}

#[test]
fn split_and_merge_back_on_parallel_groups() {
    let n = 17;
    let mut c = entangled_chain(n, 4);
    for (bit, &target) in [16usize, 15, 0, 8].iter().enumerate() {
        c.add_measure(target, bit);
    }
    for &target in &[0usize, 8, 16] {
        c.add_gate(Gate::H, &[target]);
        c.add_gate(Gate::Cx, &[target, 7]);
    }
    c.add_reset(16);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.1 * q as f64), &[q]);
    }
    for seed in 42..45 {
        let fac = assert_trajectory_matches(&c, seed);
        assert_eq!(group_widths(&fac), vec![9, 6, 1, 1]);
    }
}

#[test]
fn random_dynamic_circuits_match_statevector() {
    use rand::{RngExt, SeedableRng};
    let n = 11;
    let bits = 6;
    for seed in 42..62u64 {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut c = entangled_chain(n, bits);
        for _ in 0..60 {
            let q = rng.random_range(0..n);
            match rng.random_range(0..8) {
                0 => c.add_gate(Gate::Ry(rng.random::<f64>() * 6.0), &[q]),
                1 => c.add_gate(Gate::Rz(rng.random::<f64>() * 6.0), &[q]),
                2 => c.add_gate(Gate::H, &[q]),
                3 | 4 => {
                    let mut p = rng.random_range(0..n);
                    if p == q {
                        p = (q + 1) % n;
                    }
                    c.add_gate(Gate::Cx, &[q, p]);
                }
                5 => c.add_measure(q, rng.random_range(0..bits)),
                6 => c.add_reset(q),
                _ => c.instructions.push(Instruction::Conditional {
                    condition: ClassicalCondition::BitIsOne(rng.random_range(0..bits)),
                    gate: Gate::Ry(rng.random::<f64>() * 6.0),
                    targets: smallvec![q],
                }),
            }
        }
        assert_trajectory_matches(&c, seed);
    }
}

#[test]
fn dynamic_shots_match_statevector_per_shot() {
    let mut c = crate::circuits::measure_split_circuit(12, 3, 42);
    let first = c.num_classical_bits;
    c.num_classical_bits += 4;
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![0],
    });
    for (i, q) in [0usize, 2, 4, 6].into_iter().enumerate() {
        c.add_measure(q, first + i);
    }
    for seed in 42..45 {
        let fac = sim::simulate(&c)
            .backend(crate::BackendKind::Factored)
            .seed(seed)
            .shots(64)
            .unwrap();
        let sv: Vec<Vec<bool>> = (0..64)
            .map(|i| {
                sim::simulate(&c)
                    .backend(crate::BackendKind::Statevector)
                    .seed(crate::sim::mix_seed(seed, i))
                    .run()
                    .unwrap()
                    .classical_bits
            })
            .collect();
        assert_eq!(
            fac.metadata.backend,
            crate::metadata::ResolvedBackend::Factored
        );
        assert_eq!(fac.shots, sv, "seed {seed}");
    }
}

#[test]
fn native_sampler_matches_the_dense_factored_sampler_shot_for_shot() {
    let n = 18;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.3 + 0.07 * q as f64), &[q]);
    }
    for block in [0..6, 6..13, 13..18] {
        for q in block.start..block.end - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
            circuit.add_gate(Gate::Rz(0.41 + 0.05 * q as f64), &[q + 1]);
        }
    }
    let mut fac = FactoredBackend::new(42);
    sim::run_on(&mut fac, &circuit).unwrap();

    let blocks = fac.block_probabilities().expect("factored blocks");
    let meas_map: Vec<(usize, usize)> = (0..n).map(|q| (q, q)).collect();
    for shots in [8_192, 1_000, 300, 31] {
        let dense = crate::sim::shots::sample_shots(&blocks, &meas_map, n, shots, 42);
        let native = fac.sample_basis_states(shots, 42).unwrap();
        let native = crate::sim::shots::shots_from_basis_samples(&native, &meas_map, n);
        assert_eq!(native, dense, "{shots} shots");
    }
}

// ---- Schmidt values and entropy across a cut ----

// Three blocks on interleaved qubits: {0, 2, 4}, {1, 5} and {3, 6}.
fn three_interleaved_blocks() -> Circuit {
    let mut c = Circuit::new(7, 0);
    c.add_gate(Gate::Ry(0.7), &[0]);
    c.add_gate(Gate::Ry(1.1), &[2]);
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::Ry(0.4), &[4]);
    c.add_gate(Gate::Cx, &[2, 4]);
    c.add_gate(Gate::Rz(0.3), &[0]);
    c.add_gate(Gate::Cx, &[4, 0]);
    c.add_gate(Gate::Ry(0.9), &[1]);
    c.add_gate(Gate::Cx, &[1, 5]);
    c.add_gate(Gate::Rx(0.6), &[5]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::Cx, &[3, 6]);
    c.add_gate(Gate::Ry(0.5), &[6]);
    c
}

#[test]
fn a_cut_splitting_two_blocks_matches_the_statevector() {
    let circuit = three_interleaved_blocks();
    let mut fac = FactoredBackend::new(42);
    sim::run_on(&mut fac, &circuit).unwrap();
    assert_eq!(group_widths(&fac), [3, 2, 2]);
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &circuit).unwrap();

    // Splits {0 | 2, 4} and {1 | 5}; {3, 6} lies wholly inside.
    let subsystem = [6, 0, 3, 1];
    let expected = sv.schmidt_values(&subsystem).unwrap();
    let values = fac.schmidt_values(&subsystem).unwrap();
    assert_eq!(values.len(), 4, "{values:?}");
    assert_eq!(
        values.len(),
        expected.len(),
        "{values:?} against {expected:?}"
    );
    for (a, e) in values.iter().zip(&expected) {
        assert!((a - e).abs() < 1e-12, "{values:?} against {expected:?}");
    }
    let entropy = fac.entanglement_entropy(&subsystem).unwrap();
    let expected = sv.entanglement_entropy(&subsystem).unwrap();
    assert!(entropy > 0.0);
    assert!(
        (entropy - expected).abs() < 1e-12,
        "{entropy} against {expected}"
    );
}

#[test]
fn a_cut_splitting_no_block_has_the_single_value_one() {
    let mut fac = FactoredBackend::new(42);
    sim::run_on(&mut fac, &three_interleaved_blocks()).unwrap();
    for subsystem in [&[0, 2, 4][..], &[1, 3, 5, 6]] {
        assert_eq!(fac.schmidt_values(subsystem).unwrap(), [1.0]);
        assert_eq!(fac.entanglement_entropy(subsystem).unwrap(), 0.0);
    }
}

// Each Bell pair fits a three-qubit export cap, and the 16 values of four
// split pairs do not, so only the entropy answers.
#[test]
fn past_the_export_cap_only_the_entropy_answers() {
    let limits = ResolvedLimits::resolve(Some(&crate::limits::Limits::new().max_export_qubits(3)));
    let mut fac = FactoredBackend::with_limits(42, &limits);
    sim::run_on(&mut fac, &crate::circuits::independent_bell_pairs(4)).unwrap();
    let subsystem = [0, 2, 4, 6];
    assert!(matches!(
        fac.schmidt_values(&subsystem),
        Err(crate::error::PrismError::ResourceLimit(_))
    ));
    let entropy = fac.entanglement_entropy(&subsystem).unwrap();
    assert!(
        (entropy - 4.0 * std::f64::consts::LN_2).abs() < 1e-12,
        "{entropy}"
    );
}

// Grouping each observable's masks under the sub-states it touches must give
// the values a dense per-observable mask table gives, bit for bit, including
// observables that reuse qubits another observable already named.
#[test]
fn pauli_expectations_match_a_per_observable_mask_table() {
    use rand::{RngExt, SeedableRng};
    let circuit = crate::circuits::independent_random_blocks(6, 3, 4, 42);
    let n = circuit.num_qubits;
    let mut fac = FactoredBackend::new(42);
    sim::run_on(&mut fac, &circuit).unwrap();
    assert!(fac.substates.iter().flatten().count() > 1);

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    let mut observables: Vec<Vec<PauliTerm>> = vec![Vec::new()];
    for _ in 0..60 {
        let mut qubits: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.3)).collect();
        for i in (1..qubits.len()).rev() {
            qubits.swap(i, rng.random_range(0..=i));
        }
        observables.push(
            qubits
                .into_iter()
                .map(|q| PauliTerm::new(q, axes[rng.random_range(0..3)]))
                .collect(),
        );
    }

    let table: Vec<Vec<(usize, usize, u32)>> = observables
        .iter()
        .map(|observable| {
            let mut masks = vec![(0usize, 0usize, 0u32); fac.substates.len()];
            for term in observable {
                let ss = fac.qubit_to_substate[term.qubit];
                let sub = fac.substates[ss].as_ref().unwrap();
                let bit = 1usize << sub.qubits.iter().position(|&q| q == term.qubit).unwrap();
                let entry = &mut masks[ss];
                match term.axis {
                    PauliAxis::X => entry.0 |= bit,
                    PauliAxis::Z => entry.1 |= bit,
                    PauliAxis::Y => {
                        entry.0 |= bit;
                        entry.1 |= bit;
                        entry.2 += 1;
                    }
                }
            }
            masks
        })
        .collect();
    let mut expected = vec![1.0f64; observables.len()];
    for (ss, slot) in fac.substates.iter().enumerate() {
        let Some(sub) = slot else { continue };
        let (rows, group): (Vec<usize>, Vec<(usize, usize, u32)>) = table
            .iter()
            .enumerate()
            .filter(|(_, masks)| masks[ss].0 != 0 || masks[ss].1 != 0)
            .map(|(index, masks)| (index, masks[ss]))
            .unzip();
        if group.is_empty() {
            continue;
        }
        let (values, _) = crate::sim::pauli_expectations_from_masks(&sub.state, &group);
        for (index, value) in rows.into_iter().zip(values) {
            expected[index] *= value;
        }
    }

    assert_eq!(fac.pauli_expectations(&observables).unwrap(), expected);
    let duplicate = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(1), PauliTerm::x(1)],
    ];
    assert!(fac.pauli_expectations(&duplicate).is_err());
    let out_of_range = vec![vec![PauliTerm::z(n)]];
    assert!(fac.pauli_expectations(&out_of_range).is_err());
}

// ---- Cross-block SWAP without merging ----

#[test]
fn cross_block_swap_preserves_factorization_and_matches_statevector() {
    // Two independent 3-qubit entangled blocks: {0, 2, 4} and {1, 3, 5}.
    let mut c = Circuit::new(6, 2);
    for q in 0..6 {
        c.add_gate(Gate::Ry(0.35 + 0.21 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 2]);
    c.add_gate(Gate::Cx, &[2, 4]);
    c.add_gate(Gate::Cx, &[1, 3]);
    c.add_gate(Gate::Cx, &[3, 5]);
    for q in 0..6 {
        c.add_gate(Gate::Rz(0.19 + 0.13 * q as f64), &[q]);
    }

    // Swaps crossing the two blocks at aligned and non-aligned sorted slots.
    c.add_gate(Gate::Swap, &[0, 5]);
    c.add_gate(Gate::Swap, &[2, 1]);
    c.add_gate(Gate::Swap, &[4, 3]);
    // Subsequent 1q gates and intra-block 2q gates after ownership transfer.
    c.add_gate(Gate::H, &[5]);
    c.add_gate(Gate::Rz(0.73), &[0]);
    c.add_gate(Gate::Cx, &[5, 1]);
    c.add_gate(Gate::Cz, &[0, 4]);
    c.add_measure(5, 0);
    c.add_measure(0, 1);

    let fac = assert_trajectory_matches(&c, 42);
    assert_eq!(group_widths(&fac), vec![3, 3]);

    // Also verify reduced density matrices and block_probabilities match.
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &c).unwrap();
    let mut fac_rdm = fac;
    for sub in [&[0usize, 5][..], &[1, 2, 3], &[0, 3, 4]] {
        let a = fac_rdm.reduced_density_matrix(sub).unwrap();
        let e = sv.reduced_density_matrix(sub).unwrap();
        for (x, y) in a.iter().zip(&e) {
            assert!((x - y).norm() < 1e-10, "RDM mismatch on {sub:?}");
        }
    }
    let bp = fac_rdm.block_probabilities().unwrap().to_vec();
    assert_probs_close(&bp, &sv.probabilities().unwrap(), 1e-10);
}

#[test]
fn cross_block_swap_large_parallel_move_local_qubit() {
    // 14-qubit block {0..14} and 1-qubit block {14}: swapping (0, 14) moves
    // local bit 0 -> 13 inside the 14-qubit block (exercising parallel
    // move_local_qubit) without merging to 15 qubits.
    let n = 15;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.2 + 0.11 * q as f64), &[q]);
    }
    for q in 0..13 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::Swap, &[0, 14]);
    c.add_gate(Gate::Swap, &[14, 1]);
    c.add_gate(Gate::Rz(0.41), &[14]);
    c.add_gate(Gate::Rz(0.63), &[0]);

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();

    let mut fac = FactoredBackend::new(42);
    fac.init(n, 0).unwrap();
    fac.apply_instructions(&c.instructions).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![14, 1]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }
}

// ---- Routed Multi2q, BatchRzz, DiagonalBatch, BatchPhase ----

#[test]
fn routed_multi2q_batch_rzz_diagonal_batch_and_batch_phase_match_statevector() {
    use crate::gates::{BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Multi2qData};
    use num_complex::Complex64;

    let n = 8;
    let mut base = Circuit::new(n, 0);
    for q in 0..n {
        base.add_gate(Gate::Ry(0.3 + 0.19 * q as f64), &[q]);
        base.add_gate(Gate::Rz(0.15 + 0.11 * q as f64), &[q]);
    }

    // 1. Multi2q across two disjoint 4-qubit groups {0..4} and {4..8}: must stay [4, 4].
    let mut c_m2q = base.clone();
    let m_cx = Gate::Cx.matrix_4x4();
    let m_rzz = Gate::Rzz(0.47).matrix_4x4();
    let m_cz = Gate::Cz.matrix_4x4();
    let multi2q = Multi2qData::new(vec![
        (0, 1, m_cx),
        (4, 5, m_cx),
        (1, 2, m_rzz),
        (5, 6, m_rzz),
        (2, 3, m_cx),
        (6, 7, m_cx),
        (0, 3, m_cz),
        (4, 7, m_cz),
    ]);
    c_m2q.add_gate(Gate::Multi2q(Box::new(multi2q)), &[0, 1, 2, 3, 4, 5, 6, 7]);
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c_m2q.instructions).unwrap();
    let mut fac = FactoredBackend::new(42);
    fac.init(n, 0).unwrap();
    fac.apply_instructions(&c_m2q.instructions).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![4, 4]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }

    // 2. Multi2q with mid-batch bridge gate (3, 4) joining the two halves in order.
    let bridge = Multi2qData::new(vec![
        (0, 1, m_rzz),
        (6, 7, m_rzz),
        (3, 4, m_cx),
        (1, 6, m_rzz),
    ]);
    let bridge_inst = Instruction::Gate {
        gate: Gate::Multi2q(Box::new(bridge)),
        targets: smallvec![0, 1, 3, 4, 6, 7],
    };
    sv.apply(&bridge_inst).unwrap();
    fac.apply(&bridge_inst).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![8]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }

    // 3. BatchRzz across disjoint groups stays unmerged and matches statevector.
    let mut c_rzz = base.clone();
    let batch_rzz = BatchRzzData::new(vec![
        (0, 1, 0.31),
        (1, 2, 0.52),
        (0, 2, 0.73),
        (4, 5, 0.41),
        (5, 6, 0.62),
        (6, 7, 0.83),
    ]);
    c_rzz.add_gate(Gate::BatchRzz(Box::new(batch_rzz)), &[0, 1, 2, 4, 5, 6, 7]);
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c_rzz.instructions).unwrap();
    let mut fac = FactoredBackend::new(42);
    fac.init(n, 0).unwrap();
    fac.apply_instructions(&c_rzz.instructions).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![4, 3, 1]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }

    // 4. DiagonalBatch across disjoint groups stays unmerged and matches statevector.
    let mut c_diag = base.clone();
    let diag = DiagonalBatchData::new(vec![
        DiagEntry::Phase1q {
            qubit: 0,
            d0: Complex64::from_polar(1.0, 0.1),
            d1: Complex64::from_polar(1.0, -0.3),
        },
        DiagEntry::Phase2q {
            q0: 0,
            q1: 2,
            phase: Complex64::from_polar(1.0, 0.9),
        },
        DiagEntry::Parity2q {
            q0: 1,
            q1: 2,
            same: Complex64::from_polar(1.0, -0.25),
            diff: Complex64::from_polar(1.0, 0.25),
        },
        DiagEntry::Phase1q {
            qubit: 5,
            d0: Complex64::new(1.0, 0.0),
            d1: Complex64::from_polar(1.0, 0.7),
        },
        DiagEntry::Phase2q {
            q0: 5,
            q1: 6,
            phase: Complex64::from_polar(1.0, -1.1),
        },
        DiagEntry::Phase1q {
            qubit: 7,
            d0: Complex64::from_polar(1.0, 0.2),
            d1: Complex64::from_polar(1.0, 0.4),
        },
    ]);
    c_diag.add_gate(Gate::DiagonalBatch(Box::new(diag)), &[0, 1, 2, 5, 6, 7]);
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c_diag.instructions).unwrap();
    let mut fac = FactoredBackend::new(42);
    fac.init(n, 0).unwrap();
    fac.apply_instructions(&c_diag.instructions).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![3, 2, 1, 1, 1]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }

    // 5. BatchPhase routed through statevector LUT/BMI2 kernel matches statevector.
    let mut c_bp = base;
    let bp = BatchPhaseData::new([
        (1, Complex64::from_polar(1.0, 0.37)),
        (3, Complex64::from_polar(1.0, -0.81)),
        (5, Complex64::from_polar(1.0, 1.23)),
        (7, Complex64::from_polar(1.0, 2.05)),
    ]);
    c_bp.instructions.push(Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(bp)),
        targets: smallvec![0],
    });
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c_bp.instructions).unwrap();
    let mut fac = FactoredBackend::new(42);
    fac.init(n, 0).unwrap();
    fac.apply_instructions(&c_bp.instructions).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![5, 1, 1, 1]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }
}

// ---- Parallel kron_scatter ----

#[test]
fn parallel_kron_scatter_interleaved_15q_matches_statevector() {
    // Even block {0, 2, 4, 6, 8, 10, 12, 14} (8q) and odd block {1, 3, 5, 7, 9, 11, 13} (7q)
    // merge via kron_scatter to 15 qubits (>= PARALLEL_THRESHOLD_QUBITS).
    let n = 15;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.25 + 0.09 * q as f64), &[q]);
    }
    for q in (0..n - 2).step_by(2) {
        c.add_gate(Gate::Cx, &[q, q + 2]);
    }
    for q in (1..n - 2).step_by(2) {
        c.add_gate(Gate::Cx, &[q, q + 2]);
    }
    // Bridge even and odd blocks to trigger interleaved kron_scatter at 2^15.
    c.add_gate(Gate::Cx, &[6, 7]);

    let fac = assert_trajectory_matches(&c, 42);
    assert_eq!(group_widths(&fac), vec![15]);
}

// ---- Full component disconnection on collapse and rank-1 Kraus jumps ----

#[test]
fn collapse_on_ghz_and_cluster_chain_fully_disconnects_components() {
    // 1. Measuring any qubit of a 10-qubit GHZ state leaves all 10 qubits product.
    let mut ghz = Circuit::new(10, 1);
    ghz.add_gate(Gate::H, &[0]);
    for q in 0..9 {
        ghz.add_gate(Gate::Cx, &[q, q + 1]);
    }
    ghz.add_measure(5, 0);
    for seed in 42..46 {
        let fac = assert_trajectory_matches(&ghz, seed);
        assert_eq!(group_widths(&fac), vec![1; 10], "seed {seed}");
    }

    // 2. Measuring the middle qubit of a 9-qubit linear cluster state splits
    //    into {0..4}, {4}, {5..9}.
    let mut cluster = Circuit::new(9, 1);
    for q in 0..9 {
        cluster.add_gate(Gate::H, &[q]);
    }
    for q in 0..8 {
        cluster.add_gate(Gate::Cz, &[q, q + 1]);
    }
    cluster.add_measure(4, 0);
    for seed in 42..46 {
        let fac = assert_trajectory_matches(&cluster, seed);
        assert_eq!(group_widths(&fac), vec![4, 4, 1], "seed {seed}");
    }
}

#[test]
fn rank1_kraus_jumps_disconnect_components_and_match_statevector() {
    use num_complex::Complex64;

    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let s = Complex64::new(2.0f64.sqrt(), 0.0);

    // Amplitude damping jump |0><1|, phase damping jump |1><1|, and general
    // rank-1 projector |+><+| applied to the middle qubit of a 9-qubit cluster chain.
    let half = Complex64::new(0.5, 0.0);
    let jumps: [(&str, [[Complex64; 2]; 2]); 3] = [
        ("amplitude_damping", [[zero, s], [zero, zero]]),
        ("phase_damping", [[zero, zero], [zero, s]]),
        ("plus_projector", [[half, half], [half, half]]),
    ];

    for (label, mat) in jumps {
        let mut c = Circuit::new(9, 0);
        for q in 0..9 {
            c.add_gate(Gate::H, &[q]);
        }
        for q in 0..8 {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }

        let mut sv = StatevectorBackend::new(42);
        sim::run_on(&mut sv, &c).unwrap();
        sv.apply_1q_matrix(4, &mat).unwrap();

        let mut fac = FactoredBackend::new(42);
        sim::run_on(&mut fac, &c).unwrap();
        fac.apply_1q_matrix(4, &mat).unwrap();
        assert_layout_consistent(&fac);

        // |0><1| and |1><1| project qubit 4 in Z, splitting the cluster chain
        // into [4, 4, 1]; |+><+| projects qubit 4 in X, which still disconnects
        // qubit 4 itself while leaving {0..3} coupled to {5..8} through the
        // stabilizer parity across qubit 4.
        let expected_widths = if label == "plus_projector" {
            vec![8, 1]
        } else {
            vec![4, 4, 1]
        };
        assert_eq!(group_widths(&fac), expected_widths, "{label}");

        for (i, (a, e)) in fac
            .export_statevector()
            .unwrap()
            .iter()
            .zip(sv.export_statevector().unwrap())
            .enumerate()
        {
            assert!(
                (a - e).norm() < 1e-10,
                "{label}: amplitude {i} mismatch ({a} vs {e})"
            );
        }
    }

    // GHZ-8 plus an ancilla qubit 8 entangled via CX(0, 8): amplitude damping
    // jump on qubit 8 projects GHZ-8 to |11111111> (fully product!), splitting
    // all 9 qubits into singletons.
    let mut ghz = Circuit::new(9, 0);
    ghz.add_gate(Gate::H, &[0]);
    for q in 0..8 {
        ghz.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut sv = StatevectorBackend::new(42);
    sim::run_on(&mut sv, &ghz).unwrap();
    sv.apply_1q_matrix(4, &[[zero, s], [zero, zero]]).unwrap();
    let mut fac = FactoredBackend::new(42);
    sim::run_on(&mut fac, &ghz).unwrap();
    fac.apply_1q_matrix(4, &[[zero, s], [zero, zero]]).unwrap();
    assert_layout_consistent(&fac);
    assert_eq!(group_widths(&fac), vec![1; 9]);
    for (a, e) in fac
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv.export_statevector().unwrap())
    {
        assert!((a - e).norm() < 1e-10);
    }

    // Guard against false splits: GHZ-8 has vanishing pairwise cross-ratios
    // around |0...0>, so collapsing a 9th qubit coupled only by a weak Rzz(1e-5)
    // must NOT falsely split GHZ-8.
    let mut guarded = Circuit::new(9, 1);
    guarded.add_gate(Gate::H, &[0]);
    for q in 0..7 {
        guarded.add_gate(Gate::Cx, &[q, q + 1]);
    }
    guarded.add_gate(Gate::H, &[8]);
    guarded.add_gate(Gate::Rzz(1e-5), &[7, 8]);
    // Measure qubit 8: leaves GHZ-8 intact (with a tiny relative phase on |1...1>).
    guarded.add_measure(8, 0);
    let fac = assert_trajectory_matches(&guarded, 42);
    assert_eq!(group_widths(&fac), vec![8, 1]);

    // Weakly entangled two-qubit state must not falsely split on an unrelated collapse.
    let mut weak = Circuit::new(8, 1);
    for q in 0..8 {
        weak.add_gate(Gate::H, &[q]);
    }
    for q in 0..6 {
        weak.add_gate(Gate::Rzz(1e-5), &[q, q + 1]);
    }
    weak.add_gate(Gate::Cx, &[6, 7]);
    weak.add_measure(7, 0);
    let fac = assert_trajectory_matches(&weak, 42);
    assert_eq!(group_widths(&fac), vec![7, 1]);
    let _ = one;
}
