use super::*;
use crate::backend::Backend;
#[cfg(feature = "parallel")]
use crate::circuit::Instruction;
use crate::gates::Gate;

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

// Both sides of the 4096-amplitude tile, where a tile holds whole blocks and where it is
// a part of one high half, against the same tiles added one by one.
#[test]
fn ordered_probability_has_one_bit_pattern_at_every_thread_count() {
    const TILE: usize = 4096;
    #[cfg(feature = "parallel")]
    let pools = [1, 2, 3, 8, 24].map(|threads| crate::ThreadPool::with_threads(threads).unwrap());
    for n in [14usize, 15, 17] {
        let mut b = StatevectorBackend::new(42);
        b.init(n, 0).unwrap();
        for (i, amp) in b.state.iter_mut().enumerate() {
            let x = (i as f64).mul_add(0.618_033_988_749_895, 0.1).fract();
            *amp = Complex64::new(x, 0.3 - x * x);
        }
        b.pending_norm = 0.37;
        for qubit in 0..n {
            let half = 1usize << qubit;
            let blocks = |amps: &[Complex64]| {
                amps.chunks(half << 1).fold(0.0, |sum, block| {
                    sum + crate::backend::simd::norm_sqr_sum(&block[half..])
                })
            };
            let sum: f64 = if n < 15 {
                blocks(&b.state)
            } else if half < TILE {
                b.state.chunks(TILE).map(blocks).sum()
            } else {
                b.state
                    .chunks(half << 1)
                    .flat_map(|block| block[half..].chunks(TILE))
                    .map(crate::backend::simd::norm_sqr_sum)
                    .sum()
            };
            let want = (sum * (0.37 * 0.37)).to_bits();
            assert_eq!(
                b.qubit_probability_one_ordered(qubit).to_bits(),
                want,
                "{n}q, qubit {qubit}"
            );
            #[cfg(feature = "parallel")]
            for (pool, threads) in pools.iter().zip([1, 2, 3, 8, 24]) {
                let b = &mut b;
                let got = pool.install(move || b.qubit_probability_one_ordered(qubit));
                assert_eq!(
                    got.to_bits(),
                    want,
                    "{n}q, qubit {qubit}, {threads} threads"
                );
            }
        }
    }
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
    use crate::backend::Backend;
    #[cfg(feature = "parallel")]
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
