use super::*;
use crate::backend::Backend;
use crate::circuit::Instruction;
use crate::gates::Gate;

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
    use crate::pauli::{PauliAxis, PauliTerm};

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
    use crate::pauli::PauliAxis;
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
