use super::*;

#[test]
fn weight_minimization_reduces_weight() {
    let mut rows: Vec<Vec<u64>> = vec![vec![0b1111], vec![0b1110], vec![0b1100]];
    let (before, after) = minimize_flip_row_weight(&mut rows);
    assert!(
        after <= before,
        "weight should not increase: {} -> {}",
        before,
        after
    );
    assert!(
        after < before,
        "weight should decrease for reducible rows: {} -> {}",
        before,
        after
    );
    assert_eq!(before, 4 + 3 + 2);
    assert_eq!(after, 1 + 1 + 2);
}

#[test]
fn weight_minimization_matches_row_by_row_greedy() {
    use rand::{RngExt, SeedableRng};

    fn reference(rows: &mut [Vec<u64>]) -> usize {
        let rank = rows.len();
        let weight = |r: &[u64]| r.iter().map(|w| w.count_ones()).sum::<u32>();
        let mut weights: Vec<u32> = rows.iter().map(|r| weight(r)).collect();
        for _ in 0..5 {
            let mut improved = false;
            for i in 0..rank {
                if weights[i] == 0 {
                    continue;
                }
                let mut best = (usize::MAX, weights[i]);
                for j in (0..rank).filter(|&j| j != i) {
                    let w: u32 = rows[i]
                        .iter()
                        .zip(&rows[j])
                        .map(|(a, b)| (a ^ b).count_ones())
                        .sum();
                    if w < best.1 {
                        best = (j, w);
                    }
                }
                if best.0 != usize::MAX {
                    let src = rows[best.0].clone();
                    for (d, s) in rows[i].iter_mut().zip(&src) {
                        *d ^= s;
                    }
                    weights[i] = best.1;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
        weights.iter().map(|&w| w as usize).sum()
    }

    // One ANDed word leaves dense rows that must not pay for the column index; seven
    // leave the sparse rows it narrows. Each case also carries a duplicate and an empty
    // row, and widths past four reach the path without a const width.
    let counts = || {
        (
            super::parity::COLUMN_INDEX_BUILDS.with(|n| n.get()),
            super::parity::NARROWED_SCANS.with(|n| n.get()),
        )
    };
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for ands in [1, 3, 7] {
        let (builds_before, scans_before) = counts();
        for words in [1, 2, 3, 4, 5, 6, 7, 9] {
            for rank in [2, 3, 7, 33, 90, 200] {
                let mut rows: Vec<Vec<u64>> = (0..rank)
                    .map(|_| {
                        (0..words)
                            .map(|_| (0..ands).fold(!0u64, |w, _| w & rng.random::<u64>()))
                            .collect()
                    })
                    .collect();
                if rank >= 3 {
                    rows[rank / 2] = rows[0].clone();
                    rows[rank - 1].fill(0);
                }
                let mut expected = rows.clone();
                let expected_after = reference(&mut expected);
                let mut actual = rows;
                let (_, after) = minimize_flip_row_weight(&mut actual);
                assert_eq!(actual, expected, "ands {ands}, words {words}, rank {rank}");
                assert_eq!(
                    after, expected_after,
                    "ands {ands}, words {words}, rank {rank}"
                );
            }
        }
        let (builds, scans) = counts();
        match ands {
            1 => assert_eq!(builds, builds_before, "dense rows built the column index"),
            7 => assert!(
                scans > scans_before,
                "sparse rows never took the narrowed scan"
            ),
            _ => {}
        }
    }
}

#[test]
fn weight_minimization_preserves_sampling() {
    let mut c = circuits::clifford_random_pairs(16, 20, 42);
    c.num_classical_bits = 16;
    for i in 0..16 {
        c.add_measure(i, i);
    }
    let mut sampler = compile_forward(&c, 42).unwrap();
    let counts = sampler.sample_bulk_packed(50_000).counts();
    let total: u64 = counts.values().sum();
    assert_eq!(total, 50_000);
    assert!(counts.len() > 1);
}

#[test]
fn bts_bulk_sampling_conserves_shots() {
    let mut c = circuits::clifford_random_pairs(16, 20, 42);
    c.num_classical_bits = 16;
    for i in 0..16 {
        c.add_measure(i, i);
    }
    let mut sampler = compile_forward(&c, 42).unwrap();
    let packed = sampler.sample_bulk_packed(10_000);
    let counts = packed.counts();
    let total: u64 = counts.values().sum();
    assert_eq!(total, 10_000);
    assert!(counts.len() > 1);
}

#[test]
fn gray_code_exact_counts_bell_pair() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    let sampler = compile_measurements(&c, 42).unwrap();
    let counts = sampler.exact_counts().unwrap();
    let total: u64 = counts.values().sum();
    assert!(total.is_power_of_two());
    assert_eq!(counts.len(), 2);
    let half = total / 2;
    for &v in counts.values() {
        assert_eq!(v, half);
    }
}

#[test]
fn gray_code_exact_counts_ghz() {
    let mut c = Circuit::new(4, 4);
    c.add_gate(Gate::H, &[0]);
    for i in 0..3 {
        c.add_gate(Gate::Cx, &[i, i + 1]);
    }
    for i in 0..4 {
        c.add_measure(i, i);
    }
    let sampler = compile_measurements(&c, 42).unwrap();
    let counts = sampler.exact_counts().unwrap();
    assert_eq!(counts.len(), 2);
    let total: u64 = counts.values().sum();
    let half = total / 2;
    for &v in counts.values() {
        assert_eq!(v, half);
    }
}

#[test]
fn gray_code_matches_sampling() {
    let mut c = circuits::clifford_random_pairs(8, 10, 42);
    c.num_classical_bits = 8;
    for i in 0..8 {
        c.add_measure(i, i);
    }
    let sampler = compile_measurements(&c, 42).unwrap();
    let exact = sampler.exact_counts().unwrap();
    let total: u64 = exact.values().sum();
    let exact_probs: std::collections::HashMap<Vec<u64>, f64> = exact
        .iter()
        .map(|(k, &v)| (k.clone(), v as f64 / total as f64))
        .collect();

    let mut sampler2 = compile_measurements(&c, 123).unwrap();
    let packed = sampler2.sample_bulk_packed(100_000);
    let sample_counts = packed.counts();
    for (outcome, &exact_p) in &exact_probs {
        if exact_p > 0.01 {
            let sampled = *sample_counts.get(outcome).unwrap_or(&0) as f64 / 100_000.0;
            let diff = (sampled - exact_p).abs();
            assert!(
                diff < 0.02,
                "outcome {outcome:?}: exact={exact_p:.4}, sampled={sampled:.4}"
            );
        }
    }
}

#[test]
fn compiled_sampler_scale_fixture_reaches_batched_bts() {
    let mut circuit = circuits::clifford_heavy_circuit(100, 10, 0xDEAD_BEEF);
    circuit.num_classical_bits = 100;
    for qubit in 0..100 {
        circuit.add_measure(qubit, qubit);
    }
    let sampler = compile_forward(&circuit, 0xDEAD_BEEF).unwrap();
    assert!(sampler.parity_blocks.is_none());
    for shots in [100_000, 1_000_000, 10_000_000] {
        assert!(shots > BTS_BATCH_SHOTS);
        assert!(sampler.should_use_bts(shots));
    }
}

#[test]
fn memory_aware_bts_dispatch() {
    let mut c = circuits::clifford_random_pairs(100, 20, 42);
    c.num_classical_bits = 100;
    for i in 0..100 {
        c.add_measure(i, i);
    }
    let sampler = compile_measurements(&c, 42).unwrap();
    assert!(sampler.should_use_bts(100_000_000));
}

#[test]
fn detection_event_parity_matrix() {
    let mut c = Circuit::new(2, 4);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_measure(0, 2);
    c.add_measure(1, 3);

    let sampler = compile_measurements(&c, 42).unwrap();
    let sparse = sampler.sparse.as_ref().unwrap();

    let det = sparse.compile_detection_events(&[(2, 0), (3, 1)]);
    assert_eq!(det.num_rows, 2);
    for m in 0..2 {
        assert_eq!(
            det.row_weight(m),
            0,
            "same-stabilizer detection event must be deterministic"
        );
    }
}

#[test]
fn detection_event_sampling() {
    let mut c = Circuit::new(4, 8);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    for i in 0..4 {
        c.add_measure(i, i);
    }
    for i in 0..4 {
        c.add_measure(i, i + 4);
    }

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let packed = sampler.sample_detection_events(&[(4, 0), (5, 1), (6, 2), (7, 3)], 10_000);
    assert_eq!(packed.num_shots(), 10_000);
    assert_eq!(packed.num_measurements(), 4);

    let shots = packed.to_shots();
    for shot in &shots {
        for (i, &val) in shot.iter().enumerate().take(4) {
            assert!(!val, "detection event {i} must be 0");
        }
    }
}

#[test]
fn detection_events_carry_reference_bits_on_every_path() {
    // q8 holds the parity of eight random bits, q9 copies q0, q10 is flipped
    // and q11 stays at zero.
    let build = |random: bool| {
        let mut c = Circuit::new(12, 12);
        for q in 0..8 {
            if random {
                c.add_gate(Gate::H, &[q]);
            }
            c.add_gate(Gate::Cx, &[q, 8]);
        }
        c.add_gate(Gate::Cx, &[0, 9]);
        c.add_gate(Gate::X, &[10]);
        for q in 0..12 {
            c.add_measure(q, q);
        }
        c
    };
    let base = [(0, 9), (10, 11), (11, 10), (8, 11)];
    // Repeating the weight-8 pair pushes the projected parity weight past the
    // measurement weight, which selects the path that samples records first.
    let repeated: Vec<(usize, usize)> = base.iter().copied().cycle().take(64).collect();

    for (random, pairs) in [(true, &base[..]), (true, &repeated[..]), (false, &base[..])] {
        let mut sampler = compile_measurements(&build(random), 42).unwrap();
        let num_shots = 1000;
        let shots = sampler.sample_detection_events(pairs, num_shots).to_shots();
        assert_eq!(shots.len(), num_shots);
        let (mut fired, mut trials) = (0, 0);
        for shot in &shots {
            for (e, &(a, b)) in pairs.iter().enumerate() {
                match (a.min(b), a.max(b)) {
                    (0, 9) => assert!(!shot[e], "copied pair event {e} fired"),
                    (10, 11) => assert!(shot[e], "flipped pair event {e} did not fire"),
                    _ => {
                        fired += usize::from(shot[e]);
                        trials += 1;
                    }
                }
            }
        }
        if random {
            assert!(
                fired > trials / 3 && fired < 2 * trials / 3,
                "parity event fired {fired} of {trials}"
            );
        } else {
            assert_eq!(fired, 0);
        }
    }
}

#[test]
fn rank_space_counts_valid() {
    let mut c = circuits::clifford_heavy_circuit(20, 5, 42);
    c.num_classical_bits = 20;
    for i in 0..20 {
        c.add_measure(i, i);
    }
    let num_shots = 100_000;

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let rank = sampler.rank();
    assert!(
        rank <= 20,
        "rank {rank} should be ≤20 to use rank-space counting"
    );
    let counts = sampler.sample_counts(num_shots);

    let total: u64 = counts.values().sum();
    assert_eq!(total, num_shots as u64, "total shots must match");
    assert!(
        counts.len() <= (1 << rank),
        "distinct outcomes {} must be ≤ 2^rank={}",
        counts.len(),
        1 << rank
    );

    let m_words = 20usize.div_ceil(64);
    for key in counts.keys() {
        assert_eq!(
            key.len(),
            m_words,
            "each key must have m_words={m_words} words"
        );
    }
}

#[test]
fn rank_space_counts_matches_distribution() {
    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }
    let num_shots = 100_000;

    let mut sampler_rs = compile_measurements(&c, 42).unwrap();
    let rs_counts = sampler_rs.sample_counts(num_shots);

    let mut sampler_old = compile_measurements(&c, 99).unwrap();
    let mut acc = super::accumulator::HistogramAccumulator::new();
    sampler_old.sample_chunked(num_shots, &mut acc);
    let old_counts = acc.into_counts();

    assert_eq!(
        rs_counts.keys().collect::<std::collections::HashSet<_>>(),
        old_counts.keys().collect::<std::collections::HashSet<_>>(),
        "rank-space and chunked must produce same outcome set for GHZ"
    );

    let total_rs: u64 = rs_counts.values().sum();
    let total_old: u64 = old_counts.values().sum();
    assert_eq!(total_rs, num_shots as u64);
    assert_eq!(total_old, num_shots as u64);

    for (key, &rs_count) in &rs_counts {
        let old_count = old_counts[key];
        let expected = num_shots as f64 / rs_counts.len() as f64;
        let diff = (rs_count as f64 - old_count as f64).abs();
        assert!(
            diff < expected * 0.1,
            "counts for {key:?} differ too much: rs={rs_count} old={old_count}"
        );
    }
}

fn deterministic_circuit(clbit_of: impl Fn(usize) -> usize) -> Circuit {
    let n = 70;
    let num_clbits = 75;
    let mut c = Circuit::new(n, num_clbits);
    for q in (0..n).step_by(3) {
        c.add_gate(Gate::X, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_measure(q, clbit_of(q) % num_clbits);
    }
    c
}

fn chunked_counts(
    sampler: &mut CompiledSampler,
    shots: usize,
) -> std::collections::HashMap<Vec<u64>, u64> {
    counts_from_chunks(|acc| sampler.sample_chunked(shots, acc))
}

#[test]
fn rank_zero_counts_match_chunked_histogram() {
    let c = deterministic_circuit(|q| q * 11 + 3);
    for mut sampler in [
        compile_measurements(&c, 42).unwrap(),
        compile_forward(&c, 42).unwrap(),
    ] {
        assert_eq!(sampler.rank(), 0);
        for shots in [0, 1, 1000, 100_000] {
            let expected = chunked_counts(&mut sampler, shots);
            let first = sampler.sample_counts(shots);
            let second = sampler.sample_counts(shots);
            assert_eq!(first, expected, "shots={shots}");
            assert_eq!(second, expected, "shots={shots}");
        }
        assert!(sampler.sample_counts(0).is_empty());
    }
}

#[test]
fn rank_zero_counts_without_measurements() {
    let c = circuits::ghz_circuit(5);
    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 0);
    for shots in [0, 7] {
        assert_eq!(
            sampler.sample_counts(shots),
            chunked_counts(&mut sampler, shots)
        );
    }
}

#[test]
fn rank_zero_run_counts_match_shot_counts() {
    let c = deterministic_circuit(|q| q);
    let counts = crate::sim::run_counts_with(
        BackendKind::Auto,
        &c,
        5000,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap()
    .0;
    let shots = crate::sim::run_shots_with(
        BackendKind::Auto,
        &c,
        5000,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert_eq!(counts.len(), 1);
    assert_eq!(counts, shots.counts());
}

#[test]
fn marginals_ghz() {
    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let marginals = sampler.sample_marginals(100_000);

    for (i, &p) in marginals.iter().enumerate() {
        assert!(
            (p - 0.5).abs() < 0.02,
            "GHZ qubit {i} marginal {p} should be ~0.5"
        );
    }
}

#[test]
fn marginals_accumulator_matches_direct() {
    let mut c = circuits::clifford_heavy_circuit(20, 5, 42);
    c.num_classical_bits = 20;
    for i in 0..20 {
        c.add_measure(i, i);
    }
    let num_shots = 50_000;

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let packed = sampler.sample_bulk_packed(num_shots);
    let mut direct_ones = [0u64; 20];
    for s in 0..num_shots {
        for (m, count) in direct_ones.iter_mut().enumerate() {
            if packed.get_bit(s, m) {
                *count += 1;
            }
        }
    }
    let direct_marginals: Vec<f64> = direct_ones
        .iter()
        .map(|&c| c as f64 / num_shots as f64)
        .collect();

    let mut sampler2 = compile_measurements(&c, 42).unwrap();
    let chunked_marginals = sampler2.sample_marginals(num_shots);

    for (i, (d, ch)) in direct_marginals
        .iter()
        .zip(chunked_marginals.iter())
        .enumerate()
    {
        assert!(
            (d - ch).abs() < 1e-10,
            "marginal {i}: direct={d} chunked={ch}"
        );
    }
}

#[test]
fn pauli_expectation_ghz() {
    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }

    let observables = vec![vec![0, 1], vec![0, 9], vec![3, 7]];

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let mut acc = PauliExpectationAccumulator::new(observables);
    sampler.sample_chunked(100_000, &mut acc);
    let exps = acc.expectations();

    for (i, &e) in exps.iter().enumerate() {
        assert!(
            (e - 1.0).abs() < 0.02,
            "GHZ Z_iZ_j observable {i} expectation {e} should be ~1.0"
        );
    }
}

#[test]
fn marginals_non_64_aligned_shots() {
    let mut c = circuits::ghz_circuit(8);
    c.num_classical_bits = 8;
    for i in 0..8 {
        c.add_measure(i, i);
    }

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let mut acc = MarginalsAccumulator::new(8);
    sampler.sample_chunked_with_size(137, 50, &mut acc);
    assert_eq!(acc.total_shots(), 137);

    let marginals = acc.marginals();
    for &p in &marginals {
        assert!(
            (p - 0.5).abs() < 0.15,
            "GHZ marginal {p} should be ~0.5 (small sample)"
        );
    }
}

#[test]
fn noisy_chunked_histogram_matches_direct() {
    use crate::sim::noise::{NoiseModel, compile_noisy};

    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }
    let noise = NoiseModel::uniform_depolarizing(&c, 0.001);
    let num_shots = 10_000;

    let mut sampler_direct = compile_noisy(&c, &noise, 42).unwrap();
    let packed = sampler_direct.sample_bulk_packed(num_shots);
    let direct_counts = packed.counts();

    let mut sampler_chunked = compile_noisy(&c, &noise, 42).unwrap();
    let chunked_counts = sampler_chunked.sample_counts(num_shots);

    assert_eq!(
        direct_counts, chunked_counts,
        "noisy chunked histogram must match direct"
    );
}

#[test]
fn multinomial_ghz_correct_outcomes() {
    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }
    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 1);

    let counts = sampler.sample_counts(100_000);
    assert_eq!(counts.len(), 2, "GHZ should produce exactly 2 outcomes");
    let total: u64 = counts.values().sum();
    assert_eq!(total, 100_000);

    for (key, &count) in &counts {
        let frac = count as f64 / 100_000.0;
        assert!(
            (frac - 0.5).abs() < 0.02,
            "GHZ outcome {key:?} fraction {frac:.4} should be ~0.5"
        );
    }
}

#[test]
fn multinomial_bell_pairs_correlation() {
    let n_pairs = 5;
    let mut c = circuits::independent_bell_pairs(n_pairs);
    c.measure_all();
    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), n_pairs);

    let counts = sampler.sample_counts(100_000);
    let total: u64 = counts.values().sum();
    assert_eq!(total, 100_000);
    assert_eq!(
        counts.len(),
        1 << n_pairs,
        "5 Bell pairs should have 2^5=32 outcomes"
    );

    for key in counts.keys() {
        for p in 0..n_pairs {
            let b0 = (key[0] >> (2 * p)) & 1;
            let b1 = (key[0] >> (2 * p + 1)) & 1;
            assert_eq!(
                b0, b1,
                "Bell pair {p} must be correlated in outcome {key:?}"
            );
        }
    }
}

#[test]
fn multinomial_matches_exact_distribution() {
    let mut c = circuits::clifford_random_pairs(8, 10, 42);
    c.num_classical_bits = 8;
    for i in 0..8 {
        c.add_measure(i, i);
    }

    let sampler_exact = compile_measurements(&c, 42).unwrap();
    let exact = sampler_exact.exact_counts().unwrap();
    let exact_total: u64 = exact.values().sum();
    let exact_probs: std::collections::HashMap<Vec<u64>, f64> = exact
        .iter()
        .map(|(k, &v)| (k.clone(), v as f64 / exact_total as f64))
        .collect();

    let num_shots = 200_000;
    let mut sampler_multi = compile_measurements(&c, 42).unwrap();
    let rank = sampler_multi.rank();
    assert!(rank <= 8);
    let multi_counts = sampler_multi.sample_counts(num_shots);

    let total: u64 = multi_counts.values().sum();
    assert_eq!(total, num_shots as u64);

    for (key, &exact_p) in &exact_probs {
        if exact_p > 0.005 {
            let sampled = *multi_counts.get(key).unwrap_or(&0) as f64 / num_shots as f64;
            assert!(
                (sampled - exact_p).abs() < 0.02,
                "outcome {key:?}: exact={exact_p:.4} multinomial={sampled:.4}"
            );
        }
    }
}

#[test]
fn multinomial_identity_all_zeros() {
    let mut c = Circuit::new(4, 4);
    for i in 0..4 {
        c.add_measure(i, i);
    }
    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 0);

    let counts = sampler.sample_counts(10_000);
    assert_eq!(counts.len(), 1, "Identity circuit should produce 1 outcome");
    let total: u64 = counts.values().sum();
    assert_eq!(total, 10_000);
}

#[test]
fn multinomial_high_rank_falls_through() {
    let n = 50;
    let mut c = circuits::clifford_heavy_circuit(n, 10, 42);
    c.measure_all();
    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert!(sampler.rank() > 22, "50q clifford should have rank > 22");

    let counts = sampler.sample_counts(10_000);
    let total: u64 = counts.values().sum();
    assert_eq!(total, 10_000);
    assert!(counts.len() > 1);
}

fn serial_multinomial_counts(
    sampler: &mut CompiledSampler,
    total_shots: usize,
) -> std::collections::HashMap<Vec<u64>, u64> {
    let m_words = sampler.num_measurements.div_ceil(64);
    let num_outcomes = 1usize << sampler.rank;
    let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut sampler.rng);
    let mut counts = std::collections::HashMap::new();
    let mut remaining = total_shots;
    for key in 0..num_outcomes {
        if remaining == 0 {
            break;
        }
        let outcomes_left = num_outcomes - key;
        let count = if outcomes_left == 1 {
            remaining
        } else {
            binomial_sample(&mut fast_rng, remaining, 1.0 / outcomes_left as f64)
        };
        if count > 0 {
            let mut outcome = sampler.ref_bits_packed[..m_words].to_vec();
            for (j, row) in sampler.flip_rows.iter().enumerate() {
                if (key >> j) & 1 != 0 {
                    xor_words(&mut outcome, row);
                }
            }
            counts.insert(outcome, count as u64);
        }
        remaining -= count;
    }
    counts
}

#[test]
fn multinomial_counts_match_serial_draws_for_every_pool_size() {
    for (n, rank, parallel) in [(13, 12, false), (15, 14, true)] {
        let mut c = circuits::clifford_heavy_circuit(n, 60, 42);
        c.measure_all();
        let shots = MIN_SHOTS_PER_OUTCOME_MULTINOMIAL << rank;
        let mut reference = compile_measurements(&c, 42).unwrap();
        assert_eq!(reference.rank(), rank);
        assert!(reference.parity_blocks.is_none());
        let expected = [
            serial_multinomial_counts(&mut reference, shots),
            serial_multinomial_counts(&mut reference, shots),
        ];
        let sample = || {
            let mut sampler = compile_measurements(&c, 42).unwrap();
            [sampler.sample_counts(shots), sampler.sample_counts(shots)]
        };

        #[cfg(feature = "parallel")]
        {
            assert_eq!((1usize << rank) >= MIN_KEYS_FOR_PAR_MULTINOMIAL, parallel);
            for num_threads in [1, 2, 3, 8] {
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(num_threads)
                    .build()
                    .unwrap()
                    .install(sample);
                assert_eq!(actual, expected, "rank {rank}, {num_threads} threads");
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = parallel;
            assert_eq!(sample(), expected, "rank {rank}");
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_bts_below_threshold_with_stub_context_stays_on_cpu() {
    let threshold = crate::gpu::bts_min_shots();
    if threshold <= 1 {
        return;
    }

    let n = 128;
    let shots = threshold.min(1024).saturating_sub(1).max(1);
    let mut c = Circuit::new(n, n);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..n {
        c.add_measure(q, q);
    }

    let mut cpu = compile_measurements(&c, 42).unwrap();
    assert!(cpu.should_use_bts(shots));
    assert!(cpu.parity_blocks.is_none());
    let cpu_counts = cpu.sample_bulk_packed(shots).counts();

    let mut gpu = compile_measurements(&c, 42)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());
    assert!(gpu.should_use_bts(shots));
    assert!(!gpu.should_use_gpu_bts(shots));
    let gpu_counts = gpu.sample_bulk_packed(shots).counts();

    assert!(gpu.gpu_bts_cache.is_none());
    assert_eq!(cpu_counts, gpu_counts);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_bts_low_rank_ghz_stays_on_cpu_above_threshold() {
    let shots = crate::gpu::bts_min_shots().max(1);
    let n = 128;
    let mut c = circuits::ghz_circuit(n);
    c.measure_all();

    let gpu = compile_measurements(&c, 42)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());
    assert_eq!(gpu.rank(), 1, "GHZ should compile to rank 1");
    assert!(!gpu.should_use_gpu_bts(shots));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_bts_low_weight_h_layer_stays_on_cpu_above_threshold() {
    let shots = crate::gpu::bts_min_shots().max(1);
    let n = 128;
    let mut c = Circuit::new(n, n);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..n {
        c.add_measure(q, q);
    }

    let gpu = compile_measurements(&c, 42)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());
    assert!(gpu.should_use_bts(shots));
    assert_eq!(gpu.rank(), n, "independent H layer should have full rank");
    assert!(!gpu.should_use_gpu_bts(shots));
}
