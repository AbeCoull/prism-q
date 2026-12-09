use super::*;
pub(super) use crate::circuit::{ClassicalCondition, Instruction, smallvec};
pub(super) use crate::circuits;
pub(super) use crate::gates::Gate;
pub(super) use crate::limits::ResolvedLimits;
pub(super) use crate::sim::BackendKind;

#[test]
fn ghz_rank_is_one() {
    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }
    let sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 1, "GHZ-10 should have rank 1");
}

#[test]
fn bell_pairs_rank() {
    let n_pairs = 5;
    let mut c = circuits::independent_bell_pairs(n_pairs);
    c.measure_all();
    let sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), n_pairs, "5 Bell pairs should have rank 5");
}

#[test]
fn random_clifford_rank_is_n() {
    let n = 10;
    let mut c = circuits::clifford_heavy_circuit(n, 50, 42);
    c.measure_all();
    let sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(
        sampler.rank(),
        n,
        "Random Clifford 10q d50 should have rank {n}"
    );
}

#[test]
fn non_clifford_rejected() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::Rx(0.5), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    let result = compile_measurements(&c, 42);
    assert!(result.is_err());
}

#[test]
fn reset_rejected() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_reset(0);
    c.add_measure(0, 0);
    let result = compile_measurements(&c, 42);
    assert!(result.is_err());
}

#[test]
fn conditional_rejected() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    });
    c.add_measure(1, 1);
    let result = compile_measurements(&c, 42);
    assert!(result.is_err());
}

#[test]
fn forward_compile_rejects_what_compile_measurements_rejects() {
    let mut reset = Circuit::new(1, 1);
    reset.add_gate(Gate::H, &[0]);
    reset.add_reset(0);
    reset.add_gate(Gate::H, &[0]);
    reset.add_measure(0, 0);

    let mut mid_measure = Circuit::new(1, 2);
    mid_measure.add_gate(Gate::H, &[0]);
    mid_measure.add_measure(0, 0);
    mid_measure.add_gate(Gate::H, &[0]);
    mid_measure.add_measure(0, 1);

    let mut conditional = Circuit::new(2, 2);
    conditional.add_gate(Gate::H, &[0]);
    conditional.add_measure(0, 0);
    conditional.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![1],
    });
    conditional.add_measure(1, 1);

    for (name, c) in [
        ("reset", &reset),
        ("mid-circuit measurement", &mid_measure),
        ("conditional", &conditional),
    ] {
        let forward = compile_forward(c, 42).err().map(|e| e.to_string());
        let measured = compile_measurements(c, 42).err().map(|e| e.to_string());
        assert!(forward.is_some(), "{name}: compile_forward accepted it");
        assert_eq!(forward, measured, "{name}");
    }

    let mut terminal = circuits::ghz_circuit(3);
    terminal.measure_all();
    assert!(compile_forward(&terminal, 42).is_ok());
}

#[test]
fn no_measurements_rank_zero() {
    let c = circuits::ghz_circuit(5);
    let sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 0);
    assert_eq!(sampler.num_measurements(), 0);
}

#[test]
fn identity_circuit_all_zeros() {
    let mut c = Circuit::new(4, 4);
    for i in 0..4 {
        c.add_measure(i, i);
    }
    let sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 0, "Identity circuit should have rank 0");

    let mut sampler = sampler;
    for _ in 0..100 {
        let outcome = sampler.sample();
        assert!(outcome.iter().all(|&b| !b), "All outcomes should be 0");
    }
}

#[test]
fn single_h_measure() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);
    let sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 1, "H+measure should have rank 1");
}

#[test]
fn ghz_distribution() {
    let n = 10;
    let mut c = circuits::ghz_circuit(n);
    c.measure_all();
    let result = run_shots_compiled(&c, 10_000, 42).unwrap();
    let counts = result.counts();

    let key_zero = vec![0u64];
    let key_one = vec![(1u64 << n) - 1];

    let n_zero = counts.get(&key_zero).copied().unwrap_or(0);
    let n_one = counts.get(&key_one).copied().unwrap_or(0);

    assert_eq!(
        counts.len(),
        2,
        "GHZ should produce exactly 2 outcomes, got {}",
        counts.len()
    );
    assert!(
        n_zero + n_one == 10_000,
        "All shots should be all-0 or all-1"
    );
    let ratio = n_zero as f64 / 10_000.0;
    assert!(
        (0.45..=0.55).contains(&ratio),
        "Expected ~50/50, got {ratio:.3}"
    );
}

#[test]
fn bell_pairs_always_agree() {
    let n_pairs = 5;
    let mut c = circuits::independent_bell_pairs(n_pairs);
    c.measure_all();
    let result = run_shots_compiled(&c, 10_000, 42).unwrap();

    for shot in &result.shots {
        for p in 0..n_pairs {
            assert_eq!(
                shot[2 * p],
                shot[2 * p + 1],
                "Bell pair {p} qubits disagree"
            );
        }
    }
}

#[test]
fn run_shots_compiled_follows_the_measurement_map() {
    let mut c = Circuit::new(3, 5);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 1]);
    c.add_measure(0, 4);
    c.add_measure(1, 0);
    c.add_measure(2, 2);
    c.add_measure(0, 0);

    let result = run_shots_compiled(&c, 256, 42).unwrap();
    assert!(result.shots.iter().all(|shot| shot.len() == 5));
    let counts = result.counts();
    assert_eq!(counts.values().sum::<u64>(), 256);
    for key in counts.keys() {
        assert!(
            *key == vec![0b10001] || *key == vec![0b10101],
            "unexpected key {key:?}"
        );
    }
    assert_eq!(counts.len(), 2);
}

#[test]
fn random_clifford_marginals() {
    let n = 10;
    let mut c = circuits::clifford_heavy_circuit(n, 10, 42);
    c.measure_all();
    let compiled = run_shots_compiled(&c, 50_000, 42).unwrap();
    let reference = crate::sim::run_shots_with(
        BackendKind::Stabilizer,
        &c,
        50_000,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    for q in 0..n {
        let compiled_ones: usize = compiled.shots.iter().filter(|s| s[q]).count();
        let ref_ones: usize = reference.shots.iter().filter(|s| s[q]).count();
        let compiled_frac = compiled_ones as f64 / 50_000.0;
        let ref_frac = ref_ones as f64 / 50_000.0;
        assert!(
            (compiled_frac - ref_frac).abs() < 0.03,
            "Qubit {q} marginal mismatch: compiled={compiled_frac:.4} ref={ref_frac:.4}"
        );
    }
}

#[test]
fn lut_grouped_sampling_50q() {
    let n = 50;
    let mut c = circuits::clifford_heavy_circuit(n, 10, 42);
    c.measure_all();
    let sampler = compile_measurements(&c, 42).unwrap();
    assert!(sampler.rank() >= 40, "50q should have high rank for LUT");
    assert!(
        sampler.lut.get().is_none(),
        "compiling must not build the flip table"
    );

    let compiled = run_shots_compiled(&c, 5_000, 42).unwrap();
    let reference = crate::sim::run_shots_with(
        BackendKind::Stabilizer,
        &c,
        5_000,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    for q in 0..n {
        let compiled_ones: usize = compiled.shots.iter().filter(|s| s[q]).count();
        let ref_ones: usize = reference.shots.iter().filter(|s| s[q]).count();
        let compiled_frac = compiled_ones as f64 / 5_000.0;
        let ref_frac = ref_ones as f64 / 5_000.0;
        assert!(
            (compiled_frac - ref_frac).abs() < 0.05,
            "q{q} marginal mismatch: compiled={compiled_frac:.4} ref={ref_frac:.4}"
        );
    }
}

#[test]
fn forward_ghz_rank_and_distribution() {
    let n = 10;
    let mut c = circuits::ghz_circuit(n);
    c.measure_all();
    let sampler = compile_forward(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 1, "Forward GHZ-10 should have rank 1");

    let mut sampler = compile_forward(&c, 42).unwrap();
    let shots = sampler.sample_bulk(10_000);
    let all_zero: Vec<bool> = vec![false; n];
    let all_one: Vec<bool> = vec![true; n];
    let n_zero = shots.iter().filter(|s| *s == &all_zero).count();
    let n_one = shots.iter().filter(|s| *s == &all_one).count();
    assert_eq!(
        n_zero + n_one,
        10_000,
        "GHZ should produce only all-0 or all-1"
    );
    let ratio = n_zero as f64 / 10_000.0;
    assert!(
        (0.45..=0.55).contains(&ratio),
        "Expected ~50/50, got {ratio:.3}"
    );
}

#[test]
fn forward_bell_pairs_agree() {
    let n_pairs = 5;
    let mut c = circuits::independent_bell_pairs(n_pairs);
    c.measure_all();
    let sampler = compile_forward(&c, 42).unwrap();
    assert_eq!(
        sampler.rank(),
        n_pairs,
        "Forward 5 Bell pairs should have rank 5"
    );

    let mut sampler = compile_forward(&c, 42).unwrap();
    let shots = sampler.sample_bulk(10_000);
    for shot in &shots {
        for p in 0..n_pairs {
            assert_eq!(
                shot[2 * p],
                shot[2 * p + 1],
                "Bell pair {p} qubits disagree"
            );
        }
    }
}

#[test]
fn forward_identity_all_zeros() {
    let mut c = Circuit::new(4, 4);
    for i in 0..4 {
        c.add_measure(i, i);
    }
    let sampler = compile_forward(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 0, "Forward identity should have rank 0");

    let mut sampler = sampler;
    for _ in 0..100 {
        let outcome = sampler.sample();
        assert!(outcome.iter().all(|&b| !b), "All outcomes should be 0");
    }
}

#[test]
fn forward_single_h_measure() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);
    let sampler = compile_forward(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 1, "Forward H+measure should have rank 1");
}

#[test]
fn forward_x_measure_always_one() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    let mut sampler = compile_forward(&c, 42).unwrap();
    assert_eq!(
        sampler.rank(),
        0,
        "X+measure should have rank 0 (deterministic)"
    );
    for _ in 0..100 {
        let outcome = sampler.sample();
        assert!(outcome[0], "X(q0) + measure should always give 1");
    }
}

#[test]
fn forward_random_clifford_marginals() {
    let n = 10;
    let mut c = circuits::clifford_heavy_circuit(n, 10, 42);
    c.measure_all();

    let mut forward = compile_forward(&c, 42).unwrap();
    let mut backward = compile_measurements(&c, 42).unwrap();

    assert_eq!(forward.rank(), backward.rank(), "Ranks must match");

    let fwd_shots = forward.sample_bulk(50_000);
    let bwd_shots = backward.sample_bulk(50_000);

    for q in 0..n {
        let fwd_ones: usize = fwd_shots.iter().filter(|s| s[q]).count();
        let bwd_ones: usize = bwd_shots.iter().filter(|s| s[q]).count();
        let fwd_frac = fwd_ones as f64 / 50_000.0;
        let bwd_frac = bwd_ones as f64 / 50_000.0;
        assert!(
            (fwd_frac - bwd_frac).abs() < 0.03,
            "Qubit {q} marginal mismatch: forward={fwd_frac:.4} backward={bwd_frac:.4}"
        );
    }
}

#[test]
fn forward_clifford_50q_marginals() {
    let n = 50;
    let mut c = circuits::clifford_heavy_circuit(n, 10, 42);
    c.measure_all();

    let mut forward = compile_forward(&c, 42).unwrap();
    let reference = crate::sim::run_shots_with(
        BackendKind::Stabilizer,
        &c,
        5_000,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    let fwd_shots = forward.sample_bulk(5_000);

    for q in 0..n {
        let fwd_ones: usize = fwd_shots.iter().filter(|s| s[q]).count();
        let ref_ones: usize = reference.shots.iter().filter(|s| s[q]).count();
        let fwd_frac = fwd_ones as f64 / 5_000.0;
        let ref_frac = ref_ones as f64 / 5_000.0;
        assert!(
            (fwd_frac - ref_frac).abs() < 0.05,
            "q{q} marginal mismatch: forward={fwd_frac:.4} ref={ref_frac:.4}"
        );
    }
}

fn reduce_gf2(mut v: Vec<u64>, basis: &[(usize, Vec<u64>)]) -> Vec<u64> {
    for (pivot, row) in basis {
        if get_bit(&v, *pivot) {
            xor_words(&mut v, row);
        }
    }
    v
}

fn lowest_set_bit(v: &[u64]) -> Option<usize> {
    v.iter()
        .position(|&w| w != 0)
        .map(|i| i * 64 + v[i].trailing_zeros() as usize)
}

fn measure_in_order(mut c: Circuit, qubits: &[usize]) -> Circuit {
    c.num_classical_bits = qubits.len();
    for (bit, &q) in qubits.iter().enumerate() {
        c.add_measure(q, bit);
    }
    c
}

// Every outcome of an independent tableau run must lie in the compiled affine space,
// and enough runs span a space of the compiled rank, which pins the space exactly.
fn assert_forward_matches_tableau(c: &Circuit, runs: u64) {
    use crate::backend::Backend;
    use crate::backend::stabilizer::StabilizerBackend;

    let sampler = compile_forward(c, 42).unwrap();
    let mut compiled: Vec<(usize, Vec<u64>)> = Vec::new();
    for row in &sampler.flip_rows {
        let r = reduce_gf2(row.clone(), &compiled);
        let pivot = lowest_set_bit(&r).expect("flip rows are independent");
        compiled.push((pivot, r));
    }
    assert_eq!(compiled.len(), sampler.rank());

    let mut observed: Vec<(usize, Vec<u64>)> = Vec::new();
    for seed in 0..runs {
        let mut b = StabilizerBackend::new(seed);
        b.init(c.num_qubits, c.num_classical_bits).unwrap();
        for inst in &c.instructions {
            b.apply(inst).unwrap();
        }
        let mut diff = pack_bools(b.classical_results());
        xor_words(&mut diff, sampler.ref_bits_packed());
        assert!(
            lowest_set_bit(&reduce_gf2(diff.clone(), &compiled)).is_none(),
            "run {seed} lies outside the compiled space"
        );
        let r = reduce_gf2(diff, &observed);
        if let Some(pivot) = lowest_set_bit(&r) {
            observed.push((pivot, r));
        }
    }
    assert_eq!(observed.len(), sampler.rank(), "runs span a smaller space");
}

#[test]
fn forward_matches_tableau_across_words_in_scrambled_order() {
    let n = 130;
    let order: Vec<usize> = (0..n).map(|i| (i * 67) % n).collect();
    let c = measure_in_order(circuits::clifford_heavy_circuit(n, 2, 7), &order);
    assert_forward_matches_tableau(&c, 80);
}

#[test]
fn forward_matches_tableau_on_a_scrambled_ghz() {
    let n = 200;
    let order: Vec<usize> = (0..n).map(|i| (i * 77) % n).collect();
    let c = measure_in_order(circuits::ghz_circuit(n), &order);
    assert_forward_matches_tableau(&c, 20);
}

#[test]
fn forward_matches_tableau_measuring_in_register_order() {
    let n = 140;
    let order: Vec<usize> = (0..n).collect();
    let c = measure_in_order(circuits::clifford_heavy_circuit(n, 2, 5), &order);
    assert_forward_matches_tableau(&c, 80);
}

#[test]
fn forward_matches_tableau_on_a_partial_register() {
    let n = 150;
    let order: Vec<usize> = (0..n).rev().step_by(3).collect();
    let c = measure_in_order(circuits::clifford_heavy_circuit(n, 3, 11), &order);
    assert_forward_matches_tableau(&c, 120);
}

#[test]
fn rank_analysis_across_circuit_types() {
    let sizes = [10, 50, 100, 200];

    for &n in &sizes {
        let mut c = circuits::ghz_circuit(n);
        c.measure_all();
        let sampler = compile_measurements(&c, 42).unwrap();
        assert_eq!(sampler.rank(), 1, "GHZ-{n} should have rank 1");
    }

    for &n in &sizes {
        let pairs = n / 2;
        let mut c = circuits::independent_bell_pairs(pairs);
        let nq = c.num_qubits;
        c.num_classical_bits = nq;
        for i in 0..nq {
            c.add_measure(i, i);
        }
        let sampler = compile_measurements(&c, 42).unwrap();
        assert_eq!(
            sampler.rank(),
            pairs,
            "Bell-{pairs} should have rank {pairs}"
        );
    }

    for &n in &sizes {
        let mut c = circuits::clifford_heavy_circuit(n, 50, 42);
        c.measure_all();
        let sampler = compile_measurements(&c, 42).unwrap();
        assert!(
            sampler.rank() >= n.saturating_sub(4),
            "Random Clifford {n}q d50 should have high rank, got {}",
            sampler.rank()
        );
    }

    for &n in &sizes {
        let mut c = Circuit::new(n, n);
        for i in 0..n {
            c.add_gate(Gate::H, &[i]);
        }
        for i in 0..n {
            c.add_measure(i, i);
        }
        let sampler = compile_measurements(&c, 42).unwrap();
        assert_eq!(
            sampler.rank(),
            n,
            "Product H-measure {n}q should have rank {n} (independent random bits)"
        );
    }
}

#[test]
fn filtered_bell_pairs_matches_monolithic() {
    let n_pairs = 50;
    let mut c = circuits::independent_bell_pairs(n_pairs);
    c.measure_all();

    let blocks = c.independent_subsystems();
    assert_eq!(
        blocks.len(),
        n_pairs,
        "Bell pairs should decompose into {n_pairs} blocks"
    );

    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(
        sampler.rank(),
        n_pairs,
        "Bell pairs rank should be {n_pairs}"
    );

    let shots = sampler.sample_bulk(10_000);
    for shot in &shots {
        for p in 0..n_pairs {
            assert_eq!(
                shot[2 * p],
                shot[2 * p + 1],
                "Bell pair {p}: qubits must agree"
            );
        }
    }

    let ones: usize = shots.iter().filter(|s| s[0]).count();
    let frac = ones as f64 / shots.len() as f64;
    assert!(
        (frac - 0.5).abs() < 0.05,
        "Bell pair first qubit should be ~50/50, got {frac:.3}"
    );
}

#[test]
fn filtered_blocks_sharing_classical_bits() {
    let mut c = Circuit::new(4, 2);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_measure(2, 0);
    c.add_measure(3, 1);

    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), 0);
    for shot in sampler.sample_bulk(8) {
        assert_eq!(shot, vec![false, false, true, true]);
    }
}

#[test]
fn filtered_product_h_matches_monolithic() {
    let n = 100;
    let mut c = Circuit::new(n, n);
    for i in 0..n {
        c.add_gate(Gate::H, &[i]);
    }
    for i in 0..n {
        c.add_measure(i, i);
    }

    let blocks = c.independent_subsystems();
    assert_eq!(
        blocks.len(),
        n,
        "Product H should decompose into {n} blocks"
    );

    let mut sampler = compile_measurements(&c, 42).unwrap();
    assert_eq!(sampler.rank(), n);

    let shots = sampler.sample_bulk(5_000);
    for q in 0..n {
        let ones: usize = shots.iter().filter(|s| s[q]).count();
        let frac = ones as f64 / shots.len() as f64;
        assert!(
            (frac - 0.5).abs() < 0.06,
            "Qubit {q} should be ~50/50, got {frac:.3}"
        );
    }
}

#[test]
fn filtered_component_parity_blocks_map_to_global_rows() {
    let mut c = Circuit::new(8, 8);
    for base in [0, 4] {
        c.add_gate(Gate::H, &[base]);
        c.add_gate(Gate::Cx, &[base, base + 1]);
        c.add_gate(Gate::H, &[base + 2]);
        c.add_gate(Gate::Cx, &[base + 2, base + 3]);
        c.add_gate(Gate::Cz, &[base + 1, base + 2]);
    }
    for i in 0..8 {
        c.add_measure(i, i);
    }
    assert_eq!(c.independent_subsystems().len(), 2);

    let mut sampler = compile_measurements(&c, 42).unwrap();
    let parity_blocks = sampler.parity_blocks.as_ref().unwrap();
    assert!(parity_blocks.direct_scatter);
    let mut groups: Vec<Vec<usize>> = parity_blocks
        .blocks
        .iter()
        .map(|block| {
            let mut meas = block.meas_indices.clone();
            meas.sort_unstable();
            meas
        })
        .collect();
    groups.sort_unstable();
    assert_eq!(groups, vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]]);

    let shots = sampler.sample_bulk(2_000);
    for shot in &shots {
        for pair in 0..4 {
            assert_eq!(shot[2 * pair], shot[2 * pair + 1], "pair {pair}");
        }
    }
    for pair in 0..4 {
        let ones = shots.iter().filter(|s| s[2 * pair]).count();
        assert!((800..1200).contains(&ones), "pair {pair}: {ones} ones");
    }
}

#[test]
fn detector_sampler_preserves_bell_measure_reset_correlation() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(1, 0);
    c.add_reset(1);
    c.add_measure(0, 1);

    let detector_rows = vec![vec![0, 1], vec![0]];
    let observable_rows = vec![vec![1]];
    let mut sampler = compile_detector_sampler(&c, detector_rows, observable_rows, 42).unwrap();
    assert_eq!(sampler.num_measurements(), 2);
    assert_eq!(sampler.num_detectors(), 2);
    assert_eq!(sampler.num_observables(), 1);

    let batch = sampler.sample_packed(1024).unwrap();
    assert_eq!(batch.detectors.num_measurements(), 2);
    assert_eq!(batch.observables.num_measurements(), 1);

    let detector_shots = batch.detectors.to_shots();
    let observable_shots = batch.observables.to_shots();
    let measurement_shots = batch.measurements.to_shots();
    let mut saw_zero = false;
    let mut saw_one = false;
    for shot_idx in 0..detector_shots.len() {
        assert!(!detector_shots[shot_idx][0]);
        assert_eq!(detector_shots[shot_idx][1], measurement_shots[shot_idx][0]);
        assert_eq!(
            observable_shots[shot_idx][0],
            measurement_shots[shot_idx][1]
        );
        saw_zero |= !detector_shots[shot_idx][1];
        saw_one |= detector_shots[shot_idx][1];
    }
    assert!(saw_zero);
    assert!(saw_one);
}

// Each record carries its own reference outcome even when a later
// measurement writes the same classical bit.
#[test]
fn records_sharing_a_classical_bit_keep_their_own_outcomes() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_measure(1, 0);

    for shots in [1, 65] {
        let mut sampler = compile_measurements(&c, 42).unwrap();
        let records = sampler.sample_bulk_packed(shots).to_shots();
        assert!(records.iter().all(|r| r == &[true, false]), "{records:?}");
        assert!(
            sampler
                .sample_bulk(shots)
                .iter()
                .all(|r| r == &[true, false])
        );
    }
}

#[test]
fn a_measure_reset_loop_into_one_bit_keeps_each_record() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_reset(0);
    c.add_measure(0, 0);

    let mut sampler = compile_detector_sampler(&c, vec![vec![0], vec![1]], vec![], 42).unwrap();
    let detectors = sampler.sample_detectors_packed(65).unwrap().to_shots();
    assert!(
        detectors.iter().all(|d| d == &[true, false]),
        "{detectors:?}"
    );
}

#[test]
fn sparse_parity_ghz() {
    let mut c = circuits::ghz_circuit(4);
    c.num_classical_bits = 4;
    for i in 0..4 {
        c.add_measure(i, i);
    }
    let sampler = compile_forward(&c, 42).unwrap();

    let sp = sampler.sparse.as_ref().expect("sparse should be Some");
    assert_eq!(sp.num_rows, 4);

    let stats = sp.stats();
    assert!(stats.total_weight > 0);
    assert!(stats.min_weight <= stats.max_weight);

    for m in 0..4 {
        let cols = sp.row_cols(m);
        assert_eq!(cols.len(), sp.row_weight(m));
    }
}

#[test]
fn sparse_parity_matches_flip_rows() {
    let mut c = circuits::ghz_circuit(8);
    c.num_classical_bits = 8;
    for i in 0..8 {
        c.add_measure(i, i);
    }
    let sampler = compile_forward(&c, 42).unwrap();

    let sp = sampler.sparse.as_ref().unwrap();
    let stats = sampler.parity_stats().unwrap();
    assert_eq!(stats.min_weight, sp.stats().min_weight);
    assert_eq!(stats.max_weight, sp.stats().max_weight);
}

#[test]
fn sparse_parity_empty_circuit() {
    let c = Circuit::new(2, 0);
    let sampler = compile_forward(&c, 42).unwrap();
    assert!(sampler.sparse.as_ref().is_none());
}

#[test]
fn streaming_counts_ghz() {
    let mut c = circuits::ghz_circuit(10);
    c.num_classical_bits = 10;
    for i in 0..10 {
        c.add_measure(i, i);
    }
    let mut sampler = compile_forward(&c, 42).unwrap();
    let counts = sampler.sample_counts(10_000);

    assert_eq!(counts.len(), 2, "GHZ should produce exactly 2 outcomes");
    let total: u64 = counts.values().sum();
    assert_eq!(total, 10_000);
}

#[test]
fn marginal_probabilities_ghz() {
    let mut c = circuits::ghz_circuit(8);
    c.num_classical_bits = 8;
    for i in 0..8 {
        c.add_measure(i, i);
    }
    let sampler = compile_forward(&c, 42).unwrap();
    let probs = sampler.marginal_probabilities();
    assert_eq!(probs.len(), 8);
    for &p in &probs {
        assert!((p - 0.5).abs() < 1e-10, "GHZ marginals should be 0.5");
    }
}

#[test]
fn marginal_probabilities_x_all_ones() {
    let mut c = Circuit::new(4, 4);
    for i in 0..4 {
        c.add_gate(Gate::X, &[i]);
    }
    for i in 0..4 {
        c.add_measure(i, i);
    }
    let sampler = compile_forward(&c, 42).unwrap();
    let probs = sampler.marginal_probabilities();
    for &p in &probs {
        assert!(
            (p - 1.0).abs() < 1e-10,
            "X then measure should be deterministic 1"
        );
    }
}

#[test]
fn parity_report_not_empty() {
    let mut c = circuits::ghz_circuit(8);
    c.num_classical_bits = 8;
    for i in 0..8 {
        c.add_measure(i, i);
    }
    let sampler = compile_forward(&c, 42).unwrap();
    let report = sampler.parity_report();
    assert!(report.contains("measurements"));
    assert!(report.contains("rank"));
    assert!(report.contains("Weight"));
}

mod counts_bts;
mod live_wide;
