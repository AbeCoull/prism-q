//! Exhaustive enumeration over `Multi2q` tile geometries and sub-widths.

use super::tiling::{
    SubcubePlan, multi_2q_ordered_prefix_with, qubit_subcube_plan_with, tiers_keep_order_pairs,
};
use crate::gates::{
    MULTI_2Q_HIGH_BUDGET, MULTI_2Q_MAX_TILE_BITS, MULTI_2Q_MIN_LOW_BITS, MULTI_2Q_MIN_TILE_BITS,
    multi_2q_join_with, multi_2q_tile_bits_for_with,
};
use crate::platform::PARALLEL_THRESHOLD_QUBITS;

/// Recursive execution-order model of `StatevectorBackend::apply_multi_2q`: returns
/// the sequence of gate indices in the exact order they execute on a state of width
/// `num_qubits` with tile parameters `(tile_bits, low_bits, budget)`.
fn simulate_apply_multi_2q_order(
    pairs: &[(usize, usize)],
    indices: &[usize],
    num_qubits: usize,
    tile_bits: usize,
    low_bits: usize,
    budget: usize,
    out: &mut Vec<usize>,
) {
    assert_eq!(pairs.len(), indices.len());
    if pairs.is_empty() {
        return;
    }
    if pairs.len() == 1 {
        out.push(indices[0]);
        return;
    }
    if qubit_subcube_plan_with(
        pairs.iter().flat_map(|&(q0, q1)| [q0, q1]),
        num_qubits,
        tile_bits,
        low_bits,
        budget,
    )
    .is_some()
    {
        out.extend_from_slice(indices);
        return;
    }
    if !tiers_keep_order_pairs(pairs, tile_bits) {
        let split =
            multi_2q_ordered_prefix_with(pairs.iter().copied(), tile_bits, low_bits, budget);
        assert!(
            split >= 1 && split < pairs.len(),
            "ordered prefix must strictly split descending non-tileable batch: split={split}, len={}, n={num_qubits}, tile_bits={tile_bits}, low_bits={low_bits}, budget={budget}, pairs={pairs:?}",
            pairs.len()
        );
        simulate_apply_multi_2q_order(
            &pairs[..split],
            &indices[..split],
            num_qubits,
            tile_bits,
            low_bits,
            budget,
            out,
        );
        simulate_apply_multi_2q_order(
            &pairs[split..],
            &indices[split..],
            num_qubits,
            tile_bits,
            low_bits,
            budget,
            out,
        );
        return;
    }
    // Tiered pass: gates run in order within each tier (small, medium, large),
    // which equals list order whenever `tiers_keep_order_pairs` holds.
    let max_small = super::tiling::max_target_for_tile(1usize << tile_bits);
    for tier in 0..3usize {
        for (&(q0, q1), &idx) in pairs.iter().zip(indices) {
            let max_q = q0.max(q1);
            let t = if max_q <= max_small {
                0
            } else if max_q <= super::tiling::MULTI_GATE_MAX_L3_TARGET {
                1
            } else {
                2
            };
            if t == tier {
                out.push(idx);
            }
        }
    }
}

fn check_plan_invariants(
    plan: &SubcubePlan,
    qubits: &[usize],
    num_qubits: usize,
    tile_bits: usize,
    low_bits: usize,
) {
    assert_eq!(plan.tile_bits, tile_bits);
    assert_eq!(plan.low + plan.high.len(), tile_bits);
    assert!(plan.low >= low_bits);
    assert!(plan.high.windows(2).all(|w| w[0] < w[1]));
    for &h in &plan.high {
        assert!(h >= plan.low && h < num_qubits);
    }

    let rest = plan.rest(num_qubits);
    assert!(rest.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(plan.low + plan.high.len() + rest.len(), num_qubits);

    // Every qubit in 0..num_qubits belongs to exactly one of 0..low, high, or rest.
    let mut seen = vec![false; num_qubits];
    seen[..plan.low].fill(true);
    for &h in &plan.high {
        assert!(!seen[h], "high qubit {h} overlaps low");
        seen[h] = true;
    }
    for &r in &rest {
        assert!(!seen[r], "rest qubit {r} overlaps tile");
        seen[r] = true;
    }
    assert!(seen.iter().all(|&s| s));

    // `map` maps every tile qubit bijectively onto 0..tile_bits and covers all batch qubits.
    let mut tile_slots = vec![false; tile_bits];
    for q in 0..plan.low {
        let slot = plan.map[q];
        assert_eq!(slot, q);
        tile_slots[slot] = true;
    }
    for (j, &h) in plan.high.iter().enumerate() {
        let slot = plan.map[h];
        assert_eq!(slot, plan.low + j);
        tile_slots[slot] = true;
    }
    for &r in &rest {
        assert_eq!(plan.map[r], usize::MAX);
    }
    assert!(tile_slots.iter().all(|&s| s));
    for &q in qubits {
        assert!(plan.map[q] < tile_bits, "batch qubit {q} unmapped");
    }
}

#[test]
fn subcube_plan_is_a_valid_bijection_across_all_tile_geometries() {
    for tile_bits in MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS {
        for low_bits in MULTI_2Q_MIN_LOW_BITS..MULTI_2Q_MIN_TILE_BITS {
            let budget = tile_bits - low_bits;
            assert!((1..=MULTI_2Q_HIGH_BUDGET).contains(&budget));

            for num_qubits in [tile_bits, tile_bits + 1, tile_bits + 3, tile_bits + 6] {
                let top = num_qubits - 1;
                // Boundary cases: one qubit past tile_bits, exact budget, and fixed-point
                // absorption where high qubits sit inside low_bits..tile_bits.
                let cases: Vec<Vec<usize>> = vec![
                    vec![0, top],
                    vec![low_bits - 1, low_bits, top],
                    (low_bits..low_bits + budget).collect(),
                    (0..budget)
                        .map(|k| {
                            if k == budget - 1 {
                                top
                            } else {
                                (low_bits + k).min(top - 1)
                            }
                        })
                        .collect(),
                    vec![tile_bits - 1, top],
                ];
                for qs in cases {
                    let plan = qubit_subcube_plan_with(
                        qs.iter().copied(),
                        num_qubits,
                        tile_bits,
                        low_bits,
                        budget,
                    );
                    if num_qubits <= tile_bits {
                        assert!(plan.is_none());
                    } else if let Some(plan) = plan {
                        check_plan_invariants(&plan, &qs, num_qubits, tile_bits, low_bits);
                    }
                }
            }
        }
    }
}

#[test]
fn multi_2q_batches_joined_at_full_width_keep_order_at_every_sub_width() {
    // Sweep every valid platform tile width, low-bit floor, and parallel tile count.
    for base_tile_bits in MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS {
        for low_bits in MULTI_2Q_MIN_LOW_BITS..MULTI_2Q_MIN_TILE_BITS {
            for min_par_tiles in [16usize, 32, 64] {
                for full_width in [14usize, 18, 20, 22, 24] {
                    let full_tile = multi_2q_tile_bits_for_with(
                        full_width,
                        base_tile_bits,
                        min_par_tiles,
                        PARALLEL_THRESHOLD_QUBITS,
                    );
                    let full_budget = full_tile - low_bits;
                    assert!(full_budget >= 1);

                    // Build batches greedily joined at `full_width` using `multi_2q_join_with`
                    // from descending-tier and mixed-tier candidate streams so the worst-case
                    // tier ordering is always exercised.
                    let mut descending_candidates = Vec::new();
                    let top = full_width - 1;
                    // High untiled/L3 gates followed by low in-tile gates.
                    for q in (low_bits..=top).rev() {
                        descending_candidates.push((0, q));
                        if q > 1 {
                            descending_candidates.push((1, q));
                        }
                    }
                    descending_candidates.push((0, 1));
                    descending_candidates.push((2, low_bits - 1));

                    let mut joined_batch = Vec::new();
                    let mut high: smallvec::SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]> =
                        smallvec::SmallVec::new();
                    for &(q0, q1) in &descending_candidates {
                        if let Some(next_high) =
                            multi_2q_join_with(&high, q0, q1, low_bits, full_budget)
                        {
                            high = next_high;
                            joined_batch.push((q0, q1));
                        }
                    }
                    assert!(joined_batch.len() >= 2);

                    // Verify every sub-width <= full_width (including distributed local widths
                    // where `sub_tile < full_tile` shrinks the subcube budget).
                    for sub_width in 2..=full_width {
                        let sub_batch: Vec<(usize, usize)> = joined_batch
                            .iter()
                            .copied()
                            .filter(|&(q0, q1)| q0 < sub_width && q1 < sub_width)
                            .collect();
                        if sub_batch.len() <= 1 {
                            continue;
                        }
                        let sub_tile = multi_2q_tile_bits_for_with(
                            sub_width,
                            base_tile_bits,
                            min_par_tiles,
                            PARALLEL_THRESHOLD_QUBITS,
                        );
                        let sub_budget = sub_tile - low_bits;
                        assert!(sub_budget >= 1);

                        // Whenever the sub-width keeps at least the full tile budget, the
                        // entire batch must fit in a single pass with no recursive split.
                        if sub_tile >= full_tile {
                            let one_pass = qubit_subcube_plan_with(
                                sub_batch.iter().flat_map(|&(q0, q1)| [q0, q1]),
                                sub_width,
                                sub_tile,
                                low_bits,
                                sub_budget,
                            )
                            .is_some()
                                || tiers_keep_order_pairs(&sub_batch, sub_tile);
                            assert!(
                                one_pass,
                                "batch joined at full_width={full_width} did not fit one pass at sub_width={sub_width} (sub_tile={sub_tile}, full_tile={full_tile}, low_bits={low_bits})"
                            );
                        }

                        // At every sub-width (including when sub_tile < full_tile), the
                        // recursive split execution must preserve exact gate order.
                        let indices: Vec<usize> = (0..sub_batch.len()).collect();
                        let mut executed = Vec::with_capacity(sub_batch.len());
                        simulate_apply_multi_2q_order(
                            &sub_batch,
                            &indices,
                            sub_width,
                            sub_tile,
                            low_bits,
                            sub_budget,
                            &mut executed,
                        );
                        assert_eq!(
                            executed, indices,
                            "gate order changed at full_width={full_width}, sub_width={sub_width}, base_tile_bits={base_tile_bits}, low_bits={low_bits}, min_par_tiles={min_par_tiles}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn arbitrary_over_budget_batches_always_execute_in_exact_order() {
    // Exhaustively test small-budget over-budget splits, including budget = 1
    // (where a single gate touching two high qubits already exceeds the budget).
    for tile_bits in [13usize, 14, 16, 18] {
        for low_bits in [6usize, 10, 12] {
            let budget = tile_bits - low_bits;
            let num_qubits = tile_bits + 4;
            let top = num_qubits - 1;
            let sequences: Vec<Vec<(usize, usize)>> = vec![
                // Alternating untiled, L3, and L2 gates exceeding budget.
                (0..budget + 3)
                    .flat_map(|k| {
                        let hi = (low_bits + k).min(top);
                        [(hi.saturating_sub(1), hi), (0, 1)]
                    })
                    .collect(),
                // Strictly descending from top to 0.
                (1..=top).rev().map(|q| (q - 1, q)).collect(),
                // Single-gate high boundary followed by in-tile gates, repeated.
                vec![
                    (top - 1, top),
                    (0, 1),
                    (tile_bits, tile_bits + 1),
                    (2, 3),
                    (top - 2, top),
                    (0, tile_bits - 1),
                ],
            ];
            for pairs in sequences {
                let indices: Vec<usize> = (0..pairs.len()).collect();
                let mut executed = Vec::with_capacity(pairs.len());
                simulate_apply_multi_2q_order(
                    &pairs,
                    &indices,
                    num_qubits,
                    tile_bits,
                    low_bits,
                    budget,
                    &mut executed,
                );
                assert_eq!(
                    executed, indices,
                    "over-budget order mismatch for tile_bits={tile_bits}, low_bits={low_bits}"
                );
            }
        }
    }
}
