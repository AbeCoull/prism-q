//! Unit tests for multi-wave slice selection, subtree hoisting, buffer pool
//! reuse, and `with_serial_kernels` execution in `slice.rs`.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use super::expectation::{ScalarExpectationNetwork, expectation_zero_state};
use super::plan::{TensorMeta, plan_with_restarts};
use super::slice::{
    ContractionLimits, SlicePlan, choose_slices, contract_slices, replay_plan,
    search_slices_for_threads, slice_hoist_stats, sliced_cost,
};
#[cfg(feature = "parallel")]
use super::slice::{concurrent_slice_mem_cap, slice_concurrency};
use super::tensor::{Tensor, transpose};
use crate::limits::{LimitSource, ResolvedLimits};
use crate::pauli::PauliTerm;

fn random_tensor(rng: &mut ChaCha8Rng, shape: &[usize], legs: &[usize]) -> Tensor {
    let len: usize = shape.iter().product();
    let data = (0..len)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    Tensor {
        data,
        shape: SmallVec::from_slice(shape),
        legs: SmallVec::from_slice(legs),
    }
}

fn align_tensor(t: &Tensor, target_legs: &[usize]) -> Tensor {
    let perm: SmallVec<[usize; 6]> = target_legs
        .iter()
        .map(|leg| {
            t.legs
                .iter()
                .position(|l| l == leg)
                .expect("matching open leg")
        })
        .collect();
    if perm.iter().enumerate().all(|(i, &p)| i == p) {
        t.clone()
    } else {
        transpose(t, &perm)
    }
}

#[test]
fn hoisting_precontracts_slice_independent_subtrees_and_matches_unsliced() {
    let circuit = crate::circuits::hardware_efficient_ansatz(14, 4, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(7)];
    let exact =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();

    let network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
    let plan = plan_with_restarts(&network.tensors);
    let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
    let limits = ContractionLimits {
        peak_cap: 1 << 8,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    let slice = choose_slices(&metas, &plan, limits).expect("fixture slices");
    let (hoisted_pairs, active_pairs, _disjoint) =
        slice_hoist_stats(&network.tensors, &plan, &slice);
    assert!(
        hoisted_pairs > 0,
        "expected slice-independent subtrees to be hoisted"
    );
    assert!(active_pairs > 0, "expected active slice-dependent pairs");

    for cap in [slice.peak, slice.peak * 2, slice.peak * 8, usize::MAX] {
        let summed = contract_slices(&network.tensors, &plan, &slice, cap);
        assert!(
            (summed.data[0].re - exact).abs() < 1e-10,
            "cap={cap}: got {} vs {exact}",
            summed.data[0].re
        );
    }
}

#[test]
fn contract_slices_handles_all_edges_sliced_and_no_clean_subtrees() {
    let mut rng = ChaCha8Rng::seed_from_u64(101);
    // Triangle of 3 tensors sharing legs 0, 1, 2 with open legs 10, 11, 12.
    let tensors = vec![
        random_tensor(&mut rng, &[2, 2, 2], &[10, 0, 1]),
        random_tensor(&mut rng, &[2, 2, 2], &[11, 1, 2]),
        random_tensor(&mut rng, &[2, 2, 2], &[12, 2, 0]),
    ];
    let plan = plan_with_restarts(&tensors);
    let reference = replay_plan(&mut tensors.clone(), &plan);

    // Explicitly slice every internal leg (0, 1, 2) so no subtree is clean.
    let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
    let cost = sliced_cost(&metas, &plan, &[0, 1, 2], usize::MAX);
    let full_slice = SlicePlan::from_legs(&[0, 1, 2], &[2, 2, 2], cost.peak);
    let (hoisted_pairs, active_pairs, disjoint) = slice_hoist_stats(&tensors, &plan, &full_slice);
    assert_eq!(hoisted_pairs, 0, "all edges sliced leaves no hoisted pairs");
    assert_eq!(active_pairs, plan.pairs.len());
    assert_eq!(disjoint, 0);

    for cap in [full_slice.peak, full_slice.peak * 4, usize::MAX] {
        let summed = contract_slices(&tensors, &plan, &full_slice, cap);
        let aligned = align_tensor(&summed, &reference.legs);
        crate::test_support::assert_amps_close(&aligned.data, &reference.data, 1e-12);
    }
}

#[test]
fn contract_slices_hoists_multiple_disjoint_clean_subtrees() {
    let mut rng = ChaCha8Rng::seed_from_u64(202);
    // Component A (sliced): 3 tensors sharing internal legs 0, 1, 4, 5 and open legs 100, 101.
    // Component B (clean disjoint scalar): two rank-1 tensors sharing leg 2.
    // Component C (clean disjoint open): two tensors sharing leg 3 with open leg 102.
    let tensors = vec![
        random_tensor(&mut rng, &[2, 2, 2, 2], &[100, 0, 1, 4]),
        random_tensor(&mut rng, &[2, 2, 2, 2], &[101, 0, 1, 5]),
        random_tensor(&mut rng, &[2, 2], &[4, 5]),
        random_tensor(&mut rng, &[3], &[2]),
        random_tensor(&mut rng, &[3], &[2]),
        random_tensor(&mut rng, &[2, 3], &[102, 3]),
        random_tensor(&mut rng, &[3], &[3]),
    ];
    let plan = plan_with_restarts(&tensors);
    let reference = replay_plan(&mut tensors.clone(), &plan);
    let metas: Vec<TensorMeta> = tensors.iter().map(TensorMeta::of).collect();
    let cap = (plan.peak / 2).max(1);
    let limits = ContractionLimits {
        peak_cap: cap,
        peak_source: LimitSource::Request,
        slice_budget: 64,
        tolerance: None,
    };
    let slice = choose_slices(&metas, &plan, limits).expect("component A slices");
    let (hoisted_pairs, active_pairs, disjoint) = slice_hoist_stats(&tensors, &plan, &slice);
    assert!(
        hoisted_pairs >= 2,
        "expected clean components B and C hoisted"
    );
    assert!(active_pairs > 0);
    assert_eq!(disjoint, 2, "expected two disjoint clean components");

    for run_cap in [slice.peak, slice.peak * 4, usize::MAX] {
        let summed = contract_slices(&tensors, &plan, &slice, run_cap);
        let aligned = align_tensor(&summed, &reference.legs);
        crate::test_support::assert_amps_close(&aligned.data, &reference.data, 1e-12);
    }
}

#[test]
fn cheap_contraction_is_not_oversliced_for_parallel_waves() {
    let circuit = crate::circuits::hardware_efficient_ansatz(10, 3, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(5)];
    let network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
    let plan = plan_with_restarts(&network.tensors);
    let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
    let cap = (plan.peak / 2).max(1);
    let limits = ContractionLimits {
        peak_cap: cap,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };

    let serial = search_slices_for_threads(&metas, &plan, limits, 1).expect("fixture slices");
    let parallel = search_slices_for_threads(&metas, &plan, limits, 16).expect("fixture slices");
    assert_eq!(
        serial, parallel,
        "cheap contraction below parallel work threshold should not add extra slices"
    );
}

#[cfg(feature = "parallel")]
#[test]
fn search_slices_selects_multi_wave_parallel_slices_with_bounded_overhead() {
    // A (rank 14, legs 0..14), B (rank 14, legs 0..8 + 14..20), C (rank 12, legs 8..20).
    // Step 1 contracts A+B over 0..8 -> rank 12 (peak 4096, 2^20 FMAs).
    // Every leg in 8..20 cuts peak and step-1 FLOPs in half, so extra slicing
    // keeps total FLOPs near 1.0x while unlocking multi-wave Rayon concurrency.
    let big_metas = vec![
        TensorMeta {
            shape: SmallVec::from_elem(2, 14),
            legs: (0..14).collect(),
        },
        TensorMeta {
            shape: SmallVec::from_elem(2, 14),
            legs: (0..8).chain(14..20).collect(),
        },
        TensorMeta {
            shape: SmallVec::from_elem(2, 12),
            legs: (8..20).collect(),
        },
    ];
    let plan = super::plan::plan_pairs(big_metas.clone(), None, usize::MAX, usize::MAX)
        .expect("plan completes");
    assert!(plan.peak >= (1 << 12));

    let limits = ContractionLimits {
        peak_cap: plan.peak / 2,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 8,
        tolerance: None,
    };
    let serial = search_slices_for_threads(&big_metas, &plan, limits, 1).expect("serial slices");
    let parallel =
        search_slices_for_threads(&big_metas, &plan, limits, 8).expect("parallel slices");

    assert_eq!(serial.count, 2, "1 thread only slices once to clear cap");
    assert!(
        parallel.count >= 16,
        "8 threads should select multi-wave slices, got {}",
        parallel.count
    );
    assert!(parallel.peak <= limits.peak_cap);
    assert!(parallel.count <= limits.slice_budget);

    let serial_cost = sliced_cost(
        &big_metas,
        serial.effective_plan(&plan),
        serial.legs(),
        limits.peak_cap,
    );
    let parallel_cost = sliced_cost(
        &big_metas,
        parallel.effective_plan(&plan),
        parallel.legs(),
        limits.peak_cap,
    );
    let serial_flops = serial_cost
        .hoisted_flops
        .saturating_add(serial.count.saturating_mul(serial_cost.active_flops));
    let parallel_flops = parallel_cost
        .hoisted_flops
        .saturating_add(parallel.count.saturating_mul(parallel_cost.active_flops));
    assert!(
        (parallel_flops as f64) <= (serial_flops as f64) * 2.0,
        "FLOP overhead exceeded cap: parallel={parallel_flops} vs serial={serial_flops}"
    );

    // Verify numerical accuracy with buffer pool reuse across parallel workers.
    let mut rng = ChaCha8Rng::seed_from_u64(303);
    let real_tensors = vec![
        random_tensor(&mut rng, &[2; 10], &(0..10).collect::<Vec<_>>()),
        random_tensor(
            &mut rng,
            &[2; 10],
            &(0..6).chain(10..14).collect::<Vec<_>>(),
        ),
        random_tensor(&mut rng, &[2; 8], &(6..14).collect::<Vec<_>>()),
    ];
    let real_plan = plan_with_restarts(&real_tensors);
    let real_ref = replay_plan(&mut real_tensors.clone(), &real_plan);
    let real_metas: Vec<TensorMeta> = real_tensors.iter().map(TensorMeta::of).collect();
    let real_limits = ContractionLimits {
        peak_cap: (real_plan.peak / 4).max(1),
        peak_source: LimitSource::Request,
        slice_budget: 1 << 8,
        tolerance: None,
    };
    let real_slice =
        search_slices_for_threads(&real_metas, &real_plan, real_limits, 8).expect("real slices");
    let summed = contract_slices(&real_tensors, &real_plan, &real_slice, real_limits.peak_cap);
    assert!(
        (summed.data[0] - real_ref.data[0]).norm() < 1e-10,
        "sliced {} vs unsliced {}",
        summed.data[0],
        real_ref.data[0]
    );
}

#[cfg(feature = "parallel")]
#[test]
fn hea_l7_slicing_uses_parallel_concurrency_and_bounded_memory() {
    assert_eq!(slice_concurrency(1 << 20, 16, 1 << 28, 24), 16);
    assert_eq!(slice_concurrency(1 << 18, 32, 1 << 28, 24), 24);
    assert_eq!(slice_concurrency(1 << 26, 16, 1 << 28, 24), 4);
    assert_eq!(slice_concurrency(1 << 29, 8, 1 << 29, 24), 1);
    assert_eq!(slice_concurrency(1 << 26, 16, 1 << 30, 24), 16);

    let threads = rayon::current_num_threads().max(1);
    for n in [50usize, 40] {
        let circuit = crate::circuits::hardware_efficient_ansatz(n, 7, 0xDEAD_BEEF);
        let terms = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        let mut network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
        let mut plan = plan_with_restarts(&network.tensors);
        let fused = crate::circuit::fusion::fuse_circuit_for_backend(
            &circuit,
            true,
            n,
            crate::circuit::fusion::FusionProfile::Host,
            false,
        );
        let fused_network = ScalarExpectationNetwork::for_observable(&fused, &terms).unwrap();
        let fused_plan = plan_with_restarts(&fused_network.tensors);
        if (fused_plan.peak, fused_plan.total) < (plan.peak, plan.total) {
            network = fused_network;
            plan = fused_plan;
        }
        let cap = (plan.peak / 4).max(1);
        assert!(
            plan.peak > cap,
            "fixture should require slicing at cap={cap}"
        );

        let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
        let limits = ContractionLimits {
            peak_cap: cap,
            peak_source: LimitSource::Request,
            slice_budget: 1 << 10,
            tolerance: None,
        };
        let serial = search_slices_for_threads(&metas, &plan, limits, 1).expect("serial slices");
        let parallel =
            search_slices_for_threads(&metas, &plan, limits, threads).expect("parallel slices");
        let s_cost = sliced_cost(&metas, serial.effective_plan(&plan), serial.legs(), cap);
        let p_cost = sliced_cost(&metas, parallel.effective_plan(&plan), parallel.legs(), cap);
        assert_eq!(serial.peak, s_cost.peak);
        assert_eq!(parallel.peak, p_cost.peak);
        assert!(parallel.peak <= cap);

        let conc = slice_concurrency(
            parallel.peak,
            parallel.count,
            concurrent_slice_mem_cap(cap),
            threads,
        );
        assert_eq!(conc, threads.min(parallel.count));
        if threads >= 8 {
            assert!(
                conc >= 8,
                "n={n} cap={cap}: expected at least 8 concurrent workers, got conc={conc} (count={})",
                parallel.count
            );
        }

        let val_par = contract_slices(&network.tensors, &plan, &parallel, cap);
        let val_ser = crate::backend::with_serial_kernels(|| {
            contract_slices(&network.tensors, &plan, &serial, cap)
        });
        assert!(
            (val_par.data[0] - val_ser.data[0]).norm() < 1e-10,
            "n={n} cap={cap}: parallel {} vs serial {}",
            val_par.data[0],
            val_ser.data[0]
        );
    }
}

#[test]
fn interleaved_slice_reconfiguration_reduces_work_on_hea_l7_and_l10() {
    use super::plan::plan_network;

    let plan_hea = |n: usize, layers: usize, fuse: bool| {
        let circuit = crate::circuits::hardware_efficient_ansatz(n, layers, 0xDEAD_BEEF);
        let terms = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        let mut net = if fuse {
            let fused = crate::circuit::fusion::fuse_circuit_for_backend(
                &circuit,
                true,
                n,
                crate::circuit::fusion::FusionProfile::Host,
                false,
            );
            ScalarExpectationNetwork::for_observable(&fused, &terms).unwrap()
        } else {
            ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap()
        };
        let plan = plan_network(&mut net.tensors);
        (net.tensors, plan)
    };

    // HEA(40, 7) at cap 2^16 stays under MIN_SLICE_RECONF_WORK so it skips reconf cleanly.
    let (tensors_40, plan_40) = plan_hea(40, 7, true);
    let metas_40: Vec<TensorMeta> = tensors_40.iter().map(TensorMeta::of).collect();
    let cap_40 = 1usize << 16;
    let limits_40 = ContractionLimits {
        peak_cap: cap_40,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    let slice_40 =
        search_slices_for_threads(&metas_40, &plan_40, limits_40, 1).expect("hea40 slices");
    assert!(slice_40.peak <= cap_40);
    let reconf_cost_40 = sliced_cost(
        &metas_40,
        slice_40.effective_plan(&plan_40),
        slice_40.legs(),
        cap_40,
    );
    let fixed_cost_40 = sliced_cost(&metas_40, &plan_40, slice_40.legs(), cap_40);
    assert_eq!(slice_40.peak, reconf_cost_40.peak);
    assert!(
        reconf_cost_40.total_flops(slice_40.count) <= fixed_cost_40.total_flops(slice_40.count),
        "hea(40,7) cap=2^16 regressed FLOPs: {} vs fixed {}",
        reconf_cost_40.total_flops(slice_40.count),
        fixed_cost_40.total_flops(slice_40.count),
    );

    // HEA(30, 9) at cap 2^16 (plain unfused, identical across every cache size):
    // interleaved reconfiguration cuts total FLOPs nearly in half against the fixed tree.
    let (tensors_30, plan_30) = plan_hea(30, 9, false);
    let metas_30: Vec<TensorMeta> = tensors_30.iter().map(TensorMeta::of).collect();
    let cap_30 = 1usize << 16;
    let limits_30 = ContractionLimits {
        peak_cap: cap_30,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    let slice_30 =
        search_slices_for_threads(&metas_30, &plan_30, limits_30, 1).expect("hea30 slices");
    assert!(slice_30.peak <= cap_30);
    let reconf_cost_30 = sliced_cost(
        &metas_30,
        slice_30.effective_plan(&plan_30),
        slice_30.legs(),
        cap_30,
    );
    let fixed_cost_30 = sliced_cost(&metas_30, &plan_30, slice_30.legs(), cap_30);
    assert_eq!(slice_30.peak, reconf_cost_30.peak);
    assert!(
        slice_30.count <= 256,
        "hea(30,9) cap=2^16 expected <=256 slices after interleaved reconf, got {}",
        slice_30.count
    );
    assert!(
        reconf_cost_30.total_flops(slice_30.count) * 3
            < fixed_cost_30.total_flops(slice_30.count) * 2,
        "hea(30,9) cap=2^16 expected >33% FLOP drop after reconf: {} vs fixed {}",
        reconf_cost_30.total_flops(slice_30.count),
        fixed_cost_30.total_flops(slice_30.count)
    );

    // HEA(50, 10) at cap 2^20: interleaved reconfiguration cuts slice count and total FLOPs.
    let (tensors_50, plan_50) = plan_hea(50, 10, false);
    let metas_50: Vec<TensorMeta> = tensors_50.iter().map(TensorMeta::of).collect();
    let cap_50 = 1usize << 20;
    let limits_50 = ContractionLimits {
        peak_cap: cap_50,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 12,
        tolerance: None,
    };
    let slice_50 =
        search_slices_for_threads(&metas_50, &plan_50, limits_50, 1).expect("hea50 slices");
    assert!(slice_50.peak <= cap_50);
    assert!(
        slice_50.count <= 512,
        "hea(50,10) cap=2^20 expected <=512 slices after interleaved reconf, got {}",
        slice_50.count
    );
    let reconf_cost_50 = sliced_cost(
        &metas_50,
        slice_50.effective_plan(&plan_50),
        slice_50.legs(),
        cap_50,
    );
    assert_eq!(slice_50.peak, reconf_cost_50.peak);
    assert!(
        reconf_cost_50.total_flops(slice_50.count) < 1_500_000_000_000,
        "hea(50,10) cap=2^20 expected <1.5e12 total FLOPs, got {}",
        reconf_cost_50.total_flops(slice_50.count)
    );
}

#[test]
fn interleaved_slice_reconfiguration_matches_unsliced_replay_on_hea_and_forest() {
    use super::reconf::reconfigure_plan_with_sliced_legs;

    // 1. Capped HEA(16, 4) scalar expectation at a tight cap that forces multi-leg slicing.
    let circuit = crate::circuits::hardware_efficient_ansatz(16, 4, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(8)];
    let network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
    let plan = plan_with_restarts(&network.tensors);
    let exact = replay_plan(&mut network.tensors.clone(), &plan);
    let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
    let cap = (plan.peak / 4).clamp(16, 1 << 11);
    let limits = ContractionLimits {
        peak_cap: cap,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    let slice = search_slices_for_threads(&metas, &plan, limits, 1).expect("hea16 slices");
    assert!(slice.peak <= cap);
    let summed = contract_slices(&network.tensors, &plan, &slice, cap);
    assert!(
        (summed.data[0] - exact.data[0]).norm() < 1e-10,
        "hea(16,4) sliced {} vs unsliced {}",
        summed.data[0],
        exact.data[0]
    );

    // 2. Two-component forest where both components have >= 3 tensors and one component slices.
    let mut rng = ChaCha8Rng::seed_from_u64(404);
    let forest = vec![
        // Component 0: 4-tensor cycle (legs 0..4) with diagonal leg 4 and open leg 100.
        random_tensor(&mut rng, &[2, 2, 2, 2], &[100, 0, 1, 4]),
        random_tensor(&mut rng, &[2, 2, 2], &[0, 2, 5]),
        random_tensor(&mut rng, &[2, 2, 2], &[1, 3, 5]),
        random_tensor(&mut rng, &[2, 2, 2], &[2, 3, 4]),
        // Component 1: 4-tensor cycle (legs 10..15) with open leg 101.
        random_tensor(&mut rng, &[2, 2, 2, 2], &[101, 10, 11, 14]),
        random_tensor(&mut rng, &[2, 2, 2], &[10, 12, 15]),
        random_tensor(&mut rng, &[2, 2, 2], &[11, 13, 15]),
        random_tensor(&mut rng, &[2, 2, 2], &[12, 13, 14]),
    ];
    let forest_metas: Vec<TensorMeta> = forest.iter().map(TensorMeta::of).collect();
    // Build a deliberately suboptimal valid forest plan so reconfiguration definitely rewrites it.
    let bad_plan = super::plan::ContractionPlan {
        pairs: vec![
            (0, 3), // comp 0: contracts leg 4 only (leaves 5 open legs -> peak 32)
            (8, 1), // comp 0: contracts legs 0, 2
            (9, 2), // comp 0: contracts legs 1, 3, 5
            (4, 7), // comp 1: contracts leg 14 only (leaves 5 open legs -> peak 32)
            (11, 5),
            (12, 6),
        ],
        peak: 32,
        total: 32 + 16 + 2 + 32 + 16 + 2,
    };
    let forest_ref = replay_plan(&mut forest.clone(), &bad_plan);

    let reconf = reconfigure_plan_with_sliced_legs(&forest_metas, &bad_plan, &[0, 10], 4, 2, 32)
        .expect("forest reconfiguration should improve suboptimal pair order");
    assert_eq!(reconf.pairs.len(), bad_plan.pairs.len());
    let reconf_res = replay_plan(&mut forest.clone(), &reconf);
    let aligned_reconf = align_tensor(&reconf_res, &forest_ref.legs);
    crate::test_support::assert_amps_close(&aligned_reconf.data, &forest_ref.data, 1e-12);

    let forest_limits = ContractionLimits {
        peak_cap: 8,
        peak_source: LimitSource::Request,
        slice_budget: 64,
        tolerance: None,
    };
    let forest_slice = search_slices_for_threads(&forest_metas, &bad_plan, forest_limits, 1)
        .expect("forest slices");
    assert!(forest_slice.peak <= 8);
    let forest_summed = contract_slices(&forest, &bad_plan, &forest_slice, 8);
    let aligned_sliced = align_tensor(&forest_summed, &forest_ref.legs);
    crate::test_support::assert_amps_close(&aligned_sliced.data, &forest_ref.data, 1e-12);
}

#[test]
fn sliced_reconfiguration_preserves_hoisted_subtrees() {
    use super::reconf::reconfigure_plan_with_sliced_legs;

    // A clean 3-tensor chain (slots 0, 1, 2) with bond dim 8 feeds into a
    // sliced pair (slots 3, 4 sharing sliced leg 10 and unsliced leg 11 of dim 8).
    // Both the clean first and slice polluted trees have peak 64, so dep_mask
    // weighting must keep the clean chain hoisted out of the 64-slice loop.
    let metas = vec![
        TensorMeta {
            shape: SmallVec::from_slice(&[8, 8]),
            legs: SmallVec::from_slice(&[0, 1]),
        },
        TensorMeta {
            shape: SmallVec::from_slice(&[8, 8]),
            legs: SmallVec::from_slice(&[1, 2]),
        },
        TensorMeta {
            shape: SmallVec::from_slice(&[8, 8]),
            legs: SmallVec::from_slice(&[2, 3]),
        },
        TensorMeta {
            shape: SmallVec::from_slice(&[8, 2, 8]),
            legs: SmallVec::from_slice(&[3, 10, 11]),
        },
        TensorMeta {
            shape: SmallVec::from_slice(&[8, 2, 8]),
            legs: SmallVec::from_slice(&[0, 10, 11]),
        },
    ];
    let clean_first = super::plan::ContractionPlan {
        pairs: vec![(0, 1), (5, 2), (3, 4), (6, 7)],
        peak: 64,
        total: 64 + 64 + 64 + 1,
    };
    let slice_count = 64usize;
    let before = sliced_cost(&metas, &clean_first, &[10], usize::MAX);
    assert!(before.hoisted_flops > 0);

    if let Some(after_plan) =
        reconfigure_plan_with_sliced_legs(&metas, &clean_first, &[10], slice_count, 2, 32)
    {
        let after = sliced_cost(&metas, &after_plan, &[10], usize::MAX);
        assert!(
            after.hoisted_flops >= before.hoisted_flops,
            "hoisted work should not be pulled into the slice loop: before={}, after={}",
            before.hoisted_flops,
            after.hoisted_flops
        );
        assert!(
            after.total_flops(slice_count) <= before.total_flops(slice_count),
            "weighted total FLOPs should not worsen: before={}, after={}",
            before.total_flops(slice_count),
            after.total_flops(slice_count)
        );
    }

    // Conversely, starting from a plan that pulls clean tensors into the sliced branch,
    // sliced reconfiguration must hoist the clean chain out of the 64-slice loop.
    let polluted = super::plan::ContractionPlan {
        pairs: vec![(3, 2), (5, 1), (6, 0), (7, 4)],
        peak: 128,
        total: 128 + 128 + 128 + 1,
    };
    let pol_before = sliced_cost(&metas, &polluted, &[10], usize::MAX);
    assert_eq!(pol_before.hoisted_flops, 0);
    let hoisted_plan =
        reconfigure_plan_with_sliced_legs(&metas, &polluted, &[10], slice_count, 2, 32)
            .expect("reconfiguration should hoist clean chain out of the slice loop");
    let pol_after = sliced_cost(&metas, &hoisted_plan, &[10], usize::MAX);
    assert!(
        pol_after.hoisted_flops > 0,
        "expected hoisted FLOPs > 0 after reconfiguration"
    );
    assert!(
        pol_after.total_flops(slice_count) * 2 < pol_before.total_flops(slice_count),
        "expected >2x total FLOP reduction from hoisting: before={}, after={}",
        pol_before.total_flops(slice_count),
        pol_after.total_flops(slice_count)
    );
}
