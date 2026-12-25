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

    let serial_cost = sliced_cost(&big_metas, &plan, serial.legs(), limits.peak_cap);
    let parallel_cost = sliced_cost(&big_metas, &plan, parallel.legs(), limits.peak_cap);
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
    for (n, cap) in [(50usize, 1usize << 17), (40, 1 << 16)] {
        let circuit = crate::circuits::hardware_efficient_ansatz(n, 7, 0xDEAD_BEEF);
        let terms = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        let mut network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
        let mut plan = plan_with_restarts(&network.tensors);
        if let std::borrow::Cow::Owned(fused) = crate::circuit::fusion::fuse_circuit(&circuit, true)
        {
            let fused_network = ScalarExpectationNetwork::for_observable(&fused, &terms).unwrap();
            let fused_plan = plan_with_restarts(&fused_network.tensors);
            if (fused_plan.peak, fused_plan.total) < (plan.peak, plan.total) {
                network = fused_network;
                plan = fused_plan;
            }
        }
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
        let s_cost = sliced_cost(&metas, &plan, serial.legs(), cap);
        let p_cost = sliced_cost(&metas, &plan, parallel.legs(), cap);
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
