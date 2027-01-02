//! Contraction of the plans of one observable set side by side.

use std::cmp::Reverse;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::backend::gemm::MIN_FAER_GEMM_WORK;
use crate::error::Result;

use super::expectation::PlannedScalar;
use super::plan::{ContractionPlan, TensorMeta, contract_meta};
use super::slice::ContractionLimits;
use super::tensor::{BufferPool, Tensor};

/// Largest peak, in elements, of a plan that may share the workers.
///
/// Measured, not derived: products at this peak are large enough for faer to split across
/// workers, and `products_up_to_the_sharing_peak_ignore_the_kernel_mode` checks that the
/// split does not change a bit of them. Some products at `1 << 20` do change.
const MAX_CONCURRENT_PEAK: usize = 1 << 19;

/// Speedup of one contraction with parallel kernels over serial ones, for plans of
/// [`PlanClass::Large`].
///
/// Timed at 2.2 to 3.0 on 24 workers over the plans peaking at `1 << 18` of 14 and 16 layers
/// of brickwork and of a hardware-efficient ansatz of 6 layers. The upper end is taken, so
/// large plans share only when that wins against the fastest kernels.
const KERNEL_SPEEDUP: usize = 3;

/// Fraction of the tensor peak cap the charges of the running workers may add up to.
///
/// An allowance, not a guarantee. The charge is an estimate, and the networks and plans of
/// the whole set are held besides it, whatever they come to.
const CHARGED_CAP_DIVISOR: usize = 2;

/// Estimate of the elements a worker holds while it contracts `tensors` along `plan`.
///
/// Twice the live tensors and the peak, for transposed and packed operands and the spare
/// capacity of a [`BufferPool`]. The live tensors alone range from 2 to 30 times the peak. A
/// worker can hold more: a pool kept between plans reached 1.5 times the largest charge on
/// dense circuits, and plans peaking under `1 << 11` elements hold up to 4 times theirs. A
/// plan whose total already bounds the estimate by `share` is charged the bound without a
/// walk.
fn held_elements(tensors: &[Tensor], plan: &ContractionPlan, share: usize) -> usize {
    let mut live: usize = tensors.iter().map(|tensor| tensor.data.len()).sum();
    let loosest = live.saturating_add(plan.total).saturating_mul(4);
    if loosest <= share {
        return loosest;
    }
    let mut slots: Vec<Option<TensorMeta>> =
        tensors.iter().map(|t| Some(TensorMeta::of(t))).collect();
    let mut most = live;
    for &(i, j) in &plan.pairs {
        let a = slots[i].take().expect("planned pair is live");
        let b = slots[j].take().expect("planned pair is live");
        let result = contract_meta(&a, &b);
        live = live.saturating_add(result.num_elements());
        most = most.max(live);
        live -= a.num_elements() + b.num_elements();
        slots.push(Some(result));
    }
    most.saturating_add(plan.peak).saturating_mul(2)
}

/// How one plan of a set may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanClass {
    /// Peaks under [`MIN_FAER_GEMM_WORK`], where parallel kernels were timed at 1.3 to 1.6
    /// times serial ones. Two workers already beat that: brickwork of 14 layers ran a third
    /// faster on two than with its plans taken in turn.
    Small,
    /// Gains from parallel kernels, so it shares only when [`large_plans_share`]. Its charge
    /// fits one worker's part of the allowance, so it never lowers the worker count.
    Large,
    /// Sliced, past [`MAX_CONCURRENT_PEAK`], or charged more than one worker's part.
    Alone,
}

impl PlanClass {
    fn of((_, plan, slice): &PlannedScalar, held: usize, share: usize) -> Self {
        if slice.is_some() || plan.peak > MAX_CONCURRENT_PEAK {
            Self::Alone
        } else if plan.peak < MIN_FAER_GEMM_WORK {
            Self::Small
        } else if held <= share {
            Self::Large
        } else {
            Self::Alone
        }
    }
}

/// Whether running the large plans beside the small ones on `threads` workers beats running
/// them one after the other with parallel kernels. Both slices hold plan totals.
fn large_plans_share(large: &[usize], small: &[usize], threads: usize) -> bool {
    let sum = |totals: &[usize]| totals.iter().copied().fold(0, usize::saturating_add);
    let longest = |totals: &[usize]| totals.iter().copied().max().unwrap_or(0);
    let together = (sum(small).saturating_add(sum(large)) / threads)
        .max(longest(small))
        .max(longest(large));
    let apart =
        (sum(large) / KERNEL_SPEEDUP).saturating_add((sum(small) / threads).max(longest(small)));
    together < apart
}

/// Workers, at most `threads`, whose charges stay within `allowance` whichever plans they
/// take, `held` listing the charge of each plan.
fn concurrent_workers(mut held: Vec<usize>, threads: usize, allowance: usize) -> usize {
    held.sort_unstable_by_key(|&elements| Reverse(elements));
    let mut sum = 0usize;
    held.into_iter()
        .take(threads)
        .take_while(|&elements| {
            sum = sum.saturating_add(elements);
            sum <= allowance
        })
        .count()
}

/// Whether every plan is whole, peaks under [`MIN_FAER_GEMM_WORK`], and leaves room for one
/// of the largest on each worker. Counts that one intermediate, not all a worker holds as
/// [`held_elements`] does.
fn all_small(planned: &[PlannedScalar], limits: ContractionLimits, threads: usize) -> bool {
    let largest = planned.iter().map(|(_, plan, _)| plan.peak).max();
    let workers = threads.min(planned.len());
    planned
        .iter()
        .all(|(_, plan, slice)| slice.is_none() && plan.peak < MIN_FAER_GEMM_WORK)
        && largest.unwrap_or(0).saturating_mul(workers) <= limits.peak_cap
}

/// The plans of a set with their positions, split by how they run.
struct Schedule {
    workers: usize,
    /// Longest first.
    shared: Vec<(usize, PlannedScalar)>,
    alone: Vec<(usize, PlannedScalar)>,
}

impl Schedule {
    fn new(planned: Vec<PlannedScalar>, limits: ContractionLimits, threads: usize) -> Self {
        let allowance = limits.peak_cap / CHARGED_CAP_DIVISOR;
        let share = allowance / threads;
        let classes: Vec<(PlanClass, usize)> = planned
            .iter()
            .map(|entry| {
                let held = held_elements(&entry.0.tensors, &entry.1, share);
                (PlanClass::of(entry, held, share), held)
            })
            .collect();
        let totals = |wanted: PlanClass| -> Vec<usize> {
            let entries = planned.iter().zip(&classes);
            entries
                .filter(|&(_, &(class, _))| class == wanted)
                .map(|((_, plan, _), _)| plan.total)
                .collect()
        };
        let large_share = large_plans_share(
            &totals(PlanClass::Large),
            &totals(PlanClass::Small),
            threads,
        );

        let (mut shared, mut alone) = (Vec::new(), Vec::new());
        let mut shared_held = Vec::new();
        for (index, (entry, (class, held))) in planned.into_iter().zip(classes).enumerate() {
            let shares = match class {
                PlanClass::Small => true,
                PlanClass::Large => large_share,
                PlanClass::Alone => false,
            };
            if shares {
                shared.push((index, entry));
                shared_held.push(held);
            } else {
                alone.push((index, entry));
            }
        }
        let workers = concurrent_workers(shared_held, threads, allowance);
        if workers < 2 {
            alone.append(&mut shared);
            alone.sort_unstable_by_key(|&(index, _)| index);
        }
        shared.sort_by_key(|(_, (_, plan, _))| Reverse(plan.total));
        Self {
            workers,
            shared,
            alone,
        }
    }
}

/// Contract the plans that can share the workers into `values` and return the rest with
/// their positions.
pub(super) fn contract_concurrent(
    planned: Vec<PlannedScalar>,
    limits: ContractionLimits,
    values: &mut [Option<Result<f64>>],
) -> Vec<(usize, PlannedScalar)> {
    let threads = rayon::current_num_threads();
    if threads < 2 || planned.len() < 2 || crate::backend::serial_kernels() {
        return planned.into_iter().enumerate().collect();
    }
    if all_small(&planned, limits, threads) {
        // Contiguous ranges keep a worker on networks that were planned together, where the
        // queue below measured 4 to 8% slower on hardware-efficient ansatz sets.
        planned
            .into_par_iter()
            .zip(values.par_iter_mut())
            .for_each_init(BufferPool::default, |pool, ((network, plan, _), value)| {
                *value = Some(crate::backend::with_serial_kernels(|| {
                    network.contract_prepared_with_pool(&plan, None, limits, pool)
                }));
            });
        return Vec::new();
    }
    let Schedule {
        workers,
        shared,
        alone,
    } = Schedule::new(planned, limits, threads);
    if shared.is_empty() {
        return alone;
    }

    let queue = Mutex::new(shared.into_iter());
    let next = || queue.lock().expect("no holder panics").next();
    let done: Vec<Vec<(usize, Result<f64>)>> = (0..workers)
        .into_par_iter()
        .with_max_len(1)
        .map(|_| {
            crate::backend::with_serial_kernels(|| {
                let mut pool = BufferPool::default();
                let mut done = Vec::new();
                while let Some((index, (network, plan, _))) = next() {
                    let value = network.contract_prepared_with_pool(&plan, None, limits, &mut pool);
                    done.push((index, value));
                }
                done
            })
        })
        .collect();
    for (index, value) in done.into_iter().flatten() {
        values[index] = Some(value);
    }
    alone
}

#[cfg(test)]
mod tests {
    use super::super::cone_tests::on_threads;
    use super::super::expectation::{ScalarExpectationNetwork, plan_expectations};
    use super::super::plan::greedy_plan;
    use super::super::tensor::contract;
    use super::*;
    use crate::backend::gemm::MIN_FAER_PAR_WORK;
    use crate::circuit::Circuit;
    use crate::gates::Gate;
    use crate::limits::ResolvedLimits;
    use crate::pauli::PauliTerm;
    use num_complex::Complex64;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn schedule(
        circuit: &Circuit,
        observables: &[Vec<PauliTerm>],
        limits: &ResolvedLimits,
        threads: usize,
    ) -> Schedule {
        let planned = plan_expectations(circuit, observables, limits)
            .unwrap()
            .planned;
        Schedule::new(planned, ContractionLimits::new(limits, None), threads)
    }

    fn values(
        circuit: &Circuit,
        observables: &[Vec<PauliTerm>],
        limits: &ResolvedLimits,
    ) -> Vec<f64> {
        plan_expectations(circuit, observables, limits)
            .unwrap()
            .contract(limits)
            .unwrap()
    }

    #[test]
    fn products_up_to_the_sharing_peak_ignore_the_kernel_mode() {
        let most = MAX_CONCURRENT_PEAK.ilog2() as usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut random = |legs: Vec<usize>| Tensor {
            data: (0..1usize << legs.len())
                .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                .collect(),
            shape: legs.iter().map(|_| 2).collect(),
            legs: legs.into(),
        };
        let shapes = [
            (9, 1, 10),
            (10, 4, 9),
            (9, 9, 10),
            (2, 2, 17),
            (17, 1, 2),
            (13, 6, 6),
            (5, 13, 6),
            (4, 15, 4),
            (1, 18, 1),
            (9, 6, 9),
            (8, 10, 8),
        ];
        for (m, k, n) in shapes {
            assert!((m + k).max(k + n).max(m + n) <= most);
            assert!(1usize << (m + k + n) >= MIN_FAER_PAR_WORK);
            let a = random((0..m + k).collect());
            let b = random((m..m + k + n).collect());
            let serial = crate::backend::with_serial_kernels(|| contract(&a, &b)).data;
            for threads in [2, 3, 8] {
                let parallel = on_threads(threads, || contract(&a, &b)).data;
                assert_eq!(
                    parallel, serial,
                    "2^{m} by 2^{k} by 2^{n} on {threads} threads"
                );
            }
        }
    }

    #[test]
    fn large_plans_share_only_when_it_beats_parallel_kernels() {
        assert!(!large_plans_share(&[], &[100; 50], 24));
        assert!(!large_plans_share(&[100], &[], 24));
        assert!(!large_plans_share(&[100; KERNEL_SPEEDUP], &[], 24));
        assert!(large_plans_share(&[100; KERNEL_SPEEDUP + 1], &[], 24));
        assert!(!large_plans_share(&[100; 24], &[], 2));
        assert!(large_plans_share(&[90], &[100; 24], 24));
        assert!(!large_plans_share(&[1000, 10, 10], &[10; 24], 24));
    }

    #[test]
    fn concurrent_workers_charge_at_most_the_allowance() {
        assert_eq!(concurrent_workers(Vec::new(), 24, 1 << 20), 0);
        assert_eq!(concurrent_workers(vec![1 << 10; 100], 24, 1 << 20), 24);
        assert_eq!(concurrent_workers(vec![1 << 10; 3], 24, 1 << 20), 3);
        assert_eq!(concurrent_workers(vec![1 << 10; 100], 24, 1 << 13), 8);
        assert_eq!(
            concurrent_workers(vec![16, 1 << 12, 16, 16], 24, (1 << 12) + 31),
            2
        );
        assert_eq!(concurrent_workers(vec![1 << 12; 2], 24, 1 << 12), 1);
    }

    #[test]
    fn held_elements_count_live_tensors_and_the_peak() {
        let circuit = crate::circuits::hardware_efficient_ansatz(40, 3, 42);
        let terms = [PauliTerm::z(20)];
        let network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
        let plan = greedy_plan(&network.tensors);
        let leaves: usize = network.tensors.iter().map(|t| t.data.len()).sum();
        let walked = held_elements(&network.tensors, &plan, 0);
        let bound = held_elements(&network.tensors, &plan, usize::MAX);
        assert_eq!(bound, 4 * (leaves + plan.total));
        assert!(walked >= 2 * (leaves + plan.peak));
        assert!(walked <= bound);
    }

    #[test]
    fn sets_with_large_plans_are_bit_identical_at_every_thread_count() {
        let circuit = crate::circuits::brickwork_circuit(60, 14, 0xDEAD_BEEF);
        let observables: Vec<_> = (0..60).map(|q| vec![PauliTerm::z(q)]).collect();
        let whole = ResolvedLimits::process_default();
        let budget = crate::Limits::new().memory_budget_bytes(128 << 20);
        let small = ResolvedLimits::resolve(Some(&budget));

        let split = schedule(&circuit, &observables, &whole, 8);
        assert!(split.workers > 1);
        assert!(
            split
                .shared
                .iter()
                .any(|(_, (_, plan, _))| plan.peak >= MIN_FAER_GEMM_WORK)
        );
        let serial = crate::backend::with_serial_kernels(|| values(&circuit, &observables, &whole));
        for threads in [1, 3, 8, 24] {
            for limits in [&whole, &small] {
                let got = on_threads(threads, || values(&circuit, &observables, limits));
                assert_eq!(got, serial, "{threads} threads");
            }
        }
    }

    #[test]
    fn sets_of_small_plans_skip_the_schedule_within_the_peak_cap() {
        let circuit = crate::circuits::hardware_efficient_ansatz(40, 3, 42);
        let observables: Vec<_> = (0..40).map(|q| vec![PauliTerm::z(q)]).collect();
        let limits = ResolvedLimits::process_default();
        let planned = || {
            plan_expectations(&circuit, &observables, &limits)
                .unwrap()
                .planned
        };
        let largest = planned()
            .iter()
            .map(|(_, plan, _)| plan.peak)
            .max()
            .unwrap();
        let mut capped = ContractionLimits::new(&limits, None);
        for threads in [2, 24, 100] {
            capped.peak_cap = largest * threads.min(40);
            assert!(all_small(&planned(), capped, threads));
            capped.peak_cap -= 1;
            assert!(!all_small(&planned(), capped, threads));
        }

        let mut large = planned();
        large[7].1.peak = MIN_FAER_GEMM_WORK;
        assert!(!all_small(&large, ContractionLimits::new(&limits, None), 2));

        // The schedule would leave every plan to run alone here.
        capped.peak_cap = largest * 3;
        assert!(Schedule::new(planned(), capped, 3).workers < 2);
        let mut got: Vec<Option<Result<f64>>> = (0..40).map(|_| None).collect();
        let alone = on_threads(3, || contract_concurrent(planned(), capped, &mut got));
        assert!(alone.is_empty());
        let got: Vec<f64> = got.into_iter().map(|v| v.unwrap().unwrap()).collect();
        assert_eq!(got, values(&circuit, &observables, &limits));
    }

    #[test]
    fn sliced_plans_share_a_set_with_whole_ones() {
        let deep = crate::circuits::brickwork_circuit(24, 14, 42);
        let mut circuit = Circuit::new(40, 0);
        circuit.instructions = deep.instructions;
        for q in 24..40 {
            circuit.add_gate(Gate::Ry(0.1 * q as f64), &[q]);
        }
        for q in (24..40).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
        let mut observables: Vec<_> = (24..40).map(|q| vec![PauliTerm::z(q)]).collect();
        observables.push(vec![PauliTerm::z(12)]);
        let capped = ResolvedLimits::resolve(Some(&crate::Limits::new().max_tn_peak_qubits(12)));
        let planned = plan_expectations(&circuit, &observables, &capped)
            .unwrap()
            .planned;
        assert!(!all_small(
            &planned,
            ContractionLimits::new(&capped, None),
            3
        ));
        let split = schedule(&circuit, &observables, &capped, 3);
        assert!(split.alone.iter().any(|(_, (_, _, slice))| slice.is_some()));
        assert!(split.workers > 1);

        let expected = values(&circuit, &observables, &ResolvedLimits::process_default());
        for threads in [1, 3, 8, 24] {
            let got = on_threads(threads, || values(&circuit, &observables, &capped));
            for (got, want) in got.iter().zip(&expected) {
                assert!(
                    (got - want).abs() < 1e-12,
                    "{threads} threads: {got} vs {want}"
                );
            }
        }
    }
}
