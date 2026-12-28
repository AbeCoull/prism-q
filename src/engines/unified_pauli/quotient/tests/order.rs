//! The width bound and the schedule search.

use std::collections::BTreeMap;

use super::super::frame::Rotation;
use super::super::order::{Cost, Schedule, greedy, refine, wavefront};
use super::*;

fn anticommute(g: &Gen, h: &Gen) -> bool {
    parity(g.0 & h.1) != parity(g.1 & h.0)
}

/// `log2` of the classes some product of the applied generators reaches, by listing them.
fn listed_width(gens: &[Gen], applied: &[usize], left: &[usize], x: u64) -> u32 {
    let rest: Vec<Gen> = left.iter().map(|&g| gens[g]).collect();
    let states = span(&rest);
    let classes: BTreeSet<_> = (0..1u64 << applied.len())
        .filter_map(|subset| {
            let (x, z) = applied
                .iter()
                .enumerate()
                .filter(|(k, _)| subset >> k & 1 == 1)
                .fold((x, 0), |(x, z), (_, &g)| (x ^ gens[g].0, z ^ gens[g].1));
            key(&states, x, z)
        })
        .collect();
    assert!(classes.len().is_power_of_two(), "the classes form a coset");
    classes.len().ilog2()
}

fn schedule(frame: &Frame) -> Option<Schedule<'_>> {
    let gates: Vec<&Rotation> = frame.rotations.iter().rev().collect();
    Schedule::new(gates, &mut u64::MAX.clone())
}

/// Generators sparse enough to leave pairs that commute.
fn sparse_gens(rng: &mut ChaCha8Rng, n: usize, m: usize) -> Vec<Gen> {
    (0..m)
        .map(|_| {
            loop {
                let (mut x, mut z) = (0, 0);
                for _ in 0..2 {
                    let q = rng.random_range(0..n);
                    match rng.random_range(0..3) {
                        0 => x |= 1 << q,
                        1 => z |= 1 << q,
                        _ => {
                            x |= 1 << q;
                            z |= 1 << q;
                        }
                    }
                }
                if x | z != 0 {
                    return (x, z, rng.random::<f64>() * 3.0);
                }
            }
        })
        .collect()
}

#[test]
fn width_bound_counts_the_classes_in_any_order() {
    let mut rng = seeded(3);
    for case in 0..200 {
        let n = rng.random_range(2..6);
        let gens = if case % 2 == 0 {
            random_gens(&mut rng, n, 7)
        } else {
            sparse_gens(&mut rng, n, 8)
        };
        // Backward order, as the schedule numbers them.
        let gens: Vec<Gen> = gens.into_iter().filter(|g| g.0 | g.1 != 0).collect();
        let m = gens.len();
        let forward: Vec<Gen> = gens.iter().rev().copied().collect();
        let frame = constant_frame(n, &forward);
        let Some(schedule) = schedule(&frame) else {
            continue;
        };
        let x = gens
            .iter()
            .fold(0, |x, g| if rng.random() { x ^ g.0 } else { x });
        let mut order: Vec<usize> = (0..m).collect();
        for k in (1..m).rev() {
            order.swap(k, rng.random_range(0..=k));
        }
        for order in [(0..m).collect::<Vec<_>>(), order] {
            let listed: Vec<u32> = (0..=m)
                .map(|t| listed_width(&gens, &order[..t], &order[t..], x))
                .collect();
            let as_ids: Vec<u32> = order.iter().map(|&g| g as u32).collect();
            assert_eq!(schedule.widths(&as_ids), listed);
            let rotations: Vec<usize> = order.iter().map(|&g| m - 1 - g).collect();
            let problem = Flagged::new(&frame, &pauli(x, 0), &rotations).unwrap();
            // The flag form skips rotations that act as a phase, which move no width.
            let mut distinct = problem.widths();
            let mut wanted = listed;
            distinct.dedup();
            wanted.dedup();
            assert_eq!(distinct, wanted);
        }
    }
}

/// The bound split by X part: `dim(A & F)` plus the rank on `F` of the products without
/// an X part.
#[test]
fn width_bound_splits_into_flips_and_signs() {
    let mut rng = seeded(4);
    for _ in 0..300 {
        let n = rng.random_range(1..6);
        let gens = random_gens(&mut rng, n, 7);
        let cut = rng.random_range(0..=7);
        let (applied, left) = gens.split_at(cut);
        let states = span(left);
        let flips = span(applied)
            .into_iter()
            .filter(|x| states.binary_search(x).is_ok())
            .count();
        let signs: BTreeSet<Vec<bool>> = (0..1u64 << cut)
            .filter_map(|subset| {
                let (x, z) = (0..cut)
                    .filter(|k| subset >> k & 1 == 1)
                    .fold((0, 0), |(x, z), k| (x ^ applied[k].0, z ^ applied[k].1));
                (x == 0).then(|| key(&states, 0, z).unwrap().1)
            })
            .collect();
        let ids: Vec<usize> = (0..7).collect();
        let listed = listed_width(&gens, &ids[..cut], &ids[cut..], 0);
        assert_eq!(flips.ilog2() + signs.len().ilog2(), listed);
    }
}

/// Smallest peak over every legal order, by dynamic programming over applied sets.
fn best_peak(gens: &[Gen]) -> u32 {
    let m = gens.len();
    let width = |set: u32| {
        let (a, b): (Vec<usize>, Vec<usize>) = (0..m).partition(|&g| set >> g & 1 == 1);
        listed_width(gens, &a, &b, 0)
    };
    let mut layer = BTreeMap::from([(0u32, 0u32)]);
    for _ in 0..m {
        let mut next: BTreeMap<u32, u32> = BTreeMap::new();
        for (&set, &peak) in &layer {
            for g in 0..m {
                let blocked = (0..g).any(|h| set >> h & 1 == 0 && anticommute(&gens[h], &gens[g]));
                if set >> g & 1 == 1 || blocked {
                    continue;
                }
                let set = set | 1 << g;
                let peak = peak.max(width(set));
                next.entry(set)
                    .and_modify(|p| *p = (*p).min(peak))
                    .or_insert(peak);
            }
        }
        layer = next;
    }
    layer[&((1u32 << m) - 1)]
}

#[test]
fn searches_are_legal_and_close_to_the_exhaustive_optimum() {
    let mut rng = seeded(9);
    let (mut cases, mut beam_optimal, mut improved) = (0, 0, 0);
    let mut single_missed = 0;
    for _ in 0..60 {
        let n = rng.random_range(3..6);
        let gens = sparse_gens(&mut rng, n, 9);
        let forward: Vec<Gen> = gens.iter().rev().copied().collect();
        let frame = constant_frame(n, &forward);
        let Some(schedule) = schedule(&frame) else {
            continue;
        };
        let original = Cost::of(&schedule.widths(&(0..9).collect::<Vec<_>>())).peak;
        let best = best_peak(&gens);
        let mut peaks = Vec::new();
        for (beam, branch) in [(0, 0), (1, 1), (8, 8)] {
            let mut budget = u64::MAX;
            let found = if beam == 0 {
                greedy(&schedule, &mut budget)
            } else {
                wavefront(&schedule, beam, branch, &mut budget)
            };
            let mut order = found.unwrap();
            assert!(schedule.is_legal(&order));
            let before = Cost::of(&schedule.widths(&order));
            refine(&schedule, &mut order, &mut budget);
            assert!(schedule.is_legal(&order));
            let after = Cost::of(&schedule.widths(&order));
            assert!(!before.better_than(&after), "refining never costs");
            assert!(after.peak >= best, "the exhaustive search is a floor");
            peaks.push(after.peak);
        }
        cases += 1;
        beam_optimal += usize::from(peaks[2] == best);
        single_missed += usize::from(peaks[0] > best || peaks[1] > best);
        improved += usize::from(best < original);
    }
    assert!(
        cases > 40 && improved > 10,
        "{improved} of {cases} can improve"
    );
    assert!(single_missed > 0, "some case defeats a single greedy pass");
    assert!(
        10 * beam_optimal >= 7 * cases,
        "the beam reached the optimum in {beam_optimal} of {cases}"
    );
}

/// Rounds of `RX`, `RZ` and neighbour `RXX` on an open chain, backward.
fn chain(n: usize, rounds: usize) -> Vec<Gen> {
    let mut gens = Vec::new();
    for r in 0..rounds {
        let angle = |k: usize| 0.31 + 0.17 * r as f64 + 0.05 * k as f64;
        gens.extend((0..n).map(|q| (1 << q, 0, angle(0))));
        gens.extend((0..n).map(|q| (0, 1 << q, angle(1))));
        gens.extend((0..n - 1).map(|q| (3 << q, 0, angle(2))));
    }
    gens
}

/// The hand-made schedule of the chain, sorted by round plus site plus one for an `RXX`.
fn reference_wavefront(n: usize, rounds: usize) -> Vec<u32> {
    let mut sites: Vec<(usize, usize, usize, u32)> = Vec::new();
    let mut id = 0;
    for r in 0..rounds {
        for (kind, count) in [(0, n), (1, n), (2, n - 1)] {
            for q in 0..count {
                sites.push((r + q + usize::from(kind == 2), 3 * r + kind, q, id));
                id += 1;
            }
        }
    }
    sites.sort_unstable();
    sites.into_iter().map(|s| s.3).collect()
}

#[test]
fn chain_width_stops_growing_with_the_chain_once_reordered() {
    for (n, layered) in [(6usize, 12u32), (8, 16), (10, 20), (12, 24), (32, 64)] {
        let mut gens = chain(n, 3);
        gens.reverse();
        let frame = constant_frame(n, &gens);
        let schedule = schedule(&frame).unwrap();
        let all: Vec<u32> = (0..gens.len() as u32).collect();
        assert_eq!(Cost::of(&schedule.widths(&all)).peak, layered, "{n} sites");
        let reference = reference_wavefront(n, 3);
        assert!(schedule.is_legal(&reference));
        assert_eq!(Cost::of(&schedule.widths(&reference)).peak, 8);
        let mut order = wavefront(&schedule, 1, 1, &mut u64::MAX.clone()).unwrap();
        refine(&schedule, &mut order, &mut u64::MAX.clone());
        let found = Cost::of(&schedule.widths(&order)).peak;
        assert!(found <= 8, "{n} sites: found {found}");
    }
}

/// A CNOT network fixes `|0^n>`, so it changes how the generators look and nothing the
/// search or the propagation reads.
#[test]
fn a_cnot_network_changes_neither_schedule_nor_widths_nor_value() {
    let mut rng = seeded(21);
    let n = 8;
    let mut gens = chain(n, 3);
    gens.reverse();
    let parity_z = (0u64, (1u64 << n) - 1);
    let want = dense(n, &gens, parity_z);
    for _ in 0..5 {
        let cnots: Vec<(usize, usize)> = (0..30)
            .map(|_| {
                let c = rng.random_range(0..n);
                (c, (c + rng.random_range(1..n)) % n)
            })
            .collect();
        // Returns whether the Hermitian string picks up a sign.
        let conjugate = |x: &mut u64, z: &mut u64| {
            let mut flips = false;
            for &(c, t) in &cnots {
                let (xc, xt) = (*x >> c & 1, *x >> t & 1);
                let (zc, zt) = (*z >> c & 1, *z >> t & 1);
                flips ^= xc & zt & (xt ^ zc ^ 1) == 1;
                *x ^= xc << t;
                *z ^= zt << c;
            }
            flips
        };
        let mut mixed = gens.clone();
        for g in &mut mixed {
            if conjugate(&mut g.0, &mut g.1) {
                g.2 = -g.2;
            }
        }
        let mut o = parity_z;
        let sign = if conjugate(&mut o.0, &mut o.1) {
            -1.0
        } else {
            1.0
        };
        assert!((sign * dense(n, &mixed, o) - want).abs() < 1e-10);
        assert!((sign * quotient(n, &mixed, o, true).0 - want).abs() < 1e-10);

        let (plain, scrambled) = (constant_frame(n, &gens), constant_frame(n, &mixed));
        let (a, b) = (schedule(&plain).unwrap(), schedule(&scrambled).unwrap());
        for beam in [1, 4] {
            let first = wavefront(&a, beam, beam, &mut u64::MAX.clone()).unwrap();
            let second = wavefront(&b, beam, beam, &mut u64::MAX.clone()).unwrap();
            assert_eq!(first, second);
            assert_eq!(a.widths(&first), b.widths(&second));
        }
    }
}

#[test]
fn an_exhausted_search_reports_it() {
    let mut gens = chain(12, 3);
    gens.reverse();
    let frame = constant_frame(12, &gens);
    let schedule = schedule(&frame).unwrap();
    assert!(wavefront(&schedule, 2, 2, &mut 100).is_none());
    assert!(greedy(&schedule, &mut 100).is_none());
    let gates = frame.rotations.iter().rev().collect();
    assert!(Schedule::new(gates, &mut 100).is_none());
}
