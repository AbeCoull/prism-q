//! Values at fixed angles.

use super::*;

#[test]
fn every_ordered_triple_of_two_qubit_generators_matches_dense() {
    const ANGLES: [f64; 3] = [0.193, -1.763, 2.319];
    for code in 0..1u64 << 12 {
        let gens: Vec<Gen> = (0..3)
            .map(|k| (code >> (4 * k) & 3, code >> (4 * k + 2) & 3, ANGLES[k]))
            .collect();
        for observable in 0..16u64 {
            let o = (observable & 3, observable >> 2);
            let want = dense(2, &gens, o);
            for drop_odd in [false, true] {
                let (got, _) = quotient(2, &gens, o, drop_odd);
                assert!(
                    (got - want).abs() < 1e-12,
                    "{gens:?} {o:?}: {got} against {want}"
                );
            }
        }
    }
}

#[test]
fn random_generators_match_dense_at_generic_and_clifford_angles() {
    use std::f64::consts::{FRAC_PI_2, PI};
    let mut rng = seeded(42);
    for case in 0..600 {
        let n = 1 + case % 8;
        let m = rng.random_range(0..12);
        let mut gens = random_gens(&mut rng, n, m);
        for gate in &mut gens {
            match rng.random_range(0..8) {
                0 => gate.2 = 0.0,
                1 => gate.2 = FRAC_PI_2,
                2 => gate.2 = -FRAC_PI_2,
                3 => gate.2 = PI,
                4 => (gate.0, gate.1) = (0, 0),
                _ => {}
            }
        }
        if m > 3 {
            gens[m - 1] = gens[0];
        }
        let mask = (1u64 << n) - 1;
        // An observable the masks can undo half of the time, or most cases vanish.
        let x = if case % 2 == 0 {
            gens.iter()
                .fold(0, |x, g| if rng.random() { x ^ g.0 } else { x })
        } else {
            rng.random::<u64>() & mask
        };
        let o = (x, rng.random::<u64>() & mask);
        let want = dense(n, &gens, o);
        for drop_odd in [false, true] {
            let (got, _) = quotient(n, &gens, o, drop_odd);
            assert!(
                (got - want).abs() < 1e-11,
                "case {case}: {got} against {want}"
            );
        }
    }
}

/// `m` pairs whose `ZZ` stays positive and a probe rotated once per pair.
pub(super) fn parity_fixture(m: usize) -> (crate::circuit::Circuit, f64) {
    use crate::PauliTerm;
    use crate::gates::Gate;
    let mut c = crate::circuit::Circuit::new(2 * m + 1, 0);
    c.add_gate(Gate::Rx(0.37), &[0]);
    for i in 1..=m {
        c.add_pauli_rotation(0.7, &[PauliTerm::x(2 * i - 1), PauliTerm::x(2 * i)]);
    }
    for i in 1..=m {
        c.add_pauli_rotation(
            i as f64 / 53.0,
            &[
                PauliTerm::x(0),
                PauliTerm::z(2 * i - 1),
                PauliTerm::z(2 * i),
            ],
        );
    }
    (c, (0.37 + (m * (m + 1)) as f64 / 106.0).cos())
}

#[test]
fn parity_pairs_need_two_strings_at_any_size() {
    use super::super::{PauliQuotientOptions, QuotientOrdering, run_pauli_quotient};
    use crate::{PauliObservable, PauliTerm};
    let h = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    for m in [3, 6, 10, 12, 30, 64, 128, 256] {
        let (circuit, want) = parity_fixture(m);
        for ordering in [QuotientOrdering::Original, QuotientOrdering::Auto] {
            let options = PauliQuotientOptions::default().with_ordering(ordering);
            let got = run_pauli_quotient(&circuit, &h, &options).unwrap();
            assert!(
                (got.value - want).abs() < 1e-12,
                "{m} pairs: {} against {want}",
                got.value
            );
            assert!(got.peak_terms <= 2, "{m} pairs held {}", got.peak_terms);
        }
    }
}

#[test]
fn an_observable_no_mask_undoes_vanishes_before_any_propagation() {
    for n in [13usize, 20] {
        let h = 1u64 << (n - 1);
        let mut gens: Vec<Gen> = (0..n - 1).map(|j| (1 << j, h, 0.25)).collect();
        gens.extend_from_within(..);
        gens.reverse();
        assert_eq!(quotient(n, &gens, (h, 0), true), (0.0, 0));
    }
}

#[test]
fn strings_held_match_the_listed_classes() {
    let mut rng = seeded(5);
    for _ in 0..300 {
        let n = rng.random_range(1..6);
        let m = rng.random_range(1..9);
        let gens = random_gens(&mut rng, n, m);
        let z = rng.random::<u64>() & ((1 << n) - 1);
        let mut held = BTreeSet::from([(0u64, z)]);
        let mut peak = 1;
        for t in (0..m).rev() {
            let (a, b, _) = gens[t];
            let states = span(&gens[..t]);
            let mut next = std::collections::BTreeMap::new();
            for &(x, z) in &held {
                if let Some(k) = key(&states, x, z) {
                    next.insert(k, (x, z));
                }
                if parity(a & z) != parity(b & x)
                    && let Some(k) = key(&states, x ^ a, z ^ b)
                {
                    next.insert(k, (x ^ a, z ^ b));
                }
            }
            held = next.into_values().collect();
            peak = peak.max(held.len());
        }
        let (_, got) = quotient(n, &gens, (0, z), false);
        assert_eq!(got, peak, "{gens:?} with z {z}");
    }
}
