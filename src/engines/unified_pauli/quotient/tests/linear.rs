//! The flag coordinates.

use rand::RngExt;

use super::super::gf2::dot;
use super::*;
use crate::engines::compiled::get_bit;

/// Coordinates keep every sign, tell apart exactly the masks the reachable states tell
/// apart, and stay canonical under each smaller span.
#[test]
fn flag_coordinates_separate_exactly_the_masks_the_span_separates() {
    let mut rng = seeded(7);
    for _ in 0..200 {
        let n = rng.random_range(1..6);
        let m = rng.random_range(1..7);
        let gens = random_gens(&mut rng, n, m);
        let frame = constant_frame(n, &gens);
        let order = backward(&frame);
        let states = span(&gens);
        let mut coords: Vec<Vec<u64>> = Vec::new();
        for z in 0..1u64 << n {
            let zero_x = Flagged::new(&frame, &pauli(0, z), &order).unwrap();
            coords.push(zero_x.z.to_vec());
        }
        for a in 0..1usize << n {
            for b in 0..1usize << n {
                let alike = key(&states, 0, a as u64) == key(&states, 0, b as u64);
                assert_eq!(
                    coords[a] == coords[b],
                    alike,
                    "masks {a} and {b} of {gens:?}"
                );
                let sum: Vec<u64> = coords[a]
                    .iter()
                    .zip(&coords[b])
                    .map(|(a, b)| a ^ b)
                    .collect();
                assert_eq!(coords[a ^ b], sum, "restriction is linear");
            }
        }
        for x in 0..1u64 << n {
            let there = Flagged::new(&frame, &pauli(x, 0), &order);
            assert_eq!(there.is_some(), states.binary_search(&x).is_ok());
            if let Some(there) = there {
                for (z, coord) in coords.iter().enumerate() {
                    assert_eq!(dot(&there.x, coord), parity(x & z as u64));
                }
            }
        }
    }
}

#[test]
fn closing_steps_flip_their_own_coordinate_and_nothing_flips_it_later() {
    let mut rng = seeded(11);
    for n in [3usize, 20, 63] {
        let gens = random_gens(&mut rng, n, 2 * n + 5);
        let frame = constant_frame(n, &gens);
        let problem = Flagged::new(&frame, &pauli(0, 1), &backward(&frame)).unwrap();
        assert_eq!(
            problem.steps.iter().filter(|s| s.closes.is_some()).count(),
            problem.rank
        );
        let mut open = problem.rank;
        for step in &problem.steps {
            for bit in open..problem.rank {
                assert!(!get_bit(&step.x, bit) && !get_bit(&step.z, bit));
            }
            if let Some(bit) = step.closes {
                open -= 1;
                assert_eq!(bit, open, "coordinates close from the last to the first");
                let bits: u32 = step.x.iter().map(|w| w.count_ones()).sum();
                assert!(get_bit(&step.x, bit) && bits == 1);
            }
        }
        assert_eq!(open, 0);
    }
}
