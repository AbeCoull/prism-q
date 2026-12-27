//! The echelon basis and the flag coordinates.

use rand::RngExt;

use super::super::gf2::{Echelon, dot};
use super::*;
use crate::engines::compiled::get_bit;

const WIDTHS: [usize; 15] = [
    1, 2, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512, 1024,
];

fn random_words(rng: &mut ChaCha8Rng, cols: usize) -> Vec<u64> {
    let mut row: Vec<u64> = (0..cols.div_ceil(64)).map(|_| rng.random()).collect();
    if !cols.is_multiple_of(64) {
        *row.last_mut().unwrap() &= (1 << (cols % 64)) - 1;
    }
    row
}

fn rank_of(rows: &[Vec<u64>], cols: usize) -> usize {
    let mut rows = rows.to_vec();
    let mut rank = 0;
    for c in 0..cols {
        let Some(p) = (rank..rows.len()).find(|&r| get_bit(&rows[r], c)) else {
            continue;
        };
        rows.swap(rank, p);
        let pivot = rows[rank].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != rank && get_bit(row, c) {
                for (a, b) in row.iter_mut().zip(&pivot) {
                    *a ^= b;
                }
            }
        }
        rank += 1;
    }
    rank
}

fn assert_reduced(basis: &Echelon, cols: usize) {
    for (i, row) in basis.rows().enumerate() {
        let own: Vec<usize> = (0..cols)
            .filter(|&c| basis.pivot_row(c).is_some() && get_bit(row, c))
            .collect();
        assert_eq!(own.len(), 1, "row {i} holds one pivot column");
        assert_eq!(basis.pivot_row(own[0]).unwrap(), row);
    }
}

#[test]
fn echelon_tracks_rank_under_inserts_and_column_drops() {
    let mut rng = seeded(42);
    for cols in WIDTHS {
        let mut rows: Vec<Vec<u64>> = Vec::new();
        let mut basis = Echelon::new(cols);
        for k in 0..12 {
            let row = if k % 4 == 3 {
                // A dependent row.
                let (a, b) = (&rows[k - 1], &rows[k - 3]);
                a.iter().zip(b).map(|(a, b)| a ^ b).collect()
            } else {
                random_words(&mut rng, cols)
            };
            let before = basis.rank();
            let grew = basis.insert(&row);
            rows.push(row);
            assert_eq!(basis.rank(), rank_of(&rows, cols), "{cols} columns");
            assert_eq!(grew, basis.rank() > before);
            assert_reduced(&basis, cols);
        }
        for row in &rows {
            let mut v = row.clone();
            basis.reduce(&mut v);
            assert!(v.iter().all(|&w| w == 0), "a member reduces to zero");
        }
        for _ in 0..cols.min(40) {
            let c = rng.random_range(0..cols);
            let before = basis.rank();
            let fell = basis.drop_column(c);
            for row in &mut rows {
                row[c / 64] &= !(1 << (c % 64));
            }
            assert_eq!(
                basis.rank(),
                rank_of(&rows, cols),
                "{cols} columns, drop {c}"
            );
            assert_eq!(fell, basis.rank() < before);
            assert_reduced(&basis, cols);
        }
    }
}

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
