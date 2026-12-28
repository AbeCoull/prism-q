//! The strings kept are the fewest any linear interface between the angles already applied
//! and those to come could use.

use super::*;

/// Coefficients of the expectation over `[1, cos, sin]` of each angle, the first applied
/// (last gate) varying slowest.
fn coefficients(n: usize, gens: &[Gen], o: (u64, u64)) -> Vec<f64> {
    use std::f64::consts::{FRAC_PI_2, PI};
    let m = gens.len();
    let mut table: Vec<f64> = (0..3usize.pow(m as u32))
        .map(|mut point| {
            let mut bound = gens.to_vec();
            for gate in &mut bound {
                gate.2 = [0.0, FRAC_PI_2, PI][point % 3];
                point /= 3;
            }
            dense(n, &bound, o)
        })
        .collect();
    let mut stride = 1;
    for _ in 0..m {
        for block in (0..table.len()).step_by(3 * stride) {
            for i in block..block + stride {
                let (f0, f1, f2) = (table[i], table[i + stride], table[i + 2 * stride]);
                let mean = 0.5 * (f0 + f2);
                table[i] = mean;
                table[i + stride] = 0.5 * (f0 - f2);
                table[i + 2 * stride] = f1 - mean;
            }
        }
        stride *= 3;
    }
    table
}

/// Rank by elimination with full row pivoting. The entries are sums of signs, so anything
/// below the tolerance is rounding.
fn rank(mut a: Vec<Vec<f64>>) -> usize {
    const TOLERANCE: f64 = 1e-8;
    let cols = a[0].len();
    let mut rank = 0;
    for c in 0..cols {
        let Some(p) = (rank..a.len()).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
        else {
            break;
        };
        if a[p][c].abs() < TOLERANCE {
            continue;
        }
        a.swap(rank, p);
        let pivot = a[rank].clone();
        for row in &mut a[rank + 1..] {
            let f = row[c] / pivot[c];
            for (r, p) in row.iter_mut().zip(&pivot) {
                *r -= f * p;
            }
        }
        rank += 1;
    }
    rank
}

type Key = (u64, Vec<bool>);

/// Classes at every boundary that some choice of branches carries to a nonzero readout.
fn live_classes(gens: &[Gen], (x, z): (u64, u64)) -> Vec<usize> {
    let m = gens.len();
    let mut layers: Vec<Vec<(Key, (u64, u64))>> = Vec::new();
    layers.push(
        key(&span(gens), x, z)
            .map(|k| (k, (x, z)))
            .into_iter()
            .collect(),
    );
    let branches = |t: usize, (x, z): (u64, u64)| {
        let (a, b, _) = gens[t];
        let states = span(&gens[..t]);
        let split = parity(a & z) != parity(b & x);
        [Some((x, z)), split.then_some((x ^ a, z ^ b))]
            .into_iter()
            .flatten()
            .filter_map(move |(x, z)| key(&states, x, z).map(|k| (k, (x, z))))
    };
    for t in (0..m).rev() {
        let mut next: Vec<(Key, (u64, u64))> = Vec::new();
        for (_, rep) in layers.last().unwrap() {
            for (k, rep) in branches(t, *rep) {
                if !next.iter().any(|(other, _)| *other == k) {
                    next.push((k, rep));
                }
            }
        }
        layers.push(next);
    }
    let mut live: BTreeSet<Key> = layers[m].iter().map(|(k, _)| k.clone()).collect();
    let mut counts = vec![live.len()];
    for t in 0..m {
        live = layers[m - 1 - t]
            .iter()
            .filter(|(_, rep)| branches(t, *rep).any(|(k, _)| live.contains(&k)))
            .map(|(k, _)| k.clone())
            .collect();
        counts.push(live.len());
    }
    counts.reverse();
    counts
}

#[test]
fn live_classes_equal_the_rank_of_the_coefficient_tensor() {
    const GATES: usize = 6;
    let mut rng = seeded(42);
    let (mut boundaries, mut zero, mut widest) = (0, 0, 0);
    for case in 0..300 {
        let n = 2 + case % 3;
        let gens = random_gens(&mut rng, n, GATES);
        let mask = (1u64 << n) - 1;
        let o = (rng.random::<u64>() & mask, rng.random::<u64>() & mask);
        let table = coefficients(n, &gens, o);
        let live = live_classes(&gens, o);
        zero += usize::from(table.iter().all(|c| c.abs() < 1e-8));
        // The table's fastest index is the first gate, the last one propagation applies.
        for (applied, &classes) in live.iter().enumerate() {
            let rest = 3usize.pow((GATES - applied) as u32);
            let got = rank(table.chunks(rest).map(<[f64]>::to_vec).collect());
            assert_eq!(
                got, classes,
                "case {case} after {applied} rotations of {gens:?}"
            );
            boundaries += 1;
            widest = widest.max(classes);
        }
    }
    assert_eq!(boundaries, 2100);
    assert!(zero > 10 && zero < 250, "{zero} of the cases vanish");
    assert!(widest >= 4, "the cases reach {widest} classes");
}
