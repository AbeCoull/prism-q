use super::*;

fn factored_2x3() -> Probabilities {
    Probabilities::Factored {
        blocks: vec![
            FactoredBlock {
                probs: vec![0.25, 0.75],
                mask: 0b001,
            },
            FactoredBlock {
                probs: vec![0.1, 0.2, 0.3, 0.4],
                mask: 0b110,
            },
        ],
        total_qubits: 3,
    }
}

#[test]
fn dense_basic_accessors() {
    let p = Probabilities::Dense(vec![0.1, 0.2, 0.3, 0.4]);
    assert_eq!(p.len(), 4);
    assert!(!p.is_empty());
    assert_eq!(p.get(2), 0.3);
    assert_eq!(p.get(3), 0.4);
    assert_eq!(p.to_vec(), vec![0.1, 0.2, 0.3, 0.4]);
    let collected: Vec<f64> = p.iter().collect();
    assert_eq!(collected, vec![0.1, 0.2, 0.3, 0.4]);
}

#[test]
fn factored_get_matches_to_vec() {
    let p = factored_2x3();
    assert_eq!(p.len(), 8);
    let dense = p.to_vec();
    for (i, d) in dense.iter().enumerate() {
        assert!((p.get(i) - d).abs() < 1e-12);
    }
    let sum: f64 = dense.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12);
}

#[test]
fn factored_iter_matches_to_vec() {
    let p = factored_2x3();
    let dense = p.to_vec();
    let iter_vec: Vec<f64> = p.iter().collect();
    assert_eq!(iter_vec.len(), dense.len());
    for (a, b) in iter_vec.iter().zip(dense.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn factored_iter_size_hint_exact() {
    let p = factored_2x3();
    let mut it = p.iter();
    assert_eq!(it.size_hint(), (8, Some(8)));
    assert_eq!(it.len(), 8);
    it.next();
    assert_eq!(it.size_hint(), (7, Some(7)));
    for _ in 0..7 {
        it.next();
    }
    assert_eq!(it.size_hint(), (0, Some(0)));
    assert!(it.next().is_none());
}

#[test]
fn dense_iter_size_hint_exact() {
    let p = Probabilities::Dense(vec![0.5, 0.5]);
    let it = p.iter();
    assert_eq!(it.size_hint(), (2, Some(2)));
}

#[test]
fn factored_get_packs_block_bits() {
    let blocks = vec![FactoredBlock {
        probs: vec![0.0, 0.0, 0.0, 1.0],
        mask: 0b1010,
    }];
    let p = Probabilities::Factored {
        blocks,
        total_qubits: 4,
    };
    assert!((p.get(0b1010) - 1.0).abs() < 1e-12);
    assert!(p.get(0b0010).abs() < 1e-12);
    assert!(p.get(0b1000).abs() < 1e-12);
}

#[test]
fn factored_get_packs_scattered_mask_with_top_bit() {
    let mask = (1u64 << 3) | (1 << 30) | (1 << 63);
    let probs: Vec<f64> = (0..8).map(|k| k as f64).collect();
    let p = Probabilities::Factored {
        blocks: vec![FactoredBlock { probs, mask }],
        total_qubits: 64,
    };
    assert_eq!(p.get(0), 0.0);
    assert_eq!(p.get(1 << 3), 1.0);
    assert_eq!(p.get(1 << 30), 2.0);
    assert_eq!(p.get(1 << 63), 4.0);
    assert_eq!(p.get((1 << 3) | (1 << 63)), 5.0);
    assert_eq!(p.get(usize::MAX), 7.0);
    assert_eq!(p.get(!(mask as usize)), 0.0);
}

#[cfg(feature = "parallel")]
#[test]
fn factored_to_vec_parallel_path() {
    let mut blocks = Vec::new();
    for i in 0..5 {
        blocks.push(FactoredBlock {
            probs: vec![0.125; 8],
            mask: 0b111u64 << (3 * i),
        });
    }
    let p = Probabilities::Factored {
        blocks,
        total_qubits: 15,
    };
    let v = p.to_vec();
    assert_eq!(v.len(), 1 << 15);
    let sum: f64 = v.iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
    for (i, val) in v.iter().enumerate() {
        assert!((p.get(i) - val).abs() < 1e-12);
    }
}

#[test]
fn checked_len_returns_none_at_64_qubits() {
    let p = Probabilities::Factored {
        blocks: vec![FactoredBlock {
            probs: vec![1.0, 0.0],
            mask: 1u64 << 63,
        }],
        total_qubits: 64,
    };
    assert_eq!(p.checked_len(), None);
}

#[test]
#[should_panic(expected = "number of basis states overflows usize")]
fn factored_len_panics_at_64_qubits() {
    let p = Probabilities::Factored {
        blocks: vec![FactoredBlock {
            probs: vec![1.0, 0.0],
            mask: 1u64 << 63,
        }],
        total_qubits: 64,
    };
    let _ = p.len();
}

#[test]
#[should_panic(expected = "number of basis states overflows usize")]
fn factored_iter_panics_at_64_qubits() {
    let p = Probabilities::Factored {
        blocks: vec![FactoredBlock {
            probs: vec![1.0, 0.0],
            mask: 1u64 << 63,
        }],
        total_qubits: 64,
    };
    let _ = p.iter();
}

#[test]
#[should_panic(expected = "number of basis states overflows usize")]
fn factored_to_vec_panics_at_64_qubits() {
    let p = Probabilities::Factored {
        blocks: vec![FactoredBlock {
            probs: vec![1.0, 0.0],
            mask: 1u64 << 63,
        }],
        total_qubits: 64,
    };
    let _ = p.to_vec();
}

#[test]
#[should_panic(expected = "out of range")]
fn subset_marginal_panics_on_out_of_range_qubit() {
    let p = factored_2x3();
    let _ = p.subset_marginal(&[3]);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn factored_get_panics_at_len() {
    let p = factored_2x3();
    let _ = p.get(p.len());
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn factored_get_panics_at_usize_max() {
    let p = factored_2x3();
    let _ = p.get(usize::MAX);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn factored_get_panics_out_of_bounds_at_zero_qubits() {
    let p = Probabilities::Factored {
        blocks: Vec::new(),
        total_qubits: 0,
    };
    assert_eq!(p.get(0), 1.0);
    let _ = p.get(1);
}

fn bit_walk(probs: &[f64]) -> Vec<(f64, f64)> {
    (0..probs.len().ilog2())
        .map(|bit| {
            let side = |set: usize| {
                let held = |&(i, _): &(usize, &f64)| (i >> bit) & 1 == set;
                compensated_sum(probs.iter().enumerate().filter(held).map(|(_, &p)| p))
            };
            (side(0), side(1))
        })
        .collect()
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, carry) = values.fold((0.0f64, 0.0f64), |(sum, carry), value| {
        let next = sum + value;
        let lost = if sum >= value {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        (next, carry + lost)
    });
    sum + carry
}

fn lopsided_probs(bits: usize) -> Vec<f64> {
    let raw = |i: usize| ((i * 2_654_435_761) % 1009) as f64 * (1 + i % 3) as f64;
    let total: f64 = (0..1usize << bits).map(raw).sum();
    (0..1usize << bits).map(|i| raw(i) / total).collect()
}

fn assert_marginals_close(got: &[(f64, f64)], want: &[(f64, f64)]) {
    assert_eq!(got.len(), want.len());
    for (qubit, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g.0 - w.0).abs() < 5e-15 && (g.1 - w.1).abs() < 5e-15,
            "qubit {qubit}: {g:?} against {w:?}"
        );
    }
}

#[test]
fn dense_marginals_match_a_walk_over_each_bit() {
    for bits in [0, 1, 2, 3, 5, FOLD_BITS - 1, FOLD_BITS, FOLD_BITS + 1, 17] {
        let probs = lopsided_probs(bits);
        let want = bit_walk(&probs);
        assert_marginals_close(&Probabilities::Dense(probs).marginals(), &want);
    }
}

// One running sum per bit drifts 8.6e-14 from the exact marginals here.
#[test]
fn dense_marginals_of_a_decaying_distribution_keep_their_last_digits() {
    let raw = |i: usize| (-40.0 * i as f64 / 65536.0).exp();
    let total: f64 = (0..1usize << 16).map(raw).sum();
    let probs: Vec<f64> = (0..1usize << 16).map(|i| raw(i) / total).collect();
    let want = bit_walk(&probs);
    assert_marginals_close(&Probabilities::Dense(probs).marginals(), &want);
}

#[test]
fn dense_marginals_accept_a_length_between_powers_of_two() {
    for len in [3usize, 5, 6, 5000, 10_000] {
        let probs: Vec<f64> = lopsided_probs(14).into_iter().take(len).collect();
        let want = bit_walk(&probs);
        assert_marginals_close(&Probabilities::Dense(probs).marginals(), &want);
    }
}

#[test]
fn factored_marginals_match_the_dense_product() {
    let blocks = [
        0b0011_0000_0010_1001u64,
        0b0000_0110_0100_0010,
        0b1100_1001_1001_0100,
    ]
    .map(|mask| FactoredBlock {
        probs: lopsided_probs(mask.count_ones() as usize),
        mask,
    })
    .to_vec();
    let factored = Probabilities::Factored {
        blocks,
        total_qubits: 16,
    };
    let want = bit_walk(&factored.to_vec());
    assert_marginals_close(&factored.marginals(), &want);
}

#[test]
fn factored_marginals_fold_a_wide_scattered_block() {
    let bits = FOLD_BITS + 1;
    let probs = lopsided_probs(bits);
    let want = bit_walk(&probs);
    let mask = (0..bits).fold(0u64, |mask, bit| mask | 1 << (3 * bit + 1));
    let factored = Probabilities::Factored {
        blocks: vec![FactoredBlock { probs, mask }],
        total_qubits: 64,
    };
    let got = factored.marginals();
    let held: Vec<_> = (0..bits).map(|bit| got[3 * bit + 1]).collect();
    assert_marginals_close(&held, &want);
    assert_eq!(got.iter().filter(|&&m| m == (0.0, 0.0)).count(), 64 - bits);
}

#[cfg(feature = "parallel")]
#[test]
fn dense_marginals_hold_their_bits_at_any_thread_count() {
    let probs = Probabilities::Dense(lopsided_probs(MIN_PAR_MARGINALS.ilog2() as usize));
    let serial = crate::backend::with_serial_kernels(|| probs.marginals());
    for threads in [1, 3, 8, 24] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| probs.marginals()),
            serial,
            "{threads} threads"
        );
    }
}
