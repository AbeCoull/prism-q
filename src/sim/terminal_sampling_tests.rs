use super::*;

// Above the dense-outcome cap the direct-key shortcut must not build a
// dense CDF; counts route through the same streaming sampler as the host
// path, so the entry point and the streaming sampler agree byte-for-byte.
// Below the cap the shortcut takes the CDF sampler, which draws from a
// different RNG stream.
#[test]
fn counts_from_probs_stream_above_dense_outcome_cap() {
    let bits = 11;
    let len = 1usize << bits;
    let mut probs = vec![0.0f64; len];
    let spikes = [0usize, 123, len / 3, len / 2 + 7, len - 1];
    for &s in &spikes {
        probs[s] = 0.2;
    }
    let meas_map: Vec<(usize, usize)> = (0..bits).map(|q| (q, q)).collect();
    let map = CompactMeasurementMap::new(&meas_map, bits);
    assert!(map.direct_state_key(len));

    let capped = |cap| sample_counts_from_weights(&probs, |&p| p, &meas_map, bits, 300, 42, cap);
    let above_cap = capped(bits - 1);
    let via_streaming = streaming_counts(&probs, |&p| p, &map, bits, 300, 42);
    assert_eq!(above_cap, via_streaming);

    let below_cap = capped(bits);
    let total: u64 = below_cap.values().sum();
    assert_eq!(total, 300);
}

fn merged_counts(
    probs: &[f64],
    sorted: &[f64],
    map: &CompactMeasurementMap,
) -> HashMap<Vec<u64>, u64> {
    merged_cdf_hits(probs, |&p| p, sorted)
        .expect("nonnegative weights")
        .into_iter()
        .map(|(key, count)| (map.packed_key_from_compact(key, 1), count))
        .collect()
}

// The merge must land every uniform where the binary search does, including a
// uniform equal to a cumulative weight that zero-probability bins repeat, a
// weight sum that rounds past 1 before the last bin is pinned, and draws past
// every nonzero bin.
#[test]
fn merged_cdf_counts_match_searched_cdf() {
    let bits = 3;
    let meas_map: Vec<(usize, usize)> = (0..bits).map(|q| (q, q)).collect();
    let map = CompactMeasurementMap::new(&meas_map, bits);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let random: Vec<f64> = (0..64).map(|_| rng.random()).collect();
    let weights: Vec<f64> = (0..8).map(|_| rng.random()).collect();
    let total: f64 = weights.iter().sum();
    let distributions: Vec<Vec<f64>> = vec![
        weights.iter().map(|w| w / total).collect(),
        vec![0.25, 0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        vec![0.1, 0.2, 0.3, 0.4 + 1e-15, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        vec![0.125; 8],
    ];
    for probs in &distributions {
        let cdf = build_cdf(probs);
        let mut uniforms = random.clone();
        uniforms.extend(cdf.iter().copied().filter(|&c| c < 1.0));
        uniforms.extend([
            0.0,
            0.25 - f64::EPSILON / 8.0,
            0.5,
            1.0 - f64::EPSILON / 2.0,
        ]);
        uniforms.sort_unstable_by(f64::total_cmp);
        assert_eq!(
            merged_counts(probs, &uniforms, &map),
            searched_cdf_counts(probs, uniforms.iter().copied(), &map, 1),
            "{probs:?}"
        );
    }
    assert!(merged_cdf_hits(&[0.5, -1e-18, 0.5], |&p| p, &[0.5]).is_none());
}

#[test]
fn merged_counts_match_searched_counts_end_to_end() {
    let bits = 16;
    let len = 1usize << bits;
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut probs: Vec<f64> = (0..len)
        .map(|i| if i % 5 == 0 { 0.0 } else { rng.random::<f64>() })
        .collect();
    probs[len - 64..].fill(0.0);
    let total: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    let meas_map: Vec<(usize, usize)> = (0..bits).map(|q| (q, q)).collect();
    let map = CompactMeasurementMap::new(&meas_map, bits);

    for shots in [1_000, 100_000] {
        let counts = sample_counts_from_outcome_distribution(&probs, |&p| p, &map, bits, shots, 42);
        let mut draws = ChaCha8Rng::seed_from_u64(42);
        let searched = searched_cdf_counts(&probs, (0..shots).map(|_| draws.random()), &map, 1);
        assert_eq!(counts, searched, "{shots} shots");
    }
}

#[test]
fn compact_key_on_scattered_qubits_packs_in_cbit_order() {
    let meas_map = [(2, 0), (7, 1), (40, 2), (63, 3)];
    let map = CompactMeasurementMap::new(&meas_map, 4);
    assert_eq!(map.prefix_bits, None);
    assert!(map.pext_mask.is_some());
    for state_idx in [
        0usize,
        1 << 2,
        1 << 63,
        (1 << 7) | (1 << 40),
        usize::MAX,
        0x0123_4567_89AB_CDEF,
    ] {
        let want = meas_map.iter().fold(0usize, |key, &(qubit, cbit)| {
            key | (((state_idx >> qubit) & 1) << cbit)
        });
        assert_eq!(map.compact_key(state_idx), want, "{state_idx:#x}");
    }
}

#[cfg(feature = "parallel")]
mod split_walks {
    use super::*;
    use crate::backend::with_serial_kernels;

    const LEN: usize = MIN_PAR_COUNT_WALK;
    const BITS: usize = LEN.ilog2() as usize;

    fn at_widths(check: impl Fn(usize) + Sync) {
        for threads in [1, 3, 8, 24] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| check(threads));
        }
    }

    fn normalized(mut weights: Vec<f64>) -> Vec<f64> {
        let total: f64 = weights.iter().sum();
        weights.iter_mut().for_each(|w| *w /= total);
        weights
    }

    // Dense, zero bins and zero chunks, equal bins, mass in one early or late bin with a
    // vanishing remainder, and weights half an ulp off the grid of the upper binades, so
    // that most additions there round a tie.
    fn distributions() -> Vec<(&'static str, Vec<f64>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let random: Vec<f64> = (0..LEN).map(|_| rng.random()).collect();
        let holes = random
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                if i % 3 == 0 || (i >> 13) % 4 == 0 {
                    0.0
                } else {
                    w
                }
            })
            .collect();
        let spiked = |at: usize| {
            let mut weights: Vec<f64> = random.iter().map(|w| w * 1e-30).collect();
            weights[at] = 0.6;
            weights[at + 1] = 0.4;
            weights
        };
        let ties = random
            .iter()
            .map(|w| 1.0 / LEN as f64 + ((w * 64.0) as i64 * 2 + 1) as f64 * f64::EPSILON / 4.0)
            .collect();
        vec![
            ("random", normalized(random.clone())),
            ("holes", normalized(holes)),
            ("uniform", vec![1.0 / LEN as f64; LEN]),
            ("early spike", spiked(5)),
            ("late spike", spiked(LEN - 2)),
            ("ties", ties),
        ]
    }

    type NamedMap = (&'static str, usize, Vec<(usize, usize)>);

    fn maps() -> Vec<NamedMap> {
        let repeated: Vec<(usize, usize)> =
            (0..BITS).map(|q| (q, q)).chain([(3, 0), (0, 3)]).collect();
        vec![
            ("identity", BITS, (0..BITS).map(|q| (q, q)).collect()),
            (
                "reversed",
                BITS,
                (0..BITS).map(|q| (q, BITS - 1 - q)).collect(),
            ),
            ("swapped by repeats", BITS, repeated),
            (
                "one qubit into two bits",
                BITS,
                (0..BITS).map(|q| (q, q)).chain([(3, 0)]).collect(),
            ),
            (
                "one qubit into three bits",
                BITS + 2,
                (0..BITS)
                    .map(|q| (q, q))
                    .chain([(5, BITS), (5, BITS + 1)])
                    .collect(),
            ),
            ("overwritten", BITS, (0..BITS).map(|q| (q, q / 2)).collect()),
            (
                "scattered",
                70,
                (0..8).map(|b| (2 * b + 1, 9 * b)).collect(),
            ),
            (
                "top qubit dropped",
                BITS - 1,
                (0..BITS - 1).map(|q| (q, q)).collect(),
            ),
            (
                "top qubit dropped, two moved",
                BITS - 1,
                (0..BITS - 1)
                    .map(|q| (q, q))
                    .chain([(2, 9), (9, 2)])
                    .collect(),
            ),
            (
                "all but one, reversed",
                BITS - 1,
                (1..BITS).map(|q| (q, BITS - 1 - q)).collect(),
            ),
        ]
    }

    #[test]
    fn running_totals_hold_the_serial_bits() {
        let mut cases = distributions();
        for (name, probs) in distributions() {
            cases.push((name, probs.iter().map(|p| p * 1.7).collect()));
        }
        at_widths(|threads| {
            for (name, probs) in &cases {
                let mut total = 0.0f64;
                let mut serial = vec![total.to_bits()];
                for chunk in probs.chunks(WALK_CHUNK) {
                    total = chunk.iter().fold(total, |acc, p| acc + p);
                    serial.push(total.to_bits());
                }
                let split: Vec<u64> = running_totals(probs, |&p| p)
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect();
                assert_eq!(split, serial, "{name}, {threads} threads");
            }
        });
        let mut invalid = distributions().remove(0).1;
        invalid[LEN - 1] = -1e-18;
        assert!(running_totals(&invalid, |&p| p).is_none());
        invalid[LEN - 1] = f64::NAN;
        assert!(running_totals(&invalid, |&p| p).is_none());
    }

    #[test]
    fn split_hits_match_the_serial_walk() {
        at_widths(|threads| {
            for (name, probs) in distributions() {
                let totals = running_totals(&probs, |&p| p).unwrap();
                let mut rng = ChaCha8Rng::seed_from_u64(7);
                let mut uniforms: Vec<f64> = (0..50_000).map(|_| rng.random()).collect();
                uniforms.push(0.0);
                uniforms.extend(totals.iter().filter(|&&t| t < 1.0));
                uniforms.extend(build_cdf(&probs).iter().step_by(97).filter(|&&c| c < 1.0));
                uniforms.sort_unstable_by(f64::total_cmp);
                for sorted in [&uniforms[..], &uniforms[uniforms.len() / 2..][..1]] {
                    let label = format!("{name}, {threads} threads, {} shots", sorted.len());
                    let split = merged_cdf_hits(&probs, |&p| p, sorted);
                    let serial = with_serial_kernels(|| merged_cdf_hits(&probs, |&p| p, sorted));
                    assert!(split.is_some() && split == serial, "counts, {label}");

                    let thresholds: Vec<_> = sorted.iter().copied().zip(0..).collect();
                    let split = split_threshold_hits(&probs, |&p| p, &thresholds).unwrap();
                    let mut serial = Vec::new();
                    walk_thresholds(&probs, |&p| p, 0, 0.0, &thresholds, |hit| serial.push(hit));
                    assert!(split.concat() == serial, "shots, {label}");
                }
            }
        });
    }

    #[test]
    fn split_counts_match_the_serial_counts() {
        let cases: Vec<_> = distributions().into_iter().take(2).collect();
        at_widths(|threads| {
            for (name, probs) in &cases {
                let amps: Vec<f64> = probs.iter().map(|p| p.sqrt()).collect();
                let state: Vec<Complex64> = amps
                    .iter()
                    .map(|&a| Complex64::from_polar(a, a * 1e3))
                    .collect();
                for (label, bits, map) in maps() {
                    for shots in [1usize, 20_000] {
                        let run = || {
                            (
                                sample_counts_from_weights(
                                    &state,
                                    |a: &Complex64| a.norm_sqr() * 1.0000001,
                                    &map,
                                    bits,
                                    shots,
                                    42,
                                    usize::MAX,
                                ),
                                sample_counts_from_weights(
                                    &amps,
                                    |a| a * a,
                                    &map,
                                    bits,
                                    shots,
                                    42,
                                    usize::MAX,
                                ),
                            )
                        };
                        assert!(
                            run() == with_serial_kernels(run),
                            "{name}, {label}, {shots} shots, {threads} threads"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn gathered_outcomes_hold_the_serial_bits() {
        let cases = distributions();
        at_widths(|threads| {
            for (name, probs) in &cases {
                for (label, bits, map) in maps() {
                    let map = CompactMeasurementMap::new(&map, bits);
                    if !map.reads_whole_top(BITS) || map.num_bits() <= 16 {
                        continue;
                    }
                    let mut serial = vec![0.0f64; 1 << map.num_bits()];
                    for (idx, p) in probs.iter().enumerate() {
                        serial[map.compact_key(idx)] += p;
                    }
                    let gathered = gather_outcomes(probs, |&p| p, &map);
                    assert!(
                        gathered
                            .iter()
                            .map(|p| p.to_bits())
                            .eq(serial.iter().map(|p| p.to_bits())),
                        "{name}, {label}, {threads} threads"
                    );
                }
            }
        });
    }

    #[test]
    fn gather_takes_only_maps_that_read_the_whole_top() {
        let whole = |qubits: &[usize]| {
            let pairs: Vec<_> = qubits.iter().enumerate().map(|(c, &q)| (q, c)).collect();
            CompactMeasurementMap::new(&pairs, qubits.len()).reads_whole_top(6)
        };
        assert!(whole(&[5, 4, 3, 2, 1, 0]));
        assert!(whole(&[0, 2, 1, 3, 4, 5]));
        assert!(whole(&[2, 3, 4, 5]));
        assert!(whole(&[5, 3, 4]));
        assert!(!whole(&[0, 1, 2, 3, 4]));
        assert!(!whole(&[4, 3, 2, 1, 0]));
        assert!(!whole(&[0, 1, 2, 5, 4]));
        assert!(!whole(&[1, 2, 3, 4]));
        assert!(!whole(&[3, 1, 2, 3, 4, 5]));
    }

    // Every chunk passes at least one power of two, so all of them would need the serial sum.
    #[test]
    fn weights_that_keep_doubling_decline_the_split() {
        let rate = 40.0 / LEN as f64;
        let probs = normalized((0..LEN).map(|i| (rate * i as f64).exp()).collect());
        assert!(running_totals(&probs, |&p| p).is_none());
        at_widths(|threads| {
            let sorted = [0.0, 1e-12, 0.5, 0.999];
            let split = merged_cdf_hits(&probs, |&p| p, &sorted);
            let serial = with_serial_kernels(|| merged_cdf_hits(&probs, |&p| p, &sorted));
            assert!(split.is_some() && split == serial, "{threads} threads");
        });
    }

    // From the second chunk on, the serial total stays one ulp below 1 while chunk sums
    // taken apart pass it, so no chunk finds its binade.
    #[test]
    fn a_total_held_at_a_power_of_two_declines_the_split() {
        let mut probs = vec![f64::EPSILON / 16.0; LEN];
        probs[0] = 1.0 - f64::EPSILON / 2.0;
        assert!(running_totals(&probs, |&p| p).is_none());
        let sorted = [0.0, 0.5, 1.0 - f64::EPSILON / 2.0];
        at_widths(|threads| {
            let split = merged_cdf_hits(&probs, |&p| p, &sorted);
            let serial = with_serial_kernels(|| merged_cdf_hits(&probs, |&p| p, &sorted));
            assert!(split.is_some() && split == serial, "{threads} threads");
        });
    }

    #[test]
    fn split_shots_match_the_serial_shots() {
        let bits = MIN_PAR_SHOT_WALK.ilog2() as usize;
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let amps: Vec<f64> = (0..MIN_PAR_SHOT_WALK)
            .map(|i| if i % 3 == 0 { 0.0 } else { rng.random::<f64>() })
            .collect();
        let scale = 1.0 / amps.iter().map(|a| a * a).sum::<f64>().sqrt();
        let amps: Vec<f64> = amps.iter().map(|a| a * scale).collect();
        let maps: [Vec<(usize, usize)>; 3] = [
            (0..bits).map(|q| (q, q)).collect(),
            (0..bits).map(|q| (q, bits - 1 - q)).collect(),
            vec![(3, 0), (3, 5), (bits - 1, 2)],
        ];
        at_widths(|threads| {
            let splits = walk_splits(amps.len(), MIN_PAR_SHOT_WALK, MIN_SHOT_WALK_WORKERS);
            assert_eq!(splits, threads >= MIN_SHOT_WALK_WORKERS);
            for map in &maps {
                for shots in [1usize, 5_000] {
                    let run = || sample_shots_from_real_state(&amps, map, bits, shots, 42);
                    assert!(
                        run() == with_serial_kernels(run),
                        "{shots} shots, {threads} threads"
                    );
                }
            }
        });
    }
}
