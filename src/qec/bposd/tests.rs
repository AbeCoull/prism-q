use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;

const N: usize = 15;
const CHECKS: usize = 8;

/// Parity checks of the cyclic [15, 7, 5] BCH code, one bitmask over the 15
/// code bits per row: shifts of the reciprocal check polynomial
/// `h(x) = (x^15 + 1) / g(x)`, `g(x) = 1 + x^4 + x^6 + x^7 + x^8`.
fn bch_checks() -> Vec<u32> {
    let g = 0b1_1101_0001u32;
    let mut remainder = (1u32 << 15) | 1;
    let mut h = 0u32;
    for shift in (0..=7).rev() {
        if remainder >> (shift + 8) & 1 == 1 {
            remainder ^= g << shift;
            h |= 1 << shift;
        }
    }
    assert_eq!(remainder, 0, "g divides x^15 + 1");
    let h_reversed = (0..8).fold(0u32, |acc, bit| acc | (h >> bit & 1) << (7 - bit));
    let checks: Vec<u32> = (0..CHECKS).map(|row| h_reversed << row).collect();
    for row in 0..7 {
        let codeword = g << row;
        for &check in &checks {
            assert_eq!((codeword & check).count_ones() % 2, 0, "G H^T = 0");
        }
    }
    checks
}

fn syndrome_of(checks: &[u32], error: u32) -> u64 {
    checks.iter().enumerate().fold(0u64, |acc, (row, &check)| {
        acc | u64::from((check & error).count_ones() % 2) << row
    })
}

/// One column per code bit, each flipping observable `j` so the prediction is
/// the decoded error itself.
fn bch_decoder(priors: &[f64], options: BpOsdOptions) -> BpOsdDecoder {
    let checks = bch_checks();
    let detectors: Vec<Vec<usize>> = (0..N)
        .map(|bit| {
            (0..CHECKS)
                .filter(|&row| checks[row] >> bit & 1 == 1)
                .collect()
        })
        .collect();
    let observables: Vec<[usize; 1]> = (0..N).map(|bit| [bit]).collect();
    let columns: Vec<(&[usize], f64, &[usize])> = (0..N)
        .map(|bit| {
            (
                detectors[bit].as_slice(),
                priors[bit],
                observables[bit].as_slice(),
            )
        })
        .collect();
    BpOsdDecoder::from_columns(CHECKS, N, &columns, options)
}

fn all_options() -> Vec<BpOsdOptions> {
    let mut options = Vec::new();
    for bp_method in [BpMethod::ProductSum, BpMethod::MinSum { scaling: 0.625 }] {
        for osd_method in [
            OsdMethod::Zero,
            OsdMethod::CombinationSweep { order: 7 },
            OsdMethod::Exhaustive { order: 7 },
        ] {
            for max_iterations in [0, 30] {
                options.push(BpOsdOptions {
                    max_iterations,
                    bp_method,
                    osd_method,
                });
            }
        }
    }
    options
}

fn decode(decoder: &BpOsdDecoder, scratch: &mut BpOsdScratch, syndrome: u64) -> (u32, f64) {
    let mut out = [0u64; 1];
    let weight = decoder
        .solve_shot(&[syndrome], &mut out, scratch)
        .unwrap_or_else(|_| panic!("syndrome {syndrome:b} is in the column space"));
    (out[0] as u32, weight)
}

#[test]
fn bch_code_has_distance_five_and_full_rank() {
    let checks = bch_checks();
    let lightest = (1u32..1 << N)
        .filter(|&error| syndrome_of(&checks, error) == 0)
        .map(u32::count_ones)
        .min();
    assert_eq!(lightest, Some(5));
    let decoder = bch_decoder(&[0.05; N], BpOsdOptions::default());
    assert_eq!(decoder.rank, CHECKS);
}

#[test]
fn bposd_recovers_every_weight_one_and_two_error() {
    let checks = bch_checks();
    // OSD-0 on uniform priors has no reliability order to work from, so it
    // needs belief propagation; every sweep covers all weight-2 patterns.
    for options in all_options()
        .into_iter()
        .filter(|o| o.max_iterations > 0 || o.osd_method != OsdMethod::Zero)
    {
        let decoder = bch_decoder(&[0.05; N], options);
        let mut scratch = decoder.scratch();
        for a in 0..N {
            for b in a..N {
                let error = (1u32 << a) | (1u32 << b);
                let (decoded, _) = decode(&decoder, &mut scratch, syndrome_of(&checks, error));
                assert_eq!(decoded, error, "{options:?}: error {error:015b}");
            }
        }
    }
}

#[test]
fn exhaustive_osd_equals_brute_force_maximum_likelihood() {
    let checks = bch_checks();
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for _ in 0..8 {
        let priors: Vec<f64> = (0..N).map(|_| rng.random_range(0.01..0.3)).collect();
        let weight_of = |error: u32| -> f64 {
            (0..N)
                .filter(|&bit| error >> bit & 1 == 1)
                .map(|bit| ((1.0 - priors[bit]) / priors[bit]).ln())
                .sum()
        };
        let mut best = vec![f64::INFINITY; 1 << CHECKS];
        for error in 0u32..1 << N {
            let syndrome = syndrome_of(&checks, error) as usize;
            best[syndrome] = best[syndrome].min(weight_of(error));
        }
        for bp_method in [BpMethod::ProductSum, BpMethod::MinSum { scaling: 0.625 }] {
            let exhaustive = bch_decoder(
                &priors,
                BpOsdOptions {
                    max_iterations: 30,
                    bp_method,
                    osd_method: OsdMethod::Exhaustive { order: N - CHECKS },
                },
            );
            let sweep = bch_decoder(
                &priors,
                BpOsdOptions {
                    max_iterations: 30,
                    bp_method,
                    osd_method: OsdMethod::CombinationSweep { order: 7 },
                },
            );
            let osd0 = bch_decoder(
                &priors,
                BpOsdOptions {
                    max_iterations: 30,
                    bp_method,
                    osd_method: OsdMethod::Zero,
                },
            );
            let mut scratch = exhaustive.scratch();
            for (syndrome, &optimum) in best.iter().enumerate() {
                let syndrome = syndrome as u64;
                let (error, weight) = decode(&exhaustive, &mut scratch, syndrome);
                assert_eq!(syndrome_of(&checks, error), syndrome);
                // A converged BP decision skips OSD and may be heavier than the optimum.
                if !converges(&exhaustive, &mut scratch, syndrome) {
                    assert!(
                        (weight - optimum).abs() < 1e-9,
                        "syndrome {syndrome:b}: {weight} vs ML {optimum}"
                    );
                }
                let (sweep_error, sweep_weight) = decode(&sweep, &mut scratch, syndrome);
                let (_, zero_weight) = decode(&osd0, &mut scratch, syndrome);
                assert_eq!(syndrome_of(&checks, sweep_error), syndrome);
                assert!(sweep_weight >= optimum - 1e-9);
                assert!(sweep_weight <= zero_weight + 1e-9);
            }
        }
    }
}

fn converges(decoder: &BpOsdDecoder, scratch: &mut BpOsdScratch, syndrome: u64) -> bool {
    for (d, bit) in scratch.syndrome.iter_mut().enumerate() {
        *bit = (syndrome >> d) as u8 & 1;
    }
    decoder.belief_propagation(&decoder.prior, &decoder.prior_f32, scratch)
}

#[test]
fn bposd_rejects_syndromes_outside_the_column_space() {
    // Two checks over one column: only the all-zero and all-one syndromes exist.
    let detectors = [0usize, 1];
    let columns: Vec<(&[usize], f64, &[usize])> = vec![(&detectors, 0.1, &[])];
    let decoder = BpOsdDecoder::from_columns(2, 0, &columns, BpOsdOptions::default());
    let mut scratch = decoder.scratch();
    assert!(decoder.solve_shot(&[0b11], &mut [], &mut scratch).is_ok());
    assert!(decoder.solve_shot(&[0b01], &mut [], &mut scratch).is_err());

    let lsd = decoder.with_localized_statistics(true);
    assert!(lsd.localized_statistics());
    assert!(lsd.solve_shot(&[0b11], &mut [], &mut scratch).is_ok());
    assert!(lsd.solve_shot(&[0b01], &mut [], &mut scratch).is_err());
    let batch = PackedShots::from_shot_major(vec![0b11, 0b00, 0b01, 0b11], 4, 2);
    let err = lsd.decode_packed(&batch).unwrap_err();
    assert!(
        err.to_string().contains("shot 2"),
        "expected first failing shot index 2, got: {err}"
    );
}

#[test]
fn elimination_expands_each_column_over_the_first_independent_ones() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let options = BpOsdOptions {
        osd_method: OsdMethod::CombinationSweep { order: 0 },
        ..BpOsdOptions::default()
    };
    for _ in 0..200 {
        let rows = rng.random_range(1..=128usize);
        let count = rng.random_range(1..=200usize);
        // Rows past `independent` repeat earlier ones, so the matrix loses rank.
        let independent = rng.random_range(1..=rows);
        let detectors: Vec<Vec<usize>> = (0..count)
            .map(|_| {
                let picks: Vec<usize> = (0..rng.random_range(1..=4))
                    .map(|_| rng.random_range(0..independent))
                    .collect();
                (0..rows)
                    .filter(|row| picks.contains(&(row % independent)))
                    .collect()
            })
            .collect();
        let columns: Vec<(&[usize], f64, &[usize])> = detectors
            .iter()
            .map(|d| (d.as_slice(), 0.1, &[][..]))
            .collect();
        let decoder = BpOsdDecoder::from_columns(rows, 0, &columns, options);
        let mut s = decoder.scratch();
        for (position, column) in s.order.iter_mut().enumerate() {
            *column = position as u32;
        }
        for position in (1..count).rev() {
            s.order.swap(position, rng.random_range(0..=position));
        }
        let mask = |s: &BpOsdScratch, position: usize| {
            detectors[s.order[position] as usize]
                .iter()
                .fold(0u128, |acc, &row| acc | 1 << row)
        };

        let mut basis: Vec<u128> = Vec::new();
        let mut pivots = Vec::new();
        for position in 0..count {
            let reduced = basis.iter().fold(mask(&s, position), |v, &b| v.min(v ^ b));
            if reduced != 0 {
                basis.push(reduced);
                basis.sort_unstable_by(|a, b| b.cmp(a));
                pivots.push(position as u32);
            }
        }
        assert_eq!(decoder.rank, pivots.len());

        let syndrome = (0..count)
            .filter(|_| rng.random::<bool>())
            .fold(0u128, |acc, position| acc ^ mask(&s, position));
        for (row, bit) in s.syndrome.iter_mut().enumerate() {
            *bit = (syndrome >> row) as u8 & 1;
        }
        s.use_all_rows();
        decoder
            .ordered_statistics(&decoder.prior, &mut s, count, decoder.rank)
            .unwrap();
        assert_eq!(&s.pivot_position[..pivots.len()], pivots.as_slice());
        let expand = |bits: &[u64]| {
            (0..pivots.len())
                .filter(|r| bits[r / 64] >> (r % 64) & 1 == 1)
                .fold(0u128, |acc, r| acc ^ mask(&s, pivots[r] as usize))
        };
        assert_eq!(expand(&s.base), syndrome);
        let rank_words = pivots.len().div_ceil(64);
        for (f, &position) in s.free.iter().enumerate() {
            let bits = &s.columns[f * rank_words..][..rank_words];
            assert_eq!(expand(bits), mask(&s, position as usize));
        }
    }
}

#[test]
fn bplsd_recovers_every_weight_one_and_two_error() {
    let checks = bch_checks();
    for osd_method in [
        OsdMethod::Zero,
        OsdMethod::CombinationSweep { order: 7 },
        OsdMethod::Exhaustive { order: 7 },
    ] {
        let decoder = bch_decoder(
            &[0.05; N],
            BpOsdOptions {
                max_iterations: 30,
                bp_method: BpMethod::MinSum { scaling: 0.625 },
                osd_method,
            },
        )
        .with_localized_statistics(true);
        let mut scratch = decoder.scratch();
        for a in 0..N {
            for b in a..N {
                let error = (1u32 << a) | (1u32 << b);
                let (decoded, _) = decode(&decoder, &mut scratch, syndrome_of(&checks, error));
                assert_eq!(decoded, error, "LSD {osd_method:?}: error {error:015b}");
            }
        }
    }
}

#[test]
fn layered_batch_is_bit_identical_to_scalar_solve_shot() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let priors: Vec<f64> = (0..N).map(|_| rng.random_range(0.01..0.25)).collect();
    let shots: Vec<u64> = (0u64..1 << CHECKS).collect();
    let shot_major = PackedShots::from_shot_major(shots.clone(), shots.len(), CHECKS);
    let meas_major = shot_major.to_meas_major();

    for lsd in [false, true] {
        for max_iterations in [0usize, 1, 5, 30] {
            let decoder = bch_decoder(
                &priors,
                BpOsdOptions {
                    max_iterations,
                    bp_method: BpMethod::MinSum { scaling: 0.625 },
                    osd_method: OsdMethod::CombinationSweep { order: 7 },
                },
            )
            .with_localized_statistics(lsd);
            let mut scratch = decoder.scratch();
            let mut expected = vec![0u64; shots.len()];
            for (i, &syn) in shots.iter().enumerate() {
                decoder
                    .solve_shot(&[syn], &mut expected[i..i + 1], &mut scratch)
                    .unwrap();
            }
            let got_sm = decoder.decode_packed(&shot_major).unwrap();
            let got_mm = decoder.decode_packed(&meas_major).unwrap();
            assert_eq!(
                got_sm.raw_data(),
                expected.as_slice(),
                "ShotMajor batch mismatch (lsd={lsd}, max_iter={max_iterations})"
            );
            assert_eq!(
                got_mm.raw_data(),
                expected.as_slice(),
                "MeasMajor batch mismatch (lsd={lsd}, max_iter={max_iterations})"
            );
        }
    }
}

type DemColumn = (Vec<usize>, f64, Vec<usize>);

/// Multi-round phenomenological Bivariate Bicycle qLDPC check matrix:
/// `H_X = [A | B]` over `F_2[x, y] / (x^l - 1, y^m - 1)` repeated for `rounds`.
fn bb_qldpc_columns(
    l: usize,
    m: usize,
    a_terms: [(usize, usize); 3],
    b_terms: [(usize, usize); 3],
    rounds: usize,
    p: f64,
) -> (usize, Vec<DemColumn>) {
    let block = l * m;
    let num_detectors = rounds * block;
    let mut columns = Vec::new();
    let shift = |row: usize, dx: usize, dy: usize| -> usize {
        let rx = row / m;
        let ry = row % m;
        ((rx + dx) % l) * m + ((ry + dy) % m)
    };
    for r in 0..rounds {
        for side in 0..2 {
            let terms = if side == 0 { a_terms } else { b_terms };
            for q in 0..block {
                let mut dets = Vec::with_capacity(3);
                for (dx, dy) in terms {
                    let check = shift(q, (l - dx % l) % l, (m - dy % m) % m);
                    dets.push(r * block + check);
                }
                dets.sort_unstable();
                columns.push((dets, p, vec![side * block + q]));
            }
        }
        if r + 1 < rounds {
            for c in 0..block {
                columns.push((vec![r * block + c, (r + 1) * block + c], p, Vec::new()));
            }
        }
    }
    (num_detectors, columns)
}

#[test]
fn bplsd_solves_bivariate_bicycle_qldpc_consistently() {
    // [[72, 12, 6]] gross family BB code over 4 rounds (288 detectors, 864 columns).
    let (num_detectors, raw_cols) = bb_qldpc_columns(
        6,
        6,
        [(3, 0), (0, 1), (0, 2)],
        [(0, 3), (1, 0), (2, 0)],
        4,
        0.025,
    );
    let cols: Vec<(&[usize], f64, &[usize])> = raw_cols
        .iter()
        .map(|(d, p, o)| (d.as_slice(), *p, o.as_slice()))
        .collect();
    let num_obs = 72;
    let osd = BpOsdDecoder::from_columns(num_detectors, num_obs, &cols, BpOsdOptions::default());
    let lsd = osd.clone().with_localized_statistics(true);

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let num_shots = 128;
    let m_words = num_detectors.div_ceil(64);
    let mut syn_data = vec![0u64; num_shots * m_words];
    for shot in 0..num_shots {
        for (dets, p, _) in &raw_cols {
            if rng.random::<f64>() < *p {
                for &d in dets {
                    syn_data[shot * m_words + d / 64] ^= 1u64 << (d % 64);
                }
            }
        }
    }
    let packed = PackedShots::from_shot_major(syn_data, num_shots, num_detectors);
    let out_osd = osd.decode_packed(&packed).unwrap();
    let out_lsd = lsd.decode_packed(&packed).unwrap();
    let out_lsd_mm = lsd.decode_packed(&packed.to_meas_major()).unwrap();
    assert_eq!(out_lsd.raw_data(), out_lsd_mm.raw_data());

    // Every single shot decoded by both OSD and LSD must reproduce its syndrome.
    let mut s_osd = osd.scratch();
    let mut s_lsd = lsd.scratch();
    let obs_words = num_obs.div_ceil(64);
    let mut dummy = vec![0u64; obs_words];
    for shot in 0..num_shots {
        let row = packed.shot_words(shot);
        dummy.fill(0);
        osd.solve_shot(row, &mut dummy, &mut s_osd).unwrap();
        assert!(
            osd.satisfies_syndrome(&s_osd),
            "OSD failed syndrome on shot {shot}"
        );
        assert_eq!(dummy.as_slice(), out_osd.shot_words(shot));

        dummy.fill(0);
        lsd.solve_shot(row, &mut dummy, &mut s_lsd).unwrap();
        assert!(
            lsd.satisfies_syndrome(&s_lsd),
            "LSD failed syndrome on shot {shot}"
        );
        assert_eq!(dummy.as_slice(), out_lsd.shot_words(shot));
    }
}

#[test]
fn min_sum_degree_one_detector_stays_finite_across_all_kernels() {
    // Chain of 3 columns with degree-1 endpoints D0 and D3 so multi-iteration BP
    // must propagate unit constraints without producing Inf - Inf = NaN.
    let mut dem_text = String::from(
        "error(0.05) D0 D1 L0\n\
         error(0.05) D1 D2\n\
         error(0.05) D2 D3\n",
    );
    let small_dem = DetectorErrorModel::from_text(&dem_text).unwrap();
    let opts = BpOsdOptions {
        max_iterations: 30,
        bp_method: BpMethod::MinSum { scaling: 0.625 },
        osd_method: OsdMethod::Zero,
    };
    let small = BpOsdDecoder::with_options(&small_dem, opts).unwrap();

    // Flooding f64 kernel: syndrome D0=1, D3=1 requires all 3 columns flipped (L0=1).
    let mut scratch = small.scratch();
    scratch.syndrome.copy_from_slice(&[1, 0, 0, 1]);
    let converged_f64 = small.belief_propagation_flooding_f64(&small.prior, &mut scratch);
    assert!(converged_f64);
    assert!(
        scratch.posterior.iter().all(|v| v.is_finite()),
        "flooding f64 posteriors must stay finite: {:?}",
        scratch.posterior
    );
    assert_eq!(scratch.solution, vec![1, 1, 1]);

    // Pad DEM past MIN_NNZ_FOR_LAYERED_BP with disjoint degree-1 / degree-2 chains
    // so layered f32 (single-shot scalar and 8-shot AVX2 batch) kernels run.
    for block in 1..100 {
        let base = block * 4;
        dem_text.push_str(&format!(
            "error(0.05) D{base} D{}\n\
             error(0.05) D{} D{}\n\
             error(0.05) D{} D{}\n",
            base + 1,
            base + 1,
            base + 2,
            base + 2,
            base + 3,
        ));
    }
    let large_dem = DetectorErrorModel::from_text(&dem_text).unwrap();
    let large = BpOsdDecoder::with_options(&large_dem, opts).unwrap();
    assert!(large.use_layered_min_sum());

    // Layered f32 single-shot scalar kernel on the degree-1 chain.
    let mut large_scratch = large.scratch();
    large_scratch.syndrome.fill(0);
    large_scratch.syndrome[0] = 1;
    large_scratch.syndrome[3] = 1;
    let converged_f32 =
        large.belief_propagation_layered_f32(&large.prior_f32, &mut large_scratch, 0.625);
    assert!(converged_f32);
    assert!(
        large_scratch.posterior.iter().all(|v| v.is_finite())
            && large_scratch.posterior_f32.iter().all(|v| v.is_finite()),
        "layered f32 posteriors must stay finite"
    );
    assert_eq!(&large_scratch.solution[..3], &[1, 1, 1]);

    let m_words = large.num_detectors().div_ceil(64);
    let num_shots = 8;
    let mut det_data = vec![0u64; num_shots * m_words];
    let mut expected_l0 = Vec::with_capacity(num_shots);
    for shot in 0..num_shots {
        let row = &mut det_data[shot * m_words..(shot + 1) * m_words];
        if shot % 2 == 0 {
            // D0=1, D3=1 -> all 3 columns flip -> L0=1
            row[0] |= (1u64 << 0) | (1u64 << 3);
            expected_l0.push(1u64);
        } else {
            // D1=1, D3=1 -> columns 1 and 2 flip -> L0=0
            row[0] |= (1u64 << 1) | (1u64 << 3);
            expected_l0.push(0u64);
        }
    }
    let shots = PackedShots::from_shot_major(det_data, num_shots, large.num_detectors());
    let pred = large.decode_packed(&shots).unwrap();
    for (shot, &exp) in expected_l0.iter().enumerate() {
        assert_eq!(pred.shot_words(shot)[0] & 1, exp, "shot {shot} mismatch");
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let mut simd = scratch::BpOsdSimdScratch::new(&large);
        simd.syndrome_mask.fill(0);
        for shot in 0..num_shots {
            let bit = 1u8 << shot;
            if shot % 2 == 0 {
                simd.syndrome_mask[0] |= bit;
                simd.syndrome_mask[3] |= bit;
            } else {
                simd.syndrome_mask[1] |= bit;
                simd.syndrome_mask[3] |= bit;
            }
        }
        // SAFETY: AVX2 detected above.
        let converged = unsafe {
            large.belief_propagation_layered_f32_avx2_x8::<false>(0.625, num_shots, &mut simd, None)
        };
        assert_eq!(converged, 0xFF);
        assert!(
            simd.saved_posterior.iter().all(|v| v.is_finite()),
            "AVX2 layered f32 posteriors must stay finite"
        );
    }
}

#[test]
fn relay_bp_boosts_qldpc_convergence_and_matches_scalar_avx2() {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    // 144-qubit Bivariate Bicycle Z-check matrix (l=12, m=6, weight 6) over 6 rounds.
    let l = 12usize;
    let m = 6usize;
    let n_half = l * m;
    let rounds = 6usize;
    let p = 0.025f64;
    let a_shifts = [(3usize, 0usize), (0, 1), (0, 2)];
    let b_shifts = [(0usize, 3usize), (1, 0), (2, 0)];
    let idx = |x: usize, y: usize| (x % l) * m + (y % m);

    let mut h_data: Vec<Vec<usize>> = vec![Vec::new(); 2 * n_half];
    for cx in 0..l {
        for cy in 0..m {
            let c = idx(cx, cy);
            for &(sx, sy) in &a_shifts {
                let q = idx(cx + sx, cy + sy);
                h_data[q].push(c);
            }
            for &(sx, sy) in &b_shifts {
                let q = n_half + idx(cx + sx, cy + sy);
                h_data[q].push(c);
            }
        }
    }

    let mut dem_text = String::new();
    for r in 0..rounds {
        let base = r * n_half;
        for (q, checks) in h_data.iter().enumerate() {
            dem_text.push_str(&format!("error({p})"));
            for &c in checks {
                dem_text.push_str(&format!(" D{}", base + c));
            }
            if q % 12 == 0 {
                dem_text.push_str(" L0");
            }
            dem_text.push('\n');
        }
        if r + 1 < rounds {
            for c in 0..n_half {
                dem_text.push_str(&format!(
                    "error({p}) D{} D{}\n",
                    base + c,
                    (r + 1) * n_half + c
                ));
            }
        }
    }
    let model = DetectorErrorModel::from_text(&dem_text).unwrap();
    let base_dec = BpOsdDecoder::from_model(&model)
        .unwrap()
        .with_localized_statistics(true);
    let relay_dec = base_dec.clone().with_relay_legs(8);
    assert_eq!(base_dec.relay_legs(), 0);
    assert_eq!(relay_dec.relay_legs(), 8);
    assert!(relay_dec.use_layered_min_sum());

    let num_shots = 64usize;
    let m_words = model.num_detectors().div_ceil(64);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut det_data = vec![0u64; num_shots * m_words];
    for shot in 0..num_shots {
        let row = &mut det_data[shot * m_words..(shot + 1) * m_words];
        for mech in model.mechanisms() {
            if rng.random::<f64>() < mech.probability() {
                for &d in mech.detectors() {
                    row[d / 64] ^= 1u64 << (d % 64);
                }
            }
        }
    }
    let shots = PackedShots::from_shot_major(det_data.clone(), num_shots, model.num_detectors());

    let mut base_conv = 0usize;
    let mut relay_conv = 0usize;
    let mut base_scratch = base_dec.scratch();
    let mut relay_scratch = relay_dec.scratch();
    let mut scalar_conv_bits = vec![false; num_shots];
    for shot in 0..num_shots {
        let row = &det_data[shot * m_words..(shot + 1) * m_words];
        for d in 0..model.num_detectors() {
            let bit = u8::from((row[d / 64] >> (d % 64)) & 1 != 0);
            base_scratch.syndrome[d] = bit;
            relay_scratch.syndrome[d] = bit;
        }
        if base_dec.belief_propagation_layered_f32(&base_dec.prior_f32, &mut base_scratch, 0.625) {
            base_conv += 1;
        }
        let conv = relay_dec.belief_propagation_layered_f32(
            &relay_dec.prior_f32,
            &mut relay_scratch,
            0.625,
        );
        if conv {
            relay_conv += 1;
            assert!(relay_dec.satisfies_syndrome(&relay_scratch));
        }
        scalar_conv_bits[shot] = conv;
    }
    assert!(
        relay_conv > base_conv && relay_conv >= (num_shots * 9) / 10,
        "Relay-BP must lift qLDPC convergence: base={base_conv}/{num_shots}, relay={relay_conv}/{num_shots}"
    );

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let mut simd = scratch::BpOsdSimdScratch::new(&relay_dec);
        for chunk in 0..(num_shots / 8) {
            simd.syndrome_mask.fill(0);
            for lane in 0..8 {
                let shot = chunk * 8 + lane;
                let row = &det_data[shot * m_words..(shot + 1) * m_words];
                for d in 0..model.num_detectors() {
                    if ((row[d / 64] >> (d % 64)) & 1) != 0 {
                        simd.syndrome_mask[d] |= 1u8 << lane;
                    }
                }
            }
            // SAFETY: AVX2 detected above.
            let conv_mask = unsafe {
                relay_dec.belief_propagation_layered_f32_avx2_x8::<false>(0.625, 8, &mut simd, None)
            };
            for lane in 0..8 {
                let shot = chunk * 8 + lane;
                let avx_conv = (conv_mask & (1u8 << lane)) != 0;
                assert_eq!(
                    avx_conv, scalar_conv_bits[shot],
                    "AVX2/scalar Relay-BP convergence mismatch on shot {shot}"
                );
            }
        }
    }

    let decoded = relay_dec.decode_packed(&shots).unwrap();
    assert_eq!(decoded.num_shots(), num_shots);

    // ProductSum flooding f64 path with Relay-BP enabled.
    let small_dem = DetectorErrorModel::from_text(
        "error(0.05) D0 D1 L0\nerror(0.05) D1 D2\nerror(0.05) D0 D2\n",
    )
    .unwrap();
    let flood_opts = BpOsdOptions {
        max_iterations: 10,
        bp_method: BpMethod::ProductSum,
        osd_method: OsdMethod::Zero,
    };
    let flood_dec = BpOsdDecoder::with_options(&small_dem, flood_opts)
        .unwrap()
        .with_relay_legs(4);
    let mut s = flood_dec.scratch();
    s.syndrome.copy_from_slice(&[1, 1, 0]);
    let conv = flood_dec.belief_propagation_flooding_f64(&flood_dec.prior, &mut s);
    assert!(conv);
    assert!(s.posterior.iter().all(|v| v.is_finite()));
}
