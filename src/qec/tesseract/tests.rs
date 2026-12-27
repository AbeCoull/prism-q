use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::qec::{
    BpMethod, BpOsdDecoder, BpOsdOptions, DetectorErrorModel, OsdMethod, QecBasis, QecCircuitNoise,
    QecOptions, QecProgram, SplittingOptions, run_qec_program,
};
use crate::sim::compiled::PackedShots;

/// Build a random hypergraph DEM with `num_dets` detectors and `num_mechs`
/// mechanisms of weight 2..=4, each flipping its own observable so the decoded
/// error subset can be verified directly.
fn random_hypergraph_dem(
    num_dets: usize,
    num_mechs: usize,
    seed: u64,
) -> (DetectorErrorModel, Vec<(Vec<usize>, f64)>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut text = String::new();
    let mut mechs = Vec::with_capacity(num_mechs);
    let mut seen = std::collections::HashSet::new();
    while mechs.len() < num_mechs {
        let w = rng.random_range(2..=4usize).min(num_dets);
        let mut dets = Vec::with_capacity(w);
        while dets.len() < w {
            let d = rng.random_range(0..num_dets);
            if !dets.contains(&d) {
                dets.push(d);
            }
        }
        dets.sort_unstable();
        if !seen.insert(dets.clone()) {
            continue;
        }
        let p = rng.random_range(0.01..0.15);
        let idx = mechs.len();
        text.push_str(&format!("error({p:?})"));
        for &d in &dets {
            text.push_str(&format!(" D{d}"));
        }
        text.push_str(&format!(" L{idx}\n"));
        mechs.push((dets, p));
    }
    for d in 0..num_dets {
        text.push_str(&format!("detector D{d}\n"));
    }
    (DetectorErrorModel::from_text(&text).unwrap(), mechs)
}

#[test]
fn exact_matches_brute_force_and_exhaustive_osd_on_random_hypergraph() {
    let num_dets = 10;
    let num_mechs = 14;
    let (model, mechs) = random_hypergraph_dem(num_dets, num_mechs, 42);
    let weights: Vec<f64> = mechs.iter().map(|(_, p)| ((1.0 - p) / p).ln()).collect();
    let masks: Vec<u64> = mechs
        .iter()
        .map(|(dets, _)| dets.iter().fold(0u64, |acc, &d| acc | (1u64 << d)))
        .collect();

    // Brute-force optimal weight over all 2^14 subsets.
    let mut best_weight = vec![f64::INFINITY; 1 << num_dets];
    for subset in 0u32..(1u32 << num_mechs) {
        let mut syn = 0u64;
        let mut w = 0.0;
        for m in 0..num_mechs {
            if (subset >> m) & 1 != 0 {
                syn ^= masks[m];
                w += weights[m];
            }
        }
        if w < best_weight[syn as usize] {
            best_weight[syn as usize] = w;
        }
    }

    let tesseract = TesseractDecoder::with_options(&model, TesseractOptions::exact()).unwrap();
    let exhaustive = BpOsdDecoder::with_options(
        &model,
        BpOsdOptions {
            max_iterations: 0,
            bp_method: BpMethod::MinSum { scaling: 0.625 },
            osd_method: OsdMethod::Exhaustive { order: num_mechs },
        },
    )
    .unwrap();

    let mut scratch = tesseract.scratch();
    let mut tested = 0usize;
    let mut max_diff = 0.0f64;
    for (syn, &opt_w) in best_weight.iter().enumerate() {
        if !opt_w.is_finite() {
            continue;
        }
        tested += 1;
        let mut out = [0u64; 1];
        let stats = tesseract
            .solve_shot_internal(&[syn as u64], &mut out, &mut scratch)
            .unwrap();
        assert!(!stats.low_confidence);
        assert!(!stats.used_fallback);

        // Verify the decoded error subset reproduces the exact syndrome and weight.
        let mut actual_syn = 0u64;
        let mut actual_w = 0.0;
        for m in 0..num_mechs {
            if (out[0] >> m) & 1 != 0 {
                actual_syn ^= masks[m];
                actual_w += weights[m];
            }
        }
        assert_eq!(actual_syn, syn as u64, "syndrome mismatch on {syn:#x}");
        let diff = (stats.total_weight - opt_w).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff < 1e-12,
            "syndrome {syn:#x}: tesseract {} vs brute-force {opt_w} (diff {diff})",
            stats.total_weight
        );
        assert!((actual_w - opt_w).abs() < 1e-12);

        // Cross-check weight against exhaustive OSD (max_iterations=0 runs pure OSD).
        let packed = PackedShots::from_shot_major(vec![syn as u64], 1, num_dets);
        let osd_out = exhaustive.decode_packed(&packed).unwrap();
        let osd_bits = osd_out.shot_words(0)[0];
        let mut osd_w = 0.0;
        for (m, &w) in weights.iter().enumerate() {
            if (osd_bits >> m) & 1 != 0 {
                osd_w += w;
            }
        }
        assert!(
            (stats.total_weight - osd_w).abs() < 1e-12,
            "syndrome {syn:#x}: tesseract {} vs exhaustive OSD {osd_w}",
            stats.total_weight
        );
    }
    assert!(tested >= 100);
    assert!(max_diff < 1e-12);
}

#[test]
fn color_code_d3_and_d5_decode_accurately() {
    for (distance, shots, p) in [(3, 512, 0.005), (5, 256, 0.002)] {
        let mut program = QecProgram::color_memory(
            distance,
            distance,
            QecBasis::Z,
            &QecCircuitNoise::uniform(p),
        )
        .unwrap();
        program.set_options(QecOptions {
            shots,
            seed: 42,
            keep_measurements: false,
            ..QecOptions::default()
        });
        let model = program.detector_error_model().unwrap();
        let sample = run_qec_program(&program).unwrap();

        let tesseract = TesseractDecoder::from_model(&model).unwrap();
        let report = tesseract.decode_batch_detailed(&sample.detectors).unwrap();
        assert_eq!(report.low_confidence_count, 0);
        assert_eq!(report.fallback_count, 0);

        let tess_ler = tesseract
            .logical_error_rate(&sample.detectors, &sample.observables)
            .unwrap();
        let bposd = BpOsdDecoder::from_model(&model).unwrap();
        let bp_ler = bposd
            .logical_error_rate(&sample.detectors, &sample.observables)
            .unwrap();
        assert!(
            tess_ler <= bp_ler + 0.02,
            "color d={distance}: tesseract LER {tess_ler} exceeded bp+osd {bp_ler}"
        );
        assert!(
            tess_ler < 0.08,
            "color d={distance}: LER {tess_ler} too high"
        );
    }
}

#[test]
fn correlated_surface_code_d3_and_d5_decode_raw_hypergraph() {
    for (distance, shots, p) in [(3, 512, 0.003), (5, 256, 0.002)] {
        let mut program = QecProgram::surface_memory(
            distance,
            distance,
            QecBasis::Z,
            &QecCircuitNoise::uniform(p),
        )
        .unwrap();
        program.set_options(QecOptions {
            shots,
            seed: 42,
            keep_measurements: false,
            ..QecOptions::default()
        });
        let raw_model = program.detector_error_model().unwrap();
        assert!(
            raw_model
                .mechanisms()
                .iter()
                .any(|m| m.detectors().len() > 2),
            "raw surface code DEM should contain hyperedges"
        );
        let sample = run_qec_program(&program).unwrap();
        let decoder = TesseractDecoder::from_model(&raw_model).unwrap();
        let report = decoder.decode_batch_detailed(&sample.detectors).unwrap();
        assert_eq!(report.low_confidence_count, 0);
        let ler = decoder
            .logical_error_rate(&sample.detectors, &sample.observables)
            .unwrap();
        assert!(ler < 0.05, "surface d={distance}: LER {ler} too high");
    }
}

/// Multi-round phenomenological Bivariate Bicycle `[[72, 12, 6]]` DEM.
fn bb72_model_and_shots(rounds: usize, p: f64, shots: usize) -> (DetectorErrorModel, PackedShots) {
    let (l, m) = (6usize, 6usize);
    let block = l * m;
    let num_detectors = rounds * block;
    let a_terms = [(3, 0), (0, 1), (0, 2)];
    let b_terms = [(0, 3), (1, 0), (2, 0)];
    let shift = |row: usize, dx: usize, dy: usize| -> usize {
        let rx = row / m;
        let ry = row % m;
        ((rx + dx) % l) * m + ((ry + dy) % m)
    };
    let mut text = String::new();
    let mut columns: Vec<Vec<usize>> = Vec::new();
    for r in 0..rounds {
        for side in 0..2 {
            let terms = if side == 0 { a_terms } else { b_terms };
            for q in 0..block {
                let mut dets = Vec::with_capacity(3);
                for (dx, dy) in terms {
                    dets.push(r * block + shift(q, (l - dx % l) % l, (m - dy % m) % m));
                }
                dets.sort_unstable();
                text.push_str(&format!("error({p})"));
                for &d in &dets {
                    text.push_str(&format!(" D{d}"));
                }
                if side == 0 && q < 12 {
                    text.push_str(&format!(" L{q}"));
                }
                text.push('\n');
                columns.push(dets);
            }
        }
        if r + 1 < rounds {
            for c in 0..block {
                let d0 = r * block + c;
                let d1 = (r + 1) * block + c;
                text.push_str(&format!("error({p}) D{d0} D{d1}\n"));
                columns.push(vec![d0, d1]);
            }
        }
    }
    let model = DetectorErrorModel::from_text(&text).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let m_words = num_detectors.div_ceil(64);
    let mut data = vec![0u64; shots * m_words];
    for shot in 0..shots {
        for dets in &columns {
            if rng.random::<f64>() < p {
                for &d in dets {
                    data[shot * m_words + d / 64] ^= 1u64 << (d % 64);
                }
            }
        }
    }
    let detectors = PackedShots::from_shot_major(data, shots, num_detectors);
    (model, detectors)
}

#[test]
fn bivariate_bicycle_qldpc_decodes_cleanly() {
    let (model, detectors) = bb72_model_and_shots(3, 0.002, 128);
    let decoder = TesseractDecoder::with_options(
        &model,
        TesseractOptions::default()
            .with_fallback(TesseractFallback::BpLsd(BpOsdOptions::default())),
    )
    .unwrap();
    let report = decoder.decode_batch_detailed(&detectors).unwrap();
    assert_eq!(report.predictions.num_shots(), 128);
    assert_eq!(
        report.predictions.num_measurements(),
        model.num_observables()
    );
    assert_eq!(report.low_confidence_count, 0);
}

#[test]
fn pqlimit_triggers_low_confidence_and_bposd_bplsd_fallbacks() {
    let mut program =
        QecProgram::color_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.005)).unwrap();
    program.set_options(QecOptions {
        shots: 256,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let model = program.detector_error_model().unwrap();
    let sample = run_qec_program(&program).unwrap();

    // Very tight pqlimit guarantees multiple shots hit the node cap.
    let tight_none = TesseractOptions::default()
        .with_pqlimit(Some(8))
        .with_fallback(TesseractFallback::None);
    let dec_none = TesseractDecoder::with_options(&model, tight_none).unwrap();
    let report_none = dec_none.decode_batch_detailed(&sample.detectors).unwrap();
    assert!(
        report_none.low_confidence_count > 0,
        "expected tight pqlimit=8 to trigger low-confidence shots"
    );
    assert_eq!(report_none.fallback_count, 0);

    // BP+OSD fallback resolves every capped shot.
    let tight_bposd = tight_none.with_fallback(TesseractFallback::BpOsd(BpOsdOptions::default()));
    let dec_bposd = TesseractDecoder::with_options(&model, tight_bposd).unwrap();
    let report_bposd = dec_bposd.decode_batch_detailed(&sample.detectors).unwrap();
    assert_eq!(report_bposd.low_confidence_count, 0);
    assert_eq!(
        report_bposd.fallback_count,
        report_none.low_confidence_count
    );

    // BP+LSD fallback also resolves every capped shot.
    let tight_bplsd = tight_none.with_fallback(TesseractFallback::BpLsd(BpOsdOptions::default()));
    let dec_bplsd = TesseractDecoder::with_options(&model, tight_bplsd).unwrap();
    let report_bplsd = dec_bplsd.decode_batch_detailed(&sample.detectors).unwrap();
    assert_eq!(report_bplsd.low_confidence_count, 0);
    assert_eq!(
        report_bplsd.fallback_count,
        report_none.low_confidence_count
    );

    // Hybrid fallback must improve or match pure low-confidence LER.
    let ler_none = dec_none
        .logical_error_rate(&sample.detectors, &sample.observables)
        .unwrap();
    let ler_bposd = dec_bposd
        .logical_error_rate(&sample.detectors, &sample.observables)
        .unwrap();
    let ler_bplsd = dec_bplsd
        .logical_error_rate(&sample.detectors, &sample.observables)
        .unwrap();
    assert!(
        ler_bposd <= ler_none,
        "BP+OSD fallback LER {ler_bposd} exceeded pure low-conf {ler_none}"
    );
    assert!(
        ler_bplsd <= ler_none,
        "BP+LSD fallback LER {ler_bplsd} exceeded pure low-conf {ler_none}"
    );
}

#[test]
fn pqlimit_returns_the_lightest_solution_already_queued() {
    // From {D0, D1}, L0 solves alone at weight 6.9 and L1 with L2 at 3.9. The
    // cheap errors on D1, D2 and D3 keep other nodes ahead of both in the queue.
    let model = DetectorErrorModel::from_text(
        "error(0.001) D0 D1 L0\n\
         error(0.4) D0 D2 L1\n\
         error(0.03) D1 D2 L2\n\
         error(0.4) D2 D3 L3\n\
         error(0.4) D1 D4 L4\n\
         error(0.4) D3 D5 L5\n\
         error(0.001) D4 D5 L6\n",
    )
    .unwrap();
    let shots = PackedShots::from_shot_major(vec![0b11], 1, model.num_detectors());
    let decode = |options: TesseractOptions| {
        let decoder = TesseractDecoder::with_options(&model, options).unwrap();
        let report = decoder.decode_batch_detailed(&shots).unwrap();
        let flips: Vec<usize> = (0..model.num_observables())
            .filter(|&o| report.predictions.get_bit(0, o))
            .collect();
        (flips, report.low_confidence_count, report.fallback_count)
    };
    assert_eq!(decode(TesseractOptions::exact()), (vec![1, 2], 0, 0));

    for fallback in [
        TesseractFallback::None,
        TesseractFallback::BpOsd(BpOsdOptions::default()),
    ] {
        let limited = |limit| {
            decode(
                TesseractOptions::default()
                    .with_pqlimit(Some(limit))
                    .with_fallback(fallback),
            )
        };
        // Three nodes hold the root and its children, so only L0 is queued.
        assert_eq!(limited(3), (vec![0], 0, 0));
        // Five also hold the next expansion, which queues L1 with L2.
        assert_eq!(limited(5), (vec![1, 2], 0, 0));
        // Two stop before either solution is queued.
        let (_, low_confidence, fell_back) = limited(2);
        let expected = if fallback == TesseractFallback::None {
            (1, 0)
        } else {
            (0, 1)
        };
        assert_eq!((low_confidence, fell_back), expected);
    }
}

#[test]
fn parallel_batch_matches_serial_decode_shot_deterministically() {
    let mut program =
        QecProgram::color_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(0.01)).unwrap();
    program.set_options(QecOptions {
        shots: 200,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let model = program.detector_error_model().unwrap();
    let sample = run_qec_program(&program).unwrap();

    let decoder =
        TesseractDecoder::with_options(&model, TesseractOptions::default().with_num_det_orders(3))
            .unwrap();
    let shot_major = sample.detectors.to_shot_major();
    let meas_major = sample.detectors.to_meas_major();

    let packed_sm = decoder.decode_packed(&shot_major).unwrap();
    let packed_mm = decoder.decode_batch(&meas_major).unwrap();
    let detailed_sm = decoder.decode_batch_detailed(&shot_major).unwrap();
    let detailed_mm = decoder.decode_batch_detailed(&meas_major).unwrap();

    assert_eq!(packed_sm.raw_data(), packed_mm.raw_data());
    assert_eq!(
        detailed_sm.predictions.raw_data(),
        detailed_mm.predictions.raw_data()
    );
    assert_eq!(
        detailed_sm.low_confidence_count,
        detailed_mm.low_confidence_count
    );
    assert_eq!(detailed_sm.fallback_count, detailed_mm.fallback_count);
    assert_eq!(
        detailed_sm.total_node_expansions,
        detailed_mm.total_node_expansions
    );
    assert_eq!(detailed_sm.predictions.raw_data(), packed_sm.raw_data());

    let n_det = decoder.num_detectors();
    let n_obs = decoder.num_observables();
    for shot in 0..shot_major.num_shots() {
        let bits: Vec<bool> = (0..n_det).map(|d| shot_major.get_bit(shot, d)).collect();
        let single = decoder.decode_shot(&bits).unwrap();
        assert_eq!(single.len(), n_obs);
        for (o, &pred) in single.iter().enumerate() {
            assert_eq!(
                pred,
                packed_sm.get_bit(shot, o),
                "shot {shot} obs {o}: decode_shot disagreed with decode_packed"
            );
        }
    }
}

#[test]
fn estimate_splitting_integrates_with_tesseract() {
    let program =
        QecProgram::color_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(0.002)).unwrap();
    let model = program.detector_error_model().unwrap();
    let decoder = TesseractDecoder::with_options(
        &model,
        TesseractOptions::default()
            .with_det_beam(Some(5))
            .with_pqlimit(Some(5_000))
            .with_fallback(TesseractFallback::BpOsd(BpOsdOptions::default())),
    )
    .unwrap();
    let opts = SplittingOptions::default()
        .with_seed(42)
        .with_top_level_shots(1_000)
        .with_num_walkers(4)
        .with_burn_steps(200)
        .with_sample_steps(400)
        .with_thin(10);
    let est = decoder
        .estimate_logical_error_rate_splitting(&model, &opts)
        .unwrap();
    let est_repeat = decoder
        .estimate_logical_error_rate_splitting(&model, &opts)
        .unwrap();
    assert_eq!(est, est_repeat);
    assert!(est.logical_error_rate > 1e-5 && est.logical_error_rate < 5e-2);
    assert!(est.total_decoder_calls > 0);
    assert_eq!(est.levels.last().unwrap().scale, 1.0);
}

#[test]
fn options_beam_no_revisit_and_multi_order_behave_consistently() {
    let mut program =
        QecProgram::color_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(0.01)).unwrap();
    program.set_options(QecOptions {
        shots: 128,
        seed: 7,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let model = program.detector_error_model().unwrap();
    let sample = run_qec_program(&program).unwrap();

    for opts in [
        TesseractOptions::exact(),
        TesseractOptions::default().with_det_beam(Some(3)),
        TesseractOptions::default().with_no_revisit_dets(false),
        TesseractOptions::default()
            .with_det_beam(Some(3))
            .with_num_det_orders(4),
    ] {
        let decoder = TesseractDecoder::with_options(&model, opts).unwrap();
        assert_eq!(decoder.options(), opts);
        let report = decoder.decode_batch_detailed(&sample.detectors).unwrap();
        assert_eq!(report.predictions.num_shots(), 128);
        assert_eq!(report.low_confidence_count, 0);
    }
}

#[test]
fn edge_cases_empty_zero_detector_many_observables_and_errors() {
    // Zero-detector DEM with 2 observables.
    let zero_det = DetectorErrorModel::from_text("logical_observable L1\n").unwrap();
    let dec_zero = TesseractDecoder::from_model(&zero_det).unwrap();
    assert_eq!(dec_zero.num_detectors(), 0);
    assert_eq!(dec_zero.num_observables(), 2);
    assert_eq!(dec_zero.decode_shot(&[]).unwrap(), vec![false, false]);
    let empty_packed = PackedShots::from_shot_major(Vec::new(), 4, 0);
    let rep = dec_zero.decode_batch_detailed(&empty_packed).unwrap();
    assert_eq!(rep.predictions.num_shots(), 4);
    assert_eq!(rep.predictions.num_measurements(), 2);
    assert_eq!(rep.total_node_expansions, 0);

    // Zero-observable DEM with 2 detectors.
    let zero_obs = DetectorErrorModel::from_text("error(0.1) D0 D1\n").unwrap();
    let dec_no_obs = TesseractDecoder::from_model(&zero_obs).unwrap();
    assert_eq!(dec_no_obs.num_observables(), 0);
    assert!(dec_no_obs.decode_shot(&[true, true]).unwrap().is_empty());
    assert!(dec_no_obs.decode_shot(&[false, false]).unwrap().is_empty());
    // Impossible single-detector syndrome rejects cleanly.
    assert!(dec_no_obs.decode_shot(&[true, false]).is_err());

    // > 64 observables + duplicate mechanism collapse + p >= 0.5 clamped weight.
    let multi_obs = DetectorErrorModel::from_text(
        "error(0.05) D0 D1 L0 L70\n\
         error(0.6) D0 D1 L1 L65\n\
         error(0.1) D2 L71\n",
    )
    .unwrap();
    let dec_multi = TesseractDecoder::from_model(&multi_obs).unwrap();
    assert_eq!(dec_multi.num_observables(), 72);
    let pred = dec_multi.decode_shot(&[true, true, true]).unwrap();
    // Mechanism with p=0.6 dominates p=0.05 on (D0, D1), flipping L1 and L65; D2 flips L71.
    assert!(!pred[0]);
    assert!(pred[1]);
    assert!(pred[65]);
    assert!(!pred[70]);
    assert!(pred[71]);
    // Empty syndrome returns all false with 0 expansions.
    let all_zero = PackedShots::from_shot_major(vec![0u64; 3], 3, 3);
    let zero_rep = dec_multi.decode_batch_detailed(&all_zero).unwrap();
    assert_eq!(zero_rep.total_node_expansions, 0);
    assert_eq!(zero_rep.low_confidence_count, 0);

    // Validation errors.
    assert!(
        TesseractDecoder::with_options(
            &zero_obs,
            TesseractOptions::default().with_num_det_orders(0)
        )
        .is_err()
    );
    assert!(
        TesseractDecoder::with_options(
            &zero_obs,
            TesseractOptions::default().with_pqlimit(Some(0))
        )
        .is_err()
    );
    assert!(dec_no_obs.decode_shot(&[false]).is_err());
    let wrong_width = PackedShots::from_shot_major(vec![0u64], 1, 3);
    assert!(dec_no_obs.decode_packed(&wrong_width).is_err());
    assert!(dec_no_obs.decode_batch_detailed(&wrong_width).is_err());

    let bad_prob = DetectorErrorModel::from_text("error(1.0) D0\n").unwrap();
    assert!(TesseractDecoder::from_model(&bad_prob).is_err());

    // Disconnected detector with no incident mechanism.
    let isolated = DetectorErrorModel::from_text("error(0.1) D0\ndetector D1\n").unwrap();
    let dec_iso = TesseractDecoder::from_model(&isolated).unwrap();
    assert!(dec_iso.decode_shot(&[true, false]).is_ok());
    assert!(dec_iso.decode_shot(&[false, true]).is_err());
}
