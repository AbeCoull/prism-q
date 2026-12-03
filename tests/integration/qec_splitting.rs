//! Bravyi-Vargo multilevel splitting tests across MatchingDecoder,
//! UnionFindDecoder, and BpOsdDecoder: accuracy vs direct Monte Carlo,
//! rare-event convergence, determinism, wide observables, and validation.

use prism_q::{
    BpOsdDecoder, DetectorErrorModel, MatchingDecoder, PackedShots, QecBasis, QecCircuitNoise,
    QecProgram, SplittingOptions, UnionFindDecoder,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn direct_mc_dem(
    model: &DetectorErrorModel,
    decoder: &MatchingDecoder,
    shots: usize,
    seed: u64,
) -> (f64, f64) {
    let n_det = model.num_detectors();
    let n_obs = model.num_observables();
    let det_words = n_det.div_ceil(64);
    let obs_words = n_obs.div_ceil(64);
    let mut det_data = vec![0u64; shots * det_words];
    let mut obs_data = vec![0u64; shots * obs_words];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mechs: Vec<(f64, &[usize], &[usize])> = model
        .mechanisms()
        .iter()
        .filter(|m| m.probability() > 0.0)
        .map(|m| (m.probability(), m.detectors(), m.observables()))
        .collect();

    for shot in 0..shots {
        let det_row = &mut det_data[shot * det_words..(shot + 1) * det_words];
        let obs_row = &mut obs_data[shot * obs_words..(shot + 1) * obs_words];
        for &(p, dets, obs) in &mechs {
            if rng.random::<f64>() < p {
                for &d in dets {
                    det_row[d / 64] ^= 1u64 << (d % 64);
                }
                for &o in obs {
                    obs_row[o / 64] ^= 1u64 << (o % 64);
                }
            }
        }
    }
    let det_packed = PackedShots::from_shot_major(det_data, shots, n_det);
    let obs_packed = PackedShots::from_shot_major(obs_data, shots, n_obs);
    let rate = decoder
        .logical_error_rate(&det_packed, &obs_packed)
        .unwrap();
    let se = (rate * (1.0 - rate) / shots as f64).sqrt();
    (rate, se)
}

#[test]
fn splitting_matches_direct_mc_surface_d3() {
    let noise = QecCircuitNoise::uniform(0.0015);
    let prog = QecProgram::surface_memory(3, 3, QecBasis::Z, &noise).unwrap();
    let dem = prog
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let decoder = MatchingDecoder::from_model(&dem).unwrap();

    let (mc_rate, mc_se) = direct_mc_dem(&dem, &decoder, 100_000, 101);
    assert!(
        (5e-4..2e-2).contains(&mc_rate),
        "unexpected d=3 MC rate: {mc_rate}"
    );

    let options = SplittingOptions::default().with_seed(42);
    let est = decoder
        .estimate_logical_error_rate_splitting(&dem, &options)
        .unwrap();

    assert_eq!(est.levels.last().unwrap().scale, 1.0);
    assert!(est.standard_error > 0.0);
    let combined_se = (mc_se * mc_se + est.standard_error * est.standard_error).sqrt();
    let z = (est.logical_error_rate - mc_rate).abs() / combined_se;
    assert!(
        z <= 3.0,
        "d=3 splitting {:.6e} (se {:.2e}) disagreed with MC {:.6e} (se {:.2e}), z={z:.2}",
        est.logical_error_rate,
        est.standard_error,
        mc_rate,
        mc_se
    );
}

#[test]
fn splitting_matches_direct_mc_surface_d5() {
    let noise = QecCircuitNoise::uniform(0.0012);
    let prog = QecProgram::surface_memory(5, 5, QecBasis::Z, &noise).unwrap();
    let dem = prog
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let decoder = MatchingDecoder::from_model(&dem).unwrap();

    let (mc_rate, mc_se) = direct_mc_dem(&dem, &decoder, 250_000, 202);
    assert!(
        (5e-5..2e-3).contains(&mc_rate),
        "unexpected d=5 MC rate: {mc_rate}"
    );

    let options = SplittingOptions::default().with_seed(77);
    let est = decoder
        .estimate_logical_error_rate_splitting(&dem, &options)
        .unwrap();

    assert!(est.levels.len() >= 2);
    assert_eq!(est.levels.last().unwrap().scale, 1.0);
    let combined_se = (mc_se * mc_se + est.standard_error * est.standard_error).sqrt();
    let z = (est.logical_error_rate - mc_rate).abs() / combined_se;
    assert!(
        z <= 3.0,
        "d=5 splitting {:.6e} (se {:.2e}) disagreed with MC {:.6e} (se {:.2e}), z={z:.2}",
        est.logical_error_rate,
        est.standard_error,
        mc_rate,
        mc_se
    );
}

#[test]
fn splitting_rare_event_surface_d7_reproducible() {
    let noise = QecCircuitNoise::uniform(0.0002);
    let prog = QecProgram::surface_memory(7, 7, QecBasis::Z, &noise).unwrap();
    let dem = prog
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let decoder = MatchingDecoder::from_model(&dem).unwrap();

    let est1 = decoder
        .estimate_logical_error_rate_splitting(&dem, &SplittingOptions::default().with_seed(42))
        .unwrap();
    let est2 = decoder
        .estimate_logical_error_rate_splitting(&dem, &SplittingOptions::default().with_seed(1337))
        .unwrap();

    for est in [&est1, &est2] {
        assert!(
            (5e-9..2e-7).contains(&est.logical_error_rate),
            "d=7 p=0.0002 rate out of expected ~3e-8 range: {:.6e}",
            est.logical_error_rate
        );
        assert!((est.log10_error_rate - est.logical_error_rate.log10()).abs() < 1e-12);
        assert!(est.levels.len() >= 5);
        assert_eq!(est.levels.last().unwrap().scale, 1.0);
    }
    let ratio = est1.logical_error_rate / est2.logical_error_rate;
    assert!(
        (1.0 / 1.5..=1.5).contains(&ratio),
        "two seeds disagreed by {ratio:.3}x ({:.4e} vs {:.4e})",
        est1.logical_error_rate,
        est2.logical_error_rate
    );
}

#[test]
fn splitting_is_bit_deterministic_for_same_seed() {
    let noise = QecCircuitNoise::uniform(0.001);
    let prog = QecProgram::surface_memory(3, 3, QecBasis::Z, &noise).unwrap();
    let dem = prog
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let decoder = MatchingDecoder::from_model(&dem).unwrap();
    let options = SplittingOptions::default()
        .with_seed(99)
        .with_top_level_shots(2_000)
        .with_num_walkers(4)
        .with_burn_steps(400)
        .with_sample_steps(1_000)
        .with_thin(10);

    let a = decoder
        .estimate_logical_error_rate_splitting(&dem, &options)
        .unwrap();
    let b = decoder
        .estimate_logical_error_rate_splitting(&dem, &options)
        .unwrap();
    assert_eq!(a, b);

    #[cfg(feature = "parallel")]
    {
        let pool1 = prism_q::ThreadPool::with_threads(1).unwrap();
        let pool4 = prism_q::ThreadPool::with_threads(4).unwrap();
        let c = pool1
            .install(|| decoder.estimate_logical_error_rate_splitting(&dem, &options))
            .unwrap();
        let d = pool4
            .install(|| decoder.estimate_logical_error_rate_splitting(&dem, &options))
            .unwrap();
        assert_eq!(a, c);
        assert_eq!(a, d);
    }
}

#[test]
fn splitting_runs_across_matching_union_find_and_bposd() {
    let noise = QecCircuitNoise::uniform(0.001);
    let opts = SplittingOptions::default()
        .with_seed(17)
        .with_top_level_shots(2_000)
        .with_num_walkers(4)
        .with_burn_steps(400)
        .with_sample_steps(1_000)
        .with_thin(10);

    let surface_dem = QecProgram::surface_memory(3, 3, QecBasis::Z, &noise)
        .unwrap()
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let mwpm = MatchingDecoder::from_model(&surface_dem).unwrap();
    let uf = UnionFindDecoder::from_model(&surface_dem).unwrap();
    let est_mwpm = mwpm
        .estimate_logical_error_rate_splitting(&surface_dem, &opts)
        .unwrap();
    let est_uf = uf
        .estimate_logical_error_rate_splitting(&surface_dem, &opts)
        .unwrap();
    assert!(est_mwpm.logical_error_rate > 0.0);
    assert!(est_uf.logical_error_rate > 0.0);
    assert!(est_uf.logical_error_rate >= 0.5 * est_mwpm.logical_error_rate);

    let color_dem = QecProgram::color_memory(3, 3, QecBasis::Z, &noise)
        .unwrap()
        .detector_error_model()
        .unwrap();
    let bposd = BpOsdDecoder::from_model(&color_dem).unwrap();
    let est_bp = bposd
        .estimate_logical_error_rate_splitting(&color_dem, &opts)
        .unwrap();
    assert!(
        (1e-5..5e-2).contains(&est_bp.logical_error_rate),
        "unexpected color d=3 BP+OSD rate: {:.4e}",
        est_bp.logical_error_rate
    );
}

#[test]
fn splitting_supports_more_than_64_observables() {
    // Repetition-like 3-edge chain flipping observable L69 (word 1, bit 5).
    // Exact failure rate of MWPM on three equal edges with probability p is
    // 3*p^2*(1-p) + p^3.
    let p = 0.01f64;
    let exact = 3.0 * p * p * (1.0 - p) + p * p * p;
    let text = format!(
        "error({p}) D0 L69\n\
         error({p}) D0 D1\n\
         error({p}) D1\n\
         error(0.0) D0 L0\n"
    );
    let dem = DetectorErrorModel::from_text(&text).unwrap();
    assert_eq!(dem.num_observables(), 70);
    let decoder = MatchingDecoder::from_model(&dem).unwrap();
    let opts = SplittingOptions::default()
        .with_seed(55)
        .with_top_level_shots(6_000)
        .with_num_walkers(8)
        .with_burn_steps(800)
        .with_sample_steps(2_000)
        .with_thin(5);
    let est = decoder
        .estimate_logical_error_rate_splitting(&dem, &opts)
        .unwrap();
    let z = (est.logical_error_rate - exact).abs() / est.standard_error;
    assert!(
        z <= 3.0,
        "70-observable splitting {:.6e} (se {:.2e}) vs exact {:.6e}, z={z:.2}",
        est.logical_error_rate,
        est.standard_error,
        exact
    );
}

#[test]
fn splitting_uses_direct_mc_when_base_rate_is_high() {
    let dem = DetectorErrorModel::from_text(
        "error(0.2) D0 L0\n\
         error(0.2) D0 D1\n\
         error(0.2) D1\n",
    )
    .unwrap();
    let decoder = MatchingDecoder::from_model(&dem).unwrap();
    let opts = SplittingOptions::default()
        .with_seed(11)
        .with_top_level_shots(4_000);
    let est = decoder
        .estimate_logical_error_rate_splitting(&dem, &opts)
        .unwrap();
    assert_eq!(est.levels.len(), 1);
    assert_eq!(est.levels[0].scale, 1.0);
    // Exact rate: 3 * 0.2^2 * 0.8 + 0.2^3 = 0.104.
    assert!((est.logical_error_rate - 0.104).abs() < 0.02);
}

#[test]
fn splitting_rejects_invalid_options_and_mismatched_models() {
    let dem = DetectorErrorModel::from_text(
        "error(0.01) D0 L0\n\
         error(0.01) D0 D1\n\
         error(0.01) D1\n",
    )
    .unwrap();
    let decoder = MatchingDecoder::from_model(&dem).unwrap();

    for bad in [
        SplittingOptions::default().with_num_walkers(0),
        SplittingOptions::default().with_thin(0),
        SplittingOptions::default().with_top_level_shots(0),
        SplittingOptions::default()
            .with_sample_steps(5)
            .with_thin(10),
        SplittingOptions::default().with_initial_scale(0.5),
        SplittingOptions::default().with_initial_scale(f64::NAN),
        SplittingOptions::default().with_initial_scale(f64::INFINITY),
    ] {
        assert!(
            decoder
                .estimate_logical_error_rate_splitting(&dem, &bad)
                .is_err(),
            "expected error for options {bad:?}"
        );
    }

    let other_det = DetectorErrorModel::from_text("error(0.01) D0 L0\n").unwrap();
    assert!(
        decoder
            .estimate_logical_error_rate_splitting(&other_det, &SplittingOptions::default())
            .is_err()
    );

    let other_obs = DetectorErrorModel::from_text(
        "error(0.01) D0 L0\n\
         error(0.01) D0 D1 L1\n\
         error(0.01) D1\n",
    )
    .unwrap();
    assert!(
        decoder
            .estimate_logical_error_rate_splitting(&other_obs, &SplittingOptions::default())
            .is_err()
    );

    let no_obs = DetectorErrorModel::from_text("error(0.01) D0\n").unwrap();
    let no_obs_decoder = MatchingDecoder::from_model(&no_obs).unwrap();
    assert!(
        no_obs_decoder
            .estimate_logical_error_rate_splitting(&no_obs, &SplittingOptions::default())
            .is_err()
    );

    let high_p = DetectorErrorModel::from_text(
        "error(0.5) D0 L0\n\
         error(0.01) D0 D1\n\
         error(0.01) D1\n",
    )
    .unwrap();
    assert!(
        decoder
            .estimate_logical_error_rate_splitting(&high_p, &SplittingOptions::default())
            .is_err()
    );
}
