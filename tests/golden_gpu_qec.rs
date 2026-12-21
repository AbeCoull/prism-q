//! Device against host checks for SMEM fp16 GPU Relay-BP QEC decoding.
//! Compares logical error rates, MeasMajor and ShotMajor parity, low-p fp16 stability,
//! automatic CPU fallback above the 96 KiB SMEM cap, and error contracts against CPU
//! `BpOsdDecoder`. A missing device fails every test unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod gpu_device;

use std::sync::Arc;

use prism_q::gpu::GpuContext;
use prism_q::sim::compiled::{PackedShots, ShotLayout};
use prism_q::{
    BpOsdDecoder, BpOsdOptions, DetectorErrorModel, PrismError, QecBasis, QecCircuitNoise,
    QecProgram,
};

const SEED: u64 = 0xDEAD_BEEF;

fn ctx() -> Option<Arc<GpuContext>> {
    gpu_device::context()
}

fn next_f64(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Build a bivariate bicycle qLDPC phenomenological DEM and paired detector + observable
/// batches in both `ShotMajor` and `MeasMajor` layouts.
fn bb_qldpc_fixture(
    l: usize,
    m: usize,
    a_terms: [(usize, usize); 3],
    b_terms: [(usize, usize); 3],
    rounds: usize,
    p: f64,
    shots: usize,
) -> (DetectorErrorModel, PackedShots, PackedShots, PackedShots) {
    let block = l * m;
    let num_detectors = rounds * block;
    let num_obs = 12usize;
    let shift = |row: usize, dx: usize, dy: usize| -> usize {
        let rx = row / m;
        let ry = row % m;
        ((rx + dx) % l) * m + ((ry + dy) % m)
    };
    let mut text = String::new();
    let mut columns: Vec<(Vec<usize>, Option<usize>)> = Vec::new();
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
                let obs = if side == 0 && q < num_obs {
                    text.push_str(&format!(" L{q}"));
                    Some(q)
                } else {
                    None
                };
                text.push('\n');
                columns.push((dets, obs));
            }
        }
        if r + 1 < rounds {
            for c in 0..block {
                let d0 = r * block + c;
                let d1 = (r + 1) * block + c;
                text.push_str(&format!("error({p}) D{d0} D{d1}\n"));
                columns.push((vec![d0, d1], None));
            }
        }
    }
    let model = DetectorErrorModel::from_text(&text).unwrap();
    let mut rng = SEED ^ (shots as u64) ^ (p.to_bits());
    let m_words = num_detectors.div_ceil(64);
    let s_words = shots.div_ceil(64);
    let mut sm_data = vec![0u64; shots * m_words];
    let mut mm_data = vec![0u64; num_detectors * s_words];
    let mut obs_data = vec![0u64; shots];
    for shot in 0..shots {
        for (dets, obs) in &columns {
            if next_f64(&mut rng) < p {
                for &d in dets {
                    sm_data[shot * m_words + d / 64] ^= 1u64 << (d % 64);
                    mm_data[d * s_words + shot / 64] ^= 1u64 << (shot % 64);
                }
                if let Some(o) = *obs {
                    obs_data[shot] ^= 1u64 << o;
                }
            }
        }
    }
    let det_sm = PackedShots::from_shot_major(sm_data, shots, num_detectors);
    let det_mm = PackedShots::from_meas_major(mm_data, shots, num_detectors);
    let obs_sm = PackedShots::from_shot_major(obs_data, shots, num_obs);
    (model, det_sm, det_mm, obs_sm)
}

#[test]
fn bb144_gpu_relay_bp_ler_and_meas_major_parity() {
    let Some(ctx) = ctx() else { return };

    // Regime 1: moderate noise (p = 0.020), verifying LER parity and MeasMajor/ShotMajor identity.
    let (model, det_sm, det_mm, obs) = bb_qldpc_fixture(
        12,
        6,
        [(3, 0), (0, 1), (0, 2)],
        [(0, 3), (1, 0), (2, 0)],
        12,
        0.020,
        2048,
    );
    let cpu = BpOsdDecoder::from_model(&model)
        .unwrap()
        .with_localized_statistics(true)
        .with_relay_legs(8);
    let gpu = cpu.clone().with_gpu(ctx.clone());

    let pred_sm = gpu.decode_packed(&det_sm).unwrap();
    let pred_mm = gpu.decode_packed(&det_mm).unwrap();
    assert_eq!(pred_sm.raw_data(), pred_mm.raw_data());

    let cpu_ler = cpu.logical_error_rate(&det_sm, &obs).unwrap();
    let gpu_ler = gpu.logical_error_rate(&det_mm, &obs).unwrap();
    assert!(
        gpu_ler <= cpu_ler + 0.005,
        "bb144 p=0.020 LER mismatch: gpu={gpu_ler} cpu={cpu_ler}"
    );

    // Regime 2: low-p killer mode (p = 1e-4) verifying fp16 [-32, 32] clamp stability.
    let (low_model, low_sm, low_mm, low_obs) = bb_qldpc_fixture(
        12,
        6,
        [(3, 0), (0, 1), (0, 2)],
        [(0, 3), (1, 0), (2, 0)],
        12,
        1e-4,
        4096,
    );
    let low_cpu = BpOsdDecoder::from_model(&low_model)
        .unwrap()
        .with_localized_statistics(true)
        .with_relay_legs(8);
    let low_gpu = low_cpu.clone().with_gpu(ctx);

    let low_pred_sm = low_gpu.decode_packed(&low_sm).unwrap();
    let low_pred_mm = low_gpu.decode_packed(&low_mm).unwrap();
    assert_eq!(low_pred_sm.raw_data(), low_pred_mm.raw_data());

    let low_cpu_ler = low_cpu.logical_error_rate(&low_sm, &low_obs).unwrap();
    let low_gpu_ler = low_gpu.logical_error_rate(&low_mm, &low_obs).unwrap();
    assert_eq!(
        low_gpu_ler, low_cpu_ler,
        "bb144 p=1e-4 fp16 stability mismatch: gpu={low_gpu_ler} cpu={low_cpu_ler}"
    );
}

#[test]
fn bb288_gpu_relay_bp_ler_parity() {
    let Some(ctx) = ctx() else { return };
    let (model, det_sm, det_mm, obs) = bb_qldpc_fixture(
        12,
        12,
        [(3, 0), (0, 2), (0, 7)],
        [(0, 3), (1, 0), (2, 0)],
        12,
        0.015,
        1024,
    );
    let cpu = BpOsdDecoder::from_model(&model)
        .unwrap()
        .with_localized_statistics(true)
        .with_relay_legs(8);
    let gpu = cpu.clone().with_gpu(ctx);

    let pred_sm = gpu.decode_packed(&det_sm).unwrap();
    let pred_mm = gpu.decode_packed(&det_mm).unwrap();
    assert_eq!(pred_sm.raw_data(), pred_mm.raw_data());

    let cpu_ler = cpu.logical_error_rate(&det_sm, &obs).unwrap();
    let gpu_ler = gpu.logical_error_rate(&det_mm, &obs).unwrap();
    assert!(
        gpu_ler <= cpu_ler + 0.005,
        "bb288 p=0.015 LER mismatch: gpu={gpu_ler} cpu={cpu_ler}"
    );
}

#[test]
fn oversized_graph_falls_back_to_cpu_above_96kib_smem() {
    let Some(ctx) = ctx() else { return };
    // bb720 (l=30, m=12, r=12) needs ~116 KiB dynamic SMEM (> 96 KiB cap) and must fall
    // back automatically to CPU AVX2 Relay-BP with identical bit output.
    let (model, det_sm, _, _) = bb_qldpc_fixture(
        30,
        12,
        [(9, 0), (0, 1), (0, 2)],
        [(0, 3), (25, 0), (26, 0)],
        12,
        0.015,
        128,
    );
    let cpu = BpOsdDecoder::from_model(&model)
        .unwrap()
        .with_localized_statistics(true)
        .with_relay_legs(4);
    let gpu = cpu.clone().with_gpu(ctx);

    let cpu_pred = cpu.decode_packed(&det_sm).unwrap();
    let gpu_pred = gpu.decode_packed(&det_sm).unwrap();
    assert_eq!(gpu_pred.raw_data(), cpu_pred.raw_data());
}

#[test]
fn surface_code_from_gpu_bts_meas_major_and_error_contracts() {
    let Some(ctx) = ctx() else { return };
    let prog =
        QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.003)).unwrap();
    let dem = prog.detector_error_model().unwrap();
    let sample = prog
        .compile_sampler()
        .unwrap()
        .sample(1024, Some(SEED))
        .unwrap();
    let dets = sample.detectors;
    let obs = sample.observables;
    assert_eq!(dets.layout(), ShotLayout::MeasMajor);

    let cpu = BpOsdDecoder::from_model(&dem)
        .unwrap()
        .with_localized_statistics(true)
        .with_relay_legs(4);
    let gpu = cpu.clone().with_gpu(ctx.clone());

    let cpu_ler = cpu.logical_error_rate(&dets, &obs).unwrap();
    let gpu_ler = gpu.logical_error_rate(&dets, &obs).unwrap();
    assert!(
        (gpu_ler - cpu_ler).abs() <= 0.01,
        "surface d=5 LER mismatch: gpu={gpu_ler} cpu={cpu_ler}"
    );

    // Unsatisfiable syndrome (degree-0 detector) reports the first failing shot deterministically.
    let bad_dem = DetectorErrorModel::from_text("error(0.05) D0 D1 L0\ndetector D2\n").unwrap();
    let bad_cpu = BpOsdDecoder::with_options(&bad_dem, BpOsdOptions::default()).unwrap();
    let bad_gpu = bad_cpu.clone().with_gpu(ctx.clone());
    let mut bad_rows = vec![0u64; 128];
    bad_rows[77] = 1u64 << 2;
    bad_rows[99] = 1u64 << 2;
    let bad_packed = PackedShots::from_shot_major(bad_rows, 128, 3);
    let err_cpu = bad_cpu.decode_packed(&bad_packed).unwrap_err();
    let err_gpu = bad_gpu.decode_packed(&bad_packed).unwrap_err();
    assert!(matches!(err_gpu, PrismError::InvalidParameter { .. }));
    assert_eq!(err_gpu.to_string(), err_cpu.to_string());

    // Negative prior LLR (p > 0.5) matches CPU on zero-defect and non-zero syndromes.
    let neg_dem =
        DetectorErrorModel::from_text("error(0.75) D0 D1 L0\nerror(0.05) D1 D2\nerror(0.05) D2\n")
            .unwrap();
    let neg_cpu = BpOsdDecoder::from_model(&neg_dem).unwrap();
    let neg_gpu = neg_cpu.clone().with_gpu(ctx.clone());
    let mut neg_rows = vec![0u64; 128];
    neg_rows[0] = 0b011;
    neg_rows[1] = 0b000;
    neg_rows[5] = 0b101;
    let neg_packed = PackedShots::from_shot_major(neg_rows, 128, 3);
    assert_eq!(
        neg_gpu.decode_packed(&neg_packed).unwrap().raw_data(),
        neg_cpu.decode_packed(&neg_packed).unwrap().raw_data()
    );

    // Zero-observable model succeeds on valid syndromes.
    let no_obs_dem = DetectorErrorModel::from_text("error(0.05) D0 D1\nerror(0.05) D1\n").unwrap();
    let no_obs_gpu = BpOsdDecoder::from_model(&no_obs_dem).unwrap().with_gpu(ctx);
    let mut no_obs_rows = vec![0u64; 128];
    no_obs_rows[10] = 0b11;
    let no_obs_packed = PackedShots::from_shot_major(no_obs_rows, 128, 2);
    let res = no_obs_gpu.decode_packed(&no_obs_packed).unwrap();
    assert_eq!(res.num_shots(), 128);
    assert_eq!(res.num_measurements(), 0);
}
