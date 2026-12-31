//! Bulk decode over sampled detector batches and detector error model derivation:
//! union-find on repetition and rotated-surface memories at distances 3 and 5,
//! matching against union-find on rotated-surface memories up to distance 13, and
//! BP+OSD on a hypergraph color-code memory.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use prism_q::{
    BpOsdDecoder, BpOsdOptions, DetectorErrorModel, MatchingDecoder, PackedShots, QecBasis,
    QecCircuitNoise, QecOp, QecOptions, QecProgram, QecRecordRef, TesseractDecoder,
    TesseractFallback, TesseractOptions, UnionFindDecoder, run_qec_program,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

mod common;
use common::SEED;

const NOISE_RATE: f64 = 0.02;
const SHOT_COUNTS: [usize; 2] = [1_000, 20_000];
const COMPARE_SHOTS: usize = 4096;

fn bench_options(shots: usize) -> QecOptions {
    QecOptions {
        shots,
        seed: SEED,
        chunk_size: Some(4096),
        keep_measurements: false,
        ..QecOptions::default()
    }
}

// Distance-d repetition-code Z memory matching the shape of the decoder test
// fixture: per-round data noise and MPP ZZ checks, compare detectors, final
// readout detectors, observable on data qubit 0.
fn repetition_memory(distance: usize, rounds: usize, shots: usize) -> QecProgram {
    let z_stabs: Vec<Vec<usize>> = (0..distance - 1).map(|q| vec![q, q + 1]).collect();
    common::qec::css_z_memory(
        distance,
        &z_stabs,
        &[],
        &[0],
        rounds,
        Some(NOISE_RATE),
        bench_options(shots),
    )
}

fn noisy_surface_memory(distance: usize, rounds: usize, p: f64, shots: usize) -> QecProgram {
    common::qec::rotated_surface_memory(distance, rounds, Some(p), bench_options(shots))
}

fn bench_qec_decoder(c: &mut Criterion) {
    let mut group = c.benchmark_group("qec_decoder");
    common::configure_group(&mut group);
    for shots in SHOT_COUNTS {
        let fixtures = [
            ("rep_d3_r3", repetition_memory(3, 3, shots)),
            ("rep_d5_r5", repetition_memory(5, 5, shots)),
            (
                "surface_d3_r3",
                noisy_surface_memory(3, 3, NOISE_RATE, shots),
            ),
            (
                "surface_d5_r5",
                noisy_surface_memory(5, 5, NOISE_RATE, shots),
            ),
        ];
        for (label, program) in fixtures {
            let model = program
                .detector_error_model()
                .unwrap()
                .decompose_graphlike()
                .unwrap();
            let decoder = UnionFindDecoder::from_model(&model).unwrap();
            let detectors = run_qec_program(&program).unwrap().detectors;
            group.bench_with_input(BenchmarkId::new(label, shots), &detectors, |b, input| {
                b.iter(|| black_box(decoder.decode_packed(black_box(input)).unwrap()));
            });
        }
    }
    group.finish();
}

// Distance-3 triangular color-code Z memory (the Steane code): X and Z checks on
// each plaquette, observable on a weight-3 logical Z. A single X error on the
// center qubit flips three Z plaquettes, so the model is a hypergraph.
fn color_code_memory_d3(rounds: usize, p: f64, shots: usize) -> QecProgram {
    let plaquettes: Vec<Vec<usize>> = vec![vec![0, 2, 4, 6], vec![1, 2, 5, 6], vec![3, 4, 5, 6]];
    common::qec::css_z_memory(
        7,
        &plaquettes,
        &plaquettes,
        &[0, 1, 2],
        rounds,
        Some(p),
        bench_options(shots),
    )
}

// Per-shot decode cost of exact matching against union-find on the same
// samples, d rounds at distance d; and BP+OSD on a hypergraph model.
fn bench_qec_decoder_compare(c: &mut Criterion) {
    let mut group = c.benchmark_group("qec_decoder_compare");
    common::configure_group(&mut group);
    group.throughput(Throughput::Elements(COMPARE_SHOTS as u64));
    for distance in [5, 9, 13] {
        for (tag, p) in [("p1e-3", 0.001), ("p5e-3", 0.005)] {
            let program = noisy_surface_memory(distance, distance, p, COMPARE_SHOTS);
            let model = program
                .detector_error_model()
                .unwrap()
                .decompose_graphlike()
                .unwrap();
            let detectors = run_qec_program(&program).unwrap().detectors;
            let label = format!("surface_d{distance}_r{distance}_{tag}");
            let union_find = UnionFindDecoder::from_model(&model).unwrap();
            group.bench_with_input(
                BenchmarkId::new(format!("uf/{label}"), COMPARE_SHOTS),
                &detectors,
                |b, input| {
                    b.iter(|| black_box(union_find.decode_packed(black_box(input)).unwrap()))
                },
            );
            let matching = MatchingDecoder::from_model(&model).unwrap();
            group.bench_with_input(
                BenchmarkId::new(format!("mwpm/{label}"), COMPARE_SHOTS),
                &detectors,
                |b, input| b.iter(|| black_box(matching.decode_packed(black_box(input)).unwrap())),
            );
        }
    }
    // Circuit-level noise gives over a hundred distinct edge weights, so few edges
    // saturate together.
    let mut circuit9 =
        QecProgram::surface_memory(9, 9, QecBasis::Z, &QecCircuitNoise::uniform(0.005)).unwrap();
    circuit9.set_options(bench_options(COMPARE_SHOTS));
    let circuit9_model = circuit9
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let circuit9_dets = run_qec_program(&circuit9).unwrap().detectors;
    let circuit9_uf = UnionFindDecoder::from_model(&circuit9_model).unwrap();
    group.bench_with_input(
        BenchmarkId::new("uf/surface_circuit_d9_r9_p5e-3", COMPARE_SHOTS),
        &circuit9_dets,
        |b, input| b.iter(|| black_box(circuit9_uf.decode_packed(black_box(input)).unwrap())),
    );
    for (tag, p) in [("p1e-3", 0.001), ("p1e-2", 0.01)] {
        let program = color_code_memory_d3(3, p, COMPARE_SHOTS);
        let model = program.detector_error_model().unwrap();
        let detectors = run_qec_program(&program).unwrap().detectors;
        let bposd = BpOsdDecoder::from_model(&model).unwrap();
        group.bench_with_input(
            BenchmarkId::new(format!("bposd/color_d3_r3_{tag}"), COMPARE_SHOTS),
            &detectors,
            |b, input| b.iter(|| black_box(bposd.decode_packed(black_box(input)).unwrap())),
        );
        let tesseract = TesseractDecoder::from_model(&model).unwrap();
        group.bench_with_input(
            BenchmarkId::new(format!("tesseract/color_d3_r3_{tag}"), COMPARE_SHOTS),
            &detectors,
            |b, input| b.iter(|| black_box(tesseract.decode_packed(black_box(input)).unwrap())),
        );
    }

    // Circuit-level color code d=5 (90 detectors, ~2115 mechanisms) and multi-round
    // Bivariate Bicycle qLDPC codes where scalar flooding BP + global OSD bottleneck.
    let mut color5_p1 =
        QecProgram::color_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.001)).unwrap();
    color5_p1.set_options(bench_options(1024));
    let color5_p1_model = color5_p1.detector_error_model().unwrap();
    let color5_p1_dets = run_qec_program(&color5_p1).unwrap().detectors;
    let color5_p1_tess = TesseractDecoder::from_model(&color5_p1_model).unwrap();
    group.bench_with_input(
        BenchmarkId::new("tesseract/color_d5_r5_p1e-3", 1024),
        &color5_p1_dets,
        |b, input| b.iter(|| black_box(color5_p1_tess.decode_packed(black_box(input)).unwrap())),
    );

    let mut surface5_p1 =
        QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.001)).unwrap();
    surface5_p1.set_options(bench_options(1024));
    let surface5_p1_model = surface5_p1.detector_error_model().unwrap();
    let surface5_p1_dets = run_qec_program(&surface5_p1).unwrap().detectors;
    let surface5_p1_tess = TesseractDecoder::from_model(&surface5_p1_model).unwrap();
    group.bench_with_input(
        BenchmarkId::new("tesseract/surface_d5_r5_p1e-3", 1024),
        &surface5_p1_dets,
        |b, input| b.iter(|| black_box(surface5_p1_tess.decode_packed(black_box(input)).unwrap())),
    );

    let mut color5 =
        QecProgram::color_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.005)).unwrap();
    color5.set_options(bench_options(512));
    let color5_model = color5.detector_error_model().unwrap();
    let color5_dets = run_qec_program(&color5).unwrap().detectors;
    let color5_bposd = BpOsdDecoder::from_model(&color5_model).unwrap();
    group.bench_with_input(
        BenchmarkId::new("bposd/color_d5_r5_p5e-3", 512),
        &color5_dets,
        |b, input| b.iter(|| black_box(color5_bposd.decode_packed(black_box(input)).unwrap())),
    );
    let color5_tess_hybrid = TesseractDecoder::with_options(
        &color5_model,
        TesseractOptions::default()
            .with_pqlimit(Some(20_000))
            .with_fallback(TesseractFallback::BpOsd(BpOsdOptions::default())),
    )
    .unwrap();
    group.bench_with_input(
        BenchmarkId::new("tesseract_hybrid/color_d5_r5_p5e-3", 512),
        &color5_dets,
        |b, input| {
            b.iter(|| black_box(color5_tess_hybrid.decode_packed(black_box(input)).unwrap()))
        },
    );

    let (bb72_model, bb72_dets) = bb_qldpc_fixture(
        6,
        6,
        [(3, 0), (0, 1), (0, 2)],
        [(0, 3), (1, 0), (2, 0)],
        6,
        0.001,
        512,
    );
    let bb72_tess = TesseractDecoder::from_model(&bb72_model).unwrap();
    group.bench_with_input(
        BenchmarkId::new("tesseract/bb72_r6_p1e-3", 512),
        &bb72_dets,
        |b, input| b.iter(|| black_box(bb72_tess.decode_packed(black_box(input)).unwrap())),
    );

    let (bb144_model, bb144_dets) = bb_qldpc_fixture(
        12,
        6,
        [(3, 0), (0, 1), (0, 2)],
        [(0, 3), (1, 0), (2, 0)],
        12,
        0.025,
        256,
    );
    let bb144_osd = BpOsdDecoder::from_model(&bb144_model).unwrap();
    let bb144_lsd = bb144_osd.clone().with_localized_statistics(true);
    let bb144_relay = bb144_lsd.clone().with_relay_legs(8);
    group.bench_with_input(
        BenchmarkId::new("bposd/bb144_r12_p25e-3", 256),
        &bb144_dets,
        |b, input| b.iter(|| black_box(bb144_osd.decode_packed(black_box(input)).unwrap())),
    );
    group.bench_with_input(
        BenchmarkId::new("bplsd/bb144_r12_p25e-3", 256),
        &bb144_dets,
        |b, input| b.iter(|| black_box(bb144_lsd.decode_packed(black_box(input)).unwrap())),
    );
    group.bench_with_input(
        BenchmarkId::new("bplsd_relay/bb144_r12_p25e-3", 256),
        &bb144_dets,
        |b, input| b.iter(|| black_box(bb144_relay.decode_packed(black_box(input)).unwrap())),
    );

    let (bb288_model, bb288_dets) = bb_qldpc_fixture(
        12,
        12,
        [(3, 0), (0, 2), (0, 7)],
        [(0, 3), (1, 0), (2, 0)],
        12,
        0.02,
        128,
    );
    let bb288_osd = BpOsdDecoder::from_model(&bb288_model).unwrap();
    let bb288_lsd = bb288_osd.clone().with_localized_statistics(true);
    let bb288_relay = bb288_lsd.clone().with_relay_legs(8);
    group.bench_with_input(
        BenchmarkId::new("bposd/bb288_r12_p2e-2", 128),
        &bb288_dets,
        |b, input| b.iter(|| black_box(bb288_osd.decode_packed(black_box(input)).unwrap())),
    );
    group.bench_with_input(
        BenchmarkId::new("bplsd/bb288_r12_p2e-2", 128),
        &bb288_dets,
        |b, input| b.iter(|| black_box(bb288_lsd.decode_packed(black_box(input)).unwrap())),
    );
    group.bench_with_input(
        BenchmarkId::new("bplsd_relay/bb288_r12_p2e-2", 128),
        &bb288_dets,
        |b, input| b.iter(|| black_box(bb288_relay.decode_packed(black_box(input)).unwrap())),
    );

    // Herald-aware dynamic erasure decoding on rotated surface code d=5 (p_pauli=1e-3, p_cx=5e-3).
    let base_surface =
        QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.001)).unwrap();
    let mut old_to_new = Vec::with_capacity(base_surface.num_measurements());
    let mut old_meas = 0usize;
    let mut new_meas = 0usize;
    let mut heralded_ops = Vec::with_capacity(base_surface.ops().len() * 2);
    for op in base_surface.ops() {
        match op {
            QecOp::Gate { gate, targets } => {
                heralded_ops.push(op.clone());
                if matches!(gate, prism_q::Gate::Cx) {
                    for &q in targets {
                        heralded_ops.push(QecOp::HeraldedErase {
                            probability: 0.005,
                            qubit: q,
                        });
                        new_meas += 1;
                    }
                }
            }
            QecOp::Measure { .. }
            | QecOp::MeasurePauliProduct { .. }
            | QecOp::HeraldedErase { .. }
            | QecOp::HeraldedPauliChannel1 { .. }
            | QecOp::Pad { .. } => {
                old_to_new.push(new_meas);
                old_meas += 1;
                new_meas += 1;
                heralded_ops.push(op.clone());
            }
            QecOp::Detector { records, coords } => {
                let remapped = records
                    .iter()
                    .map(|&r| {
                        let old = match r {
                            QecRecordRef::Absolute(i) => i,
                            QecRecordRef::Lookback(k) => old_meas - k,
                            _ => unreachable!(),
                        };
                        QecRecordRef::Absolute(old_to_new[old])
                    })
                    .collect();
                heralded_ops.push(QecOp::Detector {
                    records: remapped,
                    coords: coords.clone(),
                });
            }
            QecOp::ObservableInclude {
                observable,
                records,
            } => {
                let remapped = records
                    .iter()
                    .map(|&r| {
                        let old = match r {
                            QecRecordRef::Absolute(i) => i,
                            QecRecordRef::Lookback(k) => old_meas - k,
                            _ => unreachable!(),
                        };
                        QecRecordRef::Absolute(old_to_new[old])
                    })
                    .collect();
                heralded_ops.push(QecOp::ObservableInclude {
                    observable: *observable,
                    records: remapped,
                });
            }
            other => heralded_ops.push(other.clone()),
        }
    }
    let heralded_surface =
        QecProgram::from_ops(base_surface.num_qubits(), bench_options(512), heralded_ops).unwrap();
    let hdem = heralded_surface.heralded_detector_error_model().unwrap();
    let hsample = run_qec_program(&heralded_surface).unwrap();
    let hbits = hsample.heralds.as_ref().unwrap();
    let h_mwpm =
        MatchingDecoder::from_heralded_model(&hdem.decompose_graphlike().unwrap()).unwrap();
    let h_bposd = BpOsdDecoder::from_heralded_model(&hdem).unwrap();
    let h_bplsd = h_bposd.clone().with_localized_statistics(true);
    group.bench_with_input(
        BenchmarkId::new("heralded/mwpm/surface_d5_r5", 512),
        &(&hsample.detectors, hbits),
        |b, &(dets, hers)| {
            b.iter(|| {
                black_box(
                    h_mwpm
                        .decode_packed_heralded(black_box(dets), black_box(hers))
                        .unwrap(),
                )
            })
        },
    );
    group.bench_with_input(
        BenchmarkId::new("heralded/bposd/surface_d5_r5", 512),
        &(&hsample.detectors, hbits),
        |b, &(dets, hers)| {
            b.iter(|| {
                black_box(
                    h_bposd
                        .decode_packed_heralded(black_box(dets), black_box(hers))
                        .unwrap(),
                )
            })
        },
    );
    group.bench_with_input(
        BenchmarkId::new("heralded/bplsd/surface_d5_r5", 512),
        &(&hsample.detectors, hbits),
        |b, &(dets, hers)| {
            b.iter(|| {
                black_box(
                    h_bplsd
                        .decode_packed_heralded(black_box(dets), black_box(hers))
                        .unwrap(),
                )
            })
        },
    );
    group.finish();
}

fn bb_qldpc_fixture(
    l: usize,
    m: usize,
    a_terms: [(usize, usize); 3],
    b_terms: [(usize, usize); 3],
    rounds: usize,
    p: f64,
    shots: usize,
) -> (DetectorErrorModel, PackedShots) {
    let block = l * m;
    let num_detectors = rounds * block;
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
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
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

// Model derivation alone: the walk over the deferred circuit and the symptom merge.
fn bench_qec_dem(c: &mut Criterion) {
    let mut group = c.benchmark_group("qec_dem");
    common::configure_group(&mut group);
    let fixtures = [
        ("rep_d5_r5", repetition_memory(5, 5, 1)),
        ("surface_d3_r3", noisy_surface_memory(3, 3, NOISE_RATE, 1)),
        ("surface_d5_r5", noisy_surface_memory(5, 5, NOISE_RATE, 1)),
        ("surface_d5_r25", noisy_surface_memory(5, 25, NOISE_RATE, 1)),
    ];
    for (label, program) in fixtures {
        group.bench_with_input(BenchmarkId::new(label, 0), &program, |b, program| {
            b.iter(|| black_box(program.detector_error_model().unwrap()));
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = common::criterion_config();
    targets = bench_qec_decoder, bench_qec_decoder_compare, bench_qec_dem
}
criterion_main!(benches);
