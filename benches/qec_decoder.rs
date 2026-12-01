//! Bulk decode over sampled detector batches and detector error model derivation:
//! union-find on repetition and rotated-surface memories at distances 3 and 5,
//! matching against union-find on rotated-surface memories up to distance 13, and
//! BP+OSD on a hypergraph color-code memory.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use prism_q::{
    BpOsdDecoder, MatchingDecoder, QecOptions, QecProgram, UnionFindDecoder, run_qec_program,
};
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
    }
    group.finish();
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
