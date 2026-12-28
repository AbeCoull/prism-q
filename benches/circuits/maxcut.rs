use super::common::configure_group;
use criterion::{BenchmarkId, Criterion};
use prism_q::engines::chronos::{ChronosOptions, ChronosWorkspace, CompiledChronos};
use prism_q::graphs::Graph;
use prism_q::optimization::{
    LocalSearch, SearchRng, SpectralOptions, cubic_cut_bound, random_starts, spectral_starts,
};

use std::hint::black_box;

const SEED: u64 = 0xDEAD_BEEF;
const BETA: [f64; 5] = [0.632, 0.523, 0.390, 0.276, 0.149];
const GAMMA: [f64; 5] = [0.359, 0.706, 0.822, 1.005, 1.155];

/// Causal cone correlations by phase, and the stages of the MaxCut search after them.
pub fn register(c: &mut Criterion) {
    let mut group = c.benchmark_group("maxcut");
    configure_group(&mut group);

    let graph = Graph::random_regular(2000, 3, SEED).unwrap();
    let options = ChronosOptions::default();
    for depth in [3, 4] {
        let (beta, gamma) = (&BETA[..depth], &GAMMA[..depth]);
        let row = |phase: &str| BenchmarkId::new(phase, format!("cubic_2000_p{depth}"));
        group.bench_function(row("compile"), |b| {
            b.iter(|| black_box(CompiledChronos::compile(&graph, depth, &options).unwrap()));
        });
        let compiled = CompiledChronos::compile(&graph, depth, &options).unwrap();
        let mut workspace = ChronosWorkspace::default();
        group.bench_function(row("correlations"), |b| {
            b.iter(|| {
                let out = compiled.evaluate_with(beta, gamma, &mut workspace);
                black_box(out.unwrap())
            });
        });
        group.bench_function(row("gradient"), |b| {
            b.iter(|| black_box(compiled.expected_cut_and_gradient(beta, gamma).unwrap()));
        });
    }

    let guide = vec![-1.0; graph.num_edges()];
    let spectral = SpectralOptions {
        seed: SEED,
        ..SpectralOptions::default()
    };
    group.bench_function("spectral_starts/cubic_2000", |b| {
        b.iter(|| black_box(spectral_starts(&graph, &guide, &spectral).unwrap()));
    });
    let start = random_starts(2000, 1, SEED).remove(0);
    let mut search = LocalSearch::new(&graph).unwrap();
    group.bench_function("anneal_100_sweeps/cubic_2000", |b| {
        b.iter(|| {
            let mut cut = start.clone();
            let mut rng = SearchRng::annealing(SEED, 0);
            search.anneal(&mut cut, &mut rng, 100, 0.53, 0.075, None);
            black_box(cut)
        });
    });
    group.bench_function("forest_100_updates/cubic_2000", |b| {
        b.iter(|| {
            let mut cut = start.clone();
            let mut rng = SearchRng::forest(SEED, 0);
            search.reset_forest_order();
            for _ in 0..100 {
                search.forest_update(&mut cut, &mut rng);
            }
            black_box(cut)
        });
    });
    group.bench_function("upper_bound_d60/cubic_2000", |b| {
        b.iter(|| black_box(cubic_cut_bound(&graph, 60)));
    });
    group.finish();
}
