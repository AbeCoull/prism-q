use super::common::{SEED, configure_group};
use criterion::{BenchmarkId, Criterion};
use prism_q::{Query, circuits, simulate};
use std::hint::black_box;

pub fn register(c: &mut Criterion) {
    let cases = [
        ("ghz_1000", circuits::ghz_circuit(1000)),
        ("qft_12", circuits::qft_circuit(12)),
        (
            "hea_24_l3",
            circuits::hardware_efficient_ansatz(24, 3, SEED),
        ),
        ("indep_bell_10", circuits::independent_bell_pairs(10)),
    ];

    let mut group = c.benchmark_group("analyzer");
    configure_group(&mut group);

    for (name, circuit) in &cases {
        group.bench_with_input(BenchmarkId::new("plan", name), circuit, |b, circuit| {
            let req = simulate(circuit);
            b.iter(|| black_box(req.plan(Query::Run).unwrap()));
        });
        group.bench_with_input(
            BenchmarkId::new("analyze_lightweight", name),
            circuit,
            |b, circuit| {
                let req = simulate(circuit);
                b.iter(|| black_box(req.analyze(Query::Run).unwrap()));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("analyze_detailed", name),
            circuit,
            |b, circuit| {
                let req = simulate(circuit);
                b.iter(|| black_box(req.analyze_detailed(Query::Run).unwrap()));
            },
        );
    }

    group.finish();
}
