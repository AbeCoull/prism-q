use super::common::configure_group;
use criterion::{BenchmarkId, Criterion};
use prism_q::engines::amplitude::AmplitudeEvaluator;
use prism_q::{Circuit, circuits};
use std::hint::black_box;

#[path = "../common/amplitude.rs"]
mod cases;
use cases::{SEED, adder, reachable_states, reversible, sparse_mixer_qaoa, superposed};

pub fn register(c: &mut Criterion) {
    let mut group = c.benchmark_group("amplitude");
    configure_group(&mut group);

    let rows = [
        ("reversible_b16", 64, 64, reversible(64, 1000, 16)),
        ("reversible_b16", 100, 100, reversible(100, 1000, 16)),
        ("adder_b33", 100, 66, adder(33, 33)),
        ("sparse_mixer_qaoa_b12", 64, 64, sparse_mixer_qaoa(64, 12)),
    ];
    for (name, n, inputs, body) in rows {
        let circuit = superposed(inputs, &body);
        let states = reachable_states(&circuit);
        group.bench_function(BenchmarkId::new(name, n), |b| {
            b.iter(|| {
                let evaluator = AmplitudeEvaluator::new(black_box(&circuit)).unwrap();
                black_box(evaluator.amplitudes(&states).unwrap())
            });
        });
    }

    let mut idle_qubit = Circuit::new(100, 0);
    idle_qubit.instructions = circuits::random_circuit(99, 100, SEED).instructions;
    for (name, circuit) in [
        ("refusal", circuits::random_circuit(100, 20, SEED)),
        ("refusal_idle_qubit", idle_qubit),
    ] {
        group.bench_function(BenchmarkId::new(name, 100), |b| {
            b.iter(|| black_box(AmplitudeEvaluator::new(black_box(&circuit)).unwrap_err()));
        });
    }
    group.finish();
}
