//! Criterion benchmarks for Classical Shadows acquisition, Bravyi-Maslov
//! Clifford sampling, and batched post-processing throughput.

mod common;

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use prism_q::backend::Backend;
use prism_q::circuits::random_clifford_circuit;
use prism_q::{
    BackendKind, CircuitBuilder, PauliTerm, ShadowEnsemble, StabilizerBackend, circuits, simulate,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use common::SEED;

fn shallow_mps_circuit(n: usize) -> prism_q::Circuit {
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.ry(0.37 * ((q % 7) as f64 + 1.0), q);
    }
    for q in (0..n - 1).step_by(2) {
        b.cx(q, q + 1);
    }
    for q in (1..n - 1).step_by(2) {
        b.cx(q, q + 1);
    }
    for q in 0..n {
        b.rx(0.29 * ((q % 5) as f64 + 1.0), q);
    }
    b.build()
}

fn bench_local_pauli_acquire(c: &mut Criterion) {
    let mut group = c.benchmark_group("shadow/acquire/local_pauli");
    common::configure_group(&mut group);

    // Statevector 16, 18, 20q (M = 128 in fast mode, 512 otherwise).
    let sv_snaps = if cfg!(feature = "bench-fast") {
        64
    } else {
        256
    };
    for n in [16usize, 18, 20] {
        let circ = circuits::random_circuit(n, 4, SEED);
        group.bench_with_input(BenchmarkId::new("statevector", n), &n, |b, _| {
            b.iter(|| {
                let s = simulate(&circ)
                    .backend(BackendKind::Statevector)
                    .seed(SEED)
                    .classical_shadows(ShadowEnsemble::LocalPauli, sv_snaps)
                    .unwrap();
                black_box(s.num_snapshots());
            });
        });
    }

    // MPS 32, 48, 64q (zero-clone canonical local Pauli).
    let mps_snaps = if cfg!(feature = "bench-fast") {
        256
    } else {
        1000
    };
    for n in [32usize, 48, 64] {
        let circ = shallow_mps_circuit(n);
        group.bench_with_input(BenchmarkId::new("mps", n), &n, |b, _| {
            b.iter(|| {
                let s = simulate(&circ)
                    .backend(BackendKind::Mps { max_bond_dim: 32 })
                    .seed(SEED)
                    .classical_shadows(ShadowEnsemble::LocalPauli, mps_snaps)
                    .unwrap();
                black_box(s.num_snapshots());
            });
        });
    }

    // Stabilizer 32, 64q.
    for n in [32usize, 64] {
        let circ = circuits::ghz_circuit(n);
        group.bench_with_input(BenchmarkId::new("stabilizer", n), &n, |b, _| {
            b.iter(|| {
                let s = simulate(&circ)
                    .backend(BackendKind::Stabilizer)
                    .seed(SEED)
                    .classical_shadows(ShadowEnsemble::LocalPauli, mps_snaps)
                    .unwrap();
                black_box(s.num_snapshots());
            });
        });
    }

    group.finish();
}

fn bench_global_clifford_gen_and_acquire(c: &mut Criterion) {
    let mut group = c.benchmark_group("shadow/global_clifford");
    common::configure_group(&mut group);

    // Bravyi-Maslov generation throughput.
    for n in [8usize, 16, 32, 64] {
        group.bench_with_input(BenchmarkId::new("bravyi_maslov_gen", n), &n, |b, &n| {
            let mut idx = 0u64;
            b.iter(|| {
                idx = idx.wrapping_add(1);
                black_box(random_clifford_circuit(n, SEED ^ idx));
            });
        });
    }

    let snaps = if cfg!(feature = "bench-fast") {
        64
    } else {
        256
    };
    for n in [12usize, 16] {
        let circ = circuits::random_circuit(n, 4, SEED);
        group.bench_with_input(BenchmarkId::new("acquire_statevector", n), &n, |b, _| {
            b.iter(|| {
                let s = simulate(&circ)
                    .backend(BackendKind::Statevector)
                    .seed(SEED)
                    .classical_shadows(ShadowEnsemble::GlobalClifford, snaps)
                    .unwrap();
                black_box(s.num_snapshots());
            });
        });
    }

    for n in [16usize, 32] {
        let circ = circuits::ghz_circuit(n);
        group.bench_with_input(BenchmarkId::new("acquire_stabilizer", n), &n, |b, _| {
            b.iter(|| {
                let s = simulate(&circ)
                    .backend(BackendKind::Stabilizer)
                    .seed(SEED)
                    .classical_shadows(ShadowEnsemble::GlobalClifford, snaps)
                    .unwrap();
                black_box(s.num_snapshots());
            });
        });
    }

    group.finish();
}

fn random_paulis(n: usize, count: usize, weight: usize, seed: u64) -> Vec<Vec<PauliTerm>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let axes = [
        prism_q::PauliAxis::X,
        prism_q::PauliAxis::Y,
        prism_q::PauliAxis::Z,
    ];
    (0..count)
        .map(|_| {
            let mut qs: Vec<usize> = (0..n).collect();
            let mut terms = Vec::with_capacity(weight);
            for _ in 0..weight {
                let idx = rng.random_range(0..qs.len());
                let q = qs.swap_remove(idx);
                let ax = axes[rng.random_range(0..3)];
                terms.push(PauliTerm::new(q, ax));
            }
            terms.sort_by_key(|t| t.qubit);
            terms
        })
        .collect()
}

fn bench_post_processing(c: &mut Criterion) {
    let mut group = c.benchmark_group("shadow/post");
    common::configure_group(&mut group);

    let m = 10_000usize;
    let l = 1_000usize;
    let n = 16usize;
    let circ = circuits::ghz_circuit(n);

    // Local Pauli: M = 10^4 snapshots x L = 10^3 weight-3 Pauli strings.
    let lp_shadow = simulate(&circ)
        .backend(BackendKind::Stabilizer)
        .seed(SEED)
        .classical_shadows(ShadowEnsemble::LocalPauli, m)
        .unwrap();
    let paulis = random_paulis(n, l, 3, SEED + 1);
    group.bench_function("local_pauli/m10k_l1k_w3", |b| {
        b.iter(|| black_box(lp_shadow.estimate_paulis(&paulis, 10).unwrap()));
    });

    // Local Pauli subsystem purity: M = 2000, |A| = 8.
    let lp_pur = simulate(&circ)
        .backend(BackendKind::Stabilizer)
        .seed(SEED)
        .classical_shadows(ShadowEnsemble::LocalPauli, 2_000)
        .unwrap();
    group.bench_function("purity_local_pauli/m2k_k8", |b| {
        b.iter(|| {
            black_box(
                lp_pur
                    .estimate_purity(&[0, 1, 2, 3, 4, 5, 6, 7], 10)
                    .unwrap(),
            )
        });
    });

    // Global Clifford: M = 2000 (or 10k in full) x L = 100 stabilizer targets & 1000 Paulis.
    let gc_m = if cfg!(feature = "bench-fast") {
        1_000
    } else {
        10_000
    };
    let gc_shadow = simulate(&circ)
        .backend(BackendKind::Stabilizer)
        .seed(SEED)
        .classical_shadows(ShadowEnsemble::GlobalClifford, gc_m)
        .unwrap();
    gc_shadow.prepare_tableaux();

    group.bench_function("global_clifford/pauli_l1k", |b| {
        b.iter(|| black_box(gc_shadow.estimate_paulis(&paulis, 10).unwrap()));
    });

    let targets: Vec<StabilizerBackend> = (0..100u64)
        .map(|i| {
            let mut s = StabilizerBackend::new(0);
            s.init(n, 0).unwrap();
            let tc = random_clifford_circuit(n, SEED + 100 + i);
            s.apply_instructions(&tc.instructions).unwrap();
            s
        })
        .collect();
    let target_refs: Vec<&StabilizerBackend> = targets.iter().collect();
    group.bench_function("global_clifford/fidelity_stab_l100", |b| {
        b.iter(|| {
            black_box(
                gc_shadow
                    .estimate_fidelity_stabilizers(&target_refs, 10)
                    .unwrap(),
            )
        });
    });

    group.finish();
}

criterion_group!(
    name = shadow_benches;
    config = common::criterion_config();
    targets = bench_local_pauli_acquire, bench_global_clifford_gen_and_acquire, bench_post_processing
);
criterion_main!(shadow_benches);
