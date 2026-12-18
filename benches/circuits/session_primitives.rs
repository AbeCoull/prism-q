//! Criterion benchmarks for arbitrary-width unitaries, arbitrary-width Kraus
//! channels, native projection/reset, persistent sessions, and checkpointing.

use std::f64::consts::PI;
use std::hint::black_box;

use criterion::{BenchmarkId, Criterion};
use num_complex::Complex64;
use prism_q::{
    BackendKind, Circuit, CircuitBuilder, Gate, NoiseChannel, PauliAxis, PauliObservable,
    PauliTerm, Session, simulate,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn random_unitary(k: usize, seed: u64) -> Vec<Complex64> {
    let dim = 1usize << k;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cols: Vec<Vec<Complex64>> = (0..dim)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    let u1: f64 = rng.random::<f64>().max(1e-15);
                    let u2: f64 = rng.random::<f64>();
                    let r = (-2.0 * u1.ln()).sqrt();
                    let theta = 2.0 * PI * u2;
                    Complex64::new(r * theta.cos(), r * theta.sin())
                })
                .collect()
        })
        .collect();
    for j in 0..dim {
        for i in 0..j {
            let dot: Complex64 = cols[i]
                .iter()
                .zip(cols[j].iter())
                .map(|(a, b)| a.conj() * b)
                .sum();
            let (left, right) = cols.split_at_mut(j);
            for (dst, &src) in right[0].iter_mut().zip(left[i].iter()) {
                *dst -= dot * src;
            }
        }
        let norm = cols[j].iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
        for v in &mut cols[j] {
            *v /= norm;
        }
    }
    let mut mat = vec![Complex64::new(0.0, 0.0); dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            mat[r * dim + c] = cols[c][r];
        }
    }
    mat
}

fn random_cptp_kraus(k: usize, num_ops: usize, seed: u64) -> Vec<Vec<Complex64>> {
    let extra = num_ops.trailing_zeros() as usize;
    let big = random_unitary(k + extra, seed);
    let dim = 1usize << k;
    let big_dim = dim * num_ops;
    (0..num_ops)
        .map(|m| {
            let mut op = vec![Complex64::new(0.0, 0.0); dim * dim];
            for r in 0..dim {
                for c in 0..dim {
                    op[r * dim + c] = big[(m * dim + r) * big_dim + c];
                }
            }
            op
        })
        .collect()
}

fn layered_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = CircuitBuilder::new(n);
    for _ in 0..layers {
        for q in 0..n {
            b.ry(rng.random::<f64>() * PI, q)
                .rz(rng.random::<f64>() * PI, q);
        }
        for q in (0..n.saturating_sub(1)).step_by(2) {
            b.cx(q, q + 1);
        }
        for q in (1..n.saturating_sub(1)).step_by(2) {
            b.cx(q, q + 1);
        }
    }
    b.build()
}

pub fn register(c: &mut Criterion) {
    // 1. Arbitrary-width unitaries: contiguous vs non-contiguous across k=3..=8 on 14q.
    let mut g = c.benchmark_group("wide_unitary_14q");
    for k in [3usize, 4, 5, 6, 7, 8] {
        let gate = Gate::unitary(random_unitary(k, 0xDEAD_BEEF + k as u64), k).unwrap();
        let contig: Vec<usize> = (0..k).rev().collect();
        let noncontig: Vec<usize> = (0..k)
            .map(|i| if i < 7 { i * 2 } else { (i - 7) * 2 + 1 })
            .collect();

        let mut s = Session::new(14, BackendKind::Statevector, 42).unwrap();
        s.apply_circuit(&layered_circuit(14, 2, 0xDEAD_BEEF))
            .unwrap();
        g.bench_with_input(BenchmarkId::new("contiguous", k), &k, |b, _| {
            b.iter(|| {
                s.apply_gate(black_box(&gate), black_box(&contig)).unwrap();
            });
        });
        g.bench_with_input(BenchmarkId::new("non_contiguous", k), &k, |b, _| {
            b.iter(|| {
                s.apply_gate(black_box(&gate), black_box(&noncontig))
                    .unwrap();
            });
        });
    }
    g.finish();

    // 2. Arbitrary-width Kraus on 8q density matrix (2q specialized vs 3q/4q native).
    let mut g = c.benchmark_group("wide_kraus_dm_8q");
    for (k, ops) in [(2usize, 4usize), (3, 4), (4, 4)] {
        let ch = NoiseChannel::kraus(random_cptp_kraus(k, ops, 0xDEAD_BEEF + k as u64), k).unwrap();
        let targets: Vec<usize> = (0..k).map(|i| i * 2).collect();
        let mut dm = Session::new(8, BackendKind::DensityMatrix, 42).unwrap();
        dm.apply_circuit(&layered_circuit(8, 2, 0xDEAD_BEEF))
            .unwrap();
        g.bench_with_input(BenchmarkId::new("non_contiguous", k), &k, |b, _| {
            b.iter(|| {
                dm.apply_channel(black_box(&ch), black_box(&targets))
                    .unwrap();
            });
        });
    }
    g.finish();

    // 3. Native projection & reset on 16q and 20q statevectors.
    let mut g = c.benchmark_group("native_project_reset");
    for n in [16usize, 20] {
        let mut s = Session::new(n, BackendKind::Statevector, 42).unwrap();
        s.apply_circuit(&layered_circuit(n, 2, 0xDEAD_BEEF))
            .unwrap();
        let cp = s.checkpoint().unwrap();
        g.bench_with_input(BenchmarkId::new("project_sv", n), &n, |b, _| {
            b.iter(|| {
                s.restore(&cp).unwrap();
                black_box(s.project(0, true, true).unwrap());
            });
        });
        g.bench_with_input(BenchmarkId::new("reset_sv", n), &n, |b, _| {
            b.iter(|| {
                s.restore(&cp).unwrap();
                s.reset(0).unwrap();
            });
        });
    }
    g.finish();

    // 4. Persistent session vs state extraction/reinjection vs monolithic (16q, 10 segments).
    let mut g = c.benchmark_group("session_vs_reinject_16q");
    let segs: Vec<Circuit> = (0..10)
        .map(|i| layered_circuit(16, 1, 0xDEAD_BEEF + i as u64))
        .collect();
    let mut mono = Circuit::new(16, 0);
    for seg in &segs {
        for inst in &seg.instructions {
            mono.instructions.push(inst.clone());
        }
    }
    g.bench_function("monolithic_10seg", |b| {
        b.iter(|| {
            black_box(
                simulate(&mono)
                    .backend(BackendKind::Statevector)
                    .seed(42)
                    .state_vector()
                    .unwrap(),
            )
        });
    });
    g.bench_function("session_10seg", |b| {
        let mut s = Session::new(16, BackendKind::Statevector, 42).unwrap();
        b.iter(|| {
            s.reset_all().unwrap();
            for seg in &segs {
                s.apply_circuit(seg).unwrap();
            }
            black_box(s.probabilities().unwrap())
        });
    });
    g.bench_function("reinject_10seg", |b| {
        b.iter(|| {
            let mut sv = simulate(&segs[0])
                .backend(BackendKind::Statevector)
                .seed(42)
                .state_vector()
                .unwrap();
            for seg in &segs[1..] {
                sv = simulate(seg)
                    .backend(BackendKind::Statevector)
                    .initial_state(&sv)
                    .seed(42)
                    .state_vector()
                    .unwrap();
            }
            black_box(sv)
        });
    });
    g.finish();

    // 5. Checkpointing: save, restore, restore+suffix vs recompute prefix (16q & 20q).
    let mut g = c.benchmark_group("checkpoint_shared_prefix");
    for n in [16usize, 20] {
        let prefix = layered_circuit(n, 8, 0xDEAD_BEEF);
        let suffix = layered_circuit(n, 1, 0xCAFE_BABE);
        let obs =
            PauliObservable::from_terms([(1.0, vec![PauliTerm::new(0, PauliAxis::Z)])]).unwrap();
        let mut s = Session::new(n, BackendKind::Statevector, 42).unwrap();
        s.apply_circuit(&prefix).unwrap();
        let cp = s.checkpoint().unwrap();

        g.bench_with_input(BenchmarkId::new("checkpoint_create", n), &n, |b, _| {
            b.iter(|| black_box(s.checkpoint().unwrap()));
        });
        g.bench_with_input(BenchmarkId::new("checkpoint_restore", n), &n, |b, _| {
            b.iter(|| s.restore(&cp).unwrap());
        });
        g.bench_with_input(BenchmarkId::new("restore_and_suffix", n), &n, |b, _| {
            b.iter(|| {
                s.restore(&cp).unwrap();
                s.apply_circuit(&suffix).unwrap();
                black_box(s.expectation(&obs).unwrap())
            });
        });
        g.bench_with_input(
            BenchmarkId::new("recompute_prefix_suffix", n),
            &n,
            |b, _| {
                b.iter(|| {
                    s.reset_all().unwrap();
                    s.apply_circuit(&prefix).unwrap();
                    s.apply_circuit(&suffix).unwrap();
                    black_box(s.expectation(&obs).unwrap())
                });
            },
        );
    }
    g.finish();
}
