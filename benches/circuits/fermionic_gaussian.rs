use super::common::{SEED, configure_group, with_terminal_measurements};
use criterion::{BenchmarkId, Criterion};
use prism_q::engines::fermionic_gaussian::{
    add_bdg, add_fsim, add_givens, add_heisenberg, add_jw_hopping,
};
use prism_q::{BackendKind, Circuit, Gate, PauliTerm, sim};
use std::hint::black_box;

fn free_fermion_circuit(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for layer in 0..layers {
        for q in (layer % 2..n.saturating_sub(1)).step_by(2) {
            let theta = 0.25 + 0.02 * ((q + layer) % 9) as f64;
            if (q + layer).is_multiple_of(3) {
                add_bdg(&mut c, q, theta);
            } else {
                add_givens(&mut c, q, theta);
            }
        }
        if n >= 4 {
            let p = layer % (n / 2);
            let q = n - 1 - p;
            if p < q {
                add_jw_hopping(&mut c, p, q, 0.21);
            }
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.13 * ((q % 5) as f64 + 1.0)), &[q]);
        }
    }
    c
}

fn interacting_fermion_circuit(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for layer in 0..layers {
        for q in (layer % 2..n.saturating_sub(1)).step_by(2) {
            add_givens(&mut c, q, 0.35);
        }
        let p = (layer * 2) % (n - 1);
        add_fsim(&mut c, p, 0.28, 0.18);
        if n >= 4 {
            let h = (p + 2) % (n - 1);
            add_heisenberg(&mut c, h, 0.22, 0.14);
        }
    }
    c
}

fn bench_fermionic_gaussian(c: &mut Criterion) {
    let mut group = c.benchmark_group("fermionic_gaussian");
    configure_group(&mut group);

    for &n in &[16usize, 32, 64] {
        let circuit = free_fermion_circuit(n, 4);
        group.bench_with_input(BenchmarkId::new("free_marginals", n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    sim::simulate(black_box(&circuit))
                        .backend(BackendKind::FermionicGaussian { max_rank: 1 })
                        .seed(SEED)
                        .marginals()
                        .unwrap(),
                );
            });
        });
    }

    for &n in &[16usize, 32] {
        let circuit = with_terminal_measurements(free_fermion_circuit(n, 4));
        group.bench_with_input(BenchmarkId::new("free_shots_1000", n), &n, |b, _| {
            b.iter(|| {
                black_box(
                    sim::simulate(black_box(&circuit))
                        .backend(BackendKind::FermionicGaussian { max_rank: 1 })
                        .seed(SEED)
                        .shots(1_000)
                        .unwrap(),
                );
            });
        });
    }

    for &(n, max_rank) in &[(12usize, 16usize), (24, 16)] {
        let circuit = interacting_fermion_circuit(n, 3);
        let observables = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::x(0), PauliTerm::x(1)],
        ];
        let id = format!("{n}q_r{max_rank}");
        group.bench_function(BenchmarkId::new("interacting_expectations", id), |b| {
            b.iter(|| {
                black_box(
                    sim::simulate(black_box(&circuit))
                        .backend(BackendKind::FermionicGaussian { max_rank })
                        .seed(SEED)
                        .expectation_values(black_box(&observables))
                        .unwrap(),
                );
            });
        });
    }

    group.finish();
}

pub fn register(c: &mut Criterion) {
    bench_fermionic_gaussian(c);
}
