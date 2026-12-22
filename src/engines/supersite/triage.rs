use std::time::Instant;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::tsqr::tsqr_tall_skinny;
use super::{SuperSiteOptions, SuperSiteState};
use crate::circuit::Circuit;
use crate::gates::Gate;
use crate::pauli::PauliTerm;

pub(super) fn random_tall(rows: usize, cols: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..rows * cols)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect()
}

/// Brickwork patches of depth 10 joined by CX gates only, cycling over adjacent cuts.
pub(super) fn modular_cx(patches: usize, b: usize, cross: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(patches * b, 0);
    let mut layer = 0usize;
    let mut intra = |c: &mut Circuit, rng: &mut ChaCha8Rng, layers: usize| {
        for _ in 0..layers {
            for p in 0..patches {
                let off = p * b;
                for q in 0..b {
                    c.add_gate(Gate::Rx(rng.random_range(-1.5..1.5)), &[off + q]);
                    c.add_gate(Gate::Rz(rng.random_range(-1.5..1.5)), &[off + q]);
                }
                let mut q = layer % 2;
                while q + 1 < b {
                    c.add_gate(Gate::Cx, &[off + q, off + q + 1]);
                    c.add_gate(
                        Gate::Rzz(rng.random_range(-0.9..0.9)),
                        &[off + q, off + q + 1],
                    );
                    q += 2;
                }
            }
            layer += 1;
        }
    };
    intra(&mut c, &mut rng, 5);
    for e in 0..cross {
        let cut = e % (patches - 1);
        let qa = cut * b + rng.random_range(0..b);
        let qb = (cut + 1) * b + rng.random_range(0..b);
        c.add_gate(Gate::Cx, &[qa, qb]);
        intra(&mut c, &mut rng, 1);
    }
    intra(&mut c, &mut rng, 5);
    c
}

#[test]
#[ignore = "timing"]
fn supersite_triage_cpu_tsqr() {
    let (rows, cols) = (1usize << 20, 32usize);
    let a = random_tall(rows, cols, 42);
    for rep in 0..7 {
        let t = Instant::now();
        let f = tsqr_tall_skinny(&a, rows, cols);
        println!(
            "cpu tsqr rep{rep} rank {} {:.2} ms",
            f.rank,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}

#[test]
#[ignore = "timing"]
fn supersite_triage_cpu_64q() {
    let c = modular_cx(4, 16, 12, 42);
    for rep in 0..3 {
        let t = Instant::now();
        let mut s = SuperSiteState::new(&[16; 4], SuperSiteOptions::default()).unwrap();
        s.apply_circuit(&c).unwrap();
        let wall = t.elapsed().as_secs_f64();
        println!("cpu 64q rep{rep} {:.3} s {:?}", wall, s.report());
        if rep == 0 {
            let z = s
                .pauli_expectation(&[PauliTerm::z(0), PauliTerm::z(16)])
                .unwrap();
            println!("cpu 64q <Z0 Z16> {z:.17e}");
        }
    }
}

#[cfg(feature = "gpu")]
mod gpu_qr {
    use super::*;
    use crate::backend::mps::{SvdWorkspace, svd_with_workspace};
    use crate::engines::supersite::dd::{Cdd, Dd};
    use crate::engines::supersite::gpu::Workspace;
    use crate::gpu::kernels::supersite::Blocks;
    use crate::gpu::{GpuBuffer, GpuContext, complex_as_interleaved, complex_as_interleaved_mut};
    use rayon::prelude::*;

    const ZERO: Complex64 = Complex64::new(0.0, 0.0);

    /// Column-major `a (m x k) * b (k x n)`.
    fn matmul(a: &[Complex64], b: &[Complex64], m: usize, k: usize) -> Vec<Complex64> {
        let mut out = vec![ZERO; m * (b.len() / k)];
        out.par_chunks_mut(m)
            .zip(b.par_chunks(k))
            .for_each(|(o, bc)| {
                for (ac, &f) in a.chunks_exact(m).zip(bc) {
                    for (d, &v) in o.iter_mut().zip(ac) {
                        *d += v * f;
                    }
                }
            });
        out
    }

    /// `A = U diag(10^-1 .. 10^-n) V^H` with Haar-like dense `V`, or `V = I` when `graded`.
    fn ill_conditioned(rows: usize, n: usize, graded: bool) -> Vec<Complex64> {
        let mut u = tsqr_tall_skinny(&random_tall(rows, n, 42), rows, n).q;
        for (c, col) in u.chunks_exact_mut(rows).enumerate() {
            let s = 10f64.powi(-(c as i32 + 1));
            col.iter_mut().for_each(|z| *z *= s);
        }
        if graded {
            return u;
        }
        let v = tsqr_tall_skinny(&random_tall(n, n, 7), n, n).q;
        let vh: Vec<Complex64> = (0..n * n).map(|i| v[(i % n) * n + i / n].conj()).collect();
        matmul(&u, &vh, rows, n)
    }

    fn quality(
        name: &str,
        a: &[Complex64],
        q: &[Complex64],
        r: &[Complex64],
        rows: usize,
        n: usize,
    ) {
        let k = q.len() / rows;
        let deviation = |i: usize, j: usize, d: Complex64| {
            let want = if i == j { 1.0 } else { 0.0 };
            (d - want).norm_sqr()
        };
        let (naive, orth) = (0..k * k)
            .into_par_iter()
            .map(|ij| {
                let (i, j) = (ij / k, ij % k);
                let mut plain = ZERO;
                let mut exact = Cdd::default();
                for (x, y) in q[i * rows..(i + 1) * rows].iter().zip(&q[j * rows..]) {
                    plain += x.conj() * y;
                    exact = exact + Cdd::from(x.conj()) * Cdd::from(*y);
                }
                if i == j {
                    exact.re = exact.re - Dd::from(1.0);
                }
                (deviation(i, j, plain), exact.to_c64().norm_sqr())
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        let qr = matmul(q, r, rows, k);
        let res: f64 = qr.iter().zip(a).map(|(x, y)| (x - y).norm_sqr()).sum();
        let nrm: f64 = a.iter().map(|x| x.norm_sqr()).sum();
        let mut ws = SvdWorkspace::default();
        svd_with_workspace(&mut ws, r, k, n);
        let sv: Vec<String> = ws
            .result
            .s
            .iter()
            .take(14)
            .enumerate()
            .map(|(i, s)| {
                let w = 10f64.powi(-(i as i32 + 1));
                format!("{:.1e}", (s - w).abs() / w)
            })
            .collect();
        println!(
            "{name}: rank {k}/{n} orth_fro {:.3e} (naive sum {:.3e}) resid {:.3e} sv_rel {}",
            orth.sqrt(),
            naive.sqrt(),
            (res / nrm).sqrt(),
            sv.join(" ")
        );
    }

    fn row_to_col(r: &[Complex64], rank: usize, n: usize) -> Vec<Complex64> {
        (0..rank * n)
            .map(|i| r[(i % rank) * n + i / rank])
            .collect()
    }

    #[test]
    #[ignore = "device timing"]
    fn supersite_triage_gpu_qr() {
        let ctx = GpuContext::new(0).unwrap();
        let mut ws = Workspace::default();
        for (name, rows, n, a) in [
            (
                "random 2^20x32",
                1usize << 20,
                32usize,
                random_tall(1 << 20, 32, 42),
            ),
            (
                "graded 2^14x14",
                1 << 14,
                14,
                ill_conditioned(1 << 14, 14, true),
            ),
            (
                "dense-V 2^14x14",
                1 << 14,
                14,
                ill_conditioned(1 << 14, 14, false),
            ),
            (
                "dense-V 2^20x14",
                1 << 20,
                14,
                ill_conditioned(1 << 20, 14, false),
            ),
        ] {
            let shape = Blocks {
                blocks: 1,
                rows,
                cols: n,
            };
            let host =
                GpuBuffer::<f64>::from_host(ctx.device(), complex_as_interleaved(&a)).unwrap();
            let mut dev = GpuBuffer::<f64>::alloc_zeros(ctx.device(), 2 * rows * n).unwrap();
            let mut r = None;
            for rep in 0..6 {
                dev.copy_from_device(ctx.device(), &host).unwrap();
                ctx.synchronize().unwrap();
                let t = Instant::now();
                let f = ws.orthonormalize(&ctx, &mut dev, shape).unwrap();
                ctx.synchronize().unwrap();
                println!(
                    "gpu qr {name} rep{rep} {:.2} ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
                r = Some(f);
            }
            let r = r.unwrap();
            let mut q = vec![ZERO; rows * r.rows];
            dev.copy_prefix_to_host(ctx.device(), complex_as_interleaved_mut(&mut q))
                .unwrap();
            quality(&format!("gpu {name}"), &a, &q, &r.to_c64(), rows, n);
            let c = tsqr_tall_skinny(&a, rows, n);
            quality(
                &format!("cpu {name}"),
                &a,
                &c.q,
                &row_to_col(&c.r, c.rank, n),
                rows,
                n,
            );
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "device timing"]
fn supersite_triage_gpu_64q() {
    let ctx = crate::gpu::GpuContext::new(0).unwrap();
    let c = modular_cx(4, 16, 12, 42);
    for rep in 0..4 {
        let t = Instant::now();
        let mut s =
            SuperSiteState::new_with_gpu(&[16; 4], SuperSiteOptions::default(), ctx.clone())
                .unwrap();
        s.apply_circuit(&c).unwrap();
        ctx.synchronize().unwrap();
        println!(
            "gpu 64q rep{rep} {:.3} s {:?}",
            t.elapsed().as_secs_f64(),
            s.report()
        );
        let z = s
            .pauli_expectation(&[PauliTerm::z(0), PauliTerm::z(16)])
            .unwrap();
        println!(
            "gpu 64q <Z0 Z16> {z:.17e} norm {:.17e}",
            s.pauli_expectation(&[]).unwrap()
        );
    }
}
