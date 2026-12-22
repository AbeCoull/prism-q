use std::time::{Duration, Instant};

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use super::*;
use crate::circuit::Circuit;
use crate::engines::supersite::SuperSiteState;
use crate::engines::supersite::dd::Cdd;
use crate::engines::supersite::tsqr::tsqr_tall_skinny;
use crate::gpu::complex_as_interleaved;

fn random_tall(rows: usize, cols: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..rows * cols)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect()
}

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

/// `U S V^H` with `n` singular values spaced evenly in exponent over `1e-1..1e-14` and dense
/// `V`, or `V = I` when `graded`.
fn ill_conditioned(rows: usize, n: usize, graded: bool) -> Vec<Complex64> {
    let mut u = tsqr_tall_skinny(&random_tall(rows, n, 42), rows, n).q;
    for (c, col) in u.chunks_exact_mut(rows).enumerate() {
        let s = 10f64.powf(-1.0 - 13.0 * c as f64 / (n - 1) as f64);
        col.iter_mut().for_each(|z| *z *= s);
    }
    if graded {
        return u;
    }
    let v = tsqr_tall_skinny(&random_tall(n, n, 7), n, n).q;
    let vh: Vec<Complex64> = (0..n * n).map(|i| v[(i % n) * n + i / n].conj()).collect();
    matmul(&u, &vh, rows, n)
}

/// `||Q^H Q - I||_F` with the inner products accumulated in double-double, since a plain
/// sum of `2^20` products carries more error than the `1e-13` being tested.
fn orthogonality(q: &[Complex64], rows: usize) -> f64 {
    let k = q.len() / rows;
    (0..k * k)
        .into_par_iter()
        .map(|ij| {
            let (i, j) = (ij / k, ij % k);
            let mut d = Cdd::default();
            for (x, y) in q[i * rows..(i + 1) * rows].iter().zip(&q[j * rows..]) {
                d = d + Cdd::from(x.conj()) * Cdd::from(*y);
            }
            if i == j {
                d.re = d.re - Dd::from(1.0);
            }
            d.to_c64().norm_sqr()
        })
        .sum::<f64>()
        .sqrt()
}

struct DeviceQr {
    ctx: Arc<GpuContext>,
    ws: Workspace,
}

impl DeviceQr {
    fn new() -> Self {
        Self {
            ctx: GpuContext::new(0).unwrap(),
            ws: Workspace::default(),
        }
    }

    /// Factor `a`, returning `Q`, column-major `R`, its rank, and the device milliseconds.
    fn run(
        &mut self,
        a: &[Complex64],
        rows: usize,
    ) -> (Vec<Complex64>, Vec<Complex64>, usize, f64) {
        let shape = Blocks {
            blocks: 1,
            rows,
            cols: a.len() / rows,
        };
        let device = self.ctx.device();
        let mut buf = GpuBuffer::from_host(device, complex_as_interleaved(a)).unwrap();
        self.ctx.synchronize().unwrap();
        let start = Instant::now();
        let r = self.ws.orthonormalize(&self.ctx, &mut buf, shape).unwrap();
        self.ctx.synchronize().unwrap();
        let millis = start.elapsed().as_secs_f64() * 1e3;
        let mut q = vec![ZERO; rows * r.rows];
        buf.copy_prefix_to_host(device, complex_as_interleaved_mut(&mut q))
            .unwrap();
        (q, r.to_c64(), r.rows, millis)
    }
}

fn relative_residual(a: &[Complex64], qr: &[Complex64]) -> f64 {
    let err: f64 = qr.iter().zip(a).map(|(x, y)| (x - y).norm_sqr()).sum();
    let norm: f64 = a.iter().map(|z| z.norm_sqr()).sum();
    (err / norm).sqrt()
}

#[test]
fn device_qr_keeps_fourteen_decades() {
    let mut qr = DeviceQr::new();
    let (rows, n) = (1 << 14, 14);
    for graded in [true, false] {
        let a = ill_conditioned(rows, n, graded);
        let (q, r, rank, _) = qr.run(&a, rows);
        assert_eq!(rank, n, "graded={graded}");
        let orth = orthogonality(&q, rows);
        assert!(orth < 1e-13, "graded={graded}: orthogonality {orth:.3e}");
        let residual = relative_residual(&a, &matmul(&q, &r, rows, n));
        assert!(residual < 1e-15, "graded={graded}: residual {residual:.3e}");
        let mut svd = SvdWorkspace::default();
        svd_with_workspace(&mut svd, &r, n, n);
        for (k, s) in svd.result.s.iter().enumerate() {
            let want = 10f64.powi(-(k as i32 + 1));
            // `A` is formed in double, so its own small singular values move by `1e-17`.
            let tol = 1e-14 + 1e-17 * 10.0 / want;
            assert!((s - want).abs() < tol * want, "graded={graded}: {k} {s:e}");
        }
    }
}

#[test]
fn device_qr_drops_dependent_columns() {
    let mut qr = DeviceQr::new();
    let (rows, n) = (1 << 12, 9);
    let mut a = random_tall(rows, n, 42);
    for r in 0..rows {
        a[4 * rows + r] = a[rows + r] - a[2 * rows + r];
        a[7 * rows + r] = ZERO;
    }
    let (q, r, rank, _) = qr.run(&a, rows);
    assert_eq!(rank, 7);
    assert!(orthogonality(&q, rows) < 1e-13);
    assert!(relative_residual(&a, &matmul(&q, &r, rows, rank)) < 1e-15);
}

#[test]
fn gram_covers_every_row_and_column_count() {
    let ctx = GpuContext::new(0).unwrap();
    let mut ws = Workspace::default();
    let mut shapes = vec![(1, 32772, 36), (3, 20, 68)];
    for rows in [4, 8, 12, 40, 100] {
        shapes.extend([5, 36, 48, 130, 260].map(|cols| (1, rows, cols)));
    }
    for (blocks, rows, cols) in shapes {
        let shape = Blocks { blocks, rows, cols };
        let a = random_tall(rows, blocks * cols, 42);
        let buf = GpuBuffer::from_host(ctx.device(), complex_as_interleaved(&a)).unwrap();
        let got = ws.gram(&ctx, &buf, shape).unwrap().to_c64();
        let mut want = vec![ZERO; cols * cols];
        for block in a.chunks_exact(rows * cols) {
            let adjoint: Vec<Complex64> = (0..rows * cols)
                .map(|i| block[(i % cols) * rows + i / cols].conj())
                .collect();
            for (w, z) in want.iter_mut().zip(matmul(&adjoint, block, cols, rows)) {
                *w += z;
            }
        }
        for (g, w) in got.iter().zip(&want) {
            let tol = 1e-14 * (blocks * rows) as f64;
            assert!((g - w).norm() < tol, "{shape:?}: {g} vs {w}");
        }
    }
}

#[test]
fn weak_schmidt_vectors_are_orthonormal_up_to_their_weight() {
    let ctx = GpuContext::new(0).unwrap();
    let options = SuperSiteOptions::default().with_svd_epsilon(0.0);
    for angle in [1e-2, 1e-6, 1e-12] {
        let mut state = SuperSiteState::new_with_gpu(&[6, 6], options, ctx.clone()).unwrap();
        let mut circuit = Circuit::new(12, 0);
        for q in 0..12 {
            circuit.add_gate(Gate::Ry(if q < 6 { 1.0 } else { angle }), &[q]);
        }
        circuit.add_gate(Gate::Cz, &[2, 8]);
        state.apply_circuit(&circuit).unwrap();
        let sites = state.gpu.as_ref().unwrap().to_host().unwrap();
        let [lo, hi] = &sites[..] else { unreachable!() };
        assert_eq!(hi.chi_l, 2);
        let weight = |k: usize| {
            lo.slices[k]
                .iter()
                .map(|z| z.norm_sqr())
                .sum::<f64>()
                .sqrt()
        };
        assert!(weight(1) < angle, "{angle:e}: {:e}", weight(1));
        for (i, j) in [(0, 0), (0, 1), (1, 1)] {
            let gram: Complex64 = hi.slices[i]
                .iter()
                .zip(&hi.slices[j])
                .map(|(a, b)| a.conj() * b)
                .sum();
            let off = (gram - f64::from(u8::from(i == j))).norm() * weight(i) * weight(j);
            assert!(off < 1e-14, "{angle:e} ({i},{j}): {off:.3e}");
        }
    }
}

#[test]
#[ignore = "times the device QR against the host path; needs an idle machine"]
fn device_qr_timing() {
    let mut qr = DeviceQr::new();
    let rows = 1 << 20;
    let summary = |name: &str, mut ms: Vec<f64>| {
        println!("{name} ms in order: {ms:.1?}");
        ms.sort_by(f64::total_cmp);
        let (lo, mid, hi) = (ms[0], ms[ms.len() / 2], ms[ms.len() - 1]);
        println!("{name}: min {lo:.2} median {mid:.2} max {hi:.2} ms");
    };
    for (name, n, a) in [
        ("random", 32, random_tall(rows, 32, 42)),
        ("1e-1..1e-14 dense", 32, ill_conditioned(rows, 32, false)),
        ("1e-1..1e-14 dense", 14, ill_conditioned(rows, 14, false)),
    ] {
        let host = tsqr_tall_skinny(&a, rows, n);
        let host_ms = (0..9).map(|_| {
            let start = Instant::now();
            std::hint::black_box(tsqr_tall_skinny(&a, rows, n));
            start.elapsed().as_secs_f64() * 1e3
        });
        summary(&format!("{name} x{n} host"), host_ms.collect());
        let (q, _, rank, _) = qr.run(&a, rows);
        let device_ms = (0..40).map(|_| qr.run(&a, rows).3).collect();
        summary(&format!("{name} x{n} device"), device_ms);
        for idle in [5, 10, 20] {
            std::thread::sleep(Duration::from_secs(idle));
            let ms: Vec<f64> = (0..5).map(|_| qr.run(&a, rows).3).collect();
            println!("{name} x{n} device after {idle} s idle: {ms:.1?} ms");
        }

        let (h, d) = (orthogonality(&host.q, rows), orthogonality(&q, rows));
        println!("{name} x{n} ||Q^H Q - I||_F: host {h:.3e}, device {d:.3e}");
        assert_eq!((host.rank, rank), (n, n));
        assert!(d < 1e-13);
    }
}
