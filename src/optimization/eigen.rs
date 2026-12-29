//! Largest eigenpairs of a symmetric matrix supported on the edges of a graph.
//!
//! Chebyshev filtered subspace iteration: a polynomial of the matrix damps the spectrum
//! below the wanted eigenvalues, then a Rayleigh-Ritz step separates what is left. The
//! block is wider than the number of wanted pairs, so repeated eigenvalues all appear.

use std::f64::consts::TAU;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{for_each_chunk, invalid};
use crate::error::Result;
use crate::graphs::Graph;

const DENSE_MAX_VERTICES: usize = 64;
const GUARD_VECTORS: usize = 16;
/// Columns filtered together, one task each.
const PANEL: usize = 4;
const MAX_FILTER_DEGREE: usize = 512;
/// Largest amplification of one filter pass. Past it the block turns numerically
/// dependent on its leading vector.
const MAX_FILTER_GROWTH: f64 = 1e10;

/// Largest algebraic eigenpairs, in decreasing order of eigenvalue.
#[derive(Debug, Clone, PartialEq)]
pub struct EigenPairs {
    pub values: Vec<f64>,
    /// `|Av - lambda v|` of each pair, for a unit vector `v`.
    pub residuals: Vec<f64>,
    /// Whether every residual is within the tolerance.
    pub converged: bool,
    /// Matrix products applied to each vector of the block, zero for a dense solve.
    pub products: usize,
    vectors: Vec<f64>,
    num_vertices: usize,
}

impl EigenPairs {
    /// Unit eigenvector `i`, signed so that its first entry of largest magnitude is positive.
    ///
    /// # Panics
    /// Panics when `i` is not below the number of pairs.
    pub fn vector(&self, i: usize) -> &[f64] {
        assert!(i < self.values.len(), "eigenpair {i} was not computed");
        &self.vectors[i * self.num_vertices..(i + 1) * self.num_vertices]
    }
}

/// Compute the `k` largest eigenpairs of the matrix holding `weights[e]` at both positions
/// of edge `e` and zero elsewhere.
///
/// `tolerance` bounds the residuals relative to a bound on the spectral radius. The run
/// stops after `max_products` matrix products per vector, and the result says through
/// [`EigenPairs::converged`] whether the tolerance was met. A seed gives the same bits at
/// any thread count.
///
/// # Errors
/// Rejects `k` above the vertex count, a wrong number of weights, a weight that is not
/// finite, and a tolerance that is not positive.
pub fn largest_eigenpairs(
    graph: &Graph,
    weights: &[f64],
    k: usize,
    seed: u64,
    tolerance: f64,
    max_products: usize,
) -> Result<EigenPairs> {
    let n = graph.num_vertices();
    if weights.len() != graph.num_edges() {
        return Err(invalid(format!(
            "expected {} guide weights, got {}",
            graph.num_edges(),
            weights.len()
        )));
    }
    if let Some(e) = weights.iter().position(|w| !w.is_finite()) {
        return Err(invalid(format!("guide weight of edge {e} is not finite")));
    }
    if k > n {
        return Err(invalid(format!("{k} eigenpairs of a matrix of order {n}")));
    }
    if tolerance.is_nan() || tolerance <= 0.0 {
        return Err(invalid(format!(
            "tolerance {tolerance} is not a positive number"
        )));
    }
    if k == 0 {
        return Ok(EigenPairs {
            values: Vec::new(),
            residuals: Vec::new(),
            converged: true,
            products: 0,
            vectors: Vec::new(),
            num_vertices: n,
        });
    }
    // The scale is a power of two, so scaling loses nothing and squares cannot overflow.
    let largest = weights.iter().fold(0.0f64, |m, w| m.max(w.abs()));
    let scale = if largest > 0.0 {
        2f64.powi(largest.log2().floor().clamp(-1000.0, 1000.0) as i32)
    } else {
        1.0
    };
    let matrix = EdgeMatrix::new(graph, weights, scale);
    let block = k + GUARD_VECTORS;
    let (pairs, products) = if n <= DENSE_MAX_VERTICES || n < 3 * block {
        (matrix.solve_dense(), 0)
    } else {
        matrix.solve_filtered(k, block, seed, tolerance, max_products)
    };
    Ok(matrix.finish(pairs, k, scale, tolerance, products))
}

/// Ritz values in decreasing order with their vectors, stored one after the other.
pub(super) struct Ritz {
    pub(super) values: Vec<f64>,
    vectors: Vec<f64>,
}

struct EdgeMatrix<'g> {
    graph: &'g Graph,
    /// Entry of each adjacency slot, aligned with the concatenated neighbor lists.
    entries: Vec<f64>,
    offsets: Vec<usize>,
    /// Upper bound on the magnitude of every eigenvalue.
    radius: f64,
}

impl<'g> EdgeMatrix<'g> {
    fn new(graph: &'g Graph, weights: &[f64], scale: f64) -> Self {
        let n = graph.num_vertices();
        let mut entries = Vec::with_capacity(2 * graph.num_edges());
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        for v in 0..n {
            let slots = graph.incident_edges(v).iter();
            entries.extend(slots.map(|&e| weights[e as usize] / scale));
            offsets.push(entries.len());
        }
        let mut matrix = Self {
            graph,
            entries,
            offsets,
            radius: 0.0,
        };
        matrix.radius = matrix.radius_bound();
        matrix
    }

    fn row(&self, v: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let entries = &self.entries[self.offsets[v]..self.offsets[v + 1]];
        let columns = self.graph.neighbors(v).iter().map(|&u| u as usize);
        columns.zip(entries.iter().copied())
    }

    /// Collatz-Wielandt bound: for a positive `x`, the largest ratio `(|A|x)_v / x_v`
    /// bounds the spectral radius of `|A|`, hence that of `A`.
    fn radius_bound(&self) -> f64 {
        let n = self.graph.num_vertices();
        let mut x = vec![1.0f64; n];
        let mut best = f64::INFINITY;
        for _ in 0..8 {
            let image: Vec<f64> = (0..n)
                .map(|v| self.row(v).map(|(u, a)| a.abs() * x[u]).sum())
                .collect();
            let ratio = image.iter().zip(&x).fold(0.0f64, |m, (y, x)| m.max(y / x));
            best = best.min(ratio);
            if ratio == 0.0 {
                break;
            }
            for (x, y) in x.iter_mut().zip(&image) {
                *x = (*x + y / ratio) / 2.0;
            }
        }
        best * (1.0 + 1e-12)
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        for (v, y) in y.iter_mut().enumerate() {
            *y = self.row(v).map(|(u, a)| a * x[u]).sum();
        }
    }

    fn solve_dense(&self) -> Ritz {
        let n = self.graph.num_vertices();
        let mut dense = vec![0.0; n * n];
        for v in 0..n {
            for (u, a) in self.row(v) {
                dense[v * n + u] = a;
            }
        }
        symmetric_eigen(dense, n)
    }

    fn solve_filtered(
        &self,
        k: usize,
        block: usize,
        seed: u64,
        tolerance: f64,
        max_products: usize,
    ) -> (Ritz, usize) {
        let n = self.graph.num_vertices();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut basis: Vec<f64> = (0..n * block).map(|_| gaussian(&mut rng)).collect();
        let mut images = vec![0.0; n * block];
        let mut degree = 16;
        let mut products = 0;
        loop {
            orthonormalize(&mut basis, n, &mut rng);
            for_each_chunk(&mut images, n, |j, image| {
                self.apply(&basis[j * n..(j + 1) * n], image);
            });
            products += 1;
            let mut projected = vec![0.0; block * block];
            for_each_chunk(&mut projected, block, |i, row| {
                let left = &basis[i * n..(i + 1) * n];
                for (j, entry) in row.iter_mut().enumerate() {
                    *entry = dot(left, &images[j * n..(j + 1) * n]);
                }
            });
            for i in 0..block {
                for j in 0..i {
                    let mean = (projected[i * block + j] + projected[j * block + i]) / 2.0;
                    projected[i * block + j] = mean;
                    projected[j * block + i] = mean;
                }
            }
            let inner = symmetric_eigen(projected, block);
            basis = combine(&basis, n, &inner.vectors, block);
            images = combine(&images, n, &inner.vectors, block);
            let ritz = Ritz {
                values: inner.values,
                vectors: basis,
            };
            let worst = (0..k)
                .map(|j| {
                    let span = j * n..(j + 1) * n;
                    residual(&images[span.clone()], &ritz.vectors[span], ritz.values[j])
                })
                .fold(0.0, f64::max);
            // Half the tolerance leaves room for the rounding of the final check.
            if worst <= 0.5 * tolerance * self.radius || products >= max_products {
                return (ritz, products);
            }
            basis = ritz.vectors;
            let filter = Filter::new(
                &ritz.values,
                k,
                self.radius,
                degree.min(max_products - products),
            );
            self.filter(&mut basis, &filter);
            products += filter.degree;
            degree = (2 * degree).min(MAX_FILTER_DEGREE);
        }
    }

    /// Replace each column `x` by `T_degree((A - center) / half_width) x`.
    fn filter(&self, basis: &mut [f64], filter: &Filter) {
        let n = self.graph.num_vertices();
        for_each_chunk(basis, PANEL * n, |_, columns| {
            let mut previous = vec![[0.0; PANEL]; n];
            for (c, column) in columns.chunks(n).enumerate() {
                for (row, &x) in previous.iter_mut().zip(column) {
                    row[c] = x;
                }
            }
            let mut current = vec![[0.0; PANEL]; n];
            self.filter_step(
                &previous,
                &mut current,
                1.0 / filter.half_width,
                filter,
                0.0,
            );
            for _ in 1..filter.degree {
                self.filter_step(
                    &current,
                    &mut previous,
                    2.0 / filter.half_width,
                    filter,
                    1.0,
                );
                std::mem::swap(&mut previous, &mut current);
            }
            for (c, column) in columns.chunks_mut(n).enumerate() {
                for (row, x) in current.iter().zip(column) {
                    *x = row[c];
                }
            }
        });
    }

    /// `y = factor (A - center) x - keep y`.
    #[inline(always)]
    fn filter_step(
        &self,
        x: &[[f64; PANEL]],
        y: &mut [[f64; PANEL]],
        factor: f64,
        filter: &Filter,
        keep: f64,
    ) {
        for (v, y) in y.iter_mut().enumerate() {
            let mut sum = x[v].map(|x| -filter.center * x);
            for (u, a) in self.row(v) {
                for (sum, x) in sum.iter_mut().zip(&x[u]) {
                    *sum += a * x;
                }
            }
            for (y, sum) in y.iter_mut().zip(sum) {
                *y = factor * sum - keep * *y;
            }
        }
    }

    fn finish(
        &self,
        ritz: Ritz,
        k: usize,
        scale: f64,
        tolerance: f64,
        products: usize,
    ) -> EigenPairs {
        let n = self.graph.num_vertices();
        let Ritz {
            mut values,
            mut vectors,
        } = ritz;
        values.truncate(k);
        vectors.truncate(k * n);
        let mut image = vec![0.0; n];
        let mut residuals = Vec::with_capacity(k);
        for (vector, &value) in vectors.chunks_mut(n).zip(&values) {
            let peak = vector
                .iter()
                .fold(0.0f64, |m, &x| if x.abs() > m.abs() { x } else { m });
            if peak < 0.0 {
                vector.iter_mut().for_each(|x| *x = -*x);
            }
            self.apply(vector, &mut image);
            residuals.push(residual(&image, vector, value));
        }
        let converged = residuals.iter().all(|&r| r <= tolerance * self.radius);
        values.iter_mut().for_each(|x| *x *= scale);
        residuals.iter_mut().for_each(|x| *x *= scale);
        EigenPairs {
            values,
            residuals,
            converged,
            products,
            vectors,
            num_vertices: n,
        }
    }
}

struct Filter {
    center: f64,
    half_width: f64,
    degree: usize,
}

impl Filter {
    /// Damp `[-radius, cut]` with `cut` at the last guard value, or lower when the guard
    /// values crowd the wanted ones: a polynomial of degree `d` resolves the edge of the
    /// interval to about `radius / d^2`, and a cut inside that distance amplifies nothing.
    fn new(ritz: &[f64], k: usize, radius: f64, max_degree: usize) -> Self {
        let mut filter = Self {
            center: 0.0,
            half_width: radius,
            degree: max_degree.max(1),
        };
        for _ in 0..2 {
            let resolution = 16.0 * radius / (filter.degree as f64).powi(2);
            let cut = ritz[ritz.len() - 1]
                .min(ritz[k - 1] - resolution)
                .max(-0.99 * radius);
            filter.center = (cut - radius) / 2.0;
            filter.half_width = (cut + radius) / 2.0;
            let growth = ((ritz[0] - filter.center) / filter.half_width)
                .max(1.0)
                .acosh();
            if filter.degree as f64 * growth > MAX_FILTER_GROWTH.ln() {
                filter.degree = ((MAX_FILTER_GROWTH.ln() / growth) as usize).max(1);
            }
        }
        filter
    }
}

fn gaussian(rng: &mut ChaCha8Rng) -> f64 {
    let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
    radius * (TAU * rng.random::<f64>()).cos()
}

pub(super) fn gaussian_vector(rng: &mut ChaCha8Rng, len: usize) -> Vec<f64> {
    (0..len).map(|_| gaussian(rng)).collect()
}

/// Eight partial sums, so the loop vectorizes without reassociating a single sum.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let (x_chunks, x_rest) = x.as_chunks::<8>();
    let (y_chunks, y_rest) = y.as_chunks::<8>();
    let mut lanes = [0.0; 8];
    for (x, y) in x_chunks.iter().zip(y_chunks) {
        for ((lane, x), y) in lanes.iter_mut().zip(x).zip(y) {
            *lane += x * y;
        }
    }
    let rest: f64 = x_rest.iter().zip(y_rest).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f64>() + rest
}

fn subtract_scaled(x: &mut [f64], factor: f64, y: &[f64]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x -= factor * y;
    }
}

fn residual(image: &[f64], vector: &[f64], value: f64) -> f64 {
    let squares: f64 = image
        .iter()
        .zip(vector)
        .map(|(y, x)| (y - value * x).powi(2))
        .sum();
    squares.sqrt()
}

/// Gram-Schmidt in two passes over columns of length `n`. A column that depends on the
/// earlier ones is drawn again.
fn orthonormalize(basis: &mut [f64], n: usize, rng: &mut ChaCha8Rng) {
    for j in 0..basis.len() / n {
        let (done, rest) = basis.split_at_mut(j * n);
        let column = &mut rest[..n];
        loop {
            let before = dot(column, column).sqrt();
            for _ in 0..2 {
                let mut overlaps = vec![0.0; j];
                for_each_chunk(&mut overlaps, 4, |c, overlaps| {
                    for (i, overlap) in overlaps.iter_mut().enumerate() {
                        let start = (4 * c + i) * n;
                        *overlap = dot(&done[start..start + n], column);
                    }
                });
                for (earlier, &overlap) in done.chunks(n).zip(&overlaps) {
                    subtract_scaled(column, overlap, earlier);
                }
            }
            let norm = dot(column, column).sqrt();
            if norm > 1e-13 * before {
                column.iter_mut().for_each(|x| *x /= norm);
                break;
            }
            column.iter_mut().for_each(|x| *x = gaussian(rng));
        }
    }
}

/// Columns `sum_i coefficients[j * count + i] columns[i]` for each `j`.
fn combine(columns: &[f64], n: usize, coefficients: &[f64], count: usize) -> Vec<f64> {
    let mut out = vec![0.0; columns.len()];
    for_each_chunk(&mut out, n, |j, out| {
        for (column, &factor) in columns.chunks(n).zip(&coefficients[j * count..]) {
            subtract_scaled(out, -factor, column);
        }
    });
    out
}

/// Every eigenpair of a dense symmetric matrix by cyclic Jacobi rotations.
pub(super) fn symmetric_eigen(mut a: Vec<f64>, n: usize) -> Ritz {
    let mut vectors = vec![0.0; n * n];
    for i in 0..n {
        vectors[i * n + i] = 1.0;
    }
    let negligible = f64::EPSILON * dot(&a, &a).sqrt() / (n.max(1) as f64);
    for _ in 0..64 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let off = a[p * n + q];
                if off.abs() <= negligible {
                    continue;
                }
                rotated = true;
                let slope = (a[q * n + q] - a[p * n + p]) / (2.0 * off);
                let tangent = slope.signum() / (slope.abs() + slope.hypot(1.0));
                let cosine = 1.0 / tangent.hypot(1.0);
                let sine = tangent * cosine;
                for i in 0..n {
                    let (x, y) = (a[i * n + p], a[i * n + q]);
                    a[i * n + p] = cosine * x - sine * y;
                    a[i * n + q] = sine * x + cosine * y;
                }
                rotate_rows(&mut a, n, p, q, cosine, sine);
                rotate_rows(&mut vectors, n, p, q, cosine, sine);
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
            }
        }
        if !rotated {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    Ritz {
        values: order.iter().map(|&i| a[i * n + i]).collect(),
        vectors: order
            .iter()
            .flat_map(|&i| vectors[i * n..(i + 1) * n].iter().copied())
            .collect(),
    }
}

fn rotate_rows(a: &mut [f64], n: usize, p: usize, q: usize, cosine: f64, sine: f64) {
    let (head, tail) = a.split_at_mut(q * n);
    for (x, y) in head[p * n..(p + 1) * n].iter_mut().zip(&mut tail[..n]) {
        (*x, *y) = (cosine * *x - sine * *y, sine * *x + cosine * *y);
    }
}
