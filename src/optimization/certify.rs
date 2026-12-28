//! Upper bounds on the maximum cut, proven in integer arithmetic.
//!
//! # Derivation for a simple cubic graph
//!
//! Let `A` be the adjacency matrix, `n` the vertex count and `x` the vector of plus and
//! minus ones of any cut. Write `u_v` for the uncut edges at vertex `v` and `U` for all of
//! them, so the `u_v` add up to `2U`. Then `x'Ax = 4U - 3n`, and `(A + 3I)x` has magnitude
//! `2 u_v` at `v`, so its squared norm is at least `8U` because `u_v^2 >= u_v`. The
//! spectrum of `A` lies in `[-3, 3]`. If it also lies at or above `-r`, then
//! `(A + rI)(3I - A)` is positive semidefinite, and evaluating it at `x` gives
//! `U >= 6n(3 - r) / (28 - 4r)`.
//!
//! The bound `-r` comes from `P_0 = 2`, `P_1 = x`, `P_k = x P_{k-1} - 2 P_{k-2}`. Writing
//! `x = a + b` with `ab = 2` gives `P_k = a^k + b^k`, which is positive and increasing past
//! `sqrt(8)`. For even `k`, an eigenvalue at or below `-r` with `r > sqrt(8)` adds at least
//! `((3 + r) P_k(r))^2` to the squared Frobenius norm of `(3I - A) P_k(A)`. A norm below
//! that value rules it out.

use std::cmp::Ordering;

use super::{CutAssignment, for_each_chunk, invalid, is_unweighted};
use crate::error::Result;
use crate::graphs::Graph;

const MAX_DEGREE: u32 = 128;
/// Gap between the degrees tried below the requested one.
const DEGREE_STEP: u32 = 20;
/// Largest magnitude a matrix entry may reach. One step adds three entries and twice a
/// fourth, so entries within this limit give a next step within `5 * 2^60 < 2^63`.
const ENTRY_LIMIT: i64 = 1 << 60;
/// Certified eigenvalue bounds are multiples of the inverse of this. It is also the
/// largest denominator a certificate may carry: squares of numbers below `3 q` fit 64 bits.
const GRID: u64 = 1_000_000_000;
/// Matrix columns pushed through the recurrence together.
const COLUMNS: usize = 16;

/// Proof that no cut of a simple cubic graph has more than `bound` edges.
///
/// The fields are plain data. [`verify`](Self::verify) is what gives them meaning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpectralCertificate {
    pub num_vertices: usize,
    /// Even degree of the polynomial.
    pub degree: u32,
    /// Squared Frobenius norm of `(3I - A) P_degree(A)`.
    pub trace: u128,
    /// Every adjacency eigenvalue is above `-r_numerator / r_denominator`.
    pub r_numerator: u64,
    pub r_denominator: u64,
    pub bound: u64,
}

impl SpectralCertificate {
    /// Degree that suits graphs up to about 10^5 vertices. The time grows in proportion to
    /// the degree while the gain shrinks, and the norm of a large graph passes 128 bits a
    /// little above it.
    pub const DEFAULT_DEGREE: u32 = 104;

    /// Recompute the norm from `graph`, then check the eigenvalue bound and the cut bound.
    ///
    /// # Errors
    /// Rejects a graph the proof does not cover, a certificate for another graph, and any
    /// field that does not follow from the graph.
    pub fn verify(&self, graph: &Graph) -> Result<()> {
        let neighbors = cubic_neighbors(graph).map_err(invalid)?;
        if self.num_vertices != neighbors.len() {
            return Err(invalid(format!(
                "certificate covers {} vertices, the graph has {}",
                self.num_vertices,
                neighbors.len()
            )));
        }
        check_degree(self.degree).map_err(invalid)?;
        let (p, q) = (self.r_numerator, self.r_denominator);
        if q == 0 || q > GRID || p >= 3 * q || p * p <= 8 * q * q {
            return Err(invalid(format!(
                "eigenvalue bound {p}/{q} is outside the range the proof covers"
            )));
        }
        if filtered_traces(&neighbors, &[self.degree]) != [Some(self.trace)] {
            return Err(invalid("certificate trace does not match the graph"));
        }
        if !excludes_eigenvalue(self.trace, p, q, self.degree) {
            return Err(invalid(format!(
                "certificate trace does not exclude an eigenvalue at -{p}/{q}"
            )));
        }
        let bound = cut_bound(neighbors.len(), p, q);
        if bound != self.bound {
            return Err(invalid(format!(
                "certificate claims a bound of {}, its eigenvalue bound gives {bound}",
                self.bound
            )));
        }
        Ok(())
    }
}

/// Outcome of a request for an upper bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CutBound {
    Certified(SpectralCertificate),
    /// Nothing better than the number of edges is proven, for the reason given.
    NotAvailable(String),
}

/// Bound the maximum cut of a simple unweighted cubic graph with a polynomial of even
/// `degree`, up to 128.
///
/// Takes time proportional to the degree and to the square of the vertex count, and memory
/// linear in the vertex count for each thread. Lower degrees are evaluated on the way and
/// stand in when the requested one leaves the integer range. A graph with a bipartite
/// component has an eigenvalue at -3 and gets no bound here; see [`bipartition`] for the
/// case where the whole graph is bipartite.
pub fn cubic_cut_bound(graph: &Graph, degree: u32) -> CutBound {
    match certify(graph, degree) {
        Ok(certificate) => CutBound::Certified(certificate),
        Err(reason) => CutBound::NotAvailable(reason),
    }
}

/// A cut through every edge, `None` when the graph has an odd cycle.
pub fn bipartition(graph: &Graph) -> Option<CutAssignment> {
    const UNSET: u8 = u8::MAX;
    let mut sides = vec![UNSET; graph.num_vertices()];
    let mut stack = Vec::new();
    for top in 0..sides.len() {
        if sides[top] != UNSET {
            continue;
        }
        sides[top] = 0;
        stack.push(top);
        while let Some(v) = stack.pop() {
            for &u in graph.neighbors(v) {
                let u = u as usize;
                if sides[u] == UNSET {
                    sides[u] = 1 - sides[v];
                    stack.push(u);
                } else if sides[u] == sides[v] {
                    return None;
                }
            }
        }
    }
    Some(CutAssignment::from_signs(
        sides.iter().map(|&side| side == 1),
    ))
}

fn certify(graph: &Graph, degree: u32) -> std::result::Result<SpectralCertificate, String> {
    check_degree(degree)?;
    let neighbors = cubic_neighbors(graph)?;
    let lower = (DEGREE_STEP..degree).step_by(DEGREE_STEP as usize);
    let degrees: Vec<u32> = lower.chain([degree]).collect();
    let traces = filtered_traces(&neighbors, &degrees);
    let (r_numerator, degree, trace) = degrees
        .into_iter()
        .zip(traces)
        .filter_map(|(degree, trace)| {
            let trace = trace?;
            Some((smallest_excluded(trace, degree)?, degree, trace))
        })
        .min()
        .ok_or("no eigenvalue bound above -3 could be certified")?;
    Ok(SpectralCertificate {
        num_vertices: neighbors.len(),
        degree,
        trace,
        r_numerator,
        r_denominator: GRID,
        bound: cut_bound(neighbors.len(), r_numerator, GRID),
    })
}

fn check_degree(degree: u32) -> std::result::Result<(), String> {
    if (2..=MAX_DEGREE).contains(&degree) && degree.is_multiple_of(2) {
        return Ok(());
    }
    Err(format!(
        "polynomial degree {degree} is not an even number from 2 to {MAX_DEGREE}"
    ))
}

/// Smallest numerator over `GRID` that the trace excludes, `None` when that takes 3. The
/// excluded value grows with `r`, so the numerators that work are an upper range.
fn smallest_excluded(trace: u128, degree: u32) -> Option<u64> {
    let mut low = (8 * GRID * GRID).isqrt() + 1;
    let mut high = 3 * GRID;
    while low < high {
        let middle = (low + high) / 2;
        if excludes_eigenvalue(trace, middle, GRID, degree) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    (high < 3 * GRID).then_some(high)
}

fn cubic_neighbors(graph: &Graph) -> std::result::Result<Vec<[u32; 3]>, String> {
    if !is_unweighted(graph) {
        return Err("the spectral bound covers unweighted graphs only".into());
    }
    if graph.num_vertices() == 0 {
        return Err("the spectral bound needs a graph with vertices".into());
    }
    (0..graph.num_vertices())
        .map(|v| {
            graph.neighbors(v).try_into().map_err(|_| {
                format!(
                    "the spectral bound covers cubic graphs only, vertex {v} has degree {}",
                    graph.degree(v)
                )
            })
        })
        .collect()
}

/// Squared Frobenius norm of `(3I - A) P_k(A)` for each `k` in `degrees`, in increasing
/// order. `None` marks a degree whose entries or norm leave the integer range.
fn filtered_traces(neighbors: &[[u32; 3]], degrees: &[u32]) -> Vec<Option<u128>> {
    let mut blocks = vec![Vec::new(); neighbors.len().div_ceil(COLUMNS)];
    for_each_chunk(&mut blocks, 1, |i, block| {
        block[0] = column_block_traces(neighbors, degrees, i * COLUMNS);
    });
    (0..degrees.len())
        .map(|d| {
            let mut parts = blocks.iter().map(|block| block.get(d).copied());
            parts.try_fold(0u128, |sum, part| sum.checked_add(part?))
        })
        .collect()
}

/// Contribution of `COLUMNS` columns from `first`, cut short at the first degree that
/// leaves the integer range.
///
/// Runs the recurrence on `R_k = (3I - A) P_k(A)`, from `R_0 = 2(3I - A)` and
/// `R_1 = A(3I - A)`.
fn column_block_traces(neighbors: &[[u32; 3]], degrees: &[u32], first: usize) -> Vec<u128> {
    let n = neighbors.len();
    let mut previous = vec![[0i64; COLUMNS]; n];
    let mut current = vec![[0i64; COLUMNS]; n];
    for (c, v) in (first..n.min(first + COLUMNS)).enumerate() {
        previous[v][c] += 6;
        for &u in &neighbors[v] {
            previous[u as usize][c] -= 2;
            current[u as usize][c] += 3;
            for &w in &neighbors[u as usize] {
                current[w as usize][c] -= 1;
            }
        }
    }
    let mut traces = Vec::with_capacity(degrees.len());
    let mut step = 1;
    for &degree in degrees {
        while step < degree {
            // The accumulated bits reach the limit exactly when some magnitude does.
            let mut bits = [0i64; COLUMNS];
            for (row, triple) in previous.iter_mut().zip(neighbors) {
                let [a, b, c] = triple.map(|u| &current[u as usize]);
                for (i, (x, bits)) in row.iter_mut().zip(&mut bits).enumerate() {
                    *x = a[i] + b[i] + c[i] - 2 * *x;
                    *bits |= *x ^ (*x >> 63);
                }
            }
            if bits.iter().any(|&bits| bits >= ENTRY_LIMIT) {
                return traces;
            }
            std::mem::swap(&mut previous, &mut current);
            step += 1;
        }
        let entries = current.as_flattened().iter();
        let sum = entries
            .map(|x| u128::from(x.unsigned_abs()).pow(2))
            .try_fold(0u128, |sum, square| sum.checked_add(square));
        match sum {
            Some(sum) => traces.push(sum),
            None => return traces,
        }
    }
    traces
}

/// Whether `trace < ((3 + r) P_degree(r))^2` for `r = p / q`, decided on integers.
///
/// `Q_k = q^k P_k(p / q)` obeys `Q_k = p Q_{k-1} - 2 q^2 Q_{k-2}` and stays positive for
/// `r > sqrt(8)`, so the test reads `trace q^(2 degree + 2) < ((3q + p) Q_degree)^2`.
pub(super) fn excludes_eigenvalue(trace: u128, p: u64, q: u64, degree: u32) -> bool {
    let mut previous = Natural::from(2);
    let mut current = Natural::from(u128::from(p));
    for _ in 2..=degree {
        let next = current.times(p).minus(&previous.times(2 * q * q));
        previous = std::mem::replace(&mut current, next);
    }
    let root = current.times(3 * q + p);
    let mut left = Natural::from(trace);
    for _ in 0..2 * degree + 2 {
        left = left.times(q);
    }
    left.compare(&root.squared()) == Ordering::Less
}

/// `floor(3n/2 - 6n(3 - r) / (28 - 4r))` for `r = p / q` below 3.
fn cut_bound(n: usize, p: u64, q: u64) -> u64 {
    let (n, p, q) = (n as u128, u128::from(p), u128::from(q));
    let uncut = (6 * n * (3 * q - p)).div_ceil(28 * q - 4 * p);
    (3 * n / 2 - uncut) as u64
}

/// Nonnegative integer of any size, least significant limb first, no leading zero limb.
struct Natural(Vec<u64>);

impl Natural {
    fn from(value: u128) -> Self {
        Self(vec![value as u64, (value >> 64) as u64]).trimmed()
    }

    fn trimmed(mut self) -> Self {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
        self
    }

    fn times(&self, factor: u64) -> Self {
        let mut carry = 0u128;
        let mut limbs = Vec::with_capacity(self.0.len() + 1);
        for &limb in &self.0 {
            carry += u128::from(limb) * u128::from(factor);
            limbs.push(carry as u64);
            carry >>= 64;
        }
        limbs.push(carry as u64);
        Self(limbs).trimmed()
    }

    /// # Panics
    /// Panics when `other` is larger.
    fn minus(mut self, other: &Self) -> Self {
        assert!(self.compare(other).is_ge(), "difference is negative");
        let mut borrow = false;
        for (i, limb) in self.0.iter_mut().enumerate() {
            let (partial, first) = limb.overflowing_sub(other.0.get(i).copied().unwrap_or(0));
            let (result, second) = partial.overflowing_sub(u64::from(borrow));
            *limb = result;
            borrow = first || second;
        }
        self.trimmed()
    }

    fn squared(&self) -> Self {
        let mut limbs = vec![0u64; 2 * self.0.len()];
        for (i, &x) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &y) in self.0.iter().enumerate() {
                carry += u128::from(x) * u128::from(y) + u128::from(limbs[i + j]);
                limbs[i + j] = carry as u64;
                carry >>= 64;
            }
            limbs[i + self.0.len()] = carry as u64;
        }
        Self(limbs).trimmed()
    }

    fn compare(&self, other: &Self) -> Ordering {
        let lengths = self.0.len().cmp(&other.0.len());
        lengths.then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}
