//! Starting cuts read off the signs of leading eigenvectors, and random ones.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::eigen::gaussian_vector;
use super::{CutAssignment, EigenPairs, largest_eigenpairs};
use crate::error::Result;
use crate::graphs::Graph;

/// Size, accuracy and seed of a spectral rounding.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralOptions {
    /// Leading eigenvectors to compute, capped at the vertex count.
    pub eigenvectors: usize,
    /// Gaussian combinations of those eigenvectors to round after the eigenvectors.
    pub combinations: usize,
    pub seed: u64,
    /// Residual allowed relative to a bound on the spectral radius.
    pub tolerance: f64,
    /// Matrix products allowed per vector.
    pub max_products: usize,
}

impl Default for SpectralOptions {
    fn default() -> Self {
        Self {
            eigenvectors: 16,
            combinations: 16,
            seed: 42,
            tolerance: 1e-10,
            max_products: 5000,
        }
    }
}

/// Rounded cuts with the eigenpairs they came from.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralStarts {
    /// One cut per eigenvector, then one per Gaussian combination.
    pub assignments: Vec<CutAssignment>,
    /// Not converged when the product budget ran out. The cuts are still valid starts.
    pub eigenpairs: EigenPairs,
}

/// Round the leading eigenvectors of the matrix that holds `guide[e]` at edge `e`.
///
/// A vertex goes to side 1 when its entry is above zero and to side 0 otherwise, so exact
/// zeros land on side 0. A guide is negative where the edge should be cut: minus one
/// everywhere rounds the plain graph, and `1 - 2 p` rounds estimated cut probabilities.
///
/// # Errors
/// The conditions of [`largest_eigenpairs`] on the guide and the tolerance.
pub fn spectral_starts(
    graph: &Graph,
    guide: &[f64],
    options: &SpectralOptions,
) -> Result<SpectralStarts> {
    let n = graph.num_vertices();
    let k = options.eigenvectors.min(n);
    let eigenpairs = largest_eigenpairs(
        graph,
        guide,
        k,
        options.seed,
        options.tolerance,
        options.max_products,
    )?;
    let round = |vector: &[f64]| CutAssignment::from_signs(vector.iter().map(|&x| x > 0.0));
    let mut assignments: Vec<_> = (0..k).map(|i| round(eigenpairs.vector(i))).collect();
    // A stream of its own, so the combinations do not depend on the draws of the solver.
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    rng.set_stream(1);
    for _ in 0..options.combinations {
        let mut mixed = vec![0.0; n];
        for (i, factor) in gaussian_vector(&mut rng, k).into_iter().enumerate() {
            for (x, y) in mixed.iter_mut().zip(eigenpairs.vector(i)) {
                *x += factor * y;
            }
        }
        assignments.push(round(&mixed));
    }
    Ok(SpectralStarts {
        assignments,
        eigenpairs,
    })
}

/// Draw `count` cuts with every side an independent fair coin.
pub fn random_starts(num_vertices: usize, count: usize, seed: u64) -> Vec<CutAssignment> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| CutAssignment::from_signs((0..num_vertices).map(|_| rng.random::<bool>())))
        .collect()
}
