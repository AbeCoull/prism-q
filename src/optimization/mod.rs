//! Classical MaxCut search on simple unweighted graphs: spectral starting cuts, annealing
//! and exact forest updates, independent scoring, and an upper bound for cubic graphs.
//!
//! The spectral stage reads one guide weight per edge, so any pairwise estimate can steer
//! the starts. Every score counts the edges of the graph and never reads the guide.

mod assignment;
mod certify;
mod eigen;
mod maxcut;
mod search;
mod spectral;
#[cfg(test)]
mod tests;

pub use assignment::{CutAssignment, verify_cut};
pub use certify::{CutBound, SpectralCertificate, bipartition, cubic_cut_bound};
pub use eigen::{EigenPairs, largest_eigenpairs};
pub use maxcut::{
    ClassicalStart, MaxCut, MaxCutOptions, MaxCutSolution, MaxCutSolver, MaxCutTimings,
};
pub use search::{
    CandidateHistory, LocalSearch, SearchResult, SearchRng, SearchSchedule, StageTimings,
    Termination, improve_cuts,
};
pub use spectral::{SpectralOptions, SpectralStarts, random_starts, spectral_starts};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::PrismError;
use crate::graphs::Graph;

fn invalid(message: impl Into<String>) -> PrismError {
    PrismError::InvalidParameter {
        message: message.into(),
    }
}

fn is_unweighted(graph: &Graph) -> bool {
    graph
        .weights()
        .is_none_or(|weights| weights.iter().all(|&w| w == 1.0))
}

/// Run `body` on each chunk of `data` with its index, across threads when they are built in.
fn for_each_chunk<T: Send>(data: &mut [T], size: usize, body: impl Fn(usize, &mut [T]) + Sync) {
    #[cfg(feature = "parallel")]
    data.par_chunks_mut(size)
        .enumerate()
        .for_each(|(i, chunk)| body(i, chunk));
    #[cfg(not(feature = "parallel"))]
    data.chunks_mut(size)
        .enumerate()
        .for_each(|(i, chunk)| body(i, chunk));
}
