//! MaxCut as a problem to solve: QAOA correlations that steer a classical search.

use std::time::{Duration, Instant};

use super::{
    CutAssignment, CutBound, SearchResult, SearchSchedule, SpectralCertificate, SpectralOptions,
    Termination, bipartition, cubic_cut_bound, improve_cuts, invalid, is_unweighted, random_starts,
    spectral_starts, verify_cut,
};
use crate::engines::chronos::{
    ChronosCorrelations, ChronosOptions, ChronosReport, ChronosWorkspace, CompiledChronos,
};
use crate::error::Result;
use crate::graphs::Graph;

/// Eigenvectors a spectral start rounds one by one. Later ones carry little of the guide,
/// and their cost grows with the square of their number.
const MAX_EIGENVECTORS: usize = 64;

/// Maximum cut of a simple unweighted graph.
///
/// [`solve_classical`](Self::solve_classical) needs no quantum input. After
/// [`compile`](Self::compile) the starting cuts can also follow the edge correlations of a
/// QAOA circuit, and both go through the same search.
///
/// # Examples
///
/// ```
/// use prism_q::engines::chronos::ChronosOptions;
/// use prism_q::graphs::Graph;
/// use prism_q::optimization::{MaxCut, MaxCutOptions};
///
/// let graph = Graph::random_regular(40, 3, 42)?;
/// let mut solver = MaxCut::new(graph)?.compile(2, &ChronosOptions::default())?;
/// let options = MaxCutOptions::default().with_candidates(8);
/// let solution = solver.solve(&[0.52, 0.29], &[0.45, 0.8], &options)?;
///
/// // The score belongs to one assignment. The QAOA expectation is a separate number.
/// assert_eq!(solution.assignment.cut_size(solver.graph()), solution.cut_size);
/// assert!(solution.expected_cut.unwrap() < solution.cut_size as f64);
/// assert!(solution.cut_size <= solution.upper_bound());
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MaxCut {
    graph: Graph,
}

/// Where a classical search takes its starting cuts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ClassicalStart {
    /// Leading eigenvectors of the negated adjacency matrix.
    #[default]
    Spectral,
    /// Independent fair coins.
    Random,
}

/// Size of a search and the request for an upper bound.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MaxCutOptions {
    /// Starting cuts. A spectral start spends half of them, at most 64, on single
    /// eigenvectors and the rest on Gaussian combinations.
    pub candidates: usize,
    /// Seed of the starting cuts.
    pub start_seed: u64,
    pub schedule: SearchSchedule,
    /// Polynomial degree of the upper bound, `None` to skip it. Cubic graphs only; the time
    /// grows with the square of the vertex count.
    pub bound_degree: Option<u32>,
}

impl Default for MaxCutOptions {
    fn default() -> Self {
        Self {
            candidates: 32,
            start_seed: 42,
            schedule: SearchSchedule::default(),
            bound_degree: None,
        }
    }
}

impl MaxCutOptions {
    pub fn with_candidates(mut self, candidates: usize) -> Self {
        self.candidates = candidates;
        self
    }

    /// Seed the starting cuts and the search alike.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.start_seed = seed;
        self.schedule.seed = seed;
        self
    }

    pub fn with_schedule(mut self, schedule: SearchSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Certify an upper bound at [`SpectralCertificate::DEFAULT_DEGREE`].
    pub fn with_upper_bound(mut self) -> Self {
        self.bound_degree = Some(SpectralCertificate::DEFAULT_DEGREE);
        self
    }
}

/// Wall clock time of the stages around the search, whose own are in
/// [`SearchResult::timings`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MaxCutTimings {
    /// Correlations at the requested angles, zero without a circuit. Excludes compilation.
    pub correlations: Duration,
    /// Eigenvectors and rounding, or the random draws.
    pub starts: Duration,
    pub search: Duration,
    pub verification: Duration,
    pub bound: Duration,
}

/// A cut found by heuristic search, with what is known about it.
///
/// `cut_size` is the exact score of `assignment` and a lower bound on the maximum. It is
/// neither a measurement of the QAOA state nor, unless
/// [`is_proven_optimal`](Self::is_proven_optimal) says so, a proven maximum.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MaxCutSolution {
    pub assignment: CutAssignment,
    /// Edges cut by `assignment`, counted twice by separate loops.
    pub cut_size: u64,
    pub num_edges: u64,
    /// Mean cut of the QAOA state, `None` for a classical start.
    pub expected_cut: Option<f64>,
    /// Edge correlations that steered the starts, `None` for a classical start.
    pub correlations: Option<ChronosCorrelations>,
    /// `None` when no bound was requested.
    pub bound: Option<CutBound>,
    /// Whether the graph is bipartite, which makes the number of edges the maximum. The
    /// assignment is then the bipartition, and `search` still records the heuristic run.
    pub bipartite: bool,
    /// Residual tolerance met by every eigenvector used, `None` for random starts.
    pub eigenvectors_converged: Option<bool>,
    pub search: SearchResult,
    pub timings: MaxCutTimings,
}

impl MaxCutSolution {
    /// Proven upper bound on the maximum cut: the certified one, or the number of edges.
    pub fn upper_bound(&self) -> u64 {
        match &self.bound {
            Some(CutBound::Certified(certificate)) => certificate.bound.min(self.num_edges),
            Some(CutBound::NotAvailable(_)) | None => self.num_edges,
        }
    }

    /// Fraction of the maximum cut this one is proven to reach, one for an edgeless graph.
    pub fn guaranteed_ratio(&self) -> f64 {
        match self.upper_bound() {
            0 => 1.0,
            bound => self.cut_size as f64 / bound as f64,
        }
    }

    /// Whether the cut meets the proven upper bound.
    pub fn is_proven_optimal(&self) -> bool {
        self.cut_size == self.upper_bound()
    }

    pub fn termination(&self) -> Termination {
        self.search.termination
    }
}

struct Starts {
    assignments: Vec<CutAssignment>,
    converged: Option<bool>,
}

impl MaxCut {
    /// # Errors
    /// Rejects a graph with an edge weight other than one, which the search does not score.
    pub fn new(graph: Graph) -> Result<Self> {
        if !is_unweighted(&graph) {
            return Err(invalid(
                "MaxCut search supports unweighted graphs, found an edge weight other than one",
            ));
        }
        Ok(Self { graph })
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Compile the edge correlations of a QAOA circuit with `depth` layers.
    ///
    /// # Errors
    /// Those of [`CompiledChronos::compile`].
    pub fn compile(self, depth: usize, options: &ChronosOptions) -> Result<MaxCutSolver> {
        let compiled = CompiledChronos::compile(&self.graph, depth, options)?;
        Ok(MaxCutSolver {
            problem: self,
            compiled,
            workspace: ChronosWorkspace::default(),
        })
    }

    /// Search from starting cuts that use the graph alone.
    ///
    /// # Errors
    /// Those of [`improve_cuts`].
    pub fn solve_classical(
        &self,
        start: ClassicalStart,
        options: &MaxCutOptions,
    ) -> Result<MaxCutSolution> {
        let clock = Instant::now();
        let starts = match start {
            ClassicalStart::Random => Starts {
                assignments: random_starts(
                    self.graph.num_vertices(),
                    options.candidates,
                    options.start_seed,
                ),
                converged: None,
            },
            ClassicalStart::Spectral => {
                self.rounded(&vec![-1.0; self.graph.num_edges()], options)?
            }
        };
        let timings = MaxCutTimings {
            starts: clock.elapsed(),
            ..MaxCutTimings::default()
        };
        self.search(starts, timings, options)
    }

    fn rounded(&self, guide: &[f64], options: &MaxCutOptions) -> Result<Starts> {
        let eigenvectors = options
            .candidates
            .div_ceil(2)
            .min(MAX_EIGENVECTORS)
            .min(self.graph.num_vertices());
        let spectral = SpectralOptions {
            eigenvectors,
            combinations: options.candidates - eigenvectors,
            seed: options.start_seed,
            ..SpectralOptions::default()
        };
        let starts = spectral_starts(&self.graph, guide, &spectral)?;
        Ok(Starts {
            assignments: starts.assignments,
            converged: Some(starts.eigenpairs.converged),
        })
    }

    fn search(
        &self,
        starts: Starts,
        mut timings: MaxCutTimings,
        options: &MaxCutOptions,
    ) -> Result<MaxCutSolution> {
        let graph = &self.graph;
        let clock = Instant::now();
        let search = improve_cuts(graph, &starts.assignments, &options.schedule)?;
        timings.search = clock.elapsed();

        let clock = Instant::now();
        let bipartite = bipartition(graph);
        let is_bipartite = bipartite.is_some();
        let (assignment, cut_size) = match bipartite {
            Some(exact) => (exact, graph.num_edges() as u64),
            None => (search.best.clone(), search.cut_size),
        };
        verify_cut(graph, &assignment, cut_size)?;
        timings.verification = clock.elapsed();

        let clock = Instant::now();
        let bound = options
            .bound_degree
            .map(|degree| cubic_cut_bound(graph, degree));
        timings.bound = clock.elapsed();
        Ok(MaxCutSolution {
            assignment,
            cut_size,
            num_edges: graph.num_edges() as u64,
            expected_cut: None,
            correlations: None,
            bound,
            bipartite: is_bipartite,
            eigenvectors_converged: starts.converged,
            search,
            timings,
        })
    }
}

/// [`MaxCut`] with the correlations of one QAOA depth compiled, reusable at any angles.
pub struct MaxCutSolver {
    problem: MaxCut,
    compiled: CompiledChronos,
    workspace: ChronosWorkspace,
}

impl MaxCutSolver {
    pub fn graph(&self) -> &Graph {
        &self.problem.graph
    }

    pub fn problem(&self) -> &MaxCut {
        &self.problem
    }

    pub fn compiled(&self) -> &CompiledChronos {
        &self.compiled
    }

    pub fn report(&self) -> &ChronosReport {
        self.compiled.report()
    }

    /// Exact `<Z_u Z_v>` of every edge at the angles of each layer.
    ///
    /// # Errors
    /// Those of [`CompiledChronos::evaluate`].
    pub fn correlations(&mut self, beta: &[f64], gamma: &[f64]) -> Result<ChronosCorrelations> {
        self.compiled
            .evaluate_with(beta, gamma, &mut self.workspace)
    }

    /// Search from cuts rounded from the correlations at these angles.
    ///
    /// # Errors
    /// Those of [`correlations`](Self::correlations) and [`improve_cuts`].
    pub fn solve(
        &mut self,
        beta: &[f64],
        gamma: &[f64],
        options: &MaxCutOptions,
    ) -> Result<MaxCutSolution> {
        let clock = Instant::now();
        let correlations = self.correlations(beta, gamma)?;
        let elapsed = clock.elapsed();
        let clock = Instant::now();
        let starts = self.problem.rounded(&correlations.zz, options)?;
        let timings = MaxCutTimings {
            correlations: elapsed,
            starts: clock.elapsed(),
            ..MaxCutTimings::default()
        };
        let solution = self.problem.search(starts, timings, options)?;
        Ok(MaxCutSolution {
            expected_cut: Some(self.compiled.cut_of(&correlations)),
            correlations: Some(correlations),
            ..solution
        })
    }
}
