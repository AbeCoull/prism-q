//! Staged local search over a list of starting cuts: greedy polish, annealing, exact
//! forest updates, then perturbed restarts of the best candidates.

mod stages;

use std::time::{Duration, Instant};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub use stages::{LocalSearch, SearchRng};

use super::{CutAssignment, invalid};
use crate::error::Result;
use crate::graphs::Graph;
use stages::passed;

/// Work given to each stage of [`improve_cuts`]. A count of zero skips the stage.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchSchedule {
    pub seed: u64,
    /// Annealing sweeps, of one proposal per vertex each.
    pub sweeps: usize,
    pub initial_temperature: f64,
    pub final_temperature: f64,
    /// Forest updates of every candidate after annealing.
    pub forest_updates: usize,
    /// Candidates, best first, that go on to the final stage.
    pub finalists: usize,
    /// Forest updates of a finalist before its first restart.
    pub final_forest_updates: usize,
    pub restarts: usize,
    /// Random walks that perturb the incumbent at each restart.
    pub walks: usize,
    pub walk_length: usize,
    /// Forest updates after each perturbation.
    pub restart_forest_updates: usize,
    /// Wall clock allowance of the search alone: starting cuts, verification and an upper
    /// bound come on top. Read once per annealing sweep and once per forest update. A run it
    /// cuts short is not reproducible.
    pub time_limit: Option<Duration>,
}

impl Default for SearchSchedule {
    fn default() -> Self {
        Self {
            seed: 0,
            sweeps: 800,
            initial_temperature: 0.53,
            final_temperature: 0.075,
            forest_updates: 240,
            finalists: 4,
            final_forest_updates: 900,
            restarts: 24,
            walks: 20,
            walk_length: 24,
            restart_forest_updates: 90,
            time_limit: None,
        }
    }
}

/// Cut size of one candidate after each stage, `None` for a stage it did not enter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CandidateHistory {
    pub initial: u64,
    pub greedy: u64,
    pub annealed: Option<u64>,
    pub forest: Option<u64>,
    /// Score after the restarts, for a finalist.
    pub restarted: Option<u64>,
}

/// Wall clock time of each stage over all candidates.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageTimings {
    pub greedy: Duration,
    pub annealing: Duration,
    pub forest: Duration,
    pub restarts: Duration,
}

/// Why a search stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Termination {
    /// The whole schedule ran.
    Completed,
    /// [`SearchSchedule::time_limit`] ran out.
    TimeLimit,
}

/// Best cut of a search and the record of every candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    /// Largest cut seen after any stage, with vertex 0 on side 0.
    pub best: CutAssignment,
    pub cut_size: u64,
    /// Index of the start that led to `best`, the lowest on a tie.
    pub winner: usize,
    /// One entry per start, in input order.
    pub candidates: Vec<CandidateHistory>,
    pub timings: StageTimings,
    pub seed: u64,
    pub termination: Termination,
}

impl LocalSearch<'_> {
    /// Run the final stage of `schedule`: forest updates, then perturbed copies of the
    /// incumbent that replace it when they are no worse after forest updates of their own.
    ///
    /// Returns whether all of it ran before `deadline`.
    pub fn restarts(
        &mut self,
        cut: &mut CutAssignment,
        rng: &mut SearchRng,
        schedule: &SearchSchedule,
        deadline: Option<Instant>,
    ) -> bool {
        self.reset_forest_order();
        let mut completed = forest_updates(self, cut, rng, schedule.final_forest_updates, deadline);
        let mut best = cut.cut_size(self.graph());
        let mut trial = cut.clone();
        for _ in 0..schedule.restarts {
            if !completed {
                break;
            }
            trial.clone_from(cut);
            self.perturb(&mut trial, rng, schedule.walks, schedule.walk_length);
            let updates = schedule.restart_forest_updates;
            completed = forest_updates(self, &mut trial, rng, updates, deadline);
            let score = trial.cut_size(self.graph());
            if score >= best {
                best = score;
                std::mem::swap(cut, &mut trial);
            }
        }
        self.polish(cut);
        completed
    }
}

struct Candidate {
    index: usize,
    current: CutAssignment,
    score: u64,
    best: CutAssignment,
    best_score: u64,
    history: CandidateHistory,
    interrupted: bool,
}

impl Candidate {
    fn new(index: usize, start: &CutAssignment, graph: &Graph) -> Self {
        let score = start.cut_size(graph);
        Self {
            index,
            current: start.clone(),
            score,
            best: start.clone(),
            best_score: score,
            history: CandidateHistory {
                initial: score,
                ..Default::default()
            },
            interrupted: false,
        }
    }

    /// Score the current cut and keep it when it beats the best one. An annealing run may
    /// end below the cut it started from.
    fn record(&mut self, graph: &Graph) -> u64 {
        self.score = self.current.cut_size(graph);
        if self.score > self.best_score {
            self.best_score = self.score;
            self.best.clone_from(&self.current);
        }
        self.score
    }
}

/// Run the schedule from each start and return the largest cut found.
///
/// The start at index `i` draws its own random streams from `i` and the seed, and a finalist
/// from its rank, so lists of equal length are compared on equal streams, and the result does not depend on the
/// thread count unless a time limit cuts the run short. Greedy polish always runs.
///
/// # Errors
/// Rejects an empty list, a start for another vertex count, a graph with an edge weight
/// other than one, and temperatures that are not positive and finite.
pub fn improve_cuts(
    graph: &Graph,
    starts: &[CutAssignment],
    schedule: &SearchSchedule,
) -> Result<SearchResult> {
    let begin = Instant::now();
    let deadline = schedule
        .time_limit
        .and_then(|limit| begin.checked_add(limit));
    if starts.is_empty() {
        return Err(invalid("a cut search needs at least one start"));
    }
    let n = graph.num_vertices();
    if let Some(i) = starts.iter().position(|start| start.len() != n) {
        return Err(invalid(format!(
            "start {i} covers {} vertices, the graph has {n}",
            starts[i].len()
        )));
    }
    for temperature in [schedule.initial_temperature, schedule.final_temperature] {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(invalid(format!(
                "annealing temperature {temperature} is not positive and finite"
            )));
        }
    }
    let search = LocalSearch::new(graph)?;
    let mut candidates: Vec<Candidate> = starts
        .iter()
        .enumerate()
        .map(|(i, start)| Candidate::new(i, start, graph))
        .collect();
    let greedy = run_stage(&search, &mut candidates, |search, _, candidate| {
        search.polish(&mut candidate.current);
        candidate.history.greedy = candidate.record(graph);
    });
    let mut timings = StageTimings {
        greedy,
        ..Default::default()
    };
    if schedule.sweeps > 0 {
        timings.annealing = run_stage(&search, &mut candidates, |search, _, candidate| {
            if passed(deadline) {
                candidate.interrupted = true;
                return;
            }
            let completed = search.anneal(
                &mut candidate.current,
                &mut SearchRng::annealing(schedule.seed, candidate.index),
                schedule.sweeps,
                schedule.initial_temperature,
                schedule.final_temperature,
                deadline,
            );
            candidate.interrupted |= !completed;
            candidate.history.annealed = Some(candidate.record(graph));
        });
    }
    if schedule.forest_updates > 0 {
        timings.forest = run_stage(&search, &mut candidates, |search, _, candidate| {
            if passed(deadline) {
                candidate.interrupted = true;
                return;
            }
            let mut rng = SearchRng::forest(schedule.seed, candidate.index);
            search.reset_forest_order();
            let updates = schedule.forest_updates;
            candidate.interrupted |=
                !forest_updates(search, &mut candidate.current, &mut rng, updates, deadline);
            search.polish(&mut candidate.current);
            candidate.history.forest = Some(candidate.record(graph));
        });
    }
    if schedule.finalists > 0 && (schedule.final_forest_updates > 0 || schedule.restarts > 0) {
        candidates.sort_by_key(|c| (std::cmp::Reverse(c.score), c.index));
        let finalists = schedule.finalists.min(candidates.len());
        let finalists = &mut candidates[..finalists];
        timings.restarts = run_stage(&search, finalists, |search, rank, candidate| {
            if passed(deadline) {
                candidate.interrupted = true;
                return;
            }
            let mut rng = SearchRng::restarts(schedule.seed, rank);
            candidate.interrupted |=
                !search.restarts(&mut candidate.current, &mut rng, schedule, deadline);
            candidate.history.restarted = Some(candidate.record(graph));
        });
        candidates.sort_by_key(|c| c.index);
    }

    let termination = if candidates.iter().any(|c| c.interrupted) {
        Termination::TimeLimit
    } else {
        Termination::Completed
    };
    let winner = (0..candidates.len())
        .max_by_key(|&i| (candidates[i].best_score, std::cmp::Reverse(i)))
        .expect("the start list is not empty");
    Ok(SearchResult {
        best: candidates[winner].best.clone().canonical(),
        cut_size: candidates[winner].best_score,
        winner,
        candidates: candidates.into_iter().map(|c| c.history).collect(),
        timings,
        seed: schedule.seed,
        termination,
    })
}

/// Apply `stage` to every candidate with its position, one task each.
fn run_stage(
    search: &LocalSearch,
    candidates: &mut [Candidate],
    stage: impl Fn(&mut LocalSearch, usize, &mut Candidate) + Sync,
) -> Duration {
    let begin = Instant::now();
    #[cfg(feature = "parallel")]
    candidates
        .par_iter_mut()
        .enumerate()
        .with_max_len(1)
        .for_each_init(
            || search.clone(),
            |search, (i, candidate)| stage(search, i, candidate),
        );
    #[cfg(not(feature = "parallel"))]
    {
        let mut search = search.clone();
        for (i, candidate) in candidates.iter_mut().enumerate() {
            stage(&mut search, i, candidate);
        }
    }
    begin.elapsed()
}

/// Returns whether all `count` updates ran before the deadline.
fn forest_updates(
    search: &mut LocalSearch,
    cut: &mut CutAssignment,
    rng: &mut SearchRng,
    count: usize,
    deadline: Option<Instant>,
) -> bool {
    for _ in 0..count {
        if passed(deadline) {
            return false;
        }
        search.forest_update(cut, rng);
    }
    true
}
