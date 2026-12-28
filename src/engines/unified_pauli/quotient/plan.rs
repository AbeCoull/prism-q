//! Chooses the orders one observable is propagated in.

use super::flag::Flagged;
use super::frame::Frame;
use super::options::{PauliQuotientOptions, QuotientOrdering};
use super::order::{Cost, Schedule, greedy, refine, wavefront};
use crate::backend::camps::prefix::SignedPauli;

/// `log2` of the bound on total strings under which no other order is looked for.
const TRIVIAL_LOG_TOTAL: f64 = 9.0;
/// Expected evaluations from which a beam search and several full compiles are tried.
pub(super) const THOROUGH_EVALUATIONS: usize = 16;

/// One order to propagate an observable in.
pub(super) struct Candidate {
    pub(super) problem: Flagged,
    pub(super) peak_width: u32,
    pub(super) reordered: bool,
}

/// Orders of one observable's rotations, most promising first.
pub(super) struct Plan {
    pub(super) candidates: Vec<Candidate>,
    pub(super) original_width: u32,
}

/// Plan `observable`, or `None` when its expectation is zero at every angle because the
/// rotations cannot undo its flips.
///
/// Before `Auto` looks for another order for a few evaluations, `settles` may finish the
/// original one, which ends the planning there.
pub(super) fn plan(
    frame: &Frame,
    observable: &SignedPauli,
    options: &PauliQuotientOptions,
    settles: impl FnOnce(&Candidate, usize) -> bool,
) -> Option<Plan> {
    let cone = frame.cone(observable);
    let problem = Flagged::new(frame, observable, &cone)?;
    let cost = Cost::of(&problem.widths());
    let original = Candidate {
        problem,
        peak_width: cost.peak,
        reordered: false,
    };
    let mut plan = Plan {
        candidates: Vec::new(),
        original_width: cost.peak,
    };
    let done = match options.ordering {
        QuotientOrdering::Original => true,
        QuotientOrdering::Auto => {
            cost.log_total <= TRIVIAL_LOG_TOTAL
                || (options.expected_evaluations < THOROUGH_EVALUATIONS
                    && settles(&original, cone.len()))
        }
        _ => false,
    };
    if done {
        plan.candidates.push(original);
        return Some(plan);
    }
    let mut budget = options.search_work;
    let gates = cone.iter().map(|&i| &frame.rotations[i]).collect();
    let Some(schedule) = Schedule::new(gates, &mut budget) else {
        plan.candidates.push(original);
        return Some(plan);
    };

    let beam = options.beam_width;
    let is_original = |order: &[u32]| order.iter().zip(0..).all(|(&g, at)| g == at);
    let mut orders: Vec<Vec<u32>> = Vec::new();
    let mut search = |found: Option<Vec<u32>>, budget: &mut u64| {
        if let Some(mut order) = found {
            refine(&schedule, &mut order, budget);
            debug_assert!(
                schedule.is_legal(&order),
                "a schedule keeps every dependency"
            );
            let known = options.ordering == QuotientOrdering::Auto && is_original(&order);
            if !known && !orders.contains(&order) {
                orders.push(order);
            }
        }
    };
    match options.ordering {
        QuotientOrdering::Greedy => search(greedy(&schedule, &mut budget), &mut budget),
        QuotientOrdering::Wavefront => {
            search(wavefront(&schedule, 1, 1, &mut budget), &mut budget);
        }
        QuotientOrdering::Beam => {
            search(wavefront(&schedule, beam, beam, &mut budget), &mut budget);
        }
        QuotientOrdering::Auto | QuotientOrdering::Original => {
            search(wavefront(&schedule, 1, 1, &mut budget), &mut budget);
            search(greedy(&schedule, &mut budget), &mut budget);
            if options.expected_evaluations >= THOROUGH_EVALUATIONS {
                search(wavefront(&schedule, beam, beam, &mut budget), &mut budget);
            }
        }
    }

    let keeps_original = options.ordering == QuotientOrdering::Auto || orders.is_empty();
    let mut ranked: Vec<(Cost, Candidate)> = Vec::new();
    if keeps_original {
        ranked.push((cost, original));
    }
    for order in orders {
        let reordered = !is_original(&order);
        let order: Vec<usize> = order.iter().map(|&g| cone[g as usize]).collect();
        let problem = Flagged::new(frame, observable, &order)
            .expect("the span of the masks does not depend on their order");
        let cost = Cost::of(&problem.widths());
        let at = ranked
            .iter()
            .position(|(other, _)| cost.better_than(other))
            .unwrap_or(ranked.len());
        ranked.insert(
            at,
            (
                cost,
                Candidate {
                    problem,
                    peak_width: cost.peak,
                    reordered,
                },
            ),
        );
    }
    plan.candidates = ranked.into_iter().map(|(_, candidate)| candidate).collect();
    Some(plan)
}

/// Why a run stopped short.
pub(super) enum Stop<E> {
    /// The cap of this round, which the next one raises.
    Cap,
    /// A limit no later round moves.
    Limit(E),
}

/// Run the candidates under growing caps until one finishes, so a bound that misjudges an
/// order costs a constant factor instead of the whole run. Returns the winner's index.
///
/// `run` gets a candidate and a cap. Under `max_cap` it may not report [`Stop::Cap`].
pub(super) fn race<T, E>(
    candidates: &[Candidate],
    first_cap: u64,
    max_cap: u64,
    mut run: impl FnMut(&Candidate, u64) -> Result<T, Stop<E>>,
) -> Result<(usize, T), E> {
    let mut cap = if candidates.len() == 1 {
        max_cap
    } else {
        first_cap.min(max_cap)
    };
    let mut running: Vec<usize> = (0..candidates.len()).collect();
    let mut failure = None;
    loop {
        let mut capped = Vec::with_capacity(running.len());
        for i in running {
            match run(&candidates[i], cap) {
                Ok(done) => return Ok((i, done)),
                Err(Stop::Cap) => capped.push(i),
                Err(Stop::Limit(e)) => {
                    failure.get_or_insert(e);
                }
            }
        }
        if capped.is_empty() {
            return Err(failure.expect("a plan holds at least one candidate"));
        }
        debug_assert!(cap < max_cap, "the last round runs into real limits only");
        running = capped;
        cap = cap.saturating_mul(8).min(max_cap);
    }
}
