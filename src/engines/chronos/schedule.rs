//! Buffers of an evaluation and how many cones may hold them at once.

use super::SPLIT_BITS;
use super::fold::{FoldSizes, FoldWorkspace, GateTables};
use super::grouping::Group;
use super::parity::ParityWorkspace;
use super::plan::{ConePlan, threads};
use crate::error::Result;

/// Buffers reused by [`CompiledChronos::evaluate_with`](super::CompiledChronos::evaluate_with).
#[derive(Default)]
pub struct ChronosWorkspace {
    pub(super) tables: GateTables,
    /// One set of buffers for each thread that has needed one.
    idle: std::sync::Mutex<Vec<ConeWorkspace>>,
    /// Demand the idle buffers were filled under.
    filled_for: Demand,
}

#[derive(Default)]
pub(super) struct ConeWorkspace {
    pub(super) fold: FoldWorkspace,
    pub(super) parity: ParityWorkspace,
}

impl ChronosWorkspace {
    fn idle(&self) -> std::sync::MutexGuard<'_, Vec<ConeWorkspace>> {
        self.idle.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Drop buffers left by another compile, whose sizes this one does not account for.
    pub(super) fn reuse_for(&mut self, demand: Demand) {
        if self.filled_for != demand {
            self.idle().clear();
            self.filled_for = demand;
        }
    }
}

/// Bytes of the buffers an evaluation needs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Demand {
    /// Most a single cone needs.
    pub(super) largest: u128,
    /// Most one thread holds after running every cone narrow enough to share the machine,
    /// since buffers only grow.
    pub(super) retained: u128,
}

/// Memory of every cone in a compile.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Memory {
    pub(super) value: Demand,
    pub(super) gradient: Demand,
    /// Compiled Pauli graphs, held for as long as the compile is.
    pub(super) graphs: u128,
}

fn is_wide(group: &Group) -> bool {
    matches!(group.plan.as_deref(), Some(ConePlan::Folded(plan)) if plan.width >= SPLIT_BITS)
}

impl Memory {
    pub(super) fn of(groups: &[Group]) -> Self {
        let mut memory = Self::default();
        let mut folded = FoldSizes::default();
        let (mut parity, mut quotient) = (0, [0; 2]);
        let mut largest = [0; 2];
        for group in groups {
            let bytes = match group.plan.as_deref() {
                None => continue,
                Some(ConePlan::Folded(plan)) => {
                    if !is_wide(group) {
                        folded.absorb(&plan.sizes);
                    }
                    [plan.sizes.value_bytes(), plan.sizes.gradient_bytes()]
                }
                Some(ConePlan::Parity(plan)) => {
                    let bytes = plan.report().bytes as u128;
                    parity = parity.max(bytes);
                    [bytes, 0]
                }
                Some(ConePlan::Quotient(plan)) => {
                    let report = plan.report();
                    memory.graphs += report.graph_bytes as u128;
                    let bytes = [
                        report.value_workspace_bytes as u128,
                        report.gradient_workspace_bytes as u128,
                    ];
                    quotient = [0, 1].map(|i| bytes[i].max(quotient[i]));
                    bytes
                }
            };
            largest = [0, 1].map(|i| bytes[i].max(largest[i]));
        }
        // Parity buffers come in two kinds that can peak on different cones.
        memory.value = Demand {
            largest: largest[0],
            retained: folded.value_bytes() + 2 * parity + quotient[0],
        };
        memory.gradient = Demand {
            largest: largest[1],
            retained: folded.gradient_bytes() + quotient[1],
        };
        memory
    }
}

/// Run `f` on every group with at most `limit` bytes of buffers in use, results in order.
/// Its last argument tells a wide cone, which runs alone, to use threads inside.
pub(super) fn each_group<T: Send>(
    groups: &[Group],
    workspace: &ChronosWorkspace,
    demand: Demand,
    limit: u128,
    f: impl Fn(&Group, &mut ConeWorkspace, bool) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let fit = limit / demand.retained.max(1);
    let workers = fit.clamp(1, threads()) as usize;
    let keep = fit > 0;
    let run = |group: &Group, threaded: bool| {
        let mut buffers = workspace.idle().pop().unwrap_or_default();
        let out = f(group, &mut buffers, threaded);
        if keep && !threaded {
            workspace.idle().push(buffers);
        }
        out
    };
    let mut results: Vec<Option<Result<T>>> = Vec::new();
    results.resize_with(groups.len(), || None);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = |_: usize| {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match groups.get(i) {
                None => return done,
                Some(group) if is_wide(group) => {}
                Some(group) => done.push((i, run(group, false))),
            }
        }
    };
    #[cfg(feature = "parallel")]
    let done: Vec<Vec<_>> = {
        use rayon::prelude::*;
        let workers = (0..workers).into_par_iter().with_max_len(1);
        workers.map(work).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let done: Vec<Vec<_>> = (0..workers).map(work).collect();
    for (i, result) in done.into_iter().flatten() {
        results[i] = Some(result);
    }
    if groups.iter().any(is_wide) {
        workspace.idle().clear();
    }
    results
        .into_iter()
        .zip(groups)
        .map(|(done, group)| done.unwrap_or_else(|| run(group, true)))
        .collect()
}
