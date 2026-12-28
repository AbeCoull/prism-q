//! Exact MaxCut QAOA correlations from causal cones.
//!
//! At depth `p` the correlation `<Z_u Z_v>` depends only on the graph within distance `p`
//! of `u` and `v`. The engine cuts that cone out of the graph for every measured edge,
//! groups cones that an isomorphism maps onto each other, and contracts one of each group.
//! No state of the whole register is ever formed, so the cost follows the cones and not
//! the number of vertices.
//!
//! The circuit starts in the uniform superposition and applies `exp(-i gamma_t C)`, then
//! `exp(-i beta_t sum X)`, for each layer `t`, with `C = sum_e w_e (1 - Z_u Z_v) / 2`. In
//! gates that is `Rzz(-gamma_t w_e)` on every edge and `Rx(2 beta_t)` on every vertex.

mod classes;
mod cone;
mod fold;
mod grouping;
mod options;
mod order;
mod parity;
mod plan;
mod quotient;
mod recognize;
mod schedule;
#[cfg(test)]
mod tests;

use std::time::Instant;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::graphs::Graph;
use crate::metadata::LimitSource;

use cone::{Cone, ConeGrower, WeightClasses};
use grouping::{Group, Grouping};
use plan::{ConePlan, Planner};
use schedule::{ConeWorkspace, Memory, each_group};

pub use options::{ChronosOptions, ChronosReport, ChronosRoute};
pub use recognize::QaoaCircuit;
pub use schedule::ChronosWorkspace;

/// Observables whose cones are held in memory at once while they are grouped.
const GROUPING_CHUNK: usize = 2048;
/// Cones one task grows at least, to share the vertex table it clears first.
#[cfg(feature = "parallel")]
const GROWING_BATCH: usize = 128;
/// Message bits from which a cone runs alone, its steps split across threads.
const SPLIT_BITS: u32 = 19;

fn invalid(message: String) -> PrismError {
    PrismError::InvalidParameter { message }
}

fn over_limit(
    operation: String,
    resource: ResourceKind,
    required: u128,
    limit: u128,
) -> PrismError {
    PrismError::ResourceLimit(Box::new(ResourceLimit {
        backend: "Chronos".into(),
        operation,
        resource,
        required,
        limit,
        env_var: None,
        knob: None,
        limit_source: LimitSource::Request,
    }))
}

/// Correlations of the edges of a graph at one QAOA depth, compiled for any angles.
///
/// # Examples
///
/// ```
/// use prism_q::engines::chronos::{ChronosOptions, CompiledChronos};
/// use prism_q::graphs::Graph;
///
/// let ring = Graph::new(8, (0..8).map(|v| (v, (v + 1) % 8)))?;
/// let compiled = CompiledChronos::compile(&ring, 1, &ChronosOptions::default())?;
/// assert_eq!(compiled.report().evaluations, 1);
///
/// // One layer cuts 3/4 of the edges of a long ring at its best angles.
/// let eighth = std::f64::consts::FRAC_PI_8;
/// let correlations = compiled.evaluate(&[eighth], &[2.0 * eighth])?;
/// assert!((correlations.cut_probabilities()[0] - 0.75).abs() < 1e-12);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Debug, Clone)]
pub struct CompiledChronos {
    options: ChronosOptions,
    depth: usize,
    /// Measured vertices of each observable; empty when the edges of the graph are measured.
    observables: Vec<Vec<u32>>,
    group_of: Vec<u32>,
    groups: Vec<Group>,
    /// Distinct edge weights, by class.
    weights: Vec<f64>,
    /// Weight of each observable in the objective.
    edge_weights: Option<Vec<f64>>,
    memory: Memory,
    report: ChronosReport,
}

/// Values of every compiled observable at one set of angles.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ChronosCorrelations {
    /// `<Z_u Z_v>` for each edge in graph order, or the parity of each compiled set.
    pub zz: Vec<f64>,
    /// Largest imaginary part any contraction left behind. The exact value is zero, so this
    /// samples the rounding error without bounding it.
    pub imaginary_residual: f64,
}

impl ChronosCorrelations {
    /// Probability that a measurement puts the ends of each edge on opposite sides.
    pub fn cut_probabilities(&self) -> Vec<f64> {
        self.zz.iter().map(|zz| (1.0 - zz) / 2.0).collect()
    }
}

impl CompiledChronos {
    /// Compile the correlation of every edge of `graph` after `depth` layers.
    ///
    /// # Errors
    /// Rejects a depth of zero, and cones past a limit of `options`.
    pub fn compile(graph: &Graph, depth: usize, options: &ChronosOptions) -> Result<Self> {
        Self::build(graph, Vec::new(), depth, options, Vec::new(), &[])
    }

    /// Compile the expectation of `Z` on every vertex of each of `sets`, multiplied.
    ///
    /// # Errors
    /// Those of [`compile`](Self::compile), plus a set that is empty, repeats a vertex or
    /// names one outside the graph.
    pub fn compile_parities(
        graph: &Graph,
        sets: &[Vec<usize>],
        depth: usize,
        options: &ChronosOptions,
    ) -> Result<Self> {
        let n = graph.num_vertices();
        let mut observables = Vec::with_capacity(sets.len());
        for set in sets {
            let mut sorted = set.clone();
            sorted.sort_unstable();
            let repeats = sorted.windows(2).any(|w| w[0] == w[1]);
            if repeats || sorted.last().is_none_or(|&v| v >= n) {
                return Err(invalid(format!(
                    "{set:?} is not a nonempty set of vertices of a graph with {n}"
                )));
            }
            observables.push(sorted.into_iter().map(|v| v as u32).collect());
        }
        if observables.is_empty() {
            return Err(invalid("no vertex set to measure".into()));
        }
        Self::build(graph, observables, depth, options, Vec::new(), &[])
    }

    /// Compile the edges of another graph, keeping the contraction of every cone that also
    /// occurs in this one. After a local change only the cones it reaches are planned.
    ///
    /// # Errors
    /// Same conditions as [`compile`](Self::compile).
    pub fn recompile(&self, graph: &Graph) -> Result<Self> {
        let (mut known, mut weights) = (self.groups.clone(), &self.weights[..]);
        // Plans name weights by class, so classes only go away together with the plans.
        if WeightClasses::new(graph, weights).is_mostly_stale() {
            (known, weights) = (Vec::new(), &[]);
        }
        Self::build(graph, Vec::new(), self.depth, &self.options, known, weights)
    }

    fn build(
        graph: &Graph,
        observables: Vec<Vec<u32>>,
        depth: usize,
        options: &ChronosOptions,
        known: Vec<Group>,
        known_weights: &[f64],
    ) -> Result<Self> {
        if depth == 0 || depth > 64 {
            return Err(invalid(format!("QAOA depth must be 1 to 64, got {depth}")));
        }
        let measured = if observables.is_empty() {
            graph.num_edges()
        } else {
            observables.len()
        };
        let classes = WeightClasses::new(graph, known_weights);
        let mut report = ChronosReport {
            depth,
            observables: measured,
            ..ChronosReport::default()
        };
        let kept = known.len();
        let mut grouping = Grouping::new(known);
        let mut group_of = Vec::with_capacity(measured);
        for start in (0..measured).step_by(GROUPING_CHUNK) {
            let chunk = start..(start + GROUPING_CHUNK).min(measured);
            let clock = Instant::now();
            let grow = |grower: &mut ConeGrower<'_>, i: usize| {
                let limit = options.max_cone_vertices;
                let cone = match observables.get(i) {
                    Some(set) => grower.grow(set.iter().copied(), limit),
                    None => {
                        let (u, v) = graph.edges()[i];
                        grower.grow([u, v], limit)
                    }
                };
                cone.map_err(|vertices| {
                    over_limit(
                        format!("the causal cone of observable {i}"),
                        ResourceKind::Qubits,
                        vertices as u128,
                        limit as u128,
                    )
                })
            };
            let grower = || ConeGrower::new(graph, &classes, depth);
            #[cfg(feature = "parallel")]
            let cones: Result<Vec<Cone>> = chunk
                .into_par_iter()
                .with_min_len(GROWING_BATCH)
                .map_init(grower, grow)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let cones: Result<Vec<Cone>> = {
                let mut grower = grower();
                chunk.map(|i| grow(&mut grower, i)).collect()
            };
            let cones = cones?;
            report.extraction_time += clock.elapsed();

            for cone in &cones {
                let rank = cone.cycle_rank();
                if report.cycle_ranks.len() <= rank {
                    report.cycle_ranks.resize(rank + 1, 0);
                }
                report.cycle_ranks[rank] += 1;
                report.largest_cone = report.largest_cone.max(cone.num_vertices());
            }
            let clock = Instant::now();
            grouping.assign(cones, options.group_cones, &mut group_of);
            report.grouping_time += clock.elapsed();
        }

        let clock = Instant::now();
        let mut groups = grouping.groups;
        let mut used = vec![false; groups.len()];
        for &group in &group_of {
            used[group as usize] = true;
        }
        report.reused = used[..kept].iter().filter(|&&u| u).count();
        let planner = Planner::new(options, &classes.values);
        planner.plan_all(&mut groups, &used)?;
        report.planning_time = clock.elapsed();

        let mut position = vec![0; groups.len()];
        for (i, _) in used.iter().enumerate().filter(|(_, used)| **used) {
            position[i] = report.evaluations as u32;
            report.evaluations += 1;
        }
        group_of.iter_mut().for_each(|g| *g = position[*g as usize]);
        let mut keep = used.iter();
        groups.retain(|_| *keep.next().expect("one flag for each group"));

        for group in &groups {
            match group.plan.as_deref() {
                Some(ConePlan::Folded(plan)) => {
                    report.folded += 1;
                    report.width = report.width.max(plan.width);
                    report.work += plan.work;
                }
                Some(ConePlan::Parity(plan)) => {
                    let stats = plan.report();
                    report.parity += 1;
                    report.width = report.width.max(stats.message_bits as u32);
                    report.work += stats.work;
                }
                Some(ConePlan::Quotient(_)) => report.quotient += 1,
                None => {}
            }
        }
        let memory = Memory::of(&groups);
        report.workspace_bytes = memory.value.largest;
        Ok(Self {
            options: options.clone(),
            depth,
            edge_weights: observables
                .is_empty()
                .then(|| graph.weights().map(<[f64]>::to_vec))
                .flatten(),
            observables,
            group_of,
            groups,
            weights: classes.values,
            memory,
            report,
        })
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn report(&self) -> &ChronosReport {
        &self.report
    }

    /// Index of the evaluation each observable reads, equal for grouped observables.
    pub fn group_of(&self) -> &[u32] {
        &self.group_of
    }

    fn check_angles(&self, beta: &[f64], gamma: &[f64]) -> Result<()> {
        for (name, angles) in [("beta", beta), ("gamma", gamma)] {
            if angles.len() != self.depth {
                return Err(invalid(format!(
                    "expected {} values of {name}, got {}",
                    self.depth,
                    angles.len()
                )));
            }
            if let Some(t) = angles.iter().position(|a| !a.is_finite()) {
                return Err(invalid(format!("{name}[{t}] is not finite")));
            }
        }
        let heaviest = self.weights.iter().fold(1.0f64, |m, w| m.max(w.abs()));
        let steepest = gamma.iter().fold(0.0f64, |m, g| m.max(g.abs()));
        let widest = beta.iter().fold(0.0f64, |m, b| m.max(b.abs()));
        if !(2.0 * steepest * heaviest).is_finite() || !(2.0 * widest).is_finite() {
            return Err(invalid(
                "an angle times an edge weight is too large for a rotation".into(),
            ));
        }
        Ok(())
    }

    /// Every correlation at the angles of each layer, first layer first.
    ///
    /// # Errors
    /// Rejects a wrong number of angles, and angles that are not finite or overflow once
    /// multiplied by an edge weight.
    pub fn evaluate(&self, beta: &[f64], gamma: &[f64]) -> Result<ChronosCorrelations> {
        self.evaluate_with(beta, gamma, &mut ChronosWorkspace::default())
    }

    /// [`evaluate`](Self::evaluate) into buffers the caller keeps.
    ///
    /// # Errors
    /// Same conditions as [`evaluate`](Self::evaluate).
    pub fn evaluate_with(
        &self,
        beta: &[f64],
        gamma: &[f64],
        workspace: &mut ChronosWorkspace,
    ) -> Result<ChronosCorrelations> {
        self.check_angles(beta, gamma)?;
        workspace.tables.fill(beta, gamma, &self.weights);
        workspace.reuse_for(self.memory.value);
        let tables = &workspace.tables;
        let value = |group: &Group, ws: &mut ConeWorkspace, threaded| -> Result<(f64, f64)> {
            match group.plan.as_deref() {
                None => Ok((0.0, 0.0)),
                Some(ConePlan::Folded(plan)) => {
                    let z = plan.eval(tables, &mut ws.fold, threaded);
                    Ok((z.re, z.im.abs()))
                }
                Some(ConePlan::Parity(plan)) => {
                    let zz = plan.eval(beta, gamma, &self.weights, &mut ws.parity);
                    Ok((zz, ws.parity.residual().abs()))
                }
                Some(ConePlan::Quotient(plan)) => Ok((plan.eval(&[gamma, beta].concat())?, 0.0)),
            }
        };
        let (demand, limit) = (self.memory.value, self.buffer_limit());
        let values = each_group(&self.groups, workspace, demand, limit, value)?;
        let imaginary_residual = values.iter().fold(0.0, |worst: f64, v| worst.max(v.1));
        let zz = self
            .group_of
            .iter()
            .map(|&group| values[group as usize].0)
            .collect();
        Ok(ChronosCorrelations {
            zz,
            imaginary_residual,
        })
    }

    /// Bytes left for buffers beside the compiled Pauli graphs.
    fn buffer_limit(&self) -> u128 {
        (self.options.max_workspace_bytes as u128).saturating_sub(self.memory.graphs)
    }

    /// Expected weight of the cut, `sum_e w_e (1 - <Z_u Z_v>) / 2`.
    ///
    /// # Errors
    /// Those of [`evaluate`](Self::evaluate), and a compile of vertex sets, which has no
    /// objective.
    pub fn expected_cut(&self, beta: &[f64], gamma: &[f64]) -> Result<f64> {
        self.require_edges()?;
        Ok(self.cut_of(&self.evaluate(beta, gamma)?))
    }

    pub(crate) fn cut_of(&self, correlations: &ChronosCorrelations) -> f64 {
        compensated_sum(
            correlations
                .zz
                .iter()
                .enumerate()
                .map(|(e, zz)| self.edge_weight(e) * (1.0 - zz) / 2.0),
        )
    }

    /// [`expected_cut`](Self::expected_cut) and its derivatives by `beta` and by `gamma`.
    ///
    /// # Errors
    /// Those of [`expected_cut`](Self::expected_cut), and
    /// [`PrismError::IncompatibleBackend`] when a cone was compiled for the parity route.
    pub fn expected_cut_and_gradient(
        &self,
        beta: &[f64],
        gamma: &[f64],
    ) -> Result<(f64, Vec<f64>, Vec<f64>)> {
        self.require_edges()?;
        self.check_angles(beta, gamma)?;
        let parity = |g: &Group| matches!(g.plan.as_deref(), Some(ConePlan::Parity(_)));
        if self.groups.iter().any(parity) {
            return Err(PrismError::IncompatibleBackend {
                backend: "Chronos".into(),
                reason: "the parity route, which took a cone too large to fold, has no gradient"
                    .into(),
            });
        }
        let mut workspace = ChronosWorkspace::default();
        workspace.tables.fill(beta, gamma, &self.weights);
        let tables = &workspace.tables;
        let (demand, limit) = (
            tables.with_entries(self.memory.gradient),
            self.buffer_limit(),
        );
        if demand.largest > limit {
            return Err(over_limit(
                "a gradient tape".into(),
                ResourceKind::HostBytes,
                demand.largest,
                limit,
            ));
        }
        let depth = self.depth;
        let run = |group: &Group, ws: &mut ConeWorkspace, _| -> Result<(f64, Vec<f64>)> {
            let mut grad = vec![0.0; 2 * depth];
            let value = match group.plan.as_deref() {
                None | Some(ConePlan::Parity(_)) => 0.0,
                Some(ConePlan::Folded(plan)) => {
                    let (by_beta, by_gamma) = grad.split_at_mut(depth);
                    let ws = &mut ws.fold;
                    plan.eval_and_grad(tables, &self.weights, ws, by_beta, by_gamma)
                        .re
                }
                Some(ConePlan::Quotient(plan)) => {
                    let (value, by_slot) = plan.eval_and_grad(&[gamma, beta].concat())?;
                    grad[..depth].copy_from_slice(&by_slot[depth..]);
                    grad[depth..].copy_from_slice(&by_slot[..depth]);
                    value
                }
            };
            Ok((value, grad))
        };
        let values = each_group(&self.groups, &workspace, demand, limit, run)?;
        let mut share = vec![0.0; self.groups.len()];
        for (e, &group) in self.group_of.iter().enumerate() {
            share[group as usize] += self.edge_weight(e);
        }
        let total = compensated_sum(
            values
                .iter()
                .zip(&share)
                .map(|((zz, _), w)| w * (1.0 - zz) / 2.0),
        );
        let mut gradient = (0..2 * depth).map(|slot| {
            compensated_sum(
                values
                    .iter()
                    .zip(&share)
                    .map(|((_, g), w)| -0.5 * w * g[slot]),
            )
        });
        let by_beta = gradient.by_ref().take(depth).collect();
        Ok((total, by_beta, gradient.collect()))
    }

    fn require_edges(&self) -> Result<()> {
        if self.observables.is_empty() {
            Ok(())
        } else {
            Err(invalid(
                "a compile of vertex sets has no cut objective".into(),
            ))
        }
    }

    fn edge_weight(&self, edge: usize) -> f64 {
        self.edge_weights.as_ref().map_or(1.0, |w| w[edge])
    }
}

/// Neumaier's sum, whose error does not grow with the number of terms.
fn compensated_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut lost) = (0.0f64, 0.0);
    for x in terms {
        let next = sum + x;
        lost += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    sum + lost
}
