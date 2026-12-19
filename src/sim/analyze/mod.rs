//! Circuit feasibility analyzer built on top of [`Simulate::plan`] and shared structural analysis.

mod candidates;
mod feasibility;
mod format;
mod json;
mod recommendations;
mod resources;
mod structure;

use std::fmt;

use crate::circuit::Circuit;
use crate::error::Result;

use super::{Plan, Query, Simulate, simulate};

pub use candidates::{BackendCandidate, HardwareRequirement};
pub use feasibility::{
    Feasibility, FeasibilityAssessment, FeasibilityReason, FeasibilityReasonCode,
};
pub use format::DetailedAnalysisDisplay;
pub use recommendations::{Recommendation, RecommendationCode};
pub use resources::{
    BackendResourceEstimate, ByteSize, LimitsSummary, ReferenceMemoryEstimates, ResolvedCap,
    ResourceReport, SizedMemoryEstimate,
};
pub use structure::{CircuitStructure, IndependenceBlocker};

/// Depth of analysis performed by [`Simulate::analyze_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum AnalysisMode {
    /// Reuse one planner pass and linear structural scan without probing all explicit candidates.
    #[default]
    Lightweight,
    /// Additionally plan every explicit backend candidate against the full request and query.
    Detailed,
}

impl AnalysisMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lightweight => "lightweight",
            Self::Detailed => "detailed",
        }
    }
}

/// Configuration for [`Simulate::analyze_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct AnalysisOptions {
    pub mode: AnalysisMode,
}

impl AnalysisOptions {
    pub fn lightweight() -> Self {
        Self {
            mode: AnalysisMode::Lightweight,
        }
    }

    pub fn detailed() -> Self {
        Self {
            mode: AnalysisMode::Detailed,
        }
    }
}

/// Owned discriminant naming which [`Query`] terminal was analyzed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QueryKind {
    Run,
    Shots,
    Counts,
    Marginals,
    Expectation,
    ExpectationSampled,
    Observable,
    StateVector,
    ReducedDensityMatrix,
    Entropy,
    Gradient,
    GradientShift,
    ClassicalShadows,
}

impl QueryKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Shots => "shots",
            Self::Counts => "counts",
            Self::Marginals => "marginals",
            Self::Expectation => "expectation",
            Self::ExpectationSampled => "expectation_sampled",
            Self::Observable => "observable",
            Self::StateVector => "state_vector",
            Self::ReducedDensityMatrix => "reduced_density_matrix",
            Self::Entropy => "entropy",
            Self::Gradient => "gradient",
            Self::GradientShift => "gradient_shift",
            Self::ClassicalShadows => "classical_shadows",
        }
    }
}

/// Owned summary of the [`Query`] analyzed by [`AnalysisReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct QuerySummary {
    pub kind: QueryKind,
    pub num_shots: Option<usize>,
    pub num_observables: Option<usize>,
    pub subsystem_size: Option<usize>,
    pub num_parameters: Option<usize>,
    pub num_snapshots: Option<usize>,
}

impl QuerySummary {
    fn from_query(query: Query<'_>) -> Self {
        let mut s = Self {
            kind: QueryKind::Run,
            num_shots: None,
            num_observables: None,
            subsystem_size: None,
            num_parameters: None,
            num_snapshots: None,
        };
        match query {
            Query::Run => s.kind = QueryKind::Run,
            Query::Shots(n) => {
                s.kind = QueryKind::Shots;
                s.num_shots = Some(n);
            }
            Query::Counts(n) => {
                s.kind = QueryKind::Counts;
                s.num_shots = Some(n);
            }
            Query::Marginals => s.kind = QueryKind::Marginals,
            Query::Expectation(obs) => {
                s.kind = QueryKind::Expectation;
                s.num_observables = Some(obs.len());
            }
            Query::ExpectationSampled {
                observables,
                trajectories,
            } => {
                s.kind = QueryKind::ExpectationSampled;
                s.num_observables = Some(observables.len());
                s.num_shots = Some(trajectories);
            }
            Query::Observable(obs) => {
                s.kind = QueryKind::Observable;
                s.num_observables = Some(obs.terms().len());
            }
            Query::StateVector => s.kind = QueryKind::StateVector,
            Query::ReducedDensityMatrix(q) => {
                s.kind = QueryKind::ReducedDensityMatrix;
                s.subsystem_size = Some(q.len());
            }
            Query::Entropy(q) => {
                s.kind = QueryKind::Entropy;
                s.subsystem_size = Some(q.len());
            }
            Query::Gradient {
                hamiltonian,
                parameters,
            } => {
                s.kind = QueryKind::Gradient;
                s.num_observables = Some(hamiltonian.terms().len());
                s.num_parameters = Some(parameters.num_slots());
            }
            Query::GradientShift {
                hamiltonian,
                parameters,
            } => {
                s.kind = QueryKind::GradientShift;
                s.num_observables = Some(hamiltonian.terms().len());
                s.num_parameters = Some(parameters.num_slots());
            }
            Query::ClassicalShadows { num_snapshots, .. } => {
                s.kind = QueryKind::ClassicalShadows;
                s.num_snapshots = Some(num_snapshots);
            }
        }
        s
    }
}

impl fmt::Display for QuerySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            QueryKind::Run => f.write_str("Run"),
            QueryKind::Shots => write!(f, "Shots({})", self.num_shots.unwrap_or(0)),
            QueryKind::Counts => write!(f, "Counts({})", self.num_shots.unwrap_or(0)),
            QueryKind::Marginals => f.write_str("Marginals"),
            QueryKind::Expectation => {
                write!(
                    f,
                    "Expectation({} observables)",
                    self.num_observables.unwrap_or(0)
                )
            }
            QueryKind::ExpectationSampled => write!(
                f,
                "ExpectationSampled({} observables, {} trajectories)",
                self.num_observables.unwrap_or(0),
                self.num_shots.unwrap_or(0)
            ),
            QueryKind::Observable => {
                write!(f, "Observable({} terms)", self.num_observables.unwrap_or(0))
            }
            QueryKind::StateVector => f.write_str("StateVector"),
            QueryKind::ReducedDensityMatrix => write!(
                f,
                "ReducedDensityMatrix({} qubits)",
                self.subsystem_size.unwrap_or(0)
            ),
            QueryKind::Entropy => {
                write!(f, "Entropy({} qubits)", self.subsystem_size.unwrap_or(0))
            }
            QueryKind::Gradient => write!(
                f,
                "Gradient({} parameters)",
                self.num_parameters.unwrap_or(0)
            ),
            QueryKind::GradientShift => write!(
                f,
                "GradientShift({} parameters)",
                self.num_parameters.unwrap_or(0)
            ),
            QueryKind::ClassicalShadows => write!(
                f,
                "ClassicalShadows({} snapshots)",
                self.num_snapshots.unwrap_or(0)
            ),
        }
    }
}

/// Complete feasibility, structure, routing, resource, and recommendation report.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AnalysisReport {
    pub query: QuerySummary,
    pub mode: AnalysisMode,
    pub feasibility: FeasibilityAssessment,
    pub structure: CircuitStructure,
    /// Exact [`Plan`] produced by [`Simulate::plan`] for the analyzed request and query.
    pub plan: Plan,
    pub resources: ResourceReport,
    /// Comparison entries for each candidate backend, populated under [`AnalysisMode::Detailed`].
    pub candidates: Vec<BackendCandidate>,
    pub recommendations: Vec<Recommendation>,
}

impl AnalysisReport {
    /// Return a formatter that displays the full detailed report.
    pub fn display_detailed(&self) -> DetailedAnalysisDisplay<'_> {
        DetailedAnalysisDisplay { report: self }
    }

    /// Serialize this report to RFC-8259 JSON without external dependencies.
    pub fn to_json(&self) -> String {
        json::serialize_report_json(self)
    }
}

impl<SeedState> Simulate<'_, SeedState> {
    /// Analyze circuit feasibility, structure, resources, and recommendations without
    /// executing the requested terminal.
    ///
    /// Preserves the invariant `request.analyze(query)?.plan == request.plan(query)?`.
    ///
    /// # Examples
    /// ```
    /// use prism_q::{CircuitBuilder, Query, simulate};
    ///
    /// let circuit = CircuitBuilder::new(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3).build();
    /// let report = simulate(&circuit).analyze(Query::Run)?;
    /// assert_eq!(report.plan, simulate(&circuit).plan(Query::Run)?);
    /// # Ok::<(), prism_q::PrismError>(())
    /// ```
    pub fn analyze(&self, query: Query<'_>) -> Result<AnalysisReport> {
        self.analyze_with(query, AnalysisOptions::lightweight())
    }

    /// Analyze circuit feasibility in detailed mode, including candidate backend comparisons.
    pub fn analyze_detailed(&self, query: Query<'_>) -> Result<AnalysisReport> {
        self.analyze_with(query, AnalysisOptions::detailed())
    }

    /// Analyze circuit feasibility under explicit [`AnalysisOptions`].
    pub fn analyze_with(
        &self,
        query: Query<'_>,
        options: AnalysisOptions,
    ) -> Result<AnalysisReport> {
        let limits = self.resolved_limits()?;
        let plan = self.plan_with_limits(query, &limits)?;
        let (structure, partition) = structure::analyze_structure(
            self.circuit,
            query,
            self.noise_model,
            self.shadow_noise_builder.is_some(),
            self.initial_state,
            &limits,
        );
        let request_budget = self
            .limits
            .and_then(|l| l.memory_budget_bytes)
            .or_else(|| crate::limits::default_limits().memory_budget_bytes);
        let resources = resources::build_resource_report(
            &self.kind,
            &plan,
            &structure,
            &partition,
            query,
            request_budget,
            &limits,
        );
        let feasibility = feasibility::assess_feasibility(&self.kind, &plan, &resources);
        let candidates = match options.mode {
            AnalysisMode::Lightweight => Vec::new(),
            AnalysisMode::Detailed => {
                candidates::compare_candidates(self, &plan, &structure, &partition, query, &limits)
            }
        };
        let recommendations = recommendations::generate_recommendations(
            &self.kind,
            query,
            &plan,
            &structure,
            &resources,
            &feasibility,
            &limits,
        );
        Ok(AnalysisReport {
            query: QuerySummary::from_query(query),
            mode: options.mode,
            feasibility,
            structure,
            plan,
            resources,
            candidates,
            recommendations,
        })
    }
}

/// Analyze `circuit` for a default [`Query::Run`] execution under automatic routing.
///
/// # Examples
/// ```
/// use prism_q::{CircuitBuilder, analyze};
///
/// let circuit = CircuitBuilder::new(2).h(0).cx(0, 1).build();
/// let report = analyze(&circuit)?;
/// assert!(report.plan.would_fail.is_none());
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn analyze(circuit: &Circuit) -> Result<AnalysisReport> {
    simulate(circuit).analyze(Query::Run)
}

/// Analyze `circuit` for [`Query::Run`] in detailed mode with candidate backend comparisons.
pub fn analyze_detailed(circuit: &Circuit) -> Result<AnalysisReport> {
    simulate(circuit).analyze_detailed(Query::Run)
}

#[cfg(all(test, any(feature = "gpu", feature = "distributed")))]
mod tests {
    use super::*;
    use crate::circuits::ghz_circuit;
    use crate::gates::Gate;

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_stub_reports_unavailable_vram_and_preserves_plan_parity() {
        let n = crate::gpu::min_qubits().max(4);
        let mut c = ghz_circuit(n);
        c.add_gate(Gate::T, &[0]);
        let req = simulate(&c).backend(crate::BackendKind::StatevectorGpu {
            context: crate::gpu::GpuContext::stub_for_tests(),
        });
        let plan = req.plan(Query::Run).unwrap();
        let report = req.analyze(Query::Run).unwrap();
        assert_eq!(report.plan, plan);
        assert_eq!(report.plan.placement, crate::Placement::Device);
        assert_eq!(report.feasibility.status, Feasibility::Unknown);
        assert!(
            report
                .feasibility
                .reasons
                .iter()
                .any(|r| r.code == FeasibilityReasonCode::DeviceMemoryUnavailable)
        );
        assert!(
            report
                .recommendations
                .iter()
                .any(|r| r.code == RecommendationCode::GpuUnavailableOrUnsuitable)
        );

        let detailed = req.analyze_detailed(Query::Run).unwrap();
        let selected: Vec<_> = detailed.candidates.iter().filter(|c| c.selected).collect();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].placement, crate::Placement::Device);
        assert_eq!(
            selected[0].hardware_requirement,
            HardwareRequirement::CudaGpu
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn distributed_analysis_reports_per_rank_and_comm_estimates() {
        let mut c = ghz_circuit(6);
        c.add_gate(Gate::T, &[0]);
        let ctx = crate::distributed::DistributedContext::serial();
        let req = simulate(&c).distributed(ctx);
        let plan = req.plan(Query::Run).unwrap();
        let report = req.analyze(Query::Run).unwrap();
        assert_eq!(report.plan, plan);
        assert_eq!(report.plan.backend, crate::ResolvedBackend::Distributed);
        assert!(
            report
                .resources
                .selected_route
                .per_rank_memory
                .size
                .exact_bytes()
                .is_some()
        );
        assert_eq!(report.feasibility.status, Feasibility::Feasible);
    }
}
