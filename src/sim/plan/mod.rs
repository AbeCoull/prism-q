//! Query descriptions and pre-execution route reports.

mod caps;
mod inspect;
#[cfg(any(kani, test))]
mod plan_proofs;
mod project;

use super::*;
use caps::*;
use inspect::*;

/// Terminal description for route inspection.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Query<'a> {
    Run,
    Shots(usize),
    Counts(usize),
    Marginals,
    Expectation(&'a [Vec<PauliTerm>]),
    ExpectationSampled {
        observables: &'a [Vec<PauliTerm>],
        trajectories: usize,
    },
    Observable(&'a PauliObservable),
    StateVector,
    ReducedDensityMatrix(&'a [usize]),
    Entropy(&'a [usize]),
    Gradient {
        hamiltonian: &'a PauliObservable,
        parameters: &'a crate::circuit::Parameters,
    },
    GradientShift {
        hamiltonian: &'a PauliObservable,
        parameters: &'a crate::circuit::Parameters,
    },
    ClassicalShadows {
        ensemble: &'a crate::engines::shadow::ShadowEnsemble,
        num_snapshots: usize,
    },
}

pub use crate::metadata::RouteRule;

/// Whether an estimate is a bound or leaves the allocation size unresolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryEstimateKind {
    Exact,
    UpperBound,
    Unknown,
}

/// Peak state and terminal buffer payload in bytes, excluding circuit/fusion storage,
/// allocator overhead and process memory. `Unknown` carries no byte count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryEstimate {
    pub bytes: Option<u128>,
    pub kind: MemoryEstimateKind,
}

/// Accuracy contract known before any state has been evolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlannedExactness {
    Exact,
    Approximate { bound_reported: bool },
    Estimated { samples: usize },
}

/// Rejection from the same explicit-backend validation used by execution.
#[derive(Debug, Clone, PartialEq)]
pub struct RejectReason {
    pub error: PrismError,
}

/// A possible runtime fallback, including the accuracy contract after it fires.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanFallback {
    pub backend: ResolvedBackend,
    pub rule: RouteRule,
    pub exactness: PlannedExactness,
    pub placement: Placement,
    /// A failure only if execution takes this fallback.
    pub would_fail: Option<PrismError>,
}

/// Route inspection without execution; resource and capability failures remain inspectable.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub backend: ResolvedBackend,
    pub engine: Option<Engine>,
    pub placement: Placement,
    pub rule: RouteRule,
    pub peak_memory: MemoryEstimate,
    pub exactness: PlannedExactness,
    pub alternatives: Vec<(ResolvedBackend, RejectReason)>,
    pub fallbacks: Vec<PlanFallback>,
    /// Baseline, then plus/minus evaluations in parameter-link order for a shift gradient.
    /// A link whose gate no term of the observable can see runs none and has no entry.
    pub evaluations: Vec<Plan>,
    /// A predictable execution failure; malformed query input is returned as `Err` instead.
    pub would_fail: Option<PrismError>,
    /// Register amplitude units each shot pays past its table draws, for shots on the
    /// Clifford register: `(E + 3) 2^E` for each part cut in two with `E` row pairs across
    /// the cut. `None` on every other route.
    pub units_per_shot: Option<u64>,
}

impl Plan {
    pub(super) fn new(backend: ResolvedBackend, rule: RouteRule) -> Self {
        Self {
            backend,
            engine: None,
            placement: Placement::Host,
            rule,
            peak_memory: MemoryEstimate {
                bytes: None,
                kind: MemoryEstimateKind::Unknown,
            },
            exactness: PlannedExactness::Exact,
            alternatives: Vec::new(),
            fallbacks: Vec::new(),
            evaluations: Vec::new(),
            would_fail: None,
            units_per_shot: None,
        }
    }
}

impl<SeedState> Simulate<'_, SeedState> {
    /// Inspect a terminal's route without executing the requested terminal.
    ///
    /// Runtime fallbacks are listed separately. Memory remains `Unknown` when a
    /// peak bound cannot be established without evolving state.
    ///
    /// # Examples
    /// ```
    /// use prism_q::{Circuit, Query, simulate};
    /// let circuit = Circuit::new(2, 0);
    /// let plan = simulate(&circuit).plan(Query::Run)?;
    /// assert!(plan.would_fail.is_none());
    /// # Ok::<(), prism_q::PrismError>(())
    /// ```
    pub fn plan(&self, query: Query<'_>) -> Result<Plan> {
        let limits = self.resolved_limits()?;
        self.plan_with_limits(query, &limits)
    }

    pub(super) fn plan_with_limits(
        &self,
        query: Query<'_>,
        limits: &ResolvedLimits,
    ) -> Result<Plan> {
        // Gradients differentiate the circuit's own angles and a state vector shows its
        // phase, so neither reads the named form.
        let named = match query {
            Query::Gradient { .. } | Query::GradientShift { .. } | Query::StateVector => None,
            Query::Observable(_) => self.named_clifford_past_dense(),
            _ => self.named_clifford(),
        };
        if let Some(named) = named {
            let mut plan = self.over(&named).plan_with_limits(query, limits)?;
            // An explicit backend runs the circuit as written.
            plan.alternatives = self.rejected_alternatives(limits);
            return Ok(plan);
        }
        validate_kind_parameters(&self.kind)?;
        match query {
            Query::Gradient {
                hamiltonian,
                parameters,
            }
            | Query::GradientShift {
                hamiltonian,
                parameters,
            } => {
                parameters.validate(self.circuit)?;
                validate_weighted_observable(hamiltonian.terms(), self.circuit.num_qubits)?;
            }
            Query::Expectation(observables) => {
                validate_observables(observables, self.circuit.num_qubits)?;
            }
            Query::ExpectationSampled {
                observables,
                trajectories,
            } => {
                if trajectories == 0 {
                    return Err(PrismError::InvalidParameter {
                        message: "trajectories must be at least 1".into(),
                    });
                }
                validate_observables(observables, self.circuit.num_qubits)?;
            }
            Query::Observable(observable) => {
                validate_weighted_observable(observable.terms(), self.circuit.num_qubits)?;
            }
            Query::ReducedDensityMatrix(qubits) => {
                crate::backend::schmidt::validate_qubit_set(qubits, self.circuit.num_qubits)?
            }
            Query::Entropy(qubits) => {
                crate::backend::schmidt::validate_subsystem(qubits, self.circuit.num_qubits)?
            }
            Query::ClassicalShadows { num_snapshots, .. } => {
                shadow::validate_num_snapshots(num_snapshots)?;
            }
            _ => {}
        }
        if let Some(model) = self.noise_model
            && !matches!(query, Query::ClassicalShadows { .. })
        {
            model.validate_for(self.circuit)?;
        }
        let decision = inspect(self, query, limits);
        let mut plan = match decision {
            Ok(plan) => plan,
            Err(
                error @ (PrismError::InvalidParameter { .. }
                | PrismError::InvalidQubit { .. }
                | PrismError::InvalidClassicalBit { .. }),
            ) => return Err(error),
            Err(error) => {
                let mut plan = execution_plan(
                    &resolve(&self.kind, self.circuit, false, limits),
                    &self.kind,
                    self.circuit,
                    limits,
                );
                plan.would_fail = Some(error);
                plan
            }
        };
        let saves = if matches!(query, Query::Run) {
            check_run_saves(self.circuit, &plan, self.noise_model.is_some(), limits)
        } else {
            decline_saves(
                self.circuit,
                format_args!("{:?}", self.kind),
                "this terminal",
            )
        };
        if let Err(error) = saves {
            plan.would_fail = Some(error);
        }
        if self.require_exact && (plan.exactness != PlannedExactness::Exact) {
            plan.would_fail = Some(PrismError::IncompatibleBackend {
                backend: approximation_name(&self.kind, plan.backend),
                reason: "require_exact declines a route that may approximate its result".into(),
            });
        }
        plan.alternatives.extend(self.rejected_alternatives(limits));
        if matches!(query, Query::Run) && plan.would_fail.is_none() {
            plan.would_fail =
                check_probability_width(&plan, self.circuit.num_qubits, limits, false).err();
        }
        if !matches!(query, Query::ClassicalShadows { .. }) {
            plan.peak_memory =
                estimate_buffers(&plan, self.circuit, query, self.noise_model.is_some());
        }
        Ok(plan)
    }

    fn rejected_alternatives(
        &self,
        limits: &ResolvedLimits,
    ) -> Vec<(ResolvedBackend, RejectReason)> {
        registry::explicit_plan_alternatives(limits)
            .into_iter()
            .filter_map(|(kind, backend)| {
                validate_explicit_backend(&kind, self.circuit, limits)
                    .err()
                    .map(|error| (backend, RejectReason { error }))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
