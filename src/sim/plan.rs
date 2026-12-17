//! Query descriptions and pre-execution route reports.

use super::*;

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
#[derive(Debug, Clone)]
pub struct PlanFallback {
    pub backend: ResolvedBackend,
    pub rule: RouteRule,
    pub exactness: PlannedExactness,
    pub placement: Placement,
    /// A failure only if execution takes this fallback.
    pub would_fail: Option<PrismError>,
}

/// Route inspection without execution; resource and capability failures remain inspectable.
#[derive(Debug, Clone)]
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
        let decision = inspect(self, query, &limits);
        let mut plan = match decision {
            Ok(plan) => plan,
            Err(
                error @ (PrismError::InvalidParameter { .. }
                | PrismError::InvalidQubit { .. }
                | PrismError::InvalidClassicalBit { .. }),
            ) => return Err(error),
            Err(error) => {
                let mut plan = execution_plan(
                    &resolve(&self.kind, self.circuit, false, &limits),
                    &self.kind,
                    self.circuit,
                    &limits,
                );
                plan.would_fail = Some(error);
                plan
            }
        };
        let saves = if matches!(query, Query::Run) {
            check_run_saves(self.circuit, &plan, self.noise_model.is_some(), &limits)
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
        for (kind, backend) in [
            (BackendKind::ProductState, ResolvedBackend::ProductState),
            (BackendKind::Stabilizer, ResolvedBackend::Stabilizer),
            (BackendKind::DensityMatrix, ResolvedBackend::DensityMatrix),
            (BackendKind::Statevector, ResolvedBackend::Statevector),
            (BackendKind::Sparse, ResolvedBackend::Sparse),
            (BackendKind::Factored, ResolvedBackend::Factored),
            (
                BackendKind::FactoredStabilizer,
                ResolvedBackend::FactoredStabilizer,
            ),
            (
                BackendKind::Mps {
                    max_bond_dim: limits.auto_mps_bond_dim.value,
                },
                ResolvedBackend::Mps,
            ),
            (
                BackendKind::Mpo {
                    max_bond_dim: limits.auto_mps_bond_dim.value,
                },
                ResolvedBackend::Mpo,
            ),
            (
                BackendKind::Camps {
                    max_bond_dim: limits.auto_mps_bond_dim.value,
                },
                ResolvedBackend::Camps,
            ),
            (BackendKind::TensorNetwork, ResolvedBackend::TensorNetwork),
            (
                BackendKind::TensorNetworkBp {
                    max_bond_dim: limits.auto_mps_bond_dim.value,
                },
                ResolvedBackend::TensorNetworkBp,
            ),
            (
                BackendKind::StochasticPauli { num_samples: 1000 },
                ResolvedBackend::StochasticPauli,
            ),
            (
                BackendKind::DeterministicPauli {
                    truncation: SpdTruncation::Threshold {
                        epsilon: 0.0,
                        max_terms: 0,
                    },
                },
                ResolvedBackend::DeterministicPauli,
            ),
            (
                BackendKind::PauliPath {
                    epsilon: 0.0,
                    max_terms: 0,
                },
                ResolvedBackend::PauliPath,
            ),
            (BackendKind::StabilizerRank, ResolvedBackend::StabilizerRank),
        ] {
            if let Err(error) = validate_explicit_backend(&kind, self.circuit, &limits) {
                plan.alternatives.push((backend, RejectReason { error }));
            }
        }
        if matches!(query, Query::Run) && plan.would_fail.is_none() {
            plan.would_fail =
                check_probability_width(&plan, self.circuit.num_qubits, &limits, false).err();
        }
        if !matches!(query, Query::ClassicalShadows { .. }) {
            plan.peak_memory =
                estimate_buffers(&plan, self.circuit, query, self.noise_model.is_some());
        }
        Ok(plan)
    }
}

fn check_probability_width(
    plan: &Plan,
    n: usize,
    limits: &ResolvedLimits,
    saving: bool,
) -> Result<()> {
    use crate::backend::{
        dense_probability_len, statevector_probability_len, tensor_probability_len,
    };
    match plan.backend {
        ResolvedBackend::Statevector => statevector_probability_len("statevector", n, limits),
        ResolvedBackend::RealStatevector => {
            statevector_probability_len("real_statevector", n, limits)
        }
        ResolvedBackend::DensityMatrix => statevector_probability_len("density_matrix", n, limits),
        ResolvedBackend::StabilizerRank => {
            statevector_probability_len("stabilizer_rank", n, limits)
        }
        ResolvedBackend::TensorNetwork => {
            tensor_probability_len("tensor_network", n, limits)?;
            crate::backend::dense_statevector_len("tensor_network", "contraction", n, limits)
        }
        ResolvedBackend::Distributed => dense_probability_len("distributed_statevector", n, limits),
        _ if saving => dense_probability_len(&format!("{:?}", plan.backend), n, limits),
        _ => return Ok(()),
    }
    .map(drop)
}

fn check_marginal_probability_width(plan: &Plan, n: usize, limits: &ResolvedLimits) -> Result<()> {
    check_probability_width(plan, n, limits, false)?;
    if matches!(
        plan.backend,
        ResolvedBackend::Decomposed
            | ResolvedBackend::Factored
            | ResolvedBackend::FactoredStabilizer
    ) {
        return Ok(());
    }
    crate::backend::dense_probability_len(&format!("{:?}", plan.backend), n, limits).map(drop)
}

fn check_run_saves(
    circuit: &Circuit,
    plan: &Plan,
    noisy: bool,
    limits: &ResolvedLimits,
) -> Result<()> {
    use ResolvedBackend::*;
    if noisy
        || matches!(
            plan.backend,
            StabilizerRank | StochasticPauli | DeterministicPauli | PauliPath
        )
    {
        let terminal = if noisy {
            "a noisy run"
        } else {
            "a probability-only run"
        };
        return decline_saves(circuit, format_args!("{:?}", plan.backend), terminal);
    }
    let n = circuit.num_qubits;
    for (spec, label) in circuit.save_points() {
        let backend = format!("{:?}", plan.backend);
        let result = match spec {
            SaveSpec::StateVector if matches!(plan.backend, DensityMatrix | Mpo) => {
                Err(PrismError::BackendUnsupported {
                    backend,
                    operation: "statevector export".into(),
                })
            }
            SaveSpec::StateVector => {
                check_diagnostic_width(&backend, Diagnostic::StateVector, n, limits)
            }
            SaveSpec::DensityMatrix if n == 0 => {
                crate::backend::schmidt::validate_qubit_set(&[], n)
            }
            SaveSpec::DensityMatrix if plan.backend == Mps => {
                // Static plans cannot bound runtime entanglement, so `chi = 1`
                // is the lower bound on the contraction workspace.
                check_diagnostic_width(&backend, Diagnostic::ReducedDensityMatrix, n, limits)
                    .and_then(|()| crate::backend::mps::check_density_workspace(n, 1, limits))
            }
            SaveSpec::DensityMatrix => {
                check_diagnostic_width(&backend, Diagnostic::ReducedDensityMatrix, n, limits)
            }
            SaveSpec::Probabilities => check_probability_width(plan, n, limits, true),
        };
        result.map_err(|err| name_save_error(err, label))?;
    }
    Ok(())
}

fn estimate_buffers(
    plan: &Plan,
    circuit: &Circuit,
    query: Query<'_>,
    noisy: bool,
) -> MemoryEstimate {
    let unknown = MemoryEstimate {
        bytes: None,
        kind: MemoryEstimateKind::Unknown,
    };
    if noisy
        || plan.placement != Placement::Host
        || circuit.save_count() != 0
        || !plan.fallbacks.is_empty()
    {
        return unknown;
    }
    if !matches!(query, Query::Run | Query::StateVector) {
        return unknown;
    }
    let simple = circuit
        .instructions
        .iter()
        .all(|instruction| match instruction {
            Instruction::Gate { gate, .. } => matches!(
                gate,
                crate::gates::Gate::H
                    | crate::gates::Gate::X
                    | crate::gates::Gate::Y
                    | crate::gates::Gate::Z
                    | crate::gates::Gate::S
                    | crate::gates::Gate::Sdg
                    | crate::gates::Gate::T
                    | crate::gates::Gate::Tdg
                    | crate::gates::Gate::Rx(_)
                    | crate::gates::Gate::Ry(_)
                    | crate::gates::Gate::Rz(_)
                    | crate::gates::Gate::P(_)
                    | crate::gates::Gate::Cx
                    | crate::gates::Gate::Cz
                    | crate::gates::Gate::Swap
            ),
            Instruction::Barrier { .. } => true,
            _ => false,
        });
    if !simple {
        return unknown;
    }
    let Some(dim) = u32::try_from(circuit.num_qubits)
        .ok()
        .and_then(|n| 1u128.checked_shl(n))
    else {
        return unknown;
    };
    let classical = 2 * circuit.num_classical_bits as u128;
    let bytes = match plan.backend {
        ResolvedBackend::ProductState if matches!(query, Query::Run) => dim
            .checked_mul(8)
            .and_then(|output| output.checked_add(64 * circuit.num_qubits as u128 + classical)),
        ResolvedBackend::Statevector
            if circuit.num_qubits < crate::circuit::fusion::MIN_QUBITS_FOR_FUSION =>
        {
            dim.checked_mul(32)
                .and_then(|state_and_output| state_and_output.checked_add(classical))
        }
        _ => None,
    };
    match bytes {
        Some(bytes) => MemoryEstimate {
            bytes: Some(bytes),
            kind: MemoryEstimateKind::UpperBound,
        },
        None => unknown,
    }
}

pub(super) fn inspect<S>(
    request: &Simulate<'_, S>,
    query: Query<'_>,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    let req = request.route_request(limits);
    match query {
        Query::Run => project_run(decide_run(req)?, req),
        Query::Shots(count) | Query::Counts(count) => project_shots(
            decide_shots_request(req, count, "shot sampling")?,
            query,
            req,
        ),
        Query::Marginals => {
            if should_run_prepass_upfront(req)
                && let Some(clustered) = try_prepass_marginals(req)
            {
                return Ok(clustered_plan(
                    req.kind,
                    &clustered,
                    req.noise_model.is_some(),
                ));
            }
            let decision = decide_marginals_request(req)?;
            if !should_run_prepass_upfront(req)
                && is_prepass_target_marginal_decision(&decision, req)
                && let Some(clustered) = try_prepass_marginals(req)
            {
                return Ok(clustered_plan(req.kind, &clustered, false));
            }
            project_marginals(decision, req)
        }
        Query::Expectation(observables) => {
            if should_run_prepass_upfront(req)
                && let Some(prepass) = try_prepass_expectations(req, observables, false)
            {
                return project_prepass_expectation(req, prepass);
            }
            let decision = decide_expectation_request(
                req,
                || std::borrow::Cow::Borrowed(observables),
                observables.len(),
                false,
                "expectation values",
            )?;
            if !should_run_prepass_upfront(req)
                && is_prepass_target_expectation_decision(&decision, req)
                && let Some(prepass) = try_prepass_expectations(req, observables, false)
            {
                return project_prepass_expectation(req, prepass);
            }
            project_expectation(decision, query, req)
        }
        Query::Observable(observable) => {
            let obs_vecs = observable_vecs(observable);
            if should_run_prepass_upfront(req)
                && let Some(prepass) = try_prepass_expectations(req, &obs_vecs, true)
            {
                return project_prepass_observable(req, prepass, observable);
            }
            let decision = decide_expectation_request(
                req,
                || std::borrow::Cow::Owned(obs_vecs.clone()),
                observable.terms().len(),
                true,
                "observable expectation",
            )?;
            if !should_run_prepass_upfront(req)
                && is_prepass_target_expectation_decision(&decision, req)
                && let Some(prepass) = try_prepass_expectations(req, &obs_vecs, true)
            {
                return project_prepass_observable(req, prepass, observable);
            }
            project_expectation(decision, query, req)
        }
        Query::ExpectationSampled {
            observables,
            trajectories,
        } => project_expectation_sampled(
            decide_sampled_expectation_request(req, observables.len(), trajectories)?,
            req,
        ),
        Query::StateVector | Query::ReducedDensityMatrix(_) | Query::Entropy(_) => {
            let diagnostic = match query {
                Query::StateVector => Diagnostic::StateVector,
                Query::ReducedDensityMatrix(_) => Diagnostic::ReducedDensityMatrix,
                Query::Entropy(_) => Diagnostic::Entropy,
                _ => unreachable!(),
            };
            if let Query::ReducedDensityMatrix(qubits) = query
                && should_run_prepass_upfront(req)
                && let Some(comp) = try_prepass_rdm(req, qubits)
            {
                let comp_req = RouteRequest {
                    circuit: &comp.circuit,
                    noise_model: comp.noise.as_ref(),
                    ..req
                };
                return project_diagnostic(
                    decide_diagnostic_request(comp_req, diagnostic)?,
                    Query::ReducedDensityMatrix(&comp.mapped_qubits),
                    diagnostic,
                    comp_req,
                );
            }
            let decision = decide_diagnostic_request(req, diagnostic)?;
            if let Query::ReducedDensityMatrix(qubits) = query
                && !should_run_prepass_upfront(req)
                && is_prepass_target_diagnostic_decision(&decision, req)
                && let Some(comp) = try_prepass_rdm(req, qubits)
            {
                let comp_req = RouteRequest {
                    circuit: &comp.circuit,
                    noise_model: comp.noise.as_ref(),
                    ..req
                };
                return project_diagnostic(
                    decide_diagnostic_request(comp_req, diagnostic)?,
                    Query::ReducedDensityMatrix(&comp.mapped_qubits),
                    diagnostic,
                    comp_req,
                );
            }
            project_diagnostic(decision, query, diagnostic, req)
        }
        Query::Gradient {
            hamiltonian,
            parameters,
        } => {
            validate_adjoint_gradient_request(req)?;
            #[cfg(feature = "distributed")]
            if let Some(target) = req.kind.distributed_target() {
                return Ok(backend_plan(
                    &BackendPlan::Distributed(target),
                    req.kind,
                    req.circuit,
                    limits,
                    RouteRule::ExplicitBackend,
                ));
            }
            let has_initial_state = req.initial_state.is_some();
            let initial_real = match req.initial_state {
                Some(StartState::Amplitudes(amps)) => {
                    crate::engines::adjoint_gradient::initial_state_is_real(Some(amps))
                }
                _ => true,
            };
            let subspace = !has_initial_state
                && crate::engines::subspace::can_run_subspace_adjoint(
                    req.circuit,
                    hamiltonian.terms(),
                    parameters,
                    limits,
                );
            let tapered_grad = if !has_initial_state && !subspace {
                crate::engines::adjoint_gradient::try_taper_adjoint(
                    req.circuit,
                    hamiltonian.terms(),
                    parameters,
                    limits,
                )
            } else {
                None
            };
            let (eff_circuit, eff_ham) = match &tapered_grad {
                Some(t) => (&t.circuit, t.hamiltonian.as_slice()),
                None => (req.circuit, hamiltonian.terms()),
            };
            let n = eff_circuit.num_qubits;
            let real = !subspace
                && initial_real
                && gradient::adjoint_is_real_eligible(eff_circuit, eff_ham);
            let rule = if req.kind.is_auto() {
                RouteRule::Default
            } else {
                RouteRule::ExplicitBackend
            };
            let resolved = if real {
                ResolvedBackend::RealStatevector
            } else {
                ResolvedBackend::Statevector
            };

            #[cfg(feature = "gpu")]
            if let BackendKind::StatevectorGpu { context } | BackendKind::AutoGpu { context } =
                req.kind
                && n >= crate::gpu::min_qubits()
            {
                let soft = matches!(req.kind, BackendKind::AutoGpu { .. });
                let gpu_real =
                    initial_real && gradient::adjoint_is_real_eligible(eff_circuit, eff_ham);
                let gpu_resolved = if gpu_real {
                    ResolvedBackend::RealStatevector
                } else {
                    ResolvedBackend::Statevector
                };
                let needed = gradient::adjoint_gpu_required_bytes(n, gpu_real);
                if soft {
                    let fits = match (needed, context.vram_available()) {
                        (Some(bytes), Ok(free)) => bytes <= free,
                        _ => false,
                    };
                    if fits {
                        let mut p = Plan::new(gpu_resolved, rule);
                        p.placement = Placement::Device;
                        return Ok(p);
                    }
                } else {
                    let mut p = Plan::new(gpu_resolved, rule);
                    p.placement = Placement::Device;
                    p.would_fail = context
                        .require_device_bytes(
                            if gpu_real {
                                "real-statevector-gpu"
                            } else {
                                "statevector-gpu"
                            },
                            format!("the {n}-qubit adjoint state pair on the device"),
                            needed,
                        )
                        .err();
                    return Ok(p);
                }
            }

            let mut p = Plan::new(resolved, rule);
            if n > limits.statevector_qubits.value && !subspace {
                p.would_fail = Some(crate::limits::resource_limit_error(
                    "Statevector",
                    "adjoint gradients, which hold two statevectors,",
                    crate::error::ResourceKind::Qubits,
                    n as u128,
                    limits.statevector_qubits.value as u128,
                    crate::limits::LimitKnob::StatevectorQubits,
                    limits.statevector_qubits.source,
                ));
            }
            Ok(p)
        }
        Query::GradientShift {
            hamiltonian,
            parameters,
        } => inspect_shift(request, hamiltonian.terms(), parameters, limits),
        Query::ClassicalShadows {
            ensemble,
            num_snapshots,
        } => {
            let decision = decide_shadow_request(req, ensemble, num_snapshots)?;
            let mut p = Plan::new(decision.resolved(), decision.rule());
            p.placement = decision.placement();
            p.exactness = PlannedExactness::Estimated {
                samples: num_snapshots,
            };
            let (bytes, kind) =
                shadow::shadow_memory_estimate(&decision, req.circuit.num_qubits, num_snapshots);
            p.peak_memory = MemoryEstimate { bytes, kind };
            Ok(p)
        }
    }
}

fn project_prepass_expectation(req: RouteRequest<'_>, prepass: PrepassExpectation) -> Result<Plan> {
    match prepass {
        PrepassExpectation::Single(comp) => {
            let Some((comp_c, comp_n)) = comp.subcircuit else {
                return Ok(constant_expectation_plan(
                    req.kind,
                    req.noise_model.is_some(),
                ));
            };
            let mapped_obs: Vec<Vec<PauliTerm>> =
                comp.observables.iter().map(|(_, ts)| ts.clone()).collect();
            let comp_req = RouteRequest {
                circuit: &comp_c,
                noise_model: comp_n.as_ref(),
                ..req
            };
            let decision = if compacted_uses_direct_statevector(comp_req) {
                ExpectationDecision::Standard(ExpectationRoute::Statevector)
            } else {
                decide_expectation_request(
                    comp_req,
                    || std::borrow::Cow::Borrowed(&mapped_obs),
                    mapped_obs.len(),
                    false,
                    "expectation values",
                )?
            };
            project_expectation(decision, Query::Expectation(&mapped_obs), comp_req)
        }
        PrepassExpectation::Clustered(clustered) => Ok(clustered_plan(
            req.kind,
            &clustered,
            req.noise_model.is_some(),
        )),
    }
}

fn project_prepass_observable(
    req: RouteRequest<'_>,
    prepass: PrepassExpectation,
    observable: &PauliObservable,
) -> Result<Plan> {
    match prepass {
        PrepassExpectation::Single(comp) => {
            let Some((comp_c, comp_n)) = comp.subcircuit else {
                return Ok(constant_expectation_plan(
                    req.kind,
                    req.noise_model.is_some(),
                ));
            };
            let comp_terms: Vec<(f64, Vec<PauliTerm>)> = observable
                .terms()
                .iter()
                .zip(comp.observables)
                .map(|((c, _), (scale, ts))| (c * scale, ts))
                .collect();
            let comp_obs = PauliObservable::from_terms(comp_terms)?;
            let comp_req = RouteRequest {
                circuit: &comp_c,
                noise_model: comp_n.as_ref(),
                ..req
            };
            let decision = if compacted_uses_direct_statevector(comp_req) {
                ExpectationDecision::GroupedStatevector
            } else {
                decide_expectation_request(
                    comp_req,
                    || std::borrow::Cow::Owned(observable_vecs(&comp_obs)),
                    comp_obs.terms().len(),
                    true,
                    "observable expectation",
                )?
            };
            project_expectation(decision, Query::Observable(&comp_obs), comp_req)
        }
        PrepassExpectation::Clustered(clustered) => Ok(clustered_plan(
            req.kind,
            &clustered,
            req.noise_model.is_some(),
        )),
    }
}

fn mpo_noisy_plan(max_bond_dim: usize, query: Query<'_>, req: RouteRequest<'_>) -> Plan {
    let backend = BackendPlan::Mpo { max_bond_dim };
    let mut p = backend_plan(
        &backend,
        req.kind,
        req.circuit,
        req.limits,
        RouteRule::ExplicitBackend,
    );
    if !req.circuit.has_terminal_measurements_under_reset_channel() {
        p.would_fail = Some(PrismError::IncompatibleBackend {
            backend: "Mpo".into(),
            reason: "MPO mixed-state evolution holds every branch at once; move \
                     measurements to the end of the circuit without classical conditionals"
                .into(),
        });
    } else if let Err(err) = dispatch::validate_mpo_circuit(req.circuit) {
        p.would_fail = Some(err);
    } else if let Query::ReducedDensityMatrix(qubits) = query {
        p.would_fail = check_diagnostic_width(
            "mpo",
            Diagnostic::ReducedDensityMatrix,
            qubits.len(),
            req.limits,
        )
        .err();
    } else if matches!(query, Query::Run) {
        p.would_fail =
            crate::backend::dense_probability_len("mpo", req.circuit.num_qubits, req.limits).err();
    }
    p
}

fn tn_bp_noisy_plan(max_bond_dim: usize, req: RouteRequest<'_>) -> Plan {
    let backend = BackendPlan::TensorNetworkBp { max_bond_dim };
    let mut p = backend_plan(
        &backend,
        req.kind,
        req.circuit,
        req.limits,
        RouteRule::ExplicitBackend,
    );
    if !req.circuit.has_terminal_measurements_under_reset_channel() {
        p.would_fail = Some(PrismError::IncompatibleBackend {
            backend: "TensorNetworkBp".into(),
            reason: "mixed-state TensorNetworkBp evolution holds every branch at once; move \
                     measurements to the end of the circuit without classical conditionals"
                .into(),
        });
    } else if let Err(err) = dispatch::validate_tn_bp_noisy_circuit(req.circuit) {
        p.would_fail = Some(err);
    }
    p
}

fn project_run(decision: RunDecision, req: RouteRequest<'_>) -> Result<Plan> {
    let n = req.circuit.num_qubits;
    match decision {
        RunDecision::NoisyMpo { max_bond_dim } => Ok(mpo_noisy_plan(max_bond_dim, Query::Run, req)),
        RunDecision::ExactMixture => Ok(backend_plan(
            &plan_for_family(req.kind, Family::DensityMatrix, n, req.limits),
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::ExactMixture,
        )),
        RunDecision::InitialState(backend) => Ok(backend_plan(
            &backend,
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::StartState,
        )),
        RunDecision::Standard => {
            inspect_probability(req.kind, req.circuit, req.limits, true, false)
        }
    }
}

fn project_noisy_route(route: NoisyRoute, req: RouteRequest<'_>) -> Plan {
    let n = req.circuit.num_qubits;
    match route {
        NoisyRoute::Mixture => {
            let mut p = backend_plan(
                &plan_for_family(req.kind, Family::DensityMatrix, n, req.limits),
                req.kind,
                req.circuit,
                req.limits,
                RouteRule::ExactMixture,
            );
            if p.would_fail.is_none() {
                p.would_fail =
                    crate::backend::statevector_probability_len("density_matrix", n, req.limits)
                        .err();
            }
            p
        }
        NoisyRoute::Compiled(deferred) => {
            let mut p = Plan::new(
                ResolvedBackend::CompiledStabilizer,
                RouteRule::CompiledCliffordSampler,
            );
            let frame = match deferred.as_deref() {
                Some(deferred) => {
                    deferred.guarded.is_empty() && noise::use_frame_sampler(&deferred.circuit)
                }
                None => noise::use_frame_sampler(req.circuit),
            };
            p.engine = Some(if frame {
                Engine::FrameSampler
            } else {
                Engine::NoisyCompiledSampler
            });
            p
        }
        NoisyRoute::Trajectory(backend) => backend_plan(
            &backend,
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::PerShot,
        ),
    }
}

fn project_shots(decision: ShotDecision, query: Query<'_>, req: RouteRequest<'_>) -> Result<Plan> {
    let n = req.circuit.num_qubits;
    match decision {
        ShotDecision::NoisyMpo { max_bond_dim } => Ok(mpo_noisy_plan(max_bond_dim, query, req)),
        #[cfg(feature = "distributed")]
        ShotDecision::NoisyDistributed => {
            let model = req.noise_model.expect("NoisyDistributed requires noise");
            let route = decide_noisy(req.kind, req.circuit, model, req.limits)?;
            Ok(project_noisy_route(route, req))
        }
        ShotDecision::Noisy(route) => Ok(project_noisy_route(route, req)),
        ShotDecision::InitialState(backend) => {
            let mut p = backend_plan(
                &backend,
                req.kind,
                req.circuit,
                req.limits,
                RouteRule::StartState,
            );
            if req.circuit.has_terminal_measurements_only()
                && !req.circuit.has_resets()
                && p.would_fail.is_none()
                && backend.resolved() == ResolvedBackend::DensityMatrix
            {
                p.would_fail =
                    crate::backend::statevector_probability_len("density_matrix", n, req.limits)
                        .err();
            }
            Ok(p)
        }
        #[cfg(feature = "distributed")]
        ShotDecision::Distributed(backend) => Ok(backend_plan(
            &backend,
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::ExplicitBackend,
        )),
        ShotDecision::Standard { folded, route, .. } => {
            let circuit = folded.as_ref().unwrap_or(req.circuit);
            match route {
                ShotRoute::Compiled(_) => {
                    let mut p = Plan::new(
                        ResolvedBackend::CompiledStabilizer,
                        RouteRule::CompiledCliffordSampler,
                    );
                    p.engine = Some(Engine::CompiledSampler);
                    Ok(p)
                }
                ShotRoute::Guarded(_) => {
                    let mut p = Plan::new(
                        ResolvedBackend::CompiledStabilizer,
                        RouteRule::CompiledCliffordSampler,
                    );
                    p.engine = Some(Engine::NoisyCompiledSampler);
                    Ok(p)
                }
                ShotRoute::TeleportedCompiled(_) => {
                    let mut p = Plan::new(
                        ResolvedBackend::CompiledStabilizer,
                        RouteRule::ZxPhaseTeleport,
                    );
                    p.engine = Some(Engine::CompiledSampler);
                    Ok(p)
                }
                ShotRoute::TeleportedRegister(rewritten) => Ok(stabilizer_rank_shot_plan(
                    &rewritten,
                    RouteRule::ZxPhaseTeleport,
                    req.limits,
                )),
                ShotRoute::OrbitQuotient(_, _) => Ok(Plan::new(
                    ResolvedBackend::OrbitQuotient,
                    RouteRule::OrbitSymmetry,
                )),
                ShotRoute::Subspace(_, _) => Ok(Plan::new(
                    ResolvedBackend::Statevector,
                    RouteRule::TerminalStatevector,
                )),
                ShotRoute::StabilizerRank => Ok(stabilizer_rank_shot_plan(
                    circuit,
                    RouteRule::CliffordRegister,
                    req.limits,
                )),
                ShotRoute::TerminalStatevector(_) => Ok(backend_plan(
                    &plan_for_family(req.kind, Family::Statevector, n, req.limits),
                    req.kind,
                    circuit,
                    req.limits,
                    RouteRule::TerminalStatevector,
                )),
                ShotRoute::Native(backend, _) => Ok(backend_plan(
                    &backend,
                    req.kind,
                    circuit,
                    req.limits,
                    RouteRule::NativeSampling,
                )),
                ShotRoute::TerminalProbabilities(terminal) => {
                    let mut p =
                        inspect_probability(req.kind, &terminal.circuit, req.limits, true, false)?;
                    if p.would_fail.is_none() {
                        p.would_fail = check_probability_width(
                            &p,
                            terminal.circuit.num_qubits,
                            req.limits,
                            false,
                        )
                        .err();
                    }
                    let fallback = inspect_per_shot_plan(req.kind, circuit, req.limits)?;
                    p.fallbacks.push(PlanFallback {
                        backend: fallback.backend,
                        rule: RouteRule::PerShot,
                        exactness: fallback.exactness,
                        placement: fallback.placement,
                        would_fail: fallback.would_fail,
                    });
                    Ok(p)
                }
                ShotRoute::PerShot => inspect_per_shot_plan(req.kind, circuit, req.limits),
            }
        }
    }
}

fn project_marginals(decision: MarginalDecision, req: RouteRequest<'_>) -> Result<Plan> {
    let n = req.circuit.num_qubits;
    match decision {
        MarginalDecision::PauliPath { epsilon, max_terms } => {
            let mut plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::ExplicitBackend);
            if (SpdTruncation::Threshold { epsilon, max_terms }).can_discard() {
                plan.exactness = PlannedExactness::Approximate {
                    bound_reported: false,
                };
            }
            if let Err(err) = unified_pauli::validate_pauli_circuit(req.circuit, "PauliPath", true)
            {
                plan.would_fail = Some(err);
            } else if let Some(model) = req.noise_model
                && let Err(err) = unified_pauli::validate_pauli_path_noise(model, "PauliPath")
            {
                plan.would_fail = Some(err);
            }
            Ok(plan)
        }
        MarginalDecision::NoisyMpo { max_bond_dim } => {
            Ok(mpo_noisy_plan(max_bond_dim, Query::Marginals, req))
        }
        MarginalDecision::NoisyTensorNetworkBp { max_bond_dim } => {
            Ok(tn_bp_noisy_plan(max_bond_dim, req))
        }
        MarginalDecision::ExactMixture => {
            let mut p = backend_plan(
                &plan_for_family(req.kind, Family::DensityMatrix, n, req.limits),
                req.kind,
                req.circuit,
                req.limits,
                RouteRule::ExactMixture,
            );
            if p.would_fail.is_none() {
                p.would_fail =
                    crate::backend::statevector_probability_len("density_matrix", n, req.limits)
                        .err();
            }
            Ok(p)
        }
        MarginalDecision::InitialState(backend) => Ok(backend_plan(
            &backend,
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::StartState,
        )),
        MarginalDecision::Standard(route) => {
            inspect_marginal(route, req.kind, req.circuit, req.limits)
        }
    }
}

fn project_expectation(
    decision: ExpectationDecision,
    query: Query<'_>,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    let n = req.circuit.num_qubits;
    match decision {
        ExpectationDecision::PauliPath { epsilon, max_terms } => {
            let mut plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::ExplicitBackend);
            if (SpdTruncation::Threshold { epsilon, max_terms }).can_discard() {
                plan.exactness = PlannedExactness::Approximate {
                    bound_reported: false,
                };
            }
            if let Err(err) = unified_pauli::validate_pauli_circuit(req.circuit, "PauliPath", true)
            {
                plan.would_fail = Some(err);
            } else if let Some(model) = req.noise_model
                && let Err(err) = unified_pauli::validate_pauli_path_noise(model, "PauliPath")
            {
                plan.would_fail = Some(err);
            }
            Ok(plan)
        }
        ExpectationDecision::NoisyMpo { max_bond_dim } => {
            Ok(mpo_noisy_plan(max_bond_dim, query, req))
        }
        ExpectationDecision::NoisyTensorNetworkBp { max_bond_dim } => {
            Ok(tn_bp_noisy_plan(max_bond_dim, req))
        }
        ExpectationDecision::ResetChannelMixture => {
            let rule = if req.noise_model.is_some() {
                RouteRule::ExactMixture
            } else if req.initial_state.is_some() {
                RouteRule::StartState
            } else {
                RouteRule::ExplicitBackend
            };
            Ok(backend_plan(
                &plan_for_family(req.kind, Family::DensityMatrix, n, req.limits),
                req.kind,
                req.circuit,
                req.limits,
                rule,
            ))
        }
        ExpectationDecision::AutoNoisyPauliPath => {
            let mut plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::NoisyPauliPath);
            plan.exactness = PlannedExactness::Approximate {
                bound_reported: false,
            };
            Ok(plan)
        }
        ExpectationDecision::ExactMixture => Ok(backend_plan(
            &plan_for_family(req.kind, Family::DensityMatrix, n, req.limits),
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::ExactMixture,
        )),
        ExpectationDecision::InitialState(backend) => Ok(backend_plan(
            &backend,
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::StartState,
        )),
        ExpectationDecision::GroupedStatevector => Ok(backend_plan(
            &plan_for_family(req.kind, Family::Statevector, n, req.limits),
            req.kind,
            req.circuit,
            req.limits,
            if req.kind.is_auto() {
                RouteRule::Default
            } else {
                RouteRule::ExplicitBackend
            },
        )),
        ExpectationDecision::Standard(route) => {
            inspect_expectation(route, req.kind, req.circuit, req.limits)
        }
    }
}

fn project_expectation_sampled(
    decision: SampledExpectationDecision<'_>,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    match decision {
        SampledExpectationDecision::AutoPauliPath {
            noise_model,
            trajectories,
        } => {
            let mut pauli_plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::NoisyPauliPath);
            pauli_plan.exactness = PlannedExactness::Approximate {
                bound_reported: false,
            };
            if let Ok(backend) =
                decide_noisy_program(req.kind, req.circuit, noise_model, req.limits)
            {
                let fallback = backend_plan(
                    &backend,
                    req.kind,
                    req.circuit,
                    req.limits,
                    RouteRule::PerShot,
                );
                pauli_plan.fallbacks.push(PlanFallback {
                    backend: fallback.backend,
                    rule: RouteRule::PerShot,
                    exactness: PlannedExactness::Estimated {
                        samples: trajectories,
                    },
                    placement: fallback.placement,
                    would_fail: fallback.would_fail,
                });
            }
            Ok(pauli_plan)
        }
        SampledExpectationDecision::Trajectory {
            plan: backend,
            trajectories,
            ..
        } => {
            let mut plan = backend_plan(
                &backend,
                req.kind,
                req.circuit,
                req.limits,
                RouteRule::PerShot,
            );
            plan.exactness = PlannedExactness::Estimated {
                samples: trajectories,
            };
            Ok(plan)
        }
    }
}

fn project_diagnostic(
    decision: DiagnosticDecision,
    query: Query<'_>,
    diagnostic: Diagnostic,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    let n = req.circuit.num_qubits;
    match decision {
        DiagnosticDecision::NoisyMpo { max_bond_dim } => {
            Ok(mpo_noisy_plan(max_bond_dim, query, req))
        }
        DiagnosticDecision::ExactMixture => {
            let backend = plan_for_family(req.kind, Family::DensityMatrix, n, req.limits);
            if let Query::ReducedDensityMatrix(qubits) = query {
                check_diagnostic_width(
                    "density_matrix",
                    Diagnostic::ReducedDensityMatrix,
                    qubits.len(),
                    req.limits,
                )?;
            }
            let mut plan = backend_plan(
                &backend,
                req.kind,
                req.circuit,
                req.limits,
                RouteRule::ExactMixture,
            );
            check_diagnostic_plan_caps(&mut plan, &backend, query, n, req.limits);
            Ok(plan)
        }
        DiagnosticDecision::Backend(backend, rule) => {
            if req.initial_state.is_some() {
                let width = match query {
                    Query::StateVector => n,
                    Query::ReducedDensityMatrix(q) | Query::Entropy(q) => q.len(),
                    _ => unreachable!(),
                };
                check_diagnostic_width("plan", diagnostic, width, req.limits)?;
            }
            let mut plan = backend_plan(&backend, req.kind, req.circuit, req.limits, rule);
            if !plan_answers(&backend, diagnostic) {
                plan.would_fail = Some(PrismError::BackendUnsupported {
                    backend: format!("{:?}", plan.backend),
                    operation: diagnostic.terminal().into(),
                });
            }
            check_diagnostic_plan_caps(&mut plan, &backend, query, n, req.limits);
            Ok(plan)
        }
    }
}

fn check_diagnostic_plan_caps(
    p: &mut Plan,
    backend: &BackendPlan,
    query: Query<'_>,
    n: usize,
    limits: &ResolvedLimits,
) {
    match query {
        Query::StateVector if n > limits.export_cap() => {
            p.would_fail = Some(crate::backend::schmidt::export_cap_exceeded(
                "plan",
                "a dense statevector".into(),
                n,
                limits,
            ));
        }
        Query::ReducedDensityMatrix(q) => {
            if let Err(error) =
                crate::backend::reduced_density::reduced_density_side("plan", q.len(), limits)
            {
                p.would_fail = Some(error);
            }
        }
        Query::Entropy(q) if p.would_fail.is_none() => {
            #[cfg(feature = "distributed")]
            let handled_distributed = if let BackendPlan::Distributed(target) = backend {
                let side = q.len().min(n.saturating_sub(q.len()));
                if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                    "distributed_statevector",
                    "Schmidt values",
                    side,
                    limits,
                ) {
                    p.would_fail = Some(error);
                } else {
                    let rank_bits = target.context.size().trailing_zeros() as usize;
                    let local_qubits = n.saturating_sub(rank_bits);
                    if side > local_qubits
                        && let Err(error) = crate::backend::dense_statevector_len(
                            "distributed_statevector",
                            "statevector export",
                            n,
                            limits,
                        )
                    {
                        p.would_fail = Some(error);
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "distributed"))]
            let handled_distributed = {
                let _ = backend;
                false
            };
            if !handled_distributed {
                if p.backend == ResolvedBackend::Statevector {
                    if p.placement == Placement::Device {
                        let side = q.len().min(n.saturating_sub(q.len()));
                        if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                            "statevector",
                            "Schmidt values across a cut",
                            side,
                            limits,
                        ) {
                            p.would_fail = Some(error);
                        }
                    } else if let Err(error) =
                        crate::backend::schmidt::check_dense_schmidt_width("statevector", n, limits)
                    {
                        p.would_fail = Some(error);
                    }
                } else if matches!(
                    p.backend,
                    ResolvedBackend::Sparse | ResolvedBackend::TensorNetwork
                ) {
                    let side = q.len().min(n.saturating_sub(q.len()));
                    if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                        "plan",
                        "Schmidt values",
                        side,
                        limits,
                    ) {
                        p.would_fail = Some(error);
                    }
                }
            }
        }
        _ => {}
    }
}

fn inspect_per_shot_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    let temporal = has_temporal_clifford_opportunity(kind, circuit, limits);
    let rewritten = if temporal {
        None
    } else {
        parity_rewrite(kind, circuit)
    };
    let target = rewritten.as_ref().unwrap_or(circuit);
    let mut p = inspect_probability(kind, target, limits, false, false)?;
    if !temporal
        && p.backend == ResolvedBackend::FactoredStabilizer
        && analyze_independence(target).0.is_some()
    {
        p.backend = ResolvedBackend::Decomposed;
    }
    p.rule = RouteRule::PerShot;
    Ok(p)
}

fn inspect_probability(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
    want_probabilities: bool,
    require_probabilities: bool,
) -> Result<Plan> {
    validate_explicit_backend(kind, circuit, limits)?;
    #[cfg(feature = "distributed")]
    if kind.distributed_target().is_some() {
        return Ok(execution_plan(
            &resolve(kind, circuit, false, limits),
            kind,
            circuit,
            limits,
        ));
    }
    Ok(match plan_probability_route(kind, circuit, limits) {
        ProbabilityRoute::FactoredStabilizer => Plan::new(
            ResolvedBackend::FactoredStabilizer,
            backend_rule(kind, circuit, &BackendPlan::FactoredStabilizer),
        ),
        ProbabilityRoute::Decomposed(components) => {
            let mut plan = Plan::new(ResolvedBackend::Decomposed, RouteRule::IndependentBlocks);
            let mut all_device = true;
            for (block, _, _) in circuit.partition_subcircuits(&components) {
                let mut child = inspect_probability(
                    kind,
                    &block,
                    limits,
                    want_probabilities,
                    require_probabilities,
                )?;
                if want_probabilities
                    && circuit.num_qubits < usize::BITS as usize
                    && child.would_fail.is_none()
                {
                    child.would_fail = if require_probabilities {
                        check_marginal_probability_width(&child, block.num_qubits, limits).err()
                    } else {
                        check_probability_width(&child, block.num_qubits, limits, false).err()
                    };
                }
                all_device &= child.placement == Placement::Device;
                if child.exactness != PlannedExactness::Exact {
                    plan.exactness = child.exactness;
                }
                if plan.would_fail.is_none() {
                    plan.would_fail = child.would_fail;
                }
                plan.fallbacks.extend(child.fallbacks);
            }
            if all_device {
                plan.placement = Placement::Device;
            }
            plan
        }
        ProbabilityRoute::TemporalClifford {
            has_partial_independence,
        } => {
            let mut p = execution_plan(
                &resolve(kind, circuit, has_partial_independence, limits),
                kind,
                circuit,
                limits,
            );
            if plan_temporal_clifford(kind, circuit, limits).is_some() {
                p = backend_plan(
                    &plan_for_family(kind, Family::Statevector, circuit.num_qubits, limits),
                    kind,
                    circuit,
                    limits,
                    RouteRule::TemporalCliffordPrefix,
                );
            }
            p
        }
        ProbabilityRoute::Direct {
            has_partial_independence,
        } => execution_plan(
            &resolve(kind, circuit, has_partial_independence, limits),
            kind,
            circuit,
            limits,
        ),
    })
}

fn execution_plan(
    route: &ExecutionPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Plan {
    match route {
        ExecutionPlan::Backend(backend) => backend_plan(
            backend,
            kind,
            circuit,
            limits,
            backend_rule(kind, circuit, backend),
        ),
        ExecutionPlan::StabilizerRank => {
            let mut p = Plan::new(ResolvedBackend::StabilizerRank, RouteRule::ExplicitBackend);
            p.would_fail = stabilizer_rank::validate_probability_circuit(circuit).err();
            p
        }
        ExecutionPlan::StochasticPauli { num_samples } => {
            let mut p = Plan::new(ResolvedBackend::StochasticPauli, RouteRule::ExplicitBackend);
            p.exactness = PlannedExactness::Estimated {
                samples: *num_samples,
            };
            p.would_fail = Some(PrismError::IncompatibleBackend {
                backend: "StochasticPauli".into(),
                reason: "use marginals or expectation values".into(),
            });
            p
        }
        ExecutionPlan::DeterministicPauli { truncation } => {
            let mut p = pauli_plan(*truncation, RouteRule::ExplicitBackend);
            p.would_fail = Some(PrismError::IncompatibleBackend {
                backend: "DeterministicPauli".into(),
                reason: "use marginals or expectation values".into(),
            });
            p
        }
        ExecutionPlan::PauliPath => {
            let mut p = Plan::new(ResolvedBackend::PauliPath, RouteRule::ExplicitBackend);
            p.would_fail = Some(reject_pauli_path("a single run"));
            p
        }
    }
}

fn backend_plan(
    backend: &BackendPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
    rule: RouteRule,
) -> Plan {
    let mut p = Plan::new(backend.resolved(), rule);
    if backend.is_gpu() {
        p.placement = Placement::Device;
    }
    p.exactness = backend_planned_exactness(backend, kind, circuit, limits);
    use crate::limits::LimitKnob;
    let allocation = match backend {
        BackendPlan::Statevector { .. } if !backend.is_gpu() => {
            Some((limits.statevector_qubits, LimitKnob::StatevectorQubits))
        }
        BackendPlan::RealStatevector { .. } if !backend.is_gpu() => {
            let mut cap = limits.statevector_qubits;
            cap.value = cap.value.saturating_add(1);
            Some((cap, LimitKnob::StatevectorQubits))
        }
        BackendPlan::DensityMatrix { .. } if !backend.is_gpu() => {
            Some((limits.density_matrix_qubits, LimitKnob::DensityMatrixQubits))
        }
        _ => None,
    };
    if let Some((cap, knob)) = allocation {
        p.would_fail = crate::backend::check_state_allocation(
            &format!("{:?}", backend.resolved()),
            circuit.num_qubits,
            cap,
            knob,
        )
        .err();
    }
    if matches!(backend, BackendPlan::Sparse) {
        p.would_fail = crate::backend::sparse::check_index_width(circuit.num_qubits).err();
    }
    #[cfg(feature = "distributed")]
    if let BackendPlan::Distributed(target) = backend {
        let size = target.context.size();
        if !size.is_power_of_two() {
            p.would_fail = Some(PrismError::BackendUnsupported {
                backend: "distributed_statevector".into(),
                operation: format!("rank count {size} is not a power of two"),
            });
        } else {
            let rank_bits = size.trailing_zeros() as usize;
            let min_local = crate::distributed::min_local_qubits();
            if size > 1 && circuit.num_qubits < rank_bits + min_local {
                p.would_fail = Some(PrismError::BackendUnsupported {
                    backend: "distributed_statevector".into(),
                    operation: format!(
                        "{} qubits across {size} ranks leaves fewer than \
                         {min_local} local qubits per rank",
                        circuit.num_qubits
                    ),
                });
            } else {
                let local_qubits = circuit.num_qubits.saturating_sub(rank_bits);
                p.would_fail = crate::backend::check_state_allocation(
                    "distributed_statevector",
                    local_qubits,
                    limits.statevector_qubits,
                    LimitKnob::StatevectorQubits,
                )
                .err();
                #[cfg(feature = "gpu")]
                if let Some(gpu) = target.gpu.as_ref() {
                    p.placement = Placement::Device;
                    if p.would_fail.is_none() {
                        let needed = (local_qubits < usize::BITS as usize - 4).then(|| {
                            (1usize << local_qubits) * crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE
                        });
                        p.would_fail = gpu
                            .require_device_bytes(
                                "distributed_statevector",
                                format!("the {local_qubits}-qubit shard on the device"),
                                needed,
                            )
                            .err();
                    }
                }
            }
        }
    }
    #[cfg(feature = "gpu")]
    if matches!(
        backend,
        BackendPlan::Statevector {
            accel: dispatch::Accel::Gpu { soft: true, .. }
        } | BackendPlan::RealStatevector {
            accel: dispatch::Accel::Gpu { soft: true, .. }
        } | BackendPlan::Stabilizer {
            accel: dispatch::Accel::Gpu { soft: true, .. },
            ..
        } | BackendPlan::DensityMatrix {
            accel: dispatch::Accel::Gpu { soft: true, .. }
        }
    ) {
        let fallback_would_fail = if matches!(backend, BackendPlan::RealStatevector { .. }) {
            let mut cap = limits.statevector_qubits;
            cap.value = cap.value.saturating_add(1);
            crate::backend::check_state_allocation(
                "RealStatevector",
                circuit.num_qubits,
                cap,
                LimitKnob::StatevectorQubits,
            )
            .err()
        } else {
            None
        };
        p.fallbacks.push(PlanFallback {
            backend: p.backend,
            rule: RouteRule::DeviceInitializationFallback,
            exactness: p.exactness,
            placement: Placement::Host,
            would_fail: fallback_would_fail,
        });
    }
    p
}

fn stabilizer_rank_shot_plan(circuit: &Circuit, rule: RouteRule, limits: &ResolvedLimits) -> Plan {
    let mut p = Plan::new(ResolvedBackend::StabilizerRank, rule);
    if let Err(err) = stabilizer_rank::validate_shots_circuit(circuit) {
        p.would_fail = Some(err);
    } else {
        p.units_per_shot = stabilizer_rank::register_units_per_shot(circuit);
        if p.units_per_shot.is_none() && stabilizer_rank::would_use_fastnorm(circuit, limits) {
            p.exactness = PlannedExactness::Approximate {
                bound_reported: false,
            };
        }
    }
    p
}

fn stochastic_pauli_plan(circuit: &Circuit, samples: usize, rule: RouteRule) -> Plan {
    let mut p = Plan::new(ResolvedBackend::StochasticPauli, rule);
    p.exactness = PlannedExactness::Estimated { samples };
    p.would_fail = unified_pauli::validate_pauli_circuit(circuit, "StochasticPauli", false).err();
    p
}

fn deterministic_pauli_plan(circuit: &Circuit, truncation: SpdTruncation, rule: RouteRule) -> Plan {
    let mut p = pauli_plan(truncation, rule);
    p.would_fail = unified_pauli::validate_pauli_circuit(circuit, "DeterministicPauli", true).err();
    p
}

fn pauli_plan(truncation: SpdTruncation, rule: RouteRule) -> Plan {
    let mut p = Plan::new(ResolvedBackend::DeterministicPauli, rule);
    if truncation.can_discard() {
        p.exactness = PlannedExactness::Approximate {
            bound_reported: false,
        };
    }
    p
}

fn marginal_common_rule(
    route: &CommonObservableRoute,
    kind: &BackendKind,
    circuit: &Circuit,
) -> RouteRule {
    match route {
        CommonObservableRoute::Stochastic(_) | CommonObservableRoute::Deterministic(_) => {
            RouteRule::ExplicitBackend
        }
        CommonObservableRoute::Register(_) => RouteRule::CliffordRegister,
        CommonObservableRoute::TeleportedClifford(_)
        | CommonObservableRoute::TeleportedRegister(_) => RouteRule::ZxPhaseTeleport,
        CommonObservableRoute::HypergraphC3(_) => RouteRule::CubicPhaseHypergraph,
        CommonObservableRoute::OrbitQuotient(_) => RouteRule::OrbitSymmetry,
        CommonObservableRoute::Subspace(_) => RouteRule::Default,
        CommonObservableRoute::SparseProbed(_) => backend_rule(kind, circuit, &BackendPlan::Sparse),
        CommonObservableRoute::Tensor(_, rule) => *rule,
        CommonObservableRoute::Native(backend) => backend_rule(kind, circuit, backend),
    }
}

fn inspect_common_observable(
    route: CommonObservableRoute,
    rule: RouteRule,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Plan {
    match route {
        CommonObservableRoute::Stochastic(samples) => stochastic_pauli_plan(circuit, samples, rule),
        CommonObservableRoute::Deterministic(truncation) => {
            deterministic_pauli_plan(circuit, truncation, rule)
        }
        CommonObservableRoute::Register(_) | CommonObservableRoute::TeleportedRegister(_) => {
            Plan::new(ResolvedBackend::StabilizerRank, rule)
        }
        CommonObservableRoute::TeleportedClifford(_) => {
            Plan::new(ResolvedBackend::DeterministicPauli, rule)
        }
        CommonObservableRoute::HypergraphC3(_) => Plan::new(ResolvedBackend::CubicPhase, rule),
        CommonObservableRoute::OrbitQuotient(_) => Plan::new(ResolvedBackend::OrbitQuotient, rule),
        CommonObservableRoute::Subspace(_) => Plan::new(ResolvedBackend::Statevector, rule),
        CommonObservableRoute::SparseProbed(_) => {
            backend_plan(&BackendPlan::Sparse, kind, circuit, limits, rule)
        }
        CommonObservableRoute::Tensor(planned, _) => {
            let mut plan = Plan::new(ResolvedBackend::TensorNetwork, rule);
            plan.would_fail = planned.failure().cloned();
            plan
        }
        CommonObservableRoute::Native(backend) => {
            backend_plan(&backend, kind, circuit, limits, rule)
        }
    }
}

fn inspect_expectation(
    route: ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    let rule = expectation_rule(&route, kind);
    Ok(match route {
        ExpectationRoute::Common(common) => {
            inspect_common_observable(common, rule, kind, circuit, limits)
        }
        ExpectationRoute::Statevector => backend_plan(
            &plan_for_family(kind, Family::Statevector, circuit.num_qubits, limits),
            kind,
            circuit,
            limits,
            rule,
        ),
        ExpectationRoute::Tapered(tr) => {
            return inspect_expectation(tr.inner, kind, &tr.tapered.circuit, limits);
        }
    })
}

fn inspect_marginal(
    route: MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    match route {
        MarginalRoute::Common(common) => {
            let rule = marginal_common_rule(&common, kind, circuit);
            Ok(inspect_common_observable(
                common, rule, kind, circuit, limits,
            ))
        }
        MarginalRoute::Spd { budget } => {
            let mut p = Plan::new(ResolvedBackend::DeterministicPauli, RouteRule::SpdExact);
            if budget.is_some() {
                let fallback = inspect_marginal(
                    decide_marginals_after_spd(kind, circuit, limits)?,
                    kind,
                    circuit,
                    limits,
                )?;
                p.fallbacks.push(PlanFallback {
                    backend: fallback.backend,
                    rule: RouteRule::SpdBudgetFallback,
                    exactness: fallback.exactness,
                    placement: fallback.placement,
                    would_fail: fallback.would_fail,
                });
            }
            Ok(p)
        }
        MarginalRoute::Probabilities => {
            let mut p = inspect_probability(kind, circuit, limits, true, true)?;
            if p.would_fail.is_none() {
                p.would_fail =
                    check_marginal_probability_width(&p, circuit.num_qubits, limits).err();
            }
            if p.would_fail.is_none()
                && circuit.num_qubits >= usize::BITS as usize
                && matches!(
                    p.backend,
                    ResolvedBackend::Decomposed | ResolvedBackend::FactoredStabilizer
                )
            {
                p.would_fail = Some(PrismError::BackendUnsupported {
                    backend: "simulate".into(),
                    operation: format!(
                        "marginals for {} qubits without backend probability output",
                        circuit.num_qubits
                    ),
                });
            }
            Ok(p)
        }
    }
}

fn inspect_shift<S>(
    request: &Simulate<'_, S>,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    parameters: &crate::circuit::Parameters,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    gradient::validate_shift_noise(&request.kind, request.circuit, request.noise_model)?;
    if request.initial_state.is_some() || request.noise_model.is_some() {
        require_unitary_circuit(&request.kind, request.circuit, "expectation values require")?;
    }
    let observables: Vec<_> = hamiltonian.iter().map(|(_, terms)| terms.clone()).collect();
    let prepared = if request.initial_state.is_none()
        && request.noise_model.is_none()
        && request.circuit.num_qubits >= crate::circuit::fusion::MIN_QUBITS_FOR_FUSION
    {
        prepared_route_with_params(
            &request.kind,
            request.circuit,
            Some(parameters),
            request.limits.as_ref(),
        )
    } else {
        None
    };
    let mut cached_tensor: Option<bool> = None;
    let mut inspect_evaluation = |circuit: &Circuit| -> Result<Plan> {
        if let Some(prepared) = &prepared {
            match prepared.values {
                PreparedValues::Held => {
                    return Ok(backend_plan(
                        &prepared.plan,
                        &request.kind,
                        circuit,
                        limits,
                        RouteRule::PreparedBackend,
                    ));
                }
                PreparedValues::TensorFirst => {
                    if cached_tensor != Some(false) {
                        if let Some(result) =
                            decide_tensor_expectations(circuit, &observables, limits)
                        {
                            cached_tensor.get_or_insert(true);
                            let planned = result?;
                            let mut plan = Plan::new(
                                ResolvedBackend::TensorNetwork,
                                RouteRule::TensorExpectation,
                            );
                            plan.would_fail = planned.failure().cloned();
                            return Ok(plan);
                        }
                        cached_tensor.get_or_insert(false);
                    }
                    return Ok(backend_plan(
                        &prepared.plan,
                        &request.kind,
                        circuit,
                        limits,
                        RouteRule::PreparedBackend,
                    ));
                }
                PreparedValues::Simulate => {}
            }
        }
        let mut evaluation = simulate(circuit).backend(request.kind.clone());
        if let Some(limits) = request.limits {
            evaluation = evaluation.limits(limits);
        }
        if let Some(noise) = request.noise_model {
            evaluation = evaluation.noise(noise);
        }
        if let Some(state) = request.initial_state {
            evaluation = match state {
                StartState::Amplitudes(a) => evaluation.initial_state(a),
                StartState::DensityMatrix(rho) => evaluation.initial_density_matrix(rho),
            };
        }
        inspect(&evaluation, Query::Expectation(&observables), limits)
    };
    let baseline = inspect_evaluation(request.circuit)?;
    let mut plan = baseline.clone();
    plan.rule = RouteRule::ParameterShift;
    plan.evaluations.push(baseline);
    for link in parameters.links() {
        for delta in [std::f64::consts::FRAC_PI_2, -std::f64::consts::FRAC_PI_2] {
            let mut shifted = request.circuit.clone();
            *crate::circuit::parameter::angle_mut(&mut shifted.instructions[link.instruction]) +=
                delta;
            let evaluation = inspect_evaluation(&shifted)?;
            if evaluation.exactness != PlannedExactness::Exact {
                plan.exactness = evaluation.exactness;
            }
            if plan.would_fail.is_none() {
                plan.would_fail = evaluation.would_fail.clone();
            }
            plan.evaluations.push(evaluation);
        }
    }
    Ok(plan)
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
