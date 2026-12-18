//! Terminal inspection entry points building [`Plan`] reports from shared route decisions.

use super::caps::*;
use super::project::*;
use super::*;
use crate::sim::*;

pub(in crate::sim) fn inspect<S>(
    request: &Simulate<'_, S>,
    query: Query<'_>,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    let req = request.route_request(limits);
    match query {
        Query::Run => project_decision(RouteDecision::Run(decide_run(req)?), query, req),
        Query::Shots(count) | Query::Counts(count) => project_decision(
            RouteDecision::Shots(decide_shots_request(req, count, "shot sampling")?),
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
            project_decision(RouteDecision::Marginals(decision), query, req)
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
                && let Some(mode) = prepass_mode_for_expectation_decision(&decision, req)
                && let Some(prepass) =
                    try_prepass_expectations_for_mode(req, observables, false, mode)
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
                && let Some(mode) = prepass_mode_for_expectation_decision(&decision, req)
                && let Some(prepass) = try_prepass_expectations_for_mode(req, &obs_vecs, true, mode)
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
                return project_decision(
                    RouteDecision::Diagnostic(
                        decide_diagnostic_request(comp_req, diagnostic)?,
                        diagnostic,
                    ),
                    Query::ReducedDensityMatrix(&comp.mapped_qubits),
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
                return project_decision(
                    RouteDecision::Diagnostic(
                        decide_diagnostic_request(comp_req, diagnostic)?,
                        diagnostic,
                    ),
                    Query::ReducedDensityMatrix(&comp.mapped_qubits),
                    comp_req,
                );
            }
            project_decision(RouteDecision::Diagnostic(decision, diagnostic), query, req)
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
                && !(subspace && matches!(req.kind, BackendKind::AutoGpu { .. }))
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

pub(in crate::sim) fn inspect_per_shot_plan(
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

pub(in crate::sim) fn inspect_probability(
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

pub(in crate::sim) fn execution_plan(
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

pub(in crate::sim) fn backend_plan(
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

pub(in crate::sim) fn stabilizer_rank_shot_plan(
    circuit: &Circuit,
    rule: RouteRule,
    limits: &ResolvedLimits,
) -> Plan {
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

pub(in crate::sim) fn stochastic_pauli_plan(
    circuit: &Circuit,
    samples: usize,
    rule: RouteRule,
) -> Plan {
    let mut p = Plan::new(ResolvedBackend::StochasticPauli, rule);
    p.exactness = PlannedExactness::Estimated { samples };
    p.would_fail = unified_pauli::validate_pauli_circuit(circuit, "StochasticPauli", false).err();
    p
}

pub(in crate::sim) fn deterministic_pauli_plan(
    circuit: &Circuit,
    truncation: SpdTruncation,
    rule: RouteRule,
) -> Plan {
    let mut p = pauli_plan(truncation, rule);
    p.would_fail = unified_pauli::validate_pauli_circuit(circuit, "DeterministicPauli", true).err();
    p
}

pub(in crate::sim) fn pauli_plan(truncation: SpdTruncation, rule: RouteRule) -> Plan {
    let mut p = Plan::new(ResolvedBackend::DeterministicPauli, rule);
    if truncation.can_discard() {
        p.exactness = PlannedExactness::Approximate {
            bound_reported: false,
        };
    }
    p
}

pub(in crate::sim) fn marginal_common_rule(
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

pub(in crate::sim) fn inspect_common_observable(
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

pub(in crate::sim) fn inspect_expectation(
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

pub(in crate::sim) fn inspect_marginal(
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

pub(in crate::sim) fn inspect_shift<S>(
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
