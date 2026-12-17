//! Project typed [`RouteDecision`] values onto [`Plan`] reports.

use super::caps::*;
use super::inspect::*;
use crate::sim::*;

/// Project any terminal [`RouteDecision`] onto its dry-run [`Plan`].
pub(in crate::sim) fn project_decision(
    decision: RouteDecision,
    query: Query<'_>,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    match decision {
        RouteDecision::Run(d) => project_run(d, req),
        RouteDecision::Shots(d) => project_shots(d, query, req),
        RouteDecision::Marginals(d) => project_marginals(d, req),
        RouteDecision::Diagnostic(d, diag) => project_diagnostic(d, query, diag, req),
    }
}

pub(in crate::sim) fn project_prepass_expectation(
    req: RouteRequest<'_>,
    prepass: PrepassExpectation,
) -> Result<Plan> {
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

pub(in crate::sim) fn project_prepass_observable(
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

pub(in crate::sim) fn mpo_noisy_plan(
    max_bond_dim: usize,
    query: Query<'_>,
    req: RouteRequest<'_>,
) -> Plan {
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

pub(in crate::sim) fn tn_bp_noisy_plan(max_bond_dim: usize, req: RouteRequest<'_>) -> Plan {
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

pub(in crate::sim) fn project_run(decision: RunDecision, req: RouteRequest<'_>) -> Result<Plan> {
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

pub(in crate::sim) fn project_noisy_route(route: NoisyRoute, req: RouteRequest<'_>) -> Plan {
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

pub(in crate::sim) fn project_shots(
    decision: ShotDecision,
    query: Query<'_>,
    req: RouteRequest<'_>,
) -> Result<Plan> {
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

pub(in crate::sim) fn project_marginals(
    decision: MarginalDecision,
    req: RouteRequest<'_>,
) -> Result<Plan> {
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

pub(in crate::sim) fn project_expectation(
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

pub(in crate::sim) fn project_expectation_sampled(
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

pub(in crate::sim) fn project_diagnostic(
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
