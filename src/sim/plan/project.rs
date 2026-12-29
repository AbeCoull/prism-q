//! Project typed [`RouteDecision`] values onto [`Plan`] reports.

use super::caps::*;
use super::inspect::*;
use crate::sim::batch::evaluates_terms_apart;
use crate::sim::gradient::{ShiftReuse, ShiftTerms, compile_shift, shift_terms};
use crate::sim::*;

/// Project any terminal [`RouteDecision`] onto its dry-run [`Plan`].
pub(in crate::sim) fn project_decision(
    decision: RouteDecision<'_>,
    query: Query<'_>,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    match decision {
        RouteDecision::Run(d) => project_run(d, req),
        RouteDecision::Shots(d) => project_shots(d, query, req),
        RouteDecision::Marginals(d) => project_marginals(d, req),
        RouteDecision::Expectation(d) => project_expectation(d, query, req),
        RouteDecision::SampledExpectation(d) => project_expectation_sampled(d, req),
        RouteDecision::Diagnostic(d, diag) => project_diagnostic(d, query, diag, req),
        RouteDecision::Gradient(d) => project_adjoint_gradient(d, req),
        RouteDecision::GradientShift(d) => {
            let Query::GradientShift {
                hamiltonian,
                parameters,
            } = query
            else {
                unreachable!("GradientShift decision requires Query::GradientShift");
            };
            project_shift(d, hamiltonian.terms(), parameters, req)
        }
        RouteDecision::ClassicalShadows {
            decision,
            num_snapshots,
        } => Ok(project_classical_shadows(decision, num_snapshots, req)),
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
            project_decision(
                RouteDecision::Expectation(decision),
                Query::Expectation(&mapped_obs),
                comp_req,
            )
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
            project_decision(
                RouteDecision::Expectation(decision),
                Query::Observable(&comp_obs),
                comp_req,
            )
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
                ShotRoute::FermionicGaussian {
                    max_rank,
                    terminal,
                    rule,
                } => {
                    let mut p = Plan::new(ResolvedBackend::FermionicGaussian, rule);
                    p.exactness = fermionic::planned_exactness(&terminal.circuit, max_rank);
                    p.would_fail = fermionic::validate_circuit(&terminal.circuit).err();
                    Ok(p)
                }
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
        DiagnosticDecision::FermionicGaussian { max_rank, rule } => {
            let mut plan = Plan::new(ResolvedBackend::FermionicGaussian, rule);
            plan.exactness = fermionic::planned_exactness(req.circuit, max_rank);
            plan.would_fail = fermionic::validate_circuit(req.circuit).err();
            if plan.would_fail.is_none()
                && matches!(query, Query::StateVector)
                && (n > req.limits.export_cap() || n > 20)
            {
                plan.would_fail = Some(crate::backend::schmidt::export_cap_exceeded(
                    "fermionic_gaussian",
                    "a dense statevector".into(),
                    n,
                    req.limits,
                ));
            }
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

pub(in crate::sim) fn project_adjoint_gradient(
    decision: AdjointGradientDecision,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    let rule = if req.kind.is_auto() {
        RouteRule::Default
    } else {
        RouteRule::ExplicitBackend
    };
    match decision {
        #[cfg(feature = "distributed")]
        AdjointGradientDecision::Distributed(target) => Ok(backend_plan(
            &BackendPlan::Distributed(target),
            req.kind,
            req.circuit,
            req.limits,
            RouteRule::ExplicitBackend,
        )),
        AdjointGradientDecision::Subspace => Ok(Plan::new(ResolvedBackend::Statevector, rule)),
        #[cfg(feature = "gpu")]
        AdjointGradientDecision::Gpu {
            context,
            soft,
            real,
            tapered,
        } => {
            let n = tapered
                .as_ref()
                .map_or(req.circuit.num_qubits, |t| t.circuit.num_qubits);
            let resolved = if real {
                ResolvedBackend::RealStatevector
            } else {
                ResolvedBackend::Statevector
            };
            let mut p = Plan::new(resolved, rule);
            p.placement = Placement::Device;
            if !soft {
                let needed = gradient::adjoint_gpu_required_bytes(n, real);
                p.would_fail = context
                    .require_device_bytes(
                        if real {
                            "real-statevector-gpu"
                        } else {
                            "statevector-gpu"
                        },
                        format!("the {n}-qubit adjoint state pair on the device"),
                        needed,
                    )
                    .err();
            }
            Ok(p)
        }
        AdjointGradientDecision::Host { real, tapered } => {
            let n = tapered
                .as_ref()
                .map_or(req.circuit.num_qubits, |t| t.circuit.num_qubits);
            let resolved = if real {
                ResolvedBackend::RealStatevector
            } else {
                ResolvedBackend::Statevector
            };
            let mut p = Plan::new(resolved, rule);
            if n > req.limits.statevector_qubits.value {
                p.would_fail = Some(crate::limits::resource_limit_error(
                    "Statevector",
                    "adjoint gradients, which hold two statevectors,",
                    crate::error::ResourceKind::Qubits,
                    n as u128,
                    req.limits.statevector_qubits.value as u128,
                    crate::limits::LimitKnob::StatevectorQubits,
                    req.limits.statevector_qubits.source,
                ));
            }
            Ok(p)
        }
    }
}

pub(in crate::sim) fn project_shift(
    decision: ShiftGradientDecision,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    parameters: &crate::circuit::Parameters,
    req: RouteRequest<'_>,
) -> Result<Plan> {
    if matches!(decision, ShiftGradientDecision::Prepared)
        && compile_shift(
            req.kind,
            req.circuit,
            hamiltonian,
            parameters,
            ShiftReuse::Once,
        )
        .is_some()
    {
        let mut plan = Plan::new(
            ResolvedBackend::DeterministicPauli,
            RouteRule::ParameterShift,
        );
        plan.evaluations.push(plan.clone());
        return Ok(plan);
    }
    let observables: Vec<_> = hamiltonian.iter().map(|(_, terms)| terms.clone()).collect();
    let prepared = if matches!(decision, ShiftGradientDecision::Prepared) {
        prepared_route_with_params(req.kind, req.circuit, Some(parameters), req.raw_limits)
    } else {
        None
    };
    let mut cached_tensor: Option<bool> = None;
    let mut inspect_evaluation = |circuit: &Circuit,
                                  observables: &[Vec<PauliTerm>]|
     -> Result<(Plan, bool)> {
        if let Some(prepared) = &prepared {
            match prepared.values {
                PreparedValues::Held => {
                    return Ok((
                        backend_plan(
                            &prepared.plan,
                            req.kind,
                            circuit,
                            req.limits,
                            RouteRule::PreparedBackend,
                        ),
                        false,
                    ));
                }
                PreparedValues::TensorFirst => {
                    if cached_tensor != Some(false) {
                        if let Some(result) =
                            decide_tensor_expectations(circuit, observables, req.limits)
                        {
                            cached_tensor.get_or_insert(true);
                            let planned = result?;
                            let mut plan = Plan::new(
                                ResolvedBackend::TensorNetwork,
                                RouteRule::TensorExpectation,
                            );
                            plan.would_fail = planned.failure().cloned();
                            return Ok((plan, true));
                        }
                        cached_tensor.get_or_insert(false);
                    }
                    return Ok((
                        backend_plan(
                            &prepared.plan,
                            req.kind,
                            circuit,
                            req.limits,
                            RouteRule::PreparedBackend,
                        ),
                        false,
                    ));
                }
                PreparedValues::Simulate => {}
            }
        }
        let mut evaluation = simulate(circuit).backend(req.kind.clone());
        if let Some(limits) = req.raw_limits {
            evaluation = evaluation.limits(*limits);
        }
        if let Some(noise) = req.noise_model {
            evaluation = evaluation.noise(noise);
        }
        if let Some(state) = req.initial_state {
            evaluation = match state {
                StartState::Amplitudes(a) => evaluation.initial_state(a),
                StartState::DensityMatrix(rho) => evaluation.initial_density_matrix(rho),
            };
        }
        inspect(&evaluation, Query::Expectation(observables), req.limits).map(|plan| (plan, false))
    };
    let (baseline, tensor_chosen) = inspect_evaluation(req.circuit, &observables)?;
    let mut plan = baseline.clone();
    plan.rule = RouteRule::ParameterShift;
    plan.evaluations.push(baseline);
    let links = parameters.links();
    let selected = if matches!(decision, ShiftGradientDecision::Prepared) {
        let per_term = evaluates_terms_apart(req.kind, prepared.as_ref(), tensor_chosen);
        shift_terms(req.circuit, links, &observables, per_term)
    } else {
        links.iter().map(|_| ShiftTerms::All).collect()
    };
    for (link, terms) in links.iter().zip(selected) {
        if terms.is_empty() {
            continue;
        }
        let moved = terms.select(&observables);
        let moved = moved.as_deref().unwrap_or(&observables);
        for delta in [std::f64::consts::FRAC_PI_2, -std::f64::consts::FRAC_PI_2] {
            let mut shifted = req.circuit.clone();
            *crate::circuit::parameter::angle_mut(&mut shifted.instructions[link.instruction]) +=
                delta;
            let (evaluation, _) = inspect_evaluation(&shifted, moved)?;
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

pub(in crate::sim) fn project_classical_shadows(
    decision: ShadowDecision,
    num_snapshots: usize,
    req: RouteRequest<'_>,
) -> Plan {
    let mut p = Plan::new(decision.resolved(), decision.rule());
    p.placement = decision.placement();
    p.exactness = PlannedExactness::Estimated {
        samples: num_snapshots,
    };
    let (bytes, kind) =
        shadow::shadow_memory_estimate(&decision, req.circuit.num_qubits, num_snapshots);
    p.peak_memory = MemoryEstimate { bytes, kind };
    p
}
