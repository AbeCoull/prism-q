//! Per-terminal request routing and unified [`RouteDecision`] IR shared by
//! execution and [`Simulate::plan`].

mod exactness;
mod observables;

use super::*;
pub(super) use exactness::*;
pub(super) use observables::*;

/// Request facts shared by execution and [`Simulate::plan`].
#[derive(Clone, Copy)]
pub(super) struct RouteRequest<'c> {
    pub(super) circuit: &'c Circuit,
    pub(super) kind: &'c BackendKind,
    pub(super) noise_model: Option<&'c noise::NoiseModel>,
    pub(super) shadow_noise: Option<&'c noise::NoiseBuilder>,
    pub(super) initial_state: Option<StartState<'c>>,
    pub(super) limits: &'c ResolvedLimits,
    pub(super) raw_limits: Option<&'c Limits>,
}

/// Unified route-decision IR spanning terminal execution and [`Simulate::plan`].
///
/// Every terminal planner maps into this enum so exactness checks, `require_exact`
/// validation, and dry-run plan projection share one representation.
pub(in crate::sim) enum RouteDecision<'c> {
    Run(RunDecision),
    Shots(ShotDecision),
    Marginals(MarginalDecision),
    Expectation(ExpectationDecision),
    SampledExpectation(SampledExpectationDecision<'c>),
    Diagnostic(DiagnosticDecision, Diagnostic),
    Gradient(AdjointGradientDecision),
    GradientShift(ShiftGradientDecision),
    ClassicalShadows {
        decision: ShadowDecision,
        num_snapshots: usize,
    },
}

impl RouteDecision<'_> {
    /// Planned backend and exactness contract for this decision.
    #[cfg(test)]
    pub(in crate::sim) fn exactness(
        &self,
        req: RouteRequest<'_>,
    ) -> (ResolvedBackend, PlannedExactness) {
        match self {
            RouteDecision::Run(d) => d.exactness(req),
            RouteDecision::Shots(d) => d.exactness(req),
            RouteDecision::Marginals(d) => d.exactness(req),
            RouteDecision::Expectation(d) => d.exactness(req),
            RouteDecision::SampledExpectation(d) => d.exactness(),
            RouteDecision::Diagnostic(d, _) => d.exactness(req),
            RouteDecision::Gradient(d) => d.exactness(),
            RouteDecision::GradientShift(_) => {
                (ResolvedBackend::Statevector, PlannedExactness::Exact)
            }
            RouteDecision::ClassicalShadows {
                decision,
                num_snapshots,
            } => decision.exactness(*num_snapshots),
        }
    }
}

pub(super) fn decide_initial_state(
    kind: &BackendKind,
    circuit: &Circuit,
    state: StartState<'_>,
    limits: &ResolvedLimits,
    terminal_only_shots: bool,
) -> Result<BackendPlan> {
    if terminal_only_shots && circuit.has_terminal_measurements_only() && !circuit.has_resets() {
        validate_explicit_backend(kind, &circuit.without_measurements(), limits)?;
    } else {
        validate_explicit_backend(kind, circuit, limits)?;
    }
    check_initial_state_len(state, circuit.num_qubits)?;
    match state {
        StartState::Amplitudes(a) => crate::backend::validate_initial_amplitudes(a)?,
        StartState::DensityMatrix(rho) => {
            crate::backend::validate_initial_density_matrix(rho)?;
        }
    }
    initial_state_plan(kind, circuit.num_qubits, state, limits)
}

pub(super) enum RunDecision {
    NoisyMpo { max_bond_dim: usize },
    ExactMixture,
    InitialState(BackendPlan),
    Standard,
}

impl RunDecision {
    pub(super) fn exactness(&self, req: RouteRequest<'_>) -> (ResolvedBackend, PlannedExactness) {
        match self {
            RunDecision::NoisyMpo { max_bond_dim } => mpo_planned_exactness(*max_bond_dim, req),
            RunDecision::ExactMixture => (ResolvedBackend::DensityMatrix, PlannedExactness::Exact),
            RunDecision::InitialState(backend) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
            RunDecision::Standard => probability_route_exactness(req.kind, req.circuit, req.limits),
        }
    }
}

pub(super) fn decide_run(req: RouteRequest<'_>) -> Result<RunDecision> {
    if let Some(model) = req.noise_model {
        model.validate_for(req.circuit)?;
        if let BackendKind::Mpo { max_bond_dim } = *req.kind {
            reject_mpo_initial_state(req.initial_state)?;
            reject_readout_at(req.circuit, model, "a single run")?;
            model.ensure_memoryless("mpo")?;
            return Ok(RunDecision::NoisyMpo { max_bond_dim });
        }
        require_exact_mixture(req.kind, "a single run")?;
        reject_readout_at(req.circuit, model, "a single run")?;
        noise::validate_mixture_inputs(req.circuit, Some(model), req.initial_state)?;
        return Ok(RunDecision::ExactMixture);
    }
    if let Some(state) = req.initial_state {
        return Ok(RunDecision::InitialState(decide_initial_state(
            req.kind,
            req.circuit,
            state,
            req.limits,
            false,
        )?));
    }
    validate_explicit_backend(req.kind, req.circuit, req.limits)?;
    Ok(RunDecision::Standard)
}

pub(super) enum ShotDecision {
    NoisyMpo {
        max_bond_dim: usize,
    },
    #[cfg(feature = "distributed")]
    NoisyDistributed,
    Noisy(NoisyRoute),
    InitialState(BackendPlan),
    #[cfg(feature = "distributed")]
    Distributed(BackendPlan),
    Standard {
        folded: Option<Circuit>,
        route: ShotRoute,
        probe: Option<Box<crate::backend::sparse::SparseBackend>>,
    },
}

impl ShotDecision {
    pub(super) fn exactness(&self, req: RouteRequest<'_>) -> (ResolvedBackend, PlannedExactness) {
        match self {
            ShotDecision::NoisyMpo { max_bond_dim } => mpo_planned_exactness(*max_bond_dim, req),
            #[cfg(feature = "distributed")]
            ShotDecision::NoisyDistributed => {
                (ResolvedBackend::Distributed, PlannedExactness::Exact)
            }
            ShotDecision::Noisy(NoisyRoute::Mixture) => {
                (ResolvedBackend::DensityMatrix, PlannedExactness::Exact)
            }
            ShotDecision::Noisy(NoisyRoute::Compiled(_)) => {
                (ResolvedBackend::CompiledStabilizer, PlannedExactness::Exact)
            }
            ShotDecision::Noisy(NoisyRoute::Trajectory(backend)) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
            ShotDecision::InitialState(backend) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
            #[cfg(feature = "distributed")]
            ShotDecision::Distributed(backend) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
            ShotDecision::Standard { folded, route, .. } => {
                let circuit = folded.as_ref().unwrap_or(req.circuit);
                match route {
                    ShotRoute::Compiled(_)
                    | ShotRoute::Guarded(_)
                    | ShotRoute::TeleportedCompiled(_) => {
                        (ResolvedBackend::CompiledStabilizer, PlannedExactness::Exact)
                    }
                    ShotRoute::OrbitQuotient(_, _) => {
                        (ResolvedBackend::OrbitQuotient, PlannedExactness::Exact)
                    }
                    ShotRoute::Subspace(_, _) => {
                        (ResolvedBackend::Statevector, PlannedExactness::Exact)
                    }
                    ShotRoute::FermionicGaussian {
                        max_rank, terminal, ..
                    } => (
                        ResolvedBackend::FermionicGaussian,
                        fermionic::planned_exactness(&terminal.circuit, *max_rank),
                    ),
                    ShotRoute::TeleportedRegister(rewritten) => {
                        stabilizer_rank_shot_exactness(rewritten, req.limits)
                    }
                    ShotRoute::StabilizerRank => {
                        stabilizer_rank_shot_exactness(circuit, req.limits)
                    }
                    ShotRoute::TerminalStatevector(_) => {
                        (ResolvedBackend::Statevector, PlannedExactness::Exact)
                    }
                    ShotRoute::Native(backend, _) => (
                        backend.resolved(),
                        backend_planned_exactness(backend, req.kind, circuit, req.limits),
                    ),
                    ShotRoute::TerminalProbabilities(terminal) => {
                        probability_route_exactness(req.kind, &terminal.circuit, req.limits)
                    }
                    ShotRoute::PerShot => {
                        let temporal =
                            has_temporal_clifford_opportunity(req.kind, circuit, req.limits);
                        let rewritten = if temporal {
                            None
                        } else {
                            parity_rewrite(req.kind, circuit)
                        };
                        let target = rewritten.as_ref().unwrap_or(circuit);
                        let (mut backend, exactness) =
                            probability_route_exactness(req.kind, target, req.limits);
                        if !temporal
                            && backend == ResolvedBackend::FactoredStabilizer
                            && analyze_independence(target).0.is_some()
                        {
                            backend = ResolvedBackend::Decomposed;
                        }
                        (backend, exactness)
                    }
                }
            }
        }
    }
}

pub(super) fn decide_shots_request(
    req: RouteRequest<'_>,
    num_shots: usize,
    terminal: &str,
) -> Result<ShotDecision> {
    if let Some(model) = req.noise_model {
        if req.initial_state.is_some() {
            return Err(reject_initial_state(
                req.kind,
                terminal,
                "noisy trajectory replay starts every shot from |0...0>; read the exact mixture \
                 with `run`, `marginals`, or `expectation_values` on the density-matrix backend",
            ));
        }
        #[cfg(feature = "distributed")]
        if req.kind.distributed_target().is_some() {
            return Ok(ShotDecision::NoisyDistributed);
        }
        if let BackendKind::Mpo { max_bond_dim } = *req.kind {
            model.validate_for(req.circuit)?;
            model.ensure_memoryless("mpo")?;
            return Ok(ShotDecision::NoisyMpo { max_bond_dim });
        }
        return decide_noisy(req.kind, req.circuit, model, req.limits).map(ShotDecision::Noisy);
    }
    if let Some(state) = req.initial_state {
        return Ok(ShotDecision::InitialState(decide_initial_state(
            req.kind,
            req.circuit,
            state,
            req.limits,
            true,
        )?));
    }
    #[cfg(feature = "distributed")]
    if req.kind.distributed_target().is_some() {
        return Ok(ShotDecision::Distributed(resolve_backend(
            req.kind,
            req.circuit,
            false,
            req.limits,
        )));
    }
    let folded = match req.circuit.fold_static_guards() {
        std::borrow::Cow::Borrowed(_) => None,
        std::borrow::Cow::Owned(c) => Some(c),
    };
    let target = folded.as_ref().unwrap_or(req.circuit);
    let (route, probe) = decide_shots_with_probe(req.kind, target, num_shots, req.limits)?;
    Ok(ShotDecision::Standard {
        folded,
        route,
        probe: probe.map(Box::new),
    })
}

pub(super) enum MarginalDecision {
    PauliPath { epsilon: f64, max_terms: usize },
    NoisyMpo { max_bond_dim: usize },
    NoisyTensorNetworkBp { max_bond_dim: usize },
    ExactMixture,
    InitialState(BackendPlan),
    Standard(MarginalRoute),
}

impl MarginalDecision {
    pub(super) fn exactness(&self, req: RouteRequest<'_>) -> (ResolvedBackend, PlannedExactness) {
        match self {
            MarginalDecision::PauliPath { epsilon, max_terms } => (
                ResolvedBackend::PauliPath,
                spd_truncation_exactness(SpdTruncation::Threshold {
                    epsilon: *epsilon,
                    max_terms: *max_terms,
                }),
            ),
            MarginalDecision::NoisyMpo { max_bond_dim } => {
                mpo_planned_exactness(*max_bond_dim, req)
            }
            MarginalDecision::NoisyTensorNetworkBp { max_bond_dim } => {
                tn_bp_planned_exactness(*max_bond_dim, req)
            }
            MarginalDecision::ExactMixture => {
                (ResolvedBackend::DensityMatrix, PlannedExactness::Exact)
            }
            MarginalDecision::InitialState(backend) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
            MarginalDecision::Standard(route) => {
                marginal_route_exactness(route, req.kind, req.circuit, req.limits)
            }
        }
    }
}

pub(super) fn decide_marginals_request(req: RouteRequest<'_>) -> Result<MarginalDecision> {
    if let BackendKind::PauliPath { epsilon, max_terms } = *req.kind {
        if let Some(model) = req.noise_model {
            model.validate_for(req.circuit)?;
            reject_readout_at(req.circuit, model, "marginals")?;
        }
        reject_pauli_path_initial_state(req.initial_state)?;
        return Ok(MarginalDecision::PauliPath { epsilon, max_terms });
    }
    if let Some(model) = req.noise_model {
        model.validate_for(req.circuit)?;
        if let BackendKind::Mpo { max_bond_dim } = *req.kind {
            reject_mpo_initial_state(req.initial_state)?;
            reject_readout_at(req.circuit, model, "marginals")?;
            model.ensure_memoryless("mpo")?;
            return Ok(MarginalDecision::NoisyMpo { max_bond_dim });
        }
        if let BackendKind::TensorNetworkBp { max_bond_dim } = *req.kind {
            reject_tn_bp_initial_state(req.initial_state)?;
            reject_readout_at(req.circuit, model, "marginals")?;
            model.ensure_memoryless("tn_bp")?;
            return Ok(MarginalDecision::NoisyTensorNetworkBp { max_bond_dim });
        }
        require_exact_mixture(req.kind, "marginals")?;
        reject_readout_at(req.circuit, model, "marginals")?;
        noise::validate_mixture_inputs(req.circuit, Some(model), req.initial_state)?;
        return Ok(MarginalDecision::ExactMixture);
    }
    if let Some(state) = req.initial_state {
        return Ok(MarginalDecision::InitialState(decide_initial_state(
            req.kind,
            req.circuit,
            state,
            req.limits,
            false,
        )?));
    }
    decide_marginals(req.kind, req.circuit, req.limits).map(MarginalDecision::Standard)
}

#[cfg(test)]
mod route_decision_tests {
    use super::*;

    #[test]
    fn route_decision_exactness_matches_inner_decisions() {
        let circuit = crate::circuit::builder::CircuitBuilder::new(2)
            .h(0)
            .ry(0.4, 0)
            .cx(0, 1)
            .build();
        let limits = ResolvedLimits::process_default();
        let req = RouteRequest {
            circuit: &circuit,
            kind: &BackendKind::Auto,
            noise_model: None,
            shadow_noise: None,
            initial_state: None,
            limits: &limits,
            raw_limits: None,
        };
        let run = decide_run(req).unwrap();
        assert_eq!(
            RouteDecision::Run(decide_run(req).unwrap()).exactness(req),
            run.exactness(req)
        );
        let shots = decide_shots_request(req, 16, "shot sampling").unwrap();
        assert_eq!(
            RouteDecision::Shots(decide_shots_request(req, 16, "shot sampling").unwrap())
                .exactness(req),
            shots.exactness(req)
        );
        let marg = decide_marginals_request(req).unwrap();
        assert_eq!(
            RouteDecision::Marginals(decide_marginals_request(req).unwrap()).exactness(req),
            marg.exactness(req)
        );
        let obs_list = vec![vec![PauliTerm::z(0)]];
        let exp = decide_expectation_request(
            req,
            || std::borrow::Cow::Borrowed(&obs_list),
            obs_list.len(),
            false,
            "expectation values",
        )
        .unwrap();
        assert_eq!(
            RouteDecision::Expectation(
                decide_expectation_request(
                    req,
                    || std::borrow::Cow::Borrowed(&obs_list),
                    obs_list.len(),
                    false,
                    "expectation values",
                )
                .unwrap()
            )
            .exactness(req),
            exp.exactness(req)
        );
        let sampled = decide_sampled_expectation_request(req, 1, 32).unwrap();
        assert_eq!(
            RouteDecision::SampledExpectation(
                decide_sampled_expectation_request(req, 1, 32).unwrap()
            )
            .exactness(req),
            sampled.exactness()
        );
        let diag = decide_diagnostic_request(req, Diagnostic::Entropy).unwrap();
        assert_eq!(
            RouteDecision::Diagnostic(
                decide_diagnostic_request(req, Diagnostic::Entropy).unwrap(),
                Diagnostic::Entropy,
            )
            .exactness(req),
            diag.exactness(req)
        );
        let ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
        let params = crate::circuit::Parameters::all_rotations(&circuit);
        let grad = decide_adjoint_gradient_request(req, &ham, &params).unwrap();
        assert_eq!(
            RouteDecision::Gradient(decide_adjoint_gradient_request(req, &ham, &params).unwrap())
                .exactness(req),
            grad.exactness()
        );
        let shift = decide_shift_gradient_request(req).unwrap();
        assert_eq!(shift, ShiftGradientDecision::Direct);
        let shadow_dec =
            decide_shadow_request(req, &crate::engines::shadow::ShadowEnsemble::LocalPauli, 16)
                .unwrap();
        assert_eq!(
            RouteDecision::ClassicalShadows {
                decision: decide_shadow_request(
                    req,
                    &crate::engines::shadow::ShadowEnsemble::LocalPauli,
                    16,
                )
                .unwrap(),
                num_snapshots: 16,
            }
            .exactness(req),
            shadow_dec.exactness(16)
        );
    }
}
