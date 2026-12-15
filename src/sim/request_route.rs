//! Per-terminal request routing and planned exactness shared by execution and [Simulate::plan].

use super::*;

/// Request facts shared by execution and [`Simulate::plan`].
#[derive(Clone, Copy)]
pub(super) struct RouteRequest<'c> {
    pub(super) circuit: &'c Circuit,
    pub(super) kind: &'c BackendKind,
    pub(super) noise_model: Option<&'c noise::NoiseModel>,
    pub(super) initial_state: Option<StartState<'c>>,
    pub(super) limits: &'c ResolvedLimits,
}

pub(super) fn approximation_name(kind: &BackendKind, backend: ResolvedBackend) -> String {
    if backend == ResolvedBackend::TensorNetwork
        && matches!(kind, BackendKind::TensorNetworkBounded { .. })
    {
        "TensorNetworkBounded".into()
    } else {
        format!("{backend:?}")
    }
}

pub(super) fn backend_planned_exactness(
    backend: &BackendPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> PlannedExactness {
    match backend {
        BackendPlan::Mps {
            max_bond_dim,
            exact,
        } if !exact && !circuit.is_sparse_friendly() => {
            let exact_auto = kind.is_auto()
                && circuit.num_qubits <= limits.statevector_qubits.value
                && dispatch::exact_mps_bond_bound(circuit, *max_bond_dim)
                    .is_some_and(|b| b <= *max_bond_dim);
            if exact_auto {
                PlannedExactness::Exact
            } else {
                PlannedExactness::Approximate {
                    bound_reported: true,
                }
            }
        }
        BackendPlan::Mpo { .. } if !circuit.is_sparse_friendly() => PlannedExactness::Approximate {
            bound_reported: false,
        },
        BackendPlan::Camps { .. }
            if !(circuit.is_clifford_only() || circuit.is_sparse_friendly()) =>
        {
            PlannedExactness::Approximate {
                bound_reported: true,
            }
        }
        BackendPlan::TensorNetwork { tolerance: Some(_) } => PlannedExactness::Approximate {
            bound_reported: true,
        },
        BackendPlan::TensorNetworkBp { .. } if !circuit.is_sparse_friendly() => {
            PlannedExactness::Approximate {
                bound_reported: false,
            }
        }
        _ => PlannedExactness::Exact,
    }
}

fn spd_truncation_exactness(truncation: SpdTruncation) -> PlannedExactness {
    if truncation.can_discard() {
        PlannedExactness::Approximate {
            bound_reported: false,
        }
    } else {
        PlannedExactness::Exact
    }
}

fn mpo_planned_exactness(
    max_bond_dim: usize,
    req: RouteRequest<'_>,
) -> (ResolvedBackend, PlannedExactness) {
    (
        ResolvedBackend::Mpo,
        backend_planned_exactness(
            &BackendPlan::Mpo { max_bond_dim },
            req.kind,
            req.circuit,
            req.limits,
        ),
    )
}

fn tn_bp_planned_exactness(
    max_bond_dim: usize,
    req: RouteRequest<'_>,
) -> (ResolvedBackend, PlannedExactness) {
    (
        ResolvedBackend::TensorNetworkBp,
        backend_planned_exactness(
            &BackendPlan::TensorNetworkBp { max_bond_dim },
            req.kind,
            req.circuit,
            req.limits,
        ),
    )
}

fn stabilizer_rank_shot_exactness(
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    let exactness = if stabilizer_rank::validate_shots_circuit(circuit).is_ok()
        && stabilizer_rank::register_units_per_shot(circuit).is_none()
        && stabilizer_rank::would_use_fastnorm(circuit, limits)
    {
        PlannedExactness::Approximate {
            bound_reported: false,
        }
    } else {
        PlannedExactness::Exact
    };
    (ResolvedBackend::StabilizerRank, exactness)
}

pub(super) fn execution_planned_exactness(
    route: &ExecutionPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        ExecutionPlan::Backend(backend) => (
            backend.resolved(),
            backend_planned_exactness(backend, kind, circuit, limits),
        ),
        ExecutionPlan::StabilizerRank => (ResolvedBackend::StabilizerRank, PlannedExactness::Exact),
        ExecutionPlan::StochasticPauli { num_samples } => (
            ResolvedBackend::StochasticPauli,
            PlannedExactness::Estimated {
                samples: *num_samples,
            },
        ),
        ExecutionPlan::DeterministicPauli { truncation } => (
            ResolvedBackend::DeterministicPauli,
            spd_truncation_exactness(*truncation),
        ),
        ExecutionPlan::PauliPath => (ResolvedBackend::PauliPath, PlannedExactness::Exact),
    }
}

pub(super) fn probability_route_exactness(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    #[cfg(feature = "distributed")]
    if kind.distributed_target().is_some() {
        return execution_planned_exactness(
            &resolve(kind, circuit, false, limits),
            kind,
            circuit,
            limits,
        );
    }
    match plan_probability_route(kind, circuit, limits) {
        ProbabilityRoute::FactoredStabilizer => {
            (ResolvedBackend::FactoredStabilizer, PlannedExactness::Exact)
        }
        ProbabilityRoute::Decomposed(components) => {
            let mut exactness = PlannedExactness::Exact;
            for (block, _, _) in circuit.partition_subcircuits(&components) {
                let (_, child) = probability_route_exactness(kind, &block, limits);
                if child != PlannedExactness::Exact {
                    exactness = child;
                }
            }
            (ResolvedBackend::Decomposed, exactness)
        }
        ProbabilityRoute::TemporalClifford {
            has_partial_independence,
        } => {
            if plan_temporal_clifford(kind, circuit, limits).is_some() {
                (ResolvedBackend::Statevector, PlannedExactness::Exact)
            } else {
                execution_planned_exactness(
                    &resolve(kind, circuit, has_partial_independence, limits),
                    kind,
                    circuit,
                    limits,
                )
            }
        }
        ProbabilityRoute::Direct {
            has_partial_independence,
        } => execution_planned_exactness(
            &resolve(kind, circuit, has_partial_independence, limits),
            kind,
            circuit,
            limits,
        ),
    }
}

pub(super) fn reject_if_inexact(
    require_exact: bool,
    kind: &BackendKind,
    exactness: impl FnOnce() -> (ResolvedBackend, PlannedExactness),
) -> Result<()> {
    if !require_exact {
        return Ok(());
    }
    let (backend, exactness) = exactness();
    if exactness == PlannedExactness::Exact {
        return Ok(());
    }
    let name = approximation_name(kind, backend);
    reject_predicted_route(Some(name.as_str()))
}

pub(super) fn require_exact_expectation(
    route: &ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    reject_if_inexact(true, kind, || {
        expectation_route_exactness(route, kind, circuit, limits)
    })
}

pub(super) fn require_exact_marginal(
    route: &MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    reject_if_inexact(true, kind, || {
        marginal_route_exactness(route, kind, circuit, limits)
    })
}

fn common_observable_route_exactness(
    route: &CommonObservableRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        CommonObservableRoute::Stochastic(samples) => (
            ResolvedBackend::StochasticPauli,
            PlannedExactness::Estimated { samples: *samples },
        ),
        CommonObservableRoute::Deterministic(truncation) => (
            ResolvedBackend::DeterministicPauli,
            spd_truncation_exactness(*truncation),
        ),
        CommonObservableRoute::Register(_) | CommonObservableRoute::TeleportedRegister(_) => {
            (ResolvedBackend::StabilizerRank, PlannedExactness::Exact)
        }
        CommonObservableRoute::HypergraphC3(_) => {
            (ResolvedBackend::CubicPhase, PlannedExactness::Exact)
        }
        CommonObservableRoute::OrbitQuotient(_) => {
            (ResolvedBackend::OrbitQuotient, PlannedExactness::Exact)
        }
        CommonObservableRoute::Subspace(_) => {
            (ResolvedBackend::Statevector, PlannedExactness::Exact)
        }
        CommonObservableRoute::SparseProbed(_) => {
            (ResolvedBackend::Sparse, PlannedExactness::Exact)
        }
        CommonObservableRoute::TeleportedClifford(_) => {
            (ResolvedBackend::DeterministicPauli, PlannedExactness::Exact)
        }
        CommonObservableRoute::Tensor(_, _) => {
            (ResolvedBackend::TensorNetwork, PlannedExactness::Exact)
        }
        CommonObservableRoute::Native(backend) => (
            backend.resolved(),
            backend_planned_exactness(backend, kind, circuit, limits),
        ),
    }
}

fn expectation_route_exactness(
    route: &ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        ExpectationRoute::Common(common) => {
            common_observable_route_exactness(common, kind, circuit, limits)
        }
        ExpectationRoute::Statevector => (ResolvedBackend::Statevector, PlannedExactness::Exact),
        ExpectationRoute::Tapered(tr) => {
            expectation_route_exactness(&tr.inner, kind, &tr.tapered.circuit, limits)
        }
    }
}

fn marginal_route_exactness(
    route: &MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        MarginalRoute::Common(common) => {
            common_observable_route_exactness(common, kind, circuit, limits)
        }
        MarginalRoute::Spd { .. } => (ResolvedBackend::DeterministicPauli, PlannedExactness::Exact),
        MarginalRoute::Probabilities => probability_route_exactness(kind, circuit, limits),
    }
}

fn decide_initial_state(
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

pub(super) enum ExpectationDecision {
    PauliPath { epsilon: f64, max_terms: usize },
    NoisyMpo { max_bond_dim: usize },
    NoisyTensorNetworkBp { max_bond_dim: usize },
    ResetChannelMixture,
    AutoNoisyPauliPath,
    ExactMixture,
    InitialState(BackendPlan),
    GroupedStatevector,
    Standard(ExpectationRoute),
}

impl ExpectationDecision {
    pub(super) fn exactness(&self, req: RouteRequest<'_>) -> (ResolvedBackend, PlannedExactness) {
        match self {
            ExpectationDecision::PauliPath { epsilon, max_terms } => (
                ResolvedBackend::PauliPath,
                spd_truncation_exactness(SpdTruncation::Threshold {
                    epsilon: *epsilon,
                    max_terms: *max_terms,
                }),
            ),
            ExpectationDecision::NoisyMpo { max_bond_dim } => {
                mpo_planned_exactness(*max_bond_dim, req)
            }
            ExpectationDecision::NoisyTensorNetworkBp { max_bond_dim } => {
                tn_bp_planned_exactness(*max_bond_dim, req)
            }
            ExpectationDecision::ResetChannelMixture | ExpectationDecision::ExactMixture => {
                (ResolvedBackend::DensityMatrix, PlannedExactness::Exact)
            }
            ExpectationDecision::AutoNoisyPauliPath => (
                ResolvedBackend::PauliPath,
                PlannedExactness::Approximate {
                    bound_reported: false,
                },
            ),
            ExpectationDecision::InitialState(backend) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
            ExpectationDecision::GroupedStatevector => {
                (ResolvedBackend::Statevector, PlannedExactness::Exact)
            }
            ExpectationDecision::Standard(route) => {
                expectation_route_exactness(route, req.kind, req.circuit, req.limits)
            }
        }
    }
}

pub(super) fn decide_expectation_request<'a>(
    req: RouteRequest<'_>,
    observables: impl FnOnce() -> std::borrow::Cow<'a, [Vec<PauliTerm>]>,
    num_observables: usize,
    grouped_ok: bool,
    terminal: &str,
) -> Result<ExpectationDecision> {
    if let BackendKind::PauliPath { epsilon, max_terms } = *req.kind {
        if let Some(model) = req.noise_model {
            reject_readout_at(req.circuit, model, terminal)?;
        }
        reject_pauli_path_initial_state(req.initial_state)?;
        return Ok(ExpectationDecision::PauliPath { epsilon, max_terms });
    }
    if let Some(model) = req.noise_model {
        model.validate_for(req.circuit)?;
        reject_readout_at(req.circuit, model, terminal)?;
    }
    if let BackendKind::Mpo { max_bond_dim } = *req.kind
        && let Some(model) = req.noise_model
    {
        if !has_only_unitary_or_resets(req.circuit) {
            require_unitary_expectation_circuit(req.kind, req.circuit)?;
        }
        reject_mpo_initial_state(req.initial_state)?;
        model.ensure_memoryless("mpo")?;
        return Ok(ExpectationDecision::NoisyMpo { max_bond_dim });
    }
    if let BackendKind::TensorNetworkBp { max_bond_dim } = *req.kind
        && let Some(model) = req.noise_model
    {
        if !has_only_unitary_or_resets(req.circuit) {
            require_unitary_expectation_circuit(req.kind, req.circuit)?;
        }
        reject_tn_bp_initial_state(req.initial_state)?;
        model.ensure_memoryless("tn_bp")?;
        return Ok(ExpectationDecision::NoisyTensorNetworkBp { max_bond_dim });
    }
    if evolves_resets_as_channels(req.kind, req.circuit) {
        noise::validate_mixture_inputs(req.circuit, req.noise_model, req.initial_state)?;
        return Ok(ExpectationDecision::ResetChannelMixture);
    }
    if let Some(model) = req.noise_model {
        require_unitary_expectation_circuit(req.kind, req.circuit)?;
        if req.kind.is_auto()
            && req.initial_state.is_none()
            && fingerprint::should_auto_pauli_path(req.circuit, model, num_observables)
        {
            return Ok(ExpectationDecision::AutoNoisyPauliPath);
        }
        require_exact_mixture(req.kind, "expectation values")?;
        noise::validate_mixture_inputs(req.circuit, Some(model), req.initial_state)?;
        return Ok(ExpectationDecision::ExactMixture);
    }
    if let Some(state) = req.initial_state {
        require_unitary_expectation_circuit(req.kind, req.circuit)?;
        return Ok(ExpectationDecision::InitialState(decide_initial_state(
            req.kind,
            req.circuit,
            state,
            req.limits,
            false,
        )?));
    }
    let obs = observables();
    let route = decide_expectations(req.kind, req.circuit, &obs, req.limits)?;
    if grouped_ok && matches!(route, ExpectationRoute::Statevector) {
        return Ok(ExpectationDecision::GroupedStatevector);
    }
    Ok(ExpectationDecision::Standard(route))
}

pub(super) enum SampledExpectationDecision<'c> {
    AutoPauliPath {
        noise_model: &'c NoiseModel,
        trajectories: usize,
    },
    Trajectory {
        plan: BackendPlan,
        initial_amps: Option<&'c [Complex64]>,
        trajectories: usize,
    },
}

pub(super) fn decide_sampled_expectation_request<'c>(
    req: RouteRequest<'c>,
    num_observables: usize,
    trajectories: usize,
) -> Result<SampledExpectationDecision<'c>> {
    if trajectories == 0 {
        return Err(PrismError::InvalidParameter {
            message: "trajectories must be at least 1".into(),
        });
    }
    if req.kind.is_density_matrix() {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{:?}", req.kind),
            reason: "density matrix evaluates the exact mixture directly; use \
                     expectation_values_reported() instead of expectation_values_sampled()"
                .into(),
        });
    }
    if req.circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Measure { .. } | Instruction::Conditional { .. } | Instruction::Region(_)
        )
    }) {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{:?}", req.kind),
            reason: "sampled expectation values require a circuit without measurements or \
                     conditionals"
                .into(),
        });
    }
    let initial_amps = match req.initial_state {
        None => None,
        Some(start @ StartState::Amplitudes(amps)) => {
            check_initial_state_len(start, req.circuit.num_qubits)?;
            crate::backend::validate_initial_amplitudes(amps)?;
            Some(amps)
        }
        Some(StartState::DensityMatrix(_)) => {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", req.kind),
                reason: "sampled expectation values evolve pure-state trajectories and \
                         cannot start from a density matrix"
                    .into(),
            });
        }
    };
    let empty_noise;
    let noise_model = match req.noise_model {
        Some(model) => {
            model.validate_for(req.circuit)?;
            reject_readout_at(req.circuit, model, "sampled expectation values")?;
            if model.has_leakage() {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{:?}", req.kind),
                    reason: "sampled expectation values do not support leakage channels; \
                             a Pauli observable is only defined on the computational subspace"
                        .into(),
                });
            }
            model
        }
        None => {
            empty_noise = NoiseModel::noiseless_for(req.circuit);
            &empty_noise
        }
    };
    if req.kind.is_auto()
        && initial_amps.is_none()
        && !req.circuit.has_resets()
        && let Some(model) = req.noise_model
        && fingerprint::should_auto_pauli_path(req.circuit, model, num_observables)
    {
        return Ok(SampledExpectationDecision::AutoPauliPath {
            noise_model: model,
            trajectories,
        });
    }
    let plan = match initial_amps {
        Some(amps) => decide_noisy_initial_state(
            req.kind,
            req.circuit,
            noise_model,
            StartState::Amplitudes(amps),
            req.limits,
        )?,
        None => decide_noisy_program(req.kind, req.circuit, noise_model, req.limits)?,
    };
    Ok(SampledExpectationDecision::Trajectory {
        plan,
        initial_amps,
        trajectories,
    })
}

pub(super) enum DiagnosticDecision {
    NoisyMpo { max_bond_dim: usize },
    ExactMixture,
    Backend(BackendPlan, RouteRule),
}

impl DiagnosticDecision {
    pub(super) fn exactness(&self, req: RouteRequest<'_>) -> (ResolvedBackend, PlannedExactness) {
        match self {
            DiagnosticDecision::NoisyMpo { max_bond_dim } => {
                mpo_planned_exactness(*max_bond_dim, req)
            }
            DiagnosticDecision::ExactMixture => {
                (ResolvedBackend::DensityMatrix, PlannedExactness::Exact)
            }
            DiagnosticDecision::Backend(backend, _) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
        }
    }
}

pub(super) fn decide_diagnostic_request(
    req: RouteRequest<'_>,
    diagnostic: Diagnostic,
) -> Result<DiagnosticDecision> {
    let subject = match diagnostic {
        Diagnostic::StateVector => "a statevector requires",
        Diagnostic::ReducedDensityMatrix => "a reduced density matrix requires",
        Diagnostic::Entropy => "entanglement entropy requires",
        Diagnostic::Overlap => "a state overlap requires",
    };
    require_unitary_circuit(req.kind, req.circuit, subject)?;
    if let Some(model) = req.noise_model {
        match diagnostic {
            Diagnostic::StateVector => {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{:?}", req.kind),
                    reason: format!(
                        "{} is a pure state; a noise model evolves a mixture, which \
                         `reduced_density_matrix` over the whole register reports",
                        diagnostic.terminal()
                    ),
                });
            }
            Diagnostic::Overlap => {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{:?}", req.kind),
                    reason: format!(
                        "{} is an inner product of two pure states, and a noise model \
                         evolves a mixture, whose fidelity is a different computation; drop \
                         the model, or compare the mixtures through `reduced_density_matrix`",
                        diagnostic.terminal()
                    ),
                });
            }
            Diagnostic::ReducedDensityMatrix | Diagnostic::Entropy => {}
        }
        model.validate_for(req.circuit)?;
        let terminal = diagnostic.terminal();
        if let BackendKind::Mpo { max_bond_dim } = *req.kind {
            reject_mpo_initial_state(req.initial_state)?;
            reject_readout_at(req.circuit, model, terminal)?;
            if matches!(diagnostic, Diagnostic::Entropy) {
                return Err(PrismError::BackendUnsupported {
                    backend: "mpo".into(),
                    operation: "Schmidt values of a mixed state".into(),
                });
            }
            model.ensure_memoryless("mpo")?;
            return Ok(DiagnosticDecision::NoisyMpo { max_bond_dim });
        }
        reject_readout_at(req.circuit, model, terminal)?;
        require_exact_mixture(req.kind, terminal)?;
        if matches!(diagnostic, Diagnostic::Entropy) {
            return Err(PrismError::BackendUnsupported {
                backend: "density_matrix".into(),
                operation: "Schmidt values of a mixed state".into(),
            });
        }
        noise::validate_mixture_inputs(req.circuit, Some(model), req.initial_state)?;
        return Ok(DiagnosticDecision::ExactMixture);
    }
    if let Some(state) = req.initial_state {
        let plan = decide_initial_state(req.kind, req.circuit, state, req.limits, false)?;
        return Ok(DiagnosticDecision::Backend(plan, RouteRule::StartState));
    }
    let (plan, rule) = decide_diagnostic(req.kind, req.circuit, None, diagnostic, req.limits)?;
    Ok(DiagnosticDecision::Backend(plan, rule))
}

pub(super) fn validate_adjoint_gradient_request(req: RouteRequest<'_>) -> Result<()> {
    if req.noise_model.is_some() {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{:?}", req.kind),
            reason: "the adjoint method backpropagates through a pure state, so no backend \
                     has a noisy adjoint path; drop the noise model, or take \
                     `expectation_gradient_shift` on the density-matrix backend"
                .into(),
        });
    }
    if req.initial_state.is_some() {
        return Err(reject_initial_state(
            req.kind,
            "the adjoint gradient",
            "the backward pass reconstructs the input register by inverting the circuit from \
             |0...0>, so a start state would have to be inverted with it",
        ));
    }
    require_unitary_circuit(req.kind, req.circuit, "adjoint gradients require")?;
    let allowed = match req.kind {
        BackendKind::Statevector => true,
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => true,
        #[cfg(feature = "distributed")]
        BackendKind::StatevectorDistributed { .. } => true,
        #[cfg(all(feature = "distributed", feature = "gpu"))]
        BackendKind::StatevectorDistributedGpu { .. } => true,
        _ => req.kind.is_auto(),
    };
    if !allowed {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{:?}", req.kind),
            reason: "adjoint gradients run on the statevector backend; select Auto or Statevector"
                .into(),
        });
    }
    if req.circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Gate {
                gate: crate::gates::Gate::QftBlock { .. },
                ..
            }
        )
    }) {
        return Err(PrismError::IncompatibleBackend {
            backend: "Statevector".into(),
            reason: "adjoint gradients do not support QftBlock; expand it to primitive gates first"
                .into(),
        });
    }
    Ok(())
}
