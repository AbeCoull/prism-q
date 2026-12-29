//! Expectation, sampled-expectation, diagnostic, adjoint, and shadow request routing.

use super::*;
use crate::sim::*;

pub(in crate::sim) enum ExpectationDecision {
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
    pub(in crate::sim) fn exactness(
        &self,
        req: RouteRequest<'_>,
    ) -> (ResolvedBackend, PlannedExactness) {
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

pub(in crate::sim) fn decide_expectation_request<'a>(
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

pub(in crate::sim) enum SampledExpectationDecision<'c> {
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

#[cfg(test)]
impl SampledExpectationDecision<'_> {
    pub(in crate::sim) fn exactness(&self) -> (ResolvedBackend, PlannedExactness) {
        match self {
            SampledExpectationDecision::AutoPauliPath { .. } => (
                ResolvedBackend::PauliPath,
                PlannedExactness::Approximate {
                    bound_reported: false,
                },
            ),
            SampledExpectationDecision::Trajectory {
                plan, trajectories, ..
            } => (
                plan.resolved(),
                PlannedExactness::Estimated {
                    samples: *trajectories,
                },
            ),
        }
    }
}

pub(in crate::sim) fn decide_sampled_expectation_request<'c>(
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

pub(in crate::sim) enum DiagnosticDecision {
    NoisyMpo { max_bond_dim: usize },
    ExactMixture,
    FermionicGaussian { max_rank: usize, rule: RouteRule },
    Backend(BackendPlan, RouteRule),
}

impl DiagnosticDecision {
    pub(in crate::sim) fn exactness(
        &self,
        req: RouteRequest<'_>,
    ) -> (ResolvedBackend, PlannedExactness) {
        match self {
            DiagnosticDecision::NoisyMpo { max_bond_dim } => {
                mpo_planned_exactness(*max_bond_dim, req)
            }
            DiagnosticDecision::ExactMixture => {
                (ResolvedBackend::DensityMatrix, PlannedExactness::Exact)
            }
            DiagnosticDecision::FermionicGaussian { max_rank, .. } => (
                ResolvedBackend::FermionicGaussian,
                fermionic::planned_exactness(req.circuit, *max_rank),
            ),
            DiagnosticDecision::Backend(backend, _) => (
                backend.resolved(),
                backend_planned_exactness(backend, req.kind, req.circuit, req.limits),
            ),
        }
    }
}

pub(in crate::sim) fn decide_diagnostic_request(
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
    validate_explicit_backend(req.kind, req.circuit, req.limits)?;
    let (_, partial) = analyze_independence(req.circuit);
    // The engine holds no reduced density matrix or Schmidt spectrum, so `Auto` reads
    // those from a backend below; only the explicit kind declines them.
    let engine_answers = matches!(diagnostic, Diagnostic::StateVector | Diagnostic::Overlap);
    if (engine_answers || !req.kind.is_auto())
        && let ExecutionPlan::FermionicGaussian { max_rank } =
            resolve(req.kind, req.circuit, partial, req.limits)
    {
        return match diagnostic {
            Diagnostic::StateVector | Diagnostic::Overlap => {
                Ok(DiagnosticDecision::FermionicGaussian {
                    max_rank,
                    rule: if req.kind.is_auto() {
                        RouteRule::FermionicGaussian
                    } else {
                        RouteRule::ExplicitBackend
                    },
                })
            }
            Diagnostic::ReducedDensityMatrix => Err(PrismError::BackendUnsupported {
                backend: "fermionic_gaussian".into(),
                operation: "reduced density matrix".into(),
            }),
            Diagnostic::Entropy => Err(PrismError::BackendUnsupported {
                backend: "fermionic_gaussian".into(),
                operation: "Schmidt values".into(),
            }),
        };
    }
    let (plan, rule) = decide_diagnostic(req.kind, req.circuit, None, diagnostic, req.limits)?;
    Ok(DiagnosticDecision::Backend(plan, rule))
}

pub(in crate::sim) fn validate_adjoint_gradient_request(req: RouteRequest<'_>) -> Result<()> {
    if req.noise_model.is_some() {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{:?}", req.kind),
            reason: "the adjoint method backpropagates through a pure state, so no backend \
                     has a noisy adjoint path; drop the noise model, or take \
                     `expectation_gradient_shift` on the density-matrix backend"
                .into(),
        });
    }
    if let Some(state) = req.initial_state {
        match state {
            StartState::Amplitudes(_) => {
                check_initial_state_len(state, req.circuit.num_qubits)?;
            }
            StartState::DensityMatrix(_) => {
                return Err(reject_initial_state(
                    req.kind,
                    "the adjoint gradient",
                    "adjoint backpropagation requires a pure state; pass initial_state \
                     amplitudes or use expectation_gradient_shift on DensityMatrix",
                ));
            }
        }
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

pub(in crate::sim) enum AdjointGradientDecision {
    #[cfg(feature = "distributed")]
    Distributed(dispatch::DistributedTarget),
    Subspace,
    #[cfg(feature = "gpu")]
    Gpu {
        context: std::sync::Arc<crate::gpu::GpuContext>,
        soft: bool,
        real: bool,
        tapered: Option<Box<crate::engines::adjoint_gradient::TaperedAdjoint>>,
    },
    Host {
        real: bool,
        tapered: Option<Box<crate::engines::adjoint_gradient::TaperedAdjoint>>,
    },
}

#[cfg(test)]
impl AdjointGradientDecision {
    pub(in crate::sim) fn exactness(&self) -> (ResolvedBackend, PlannedExactness) {
        let backend = match self {
            #[cfg(feature = "distributed")]
            AdjointGradientDecision::Distributed(_) => ResolvedBackend::Distributed,
            AdjointGradientDecision::Subspace => ResolvedBackend::Statevector,
            #[cfg(feature = "gpu")]
            AdjointGradientDecision::Gpu { real: true, .. } => ResolvedBackend::RealStatevector,
            #[cfg(feature = "gpu")]
            AdjointGradientDecision::Gpu { real: false, .. } => ResolvedBackend::Statevector,
            AdjointGradientDecision::Host { real: true, .. } => ResolvedBackend::RealStatevector,
            AdjointGradientDecision::Host { real: false, .. } => ResolvedBackend::Statevector,
        };
        (backend, PlannedExactness::Exact)
    }
}

pub(in crate::sim) fn decide_adjoint_gradient_request(
    req: RouteRequest<'_>,
    hamiltonian: &PauliObservable,
    parameters: &crate::circuit::Parameters,
) -> Result<AdjointGradientDecision> {
    validate_adjoint_gradient_request(req)?;
    parameters.validate(req.circuit)?;
    #[cfg(feature = "distributed")]
    if let Some(target) = req.kind.distributed_target() {
        return Ok(AdjointGradientDecision::Distributed(target));
    }
    let has_initial_state = req.initial_state.is_some();
    let initial_real = match req.initial_state {
        Some(StartState::Amplitudes(amps)) => {
            crate::engines::adjoint_gradient::initial_state_is_real(Some(amps))
        }
        _ => true,
    };
    #[cfg(feature = "gpu")]
    let explicit_gpu = matches!(req.kind, BackendKind::StatevectorGpu { .. });
    #[cfg(not(feature = "gpu"))]
    let explicit_gpu = false;

    if !explicit_gpu
        && !has_initial_state
        && crate::engines::subspace::can_run_subspace_adjoint(
            req.circuit,
            hamiltonian.terms(),
            parameters,
            req.limits,
        )
    {
        return Ok(AdjointGradientDecision::Subspace);
    }

    let tapered = if !has_initial_state {
        crate::engines::adjoint_gradient::try_taper_adjoint(
            req.circuit,
            hamiltonian.terms(),
            parameters,
            req.limits,
        )
        .map(Box::new)
    } else {
        None
    };
    let (eff_circuit, eff_ham, eff_params) = match &tapered {
        Some(t) => (&t.circuit, t.hamiltonian.as_slice(), &t.params),
        None => (req.circuit, hamiltonian.terms(), parameters),
    };
    let real = initial_real && gradient::adjoint_is_real_eligible(eff_circuit, eff_ham);

    #[cfg(feature = "gpu")]
    if let BackendKind::StatevectorGpu { context } | BackendKind::AutoGpu { context } = req.kind
        && eff_circuit.num_qubits >= crate::gpu::min_qubits()
    {
        let soft = matches!(req.kind, BackendKind::AutoGpu { .. });
        if !soft {
            return Ok(AdjointGradientDecision::Gpu {
                context: context.clone(),
                soft: false,
                real,
                tapered,
            });
        }
        let needed = gradient::adjoint_gpu_required_bytes(eff_circuit.num_qubits, real);
        let fits = match (needed, context.vram_available()) {
            (Some(bytes), Ok(free)) => bytes <= free,
            _ => false,
        };
        if fits {
            return Ok(AdjointGradientDecision::Gpu {
                context: context.clone(),
                soft: true,
                real,
                tapered,
            });
        }
    }

    if explicit_gpu
        && !has_initial_state
        && crate::engines::subspace::can_run_subspace_adjoint(
            eff_circuit,
            eff_ham,
            eff_params,
            req.limits,
        )
    {
        return Ok(AdjointGradientDecision::Subspace);
    }

    Ok(AdjointGradientDecision::Host { real, tapered })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::sim) enum ShiftGradientDecision {
    Prepared,
    Direct,
}

pub(in crate::sim) fn decide_shift_gradient_request(
    req: RouteRequest<'_>,
) -> Result<ShiftGradientDecision> {
    gradient::validate_shift_noise(req.kind, req.circuit, req.noise_model)?;
    if req.initial_state.is_some() || req.noise_model.is_some() {
        require_unitary_circuit(req.kind, req.circuit, "expectation values require")?;
    }
    // Below the fusion floor there is no plan to replay, and the prepared copy
    // each worker builds costs more than the route and allocation it saves.
    if req.initial_state.is_none()
        && req.noise_model.is_none()
        && req.circuit.num_qubits >= crate::circuit::fusion::MIN_QUBITS_FOR_FUSION
    {
        Ok(ShiftGradientDecision::Prepared)
    } else {
        Ok(ShiftGradientDecision::Direct)
    }
}

pub(in crate::sim) enum ShadowBackendChoice {
    Statevector { accel: dispatch::Accel },
    RealStatevector,
    Mps { max_bond_dim: usize },
    Stabilizer { accel: dispatch::Accel },
    DensityMatrix { accel: dispatch::Accel },
    ProductState,
}

impl ShadowBackendChoice {
    pub(in crate::sim) fn resolved(&self) -> ResolvedBackend {
        match self {
            ShadowBackendChoice::Statevector { .. } => ResolvedBackend::Statevector,
            ShadowBackendChoice::RealStatevector => ResolvedBackend::RealStatevector,
            ShadowBackendChoice::Mps { .. } => ResolvedBackend::Mps,
            ShadowBackendChoice::Stabilizer { .. } => ResolvedBackend::Stabilizer,
            ShadowBackendChoice::DensityMatrix { .. } => ResolvedBackend::DensityMatrix,
            ShadowBackendChoice::ProductState => ResolvedBackend::ProductState,
        }
    }

    pub(in crate::sim) fn placement(&self) -> Placement {
        match self {
            #[cfg(feature = "gpu")]
            ShadowBackendChoice::Statevector {
                accel: dispatch::Accel::Gpu { .. },
            }
            | ShadowBackendChoice::Stabilizer {
                accel: dispatch::Accel::Gpu { .. },
            }
            | ShadowBackendChoice::DensityMatrix {
                accel: dispatch::Accel::Gpu { .. },
            } => Placement::Device,
            _ => Placement::Host,
        }
    }
}

pub(in crate::sim) enum ShadowDecision {
    ExactMixture {
        #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
        accel: dispatch::Accel,
        rule: RouteRule,
    },
    NoisyTrajectory {
        choice: ShadowBackendChoice,
        rule: RouteRule,
    },
    Backend {
        choice: ShadowBackendChoice,
        rule: RouteRule,
    },
}

impl ShadowDecision {
    pub(in crate::sim) fn resolved(&self) -> ResolvedBackend {
        match self {
            ShadowDecision::ExactMixture { .. } => ResolvedBackend::DensityMatrix,
            ShadowDecision::NoisyTrajectory { choice, .. }
            | ShadowDecision::Backend { choice, .. } => choice.resolved(),
        }
    }

    pub(in crate::sim) fn rule(&self) -> RouteRule {
        match self {
            ShadowDecision::ExactMixture { rule, .. }
            | ShadowDecision::NoisyTrajectory { rule, .. }
            | ShadowDecision::Backend { rule, .. } => *rule,
        }
    }

    pub(in crate::sim) fn placement(&self) -> Placement {
        match self {
            #[cfg(feature = "gpu")]
            ShadowDecision::ExactMixture {
                accel: dispatch::Accel::Gpu { .. },
                ..
            } => Placement::Device,
            ShadowDecision::ExactMixture { .. } => Placement::Host,
            ShadowDecision::NoisyTrajectory { choice, .. }
            | ShadowDecision::Backend { choice, .. } => choice.placement(),
        }
    }

    #[cfg(test)]
    pub(in crate::sim) fn exactness(
        &self,
        num_snapshots: usize,
    ) -> (ResolvedBackend, PlannedExactness) {
        (
            self.resolved(),
            PlannedExactness::Estimated {
                samples: num_snapshots,
            },
        )
    }
}

/// Validate a `NoiseModel` for classical shadows: allows `readout.len() == num_qubits`
/// even when the state-preparation circuit has `num_classical_bits == 0`.
fn validate_shadow_noise_model(model: &noise::NoiseModel, circuit: &Circuit) -> Result<()> {
    let expected_slots = circuit.noise_slot_count();
    if model.after_gate.len() != expected_slots {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "noise model has {} gate slots, expected {expected_slots}",
                model.after_gate.len()
            ),
        });
    }
    if !model.readout.is_empty()
        && model.readout.len() != circuit.num_classical_bits
        && model.readout.len() != circuit.num_qubits
    {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "shadow readout error length ({}) must be 0, num_classical_bits ({}), or num_qubits ({})",
                model.readout.len(),
                circuit.num_classical_bits,
                circuit.num_qubits
            ),
        });
    }
    for events in &model.after_gate {
        for ev in events {
            for &q in &ev.qubits {
                if q >= circuit.num_qubits {
                    return Err(PrismError::InvalidQubit {
                        index: q,
                        register_size: circuit.num_qubits,
                    });
                }
            }
        }
    }
    model.validate()
}

pub(in crate::sim) fn decide_shadow_request(
    req: RouteRequest<'_>,
    ensemble: &crate::engines::shadow::ShadowEnsemble,
    num_snapshots: usize,
) -> Result<ShadowDecision> {
    shadow::validate_num_snapshots(num_snapshots)?;
    let n = req.circuit.num_qubits;

    if let crate::engines::shadow::ShadowEnsemble::DerandomizedPauli { observable, eta } = ensemble
    {
        if !eta.is_finite() || *eta <= 0.0 || *eta >= 1.0 {
            return Err(PrismError::InvalidParameter {
                message: format!("derandomization eta must be finite and in (0, 1), got {eta}"),
            });
        }
        let (_, non_id) = observable.split_identity();
        if non_id.num_terms() == 0 {
            return Err(PrismError::InvalidParameter {
                message: "DerandomizedPauli requires at least one non-identity term".to_string(),
            });
        }
        for (_, factors) in non_id.terms() {
            crate::observable::validate_observable(factors, n)?;
        }
    }

    let is_dm_kind = matches!(req.kind, BackendKind::DensityMatrix) || {
        #[cfg(feature = "gpu")]
        {
            matches!(req.kind, BackendKind::DensityMatrixGpu { .. })
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    };

    let is_noisy = req.noise_model.is_some() || req.shadow_noise.is_some();
    shadow::validate_shadow_circuit(req.kind, req.circuit, is_dm_kind || is_noisy)?;

    if is_noisy {
        if let Some(model) = req.noise_model {
            validate_shadow_noise_model(model, req.circuit)?;
        }
        if is_dm_kind && req.shadow_noise.is_none() {
            if let Some(model) = req.noise_model {
                model.ensure_memoryless("density_matrix")?;
            }
            let accel = accel_for(req.kind, Family::DensityMatrix, n);
            return Ok(ShadowDecision::ExactMixture {
                accel,
                rule: RouteRule::ExactMixture,
            });
        }
        if req.initial_state.is_some() {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", req.kind),
                reason: "noisy trajectory classical_shadows does not support initial_state; use DensityMatrix instead"
                    .to_string(),
            });
        }
        let pauli_only_prep = req.noise_model.is_none_or(|m| m.has_only_pauli_channels());
        let pauli_only_suffix = req.shadow_noise.is_none_or(|b| {
            let probe = Circuit::new(n, n);
            b.build(&probe).is_ok_and(|m| m.has_only_pauli_channels())
        });
        if req.kind.is_auto() {
            if req.circuit.is_clifford_only() && pauli_only_prep && pauli_only_suffix {
                let accel = accel_for(req.kind, Family::Stabilizer, n);
                return Ok(ShadowDecision::NoisyTrajectory {
                    choice: ShadowBackendChoice::Stabilizer { accel },
                    rule: RouteRule::CliffordOnly,
                });
            }
            if n <= req.limits.statevector_qubits.value {
                let accel = accel_for(req.kind, Family::Statevector, n);
                return Ok(ShadowDecision::NoisyTrajectory {
                    choice: ShadowBackendChoice::Statevector { accel },
                    rule: RouteRule::Default,
                });
            }
            return Ok(ShadowDecision::NoisyTrajectory {
                choice: ShadowBackendChoice::Mps {
                    max_bond_dim: req.limits.auto_mps_bond_dim.value,
                },
                rule: RouteRule::OverStatevectorCapMps,
            });
        }

        validate_explicit_backend(req.kind, req.circuit, req.limits)?;
        let choice = match *req.kind {
            BackendKind::Statevector => ShadowBackendChoice::Statevector {
                accel: dispatch::Accel::Cpu,
            },
            #[cfg(feature = "gpu")]
            BackendKind::StatevectorGpu { .. } => ShadowBackendChoice::Statevector {
                accel: accel_for(req.kind, Family::Statevector, n),
            },
            BackendKind::Stabilizer => {
                if !pauli_only_prep {
                    return Err(PrismError::IncompatibleBackend {
                        backend: "Stabilizer".to_string(),
                        reason:
                            "Stabilizer noisy trajectories support Pauli/depolarizing channels only"
                                .to_string(),
                    });
                }
                ShadowBackendChoice::Stabilizer {
                    accel: dispatch::Accel::Cpu,
                }
            }
            BackendKind::Mps { max_bond_dim } => ShadowBackendChoice::Mps { max_bond_dim },
            _ => {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{:?}", req.kind),
                    reason: "noisy classical_shadows supports Auto, Statevector, Stabilizer, Mps, and DensityMatrix"
                        .to_string(),
                });
            }
        };
        return Ok(ShadowDecision::NoisyTrajectory {
            choice,
            rule: RouteRule::ExplicitBackend,
        });
    }

    if let Some(start) = req.initial_state {
        check_initial_state_len(start, n)?;
        match start {
            StartState::DensityMatrix(_) => {
                if is_dm_kind || req.kind.is_auto() {
                    let accel = accel_for(req.kind, Family::DensityMatrix, n);
                    return Ok(ShadowDecision::Backend {
                        choice: ShadowBackendChoice::DensityMatrix { accel },
                        rule: RouteRule::StartState,
                    });
                }
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{:?}", req.kind),
                    reason: "initial_density_matrix requires DensityMatrix or Auto".to_string(),
                });
            }
            StartState::Amplitudes(_) => {
                if is_dm_kind {
                    let accel = accel_for(req.kind, Family::DensityMatrix, n);
                    return Ok(ShadowDecision::Backend {
                        choice: ShadowBackendChoice::DensityMatrix { accel },
                        rule: RouteRule::StartState,
                    });
                }
                if req.kind.is_auto() || matches!(req.kind, BackendKind::Statevector) {
                    let accel = accel_for(req.kind, Family::Statevector, n);
                    return Ok(ShadowDecision::Backend {
                        choice: ShadowBackendChoice::Statevector { accel },
                        rule: RouteRule::StartState,
                    });
                }
                #[cfg(feature = "gpu")]
                if matches!(req.kind, BackendKind::StatevectorGpu { .. }) {
                    let accel = accel_for(req.kind, Family::Statevector, n);
                    return Ok(ShadowDecision::Backend {
                        choice: ShadowBackendChoice::Statevector { accel },
                        rule: RouteRule::StartState,
                    });
                }
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{:?}", req.kind),
                    reason: "classical_shadows with initial_state supports Auto, Statevector, or DensityMatrix".to_string(),
                });
            }
        }
    }

    let is_local_pauli = matches!(
        ensemble,
        crate::engines::shadow::ShadowEnsemble::LocalPauli
            | crate::engines::shadow::ShadowEnsemble::DerandomizedPauli { .. }
    );

    if req.kind.is_auto() {
        if is_local_pauli && !req.circuit.has_entangling_gates() {
            return Ok(ShadowDecision::Backend {
                choice: ShadowBackendChoice::ProductState,
                rule: RouteRule::NoEntanglingGates,
            });
        }
        if req.circuit.is_clifford_only() {
            let accel = accel_for(req.kind, Family::Stabilizer, n);
            return Ok(ShadowDecision::Backend {
                choice: ShadowBackendChoice::Stabilizer { accel },
                rule: RouteRule::CliffordOnly,
            });
        }
        if n <= req.limits.statevector_qubits.value {
            let accel = accel_for(req.kind, Family::Statevector, n);
            if matches!(accel, dispatch::Accel::Cpu)
                && n >= 20
                && crate::backend::real_statevector::circuit_is_real(req.circuit)
            {
                return Ok(ShadowDecision::Backend {
                    choice: ShadowBackendChoice::RealStatevector,
                    rule: RouteRule::RealStatevector,
                });
            }
            return Ok(ShadowDecision::Backend {
                choice: ShadowBackendChoice::Statevector { accel },
                rule: RouteRule::Default,
            });
        }
        return Ok(ShadowDecision::Backend {
            choice: ShadowBackendChoice::Mps {
                max_bond_dim: req.limits.auto_mps_bond_dim.value,
            },
            rule: RouteRule::OverStatevectorCapMps,
        });
    }

    validate_explicit_backend(req.kind, req.circuit, req.limits)?;
    let choice = match *req.kind {
        BackendKind::Statevector => ShadowBackendChoice::Statevector {
            accel: dispatch::Accel::Cpu,
        },
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => ShadowBackendChoice::Statevector {
            accel: accel_for(req.kind, Family::Statevector, n),
        },
        BackendKind::Stabilizer => ShadowBackendChoice::Stabilizer {
            accel: dispatch::Accel::Cpu,
        },
        #[cfg(feature = "gpu")]
        BackendKind::StabilizerGpu { .. } => ShadowBackendChoice::Stabilizer {
            accel: accel_for(req.kind, Family::Stabilizer, n),
        },
        BackendKind::Mps { max_bond_dim } => ShadowBackendChoice::Mps { max_bond_dim },
        BackendKind::DensityMatrix => ShadowBackendChoice::DensityMatrix {
            accel: dispatch::Accel::Cpu,
        },
        #[cfg(feature = "gpu")]
        BackendKind::DensityMatrixGpu { .. } => ShadowBackendChoice::DensityMatrix {
            accel: accel_for(req.kind, Family::DensityMatrix, n),
        },
        BackendKind::ProductState => {
            if !is_local_pauli {
                return Err(PrismError::IncompatibleBackend {
                    backend: "ProductState".to_string(),
                    reason: "ProductState supports LocalPauli classical shadows only".to_string(),
                });
            }
            ShadowBackendChoice::ProductState
        }
        _ => {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", req.kind),
                reason: "classical_shadows supports Auto, Statevector, Stabilizer, Mps, DensityMatrix, and ProductState".to_string(),
            });
        }
    };

    Ok(ShadowDecision::Backend {
        choice,
        rule: RouteRule::ExplicitBackend,
    })
}
