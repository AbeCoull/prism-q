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
            _ => {}
        }
        if let Some(model) = self.noise_model {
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
        plan.peak_memory = estimate_buffers(&plan, self.circuit, query, self.noise_model.is_some());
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
    let kind = &request.kind;
    let circuit = request.circuit;
    let n = circuit.num_qubits;
    if let Query::GradientShift {
        hamiltonian,
        parameters,
    } = query
    {
        return inspect_shift(request, hamiltonian.terms(), parameters, limits);
    }
    if let Query::ExpectationSampled {
        observables,
        trajectories,
    } = query
    {
        return inspect_expectation_sampled(request, observables, trajectories, limits);
    }
    if matches!(query, Query::Expectation(_) | Query::Observable(_))
        && evolves_resets_as_channels(kind, circuit)
    {
        if let Some(model) = request.noise_model {
            reject_readout_at(circuit, model, "the planned terminal")?;
        }
        noise::validate_mixture_inputs(circuit, request.noise_model, request.initial_state)?;
        let rule = if request.noise_model.is_some() {
            RouteRule::ExactMixture
        } else if request.initial_state.is_some() {
            RouteRule::StartState
        } else {
            RouteRule::ExplicitBackend
        };
        return Ok(backend_plan(
            &plan_for_family(kind, Family::DensityMatrix, n, limits),
            kind,
            circuit,
            limits,
            rule,
        ));
    }
    let mpo_noisy_reset_expectation = matches!(kind, BackendKind::Mpo { .. })
        && request.noise_model.is_some()
        && matches!(query, Query::Expectation(_) | Query::Observable(_))
        && super::has_only_unitary_or_resets(circuit);
    if !mpo_noisy_reset_expectation
        && matches!(
            query,
            Query::Expectation(_)
                | Query::Observable(_)
                | Query::StateVector
                | Query::ReducedDensityMatrix(_)
                | Query::Entropy(_)
                | Query::Gradient { .. }
        )
    {
        require_unitary_circuit(kind, circuit, "the planned terminal requires")?;
    }
    if let BackendKind::PauliPath { epsilon, max_terms } = kind
        && matches!(query, Query::Expectation(_) | Query::Observable(_))
    {
        reject_pauli_path_initial_state(request.initial_state)?;
        if let Some(model) = request.noise_model {
            reject_readout_at(circuit, model, "expectation values")?;
        }
        let mut plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::ExplicitBackend);
        if (SpdTruncation::Threshold {
            epsilon: *epsilon,
            max_terms: *max_terms,
        })
        .can_discard()
        {
            plan.exactness = PlannedExactness::Approximate {
                bound_reported: false,
            };
        }
        if let Err(err) = unified_pauli::validate_pauli_circuit(circuit, "PauliPath", true) {
            plan.would_fail = Some(err);
        } else if let Some(model) = request.noise_model
            && let Err(err) = unified_pauli::validate_pauli_path_noise(model, "PauliPath")
        {
            plan.would_fail = Some(err);
        }
        return Ok(plan);
    }
    if let Some(model) = request.noise_model {
        if let BackendKind::Mpo { max_bond_dim } = kind {
            if matches!(query, Query::StateVector | Query::Gradient { .. }) {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{kind:?}"),
                    reason: "this terminal requires a pure state without noise".into(),
                });
            }
            if matches!(query, Query::Shots(_) | Query::Counts(_)) {
                if request.initial_state.is_some() {
                    return Err(reject_initial_state(
                        kind,
                        "shot sampling",
                        "noise trajectories start from the zero state",
                    ));
                }
            } else {
                reject_mpo_initial_state(request.initial_state)?;
                let terminal = if matches!(query, Query::Entropy(_)) {
                    "entanglement entropy"
                } else {
                    "the planned terminal"
                };
                reject_readout_at(circuit, model, terminal)?;
            }
            if matches!(query, Query::Entropy(_)) {
                return Err(PrismError::BackendUnsupported {
                    backend: "mpo".into(),
                    operation: "Schmidt values of a mixed state".into(),
                });
            }
            model.validate_for(circuit)?;
            model.ensure_memoryless("mpo")?;
            let backend = BackendPlan::Mpo {
                max_bond_dim: *max_bond_dim,
            };
            let mut p = backend_plan(&backend, kind, circuit, limits, RouteRule::ExplicitBackend);
            if !circuit.has_terminal_measurements_under_reset_channel() {
                p.would_fail = Some(PrismError::IncompatibleBackend {
                    backend: "Mpo".into(),
                    reason: "MPO mixed-state evolution holds every branch at once; move \
                             measurements to the end of the circuit without classical conditionals"
                        .into(),
                });
            } else if let Err(err) = dispatch::validate_mpo_circuit(circuit) {
                p.would_fail = Some(err);
            } else if let Query::ReducedDensityMatrix(qubits) = query {
                p.would_fail = check_diagnostic_width(
                    "mpo",
                    Diagnostic::ReducedDensityMatrix,
                    qubits.len(),
                    limits,
                )
                .err();
            } else if matches!(query, Query::Run) {
                p.would_fail = crate::backend::dense_probability_len("mpo", n, limits).err();
            }
            return Ok(p);
        }
        if matches!(query, Query::Shots(_) | Query::Counts(_)) {
            if request.initial_state.is_some() {
                return Err(reject_initial_state(
                    kind,
                    "shot sampling",
                    "noise trajectories start from the zero state",
                ));
            }
            return Ok(match decide_noisy(kind, circuit, model, limits)? {
                NoisyRoute::Mixture => {
                    let mut p = backend_plan(
                        &plan_for_family(kind, Family::DensityMatrix, n, limits),
                        kind,
                        circuit,
                        limits,
                        RouteRule::ExactMixture,
                    );
                    if p.would_fail.is_none() {
                        p.would_fail = crate::backend::statevector_probability_len(
                            "density_matrix",
                            n,
                            limits,
                        )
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
                            deferred.guarded.is_empty()
                                && noise::use_frame_sampler(&deferred.circuit)
                        }
                        None => noise::use_frame_sampler(circuit),
                    };
                    p.engine = Some(if frame {
                        Engine::FrameSampler
                    } else {
                        Engine::NoisyCompiledSampler
                    });
                    p
                }
                NoisyRoute::Trajectory(backend) => {
                    backend_plan(&backend, kind, circuit, limits, RouteRule::PerShot)
                }
            });
        }
        if matches!(query, Query::StateVector | Query::Gradient { .. }) {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{kind:?}"),
                reason: "this terminal requires a pure state without noise".into(),
            });
        }
        let terminal = if matches!(query, Query::Entropy(_)) {
            "entanglement entropy"
        } else {
            "the planned terminal"
        };
        if matches!(query, Query::Run | Query::Marginals) {
            require_exact_mixture(kind, terminal)?;
            reject_readout_at(circuit, model, terminal)?;
        } else {
            reject_readout_at(circuit, model, terminal)?;
            let auto_pauli_obs = match query {
                Query::Expectation(observables) => Some(observables.len()),
                Query::Observable(observable) => Some(observable.terms().len()),
                _ => None,
            };
            if let Some(num_obs) = auto_pauli_obs
                && kind.is_auto()
                && request.initial_state.is_none()
                && fingerprint::should_auto_pauli_path(circuit, model, num_obs)
            {
                let mut plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::NoisyPauliPath);
                plan.exactness = PlannedExactness::Approximate {
                    bound_reported: false,
                };
                return Ok(plan);
            }
            require_exact_mixture(kind, terminal)?;
        }
        if matches!(query, Query::Entropy(_)) {
            return Err(PrismError::BackendUnsupported {
                backend: "density_matrix".into(),
                operation: "Schmidt values of a mixed state".into(),
            });
        }
        noise::validate_mixture_inputs(circuit, Some(model), request.initial_state)?;
        let backend = plan_for_family(kind, Family::DensityMatrix, n, limits);
        if let Query::ReducedDensityMatrix(qubits) = query {
            check_diagnostic_width(
                "density_matrix",
                Diagnostic::ReducedDensityMatrix,
                qubits.len(),
                limits,
            )?;
        }
        let mut plan = backend_plan(&backend, kind, circuit, limits, RouteRule::ExactMixture);
        check_diagnostic_plan_caps(&mut plan, &backend, query, n, limits);
        if matches!(query, Query::Marginals) && plan.would_fail.is_none() {
            plan.would_fail =
                crate::backend::statevector_probability_len("density_matrix", n, limits).err();
        }
        return Ok(plan);
    }
    if let Some(state) = request.initial_state {
        if matches!(query, Query::Gradient { .. }) {
            return Err(reject_initial_state(
                kind,
                "the adjoint gradient",
                "the backward pass reconstructs the zero state",
            ));
        }
        if matches!(query, Query::Shots(_) | Query::Counts(_))
            && circuit.has_terminal_measurements_only()
            && !circuit.has_resets()
        {
            validate_explicit_backend(kind, &circuit.without_measurements(), limits)?;
        } else {
            validate_explicit_backend(kind, circuit, limits)?;
        }
        check_initial_state_len(state, n)?;
        match state {
            StartState::Amplitudes(a) => crate::backend::validate_initial_amplitudes(a)?,
            StartState::DensityMatrix(rho) => {
                crate::backend::validate_initial_density_matrix(rho)?;
            }
        }
        let backend = initial_state_plan(kind, n, state, limits)?;
        let mut plan = backend_plan(&backend, kind, circuit, limits, RouteRule::StartState);
        match query {
            Query::StateVector | Query::ReducedDensityMatrix(_) | Query::Entropy(_) => {
                require_unitary_circuit(kind, circuit, "state diagnostics require")?;
                let (diagnostic, width) = match query {
                    Query::StateVector => (Diagnostic::StateVector, n),
                    Query::ReducedDensityMatrix(q) => (Diagnostic::ReducedDensityMatrix, q.len()),
                    Query::Entropy(q) => (Diagnostic::Entropy, q.len()),
                    _ => unreachable!(),
                };
                check_diagnostic_width("plan", diagnostic, width, limits)?;
                if !plan_answers(&backend, diagnostic) {
                    plan.would_fail = Some(PrismError::BackendUnsupported {
                        backend: format!("{:?}", plan.backend),
                        operation: diagnostic.terminal().into(),
                    });
                }
                check_diagnostic_plan_caps(&mut plan, &backend, query, n, limits);
            }
            Query::Shots(_) | Query::Counts(_)
                if circuit.has_terminal_measurements_only()
                    && !circuit.has_resets()
                    && plan.would_fail.is_none()
                    && backend.resolved() == ResolvedBackend::DensityMatrix =>
            {
                plan.would_fail =
                    crate::backend::statevector_probability_len("density_matrix", n, limits).err();
            }
            _ => {}
        }
        return Ok(plan);
    }
    match query {
        Query::Run => inspect_probability(kind, circuit, limits, true, false),
        Query::Shots(count) | Query::Counts(count) => {
            #[cfg(feature = "distributed")]
            if matches!(kind, BackendKind::StatevectorDistributed { .. }) {
                return Ok(backend_plan(
                    &resolve_backend(kind, circuit, false, limits),
                    kind,
                    circuit,
                    limits,
                    RouteRule::ExplicitBackend,
                ));
            }
            let folded = circuit.fold_static_guards();
            let circuit = folded.as_ref();
            match decide_shots(kind, circuit, count, limits)? {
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
                ShotRoute::StabilizerRank => {
                    let mut p =
                        Plan::new(ResolvedBackend::StabilizerRank, RouteRule::CliffordRegister);
                    if let Err(err) = stabilizer_rank::validate_shots_circuit(circuit) {
                        p.would_fail = Some(err);
                    } else {
                        p.units_per_shot = stabilizer_rank::register_units_per_shot(circuit);
                        if p.units_per_shot.is_none()
                            && stabilizer_rank::would_use_fastnorm(circuit, limits)
                        {
                            p.exactness = PlannedExactness::Approximate {
                                bound_reported: false,
                            };
                        }
                    }
                    Ok(p)
                }
                ShotRoute::TerminalStatevector(_) => Ok(backend_plan(
                    &plan_for_family(kind, Family::Statevector, n, limits),
                    kind,
                    circuit,
                    limits,
                    RouteRule::TerminalStatevector,
                )),
                ShotRoute::Native(backend, _) => Ok(backend_plan(
                    &backend,
                    kind,
                    circuit,
                    limits,
                    RouteRule::NativeSampling,
                )),
                ShotRoute::TerminalProbabilities(terminal) => {
                    let mut p = inspect_probability(kind, &terminal.circuit, limits, true, false)?;
                    if p.would_fail.is_none() {
                        p.would_fail =
                            check_probability_width(&p, terminal.circuit.num_qubits, limits, false)
                                .err();
                    }
                    let fallback = inspect_per_shot_plan(kind, circuit, limits)?;
                    p.fallbacks.push(PlanFallback {
                        backend: fallback.backend,
                        rule: RouteRule::PerShot,
                        exactness: fallback.exactness,
                        placement: fallback.placement,
                        would_fail: fallback.would_fail,
                    });
                    Ok(p)
                }
                ShotRoute::PerShot => inspect_per_shot_plan(kind, circuit, limits),
            }
        }
        Query::Marginals => inspect_marginal(
            decide_marginals(kind, circuit, limits)?,
            kind,
            circuit,
            limits,
        ),
        Query::Expectation(observables) => inspect_expectation(
            decide_expectations(kind, circuit, observables, limits)?,
            kind,
            circuit,
            limits,
        ),
        Query::Observable(observable) => {
            if grouped_statevector(kind, circuit, limits) {
                require_unitary_expectation_circuit(kind, circuit)?;
                Ok(backend_plan(
                    &plan_for_family(kind, Family::Statevector, n, limits),
                    kind,
                    circuit,
                    limits,
                    if kind.is_auto() {
                        RouteRule::Default
                    } else {
                        RouteRule::ExplicitBackend
                    },
                ))
            } else {
                inspect_expectation(
                    decide_expectations(kind, circuit, &observable_vecs(observable), limits)?,
                    kind,
                    circuit,
                    limits,
                )
            }
        }
        Query::StateVector | Query::ReducedDensityMatrix(_) | Query::Entropy(_) => {
            require_unitary_circuit(kind, circuit, "state diagnostics require")?;
            let diagnostic = match query {
                Query::StateVector => Diagnostic::StateVector,
                Query::ReducedDensityMatrix(_) => Diagnostic::ReducedDensityMatrix,
                _ => Diagnostic::Entropy,
            };
            let (backend, rule) = decide_diagnostic(kind, circuit, None, diagnostic, limits)?;
            let mut p = backend_plan(&backend, kind, circuit, limits, rule);
            if !plan_answers(&backend, diagnostic) {
                p.would_fail = Some(PrismError::BackendUnsupported {
                    backend: format!("{:?}", p.backend),
                    operation: diagnostic.terminal().into(),
                });
            }
            check_diagnostic_plan_caps(&mut p, &backend, query, n, limits);
            Ok(p)
        }
        Query::Gradient { .. } => {
            require_unitary_circuit(kind, circuit, "adjoint gradients require")?;
            if !(kind.is_auto() || matches!(kind, BackendKind::Statevector)) {
                return Err(PrismError::IncompatibleBackend { backend: format!("{kind:?}"), reason: "adjoint gradients run on the statevector backend; select Auto or Statevector".into() });
            }
            if circuit.instructions.iter().any(|inst| {
                matches!(
                    inst,
                    Instruction::Gate {
                        gate: crate::gates::Gate::QftBlock { .. },
                        ..
                    }
                )
            }) {
                return Err(PrismError::IncompatibleBackend { backend: "Statevector".into(), reason: "adjoint gradients do not support QftBlock; expand it to primitive gates first".into() });
            }
            Ok(backend_plan(
                &plan_for_family(&BackendKind::Statevector, Family::Statevector, n, limits),
                kind,
                circuit,
                limits,
                if kind.is_auto() {
                    RouteRule::Default
                } else {
                    RouteRule::ExplicitBackend
                },
            ))
        }
        Query::GradientShift { .. } | Query::ExpectationSampled { .. } => {
            unreachable!("handled above")
        }
    }
}

fn inspect_expectation_sampled<S>(
    request: &Simulate<'_, S>,
    observables: &[Vec<PauliTerm>],
    trajectories: usize,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    let kind = &request.kind;
    let circuit = request.circuit;
    if kind.is_density_matrix() {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "density matrix evaluates the exact mixture directly; use \
                     expectation_values_reported() instead of expectation_values_sampled()"
                .into(),
        });
    }
    if circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Measure { .. } | Instruction::Conditional { .. } | Instruction::Region(_)
        )
    }) {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "sampled expectation values require a circuit without measurements or \
                     conditionals"
                .into(),
        });
    }
    let initial_amps = match request.initial_state {
        None => None,
        Some(start @ StartState::Amplitudes(amps)) => {
            check_initial_state_len(start, circuit.num_qubits)?;
            crate::backend::validate_initial_amplitudes(amps)?;
            Some(amps)
        }
        Some(StartState::DensityMatrix(_)) => {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{kind:?}"),
                reason: "sampled expectation values evolve pure-state trajectories and \
                         cannot start from a density matrix"
                    .into(),
            });
        }
    };
    let empty_noise;
    let noise_model = match request.noise_model {
        Some(model) => {
            reject_readout_at(circuit, model, "sampled expectation values")?;
            if model.has_leakage() {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{kind:?}"),
                    reason: "sampled expectation values do not support leakage channels; \
                             a Pauli observable is only defined on the computational subspace"
                        .into(),
                });
            }
            model
        }
        None => {
            empty_noise = NoiseModel::noiseless_for(circuit);
            &empty_noise
        }
    };
    let build_trajectory = || -> Result<Plan> {
        let backend = match initial_amps {
            Some(amps) => decide_noisy_initial_state(
                kind,
                circuit,
                noise_model,
                StartState::Amplitudes(amps),
                limits,
            )?,
            None => decide_noisy_program(kind, circuit, noise_model, limits)?,
        };
        let mut plan = backend_plan(&backend, kind, circuit, limits, RouteRule::PerShot);
        plan.exactness = PlannedExactness::Estimated {
            samples: trajectories,
        };
        Ok(plan)
    };
    if kind.is_auto()
        && initial_amps.is_none()
        && !circuit.has_resets()
        && let Some(model) = request.noise_model
        && fingerprint::should_auto_pauli_path(circuit, model, observables.len())
    {
        let mut pauli_plan = Plan::new(ResolvedBackend::PauliPath, RouteRule::NoisyPauliPath);
        pauli_plan.exactness = PlannedExactness::Approximate {
            bound_reported: false,
        };
        if let Ok(fallback) = build_trajectory() {
            pauli_plan.fallbacks.push(PlanFallback {
                backend: fallback.backend,
                rule: RouteRule::PerShot,
                exactness: fallback.exactness,
                placement: fallback.placement,
                would_fail: fallback.would_fail,
            });
        }
        return Ok(pauli_plan);
    }
    build_trajectory()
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
            } else if p.would_fail.is_none() && p.placement == Placement::Device {
                let readback_width = match p.backend {
                    ResolvedBackend::Statevector => Some(("statevector", n)),
                    ResolvedBackend::DensityMatrix => Some(("density_matrix", 2 * n)),
                    _ => None,
                };
                if let Some((name, width)) = readback_width
                    && let Err(error) = crate::backend::dense_statevector_len(
                        name,
                        "reduced density matrix GPU readback",
                        width,
                        limits,
                    )
                {
                    p.would_fail = Some(error);
                }
            }
        }
        Query::Entropy(q) if p.would_fail.is_none() => {
            #[cfg(feature = "distributed")]
            let handled_distributed = if let BackendPlan::Distributed(ctx) = backend {
                let side = q.len().min(n.saturating_sub(q.len()));
                if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                    "distributed_statevector",
                    "Schmidt values",
                    side,
                    limits,
                ) {
                    p.would_fail = Some(error);
                } else {
                    let rank_bits = ctx.size().trailing_zeros() as usize;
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
                    if let Err(error) =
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
    if matches!(kind, BackendKind::StatevectorDistributed { .. }) {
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
    match backend {
        BackendPlan::Mps {
            max_bond_dim,
            exact,
        } if !exact && !circuit.is_sparse_friendly() => {
            let exact_auto = kind.is_auto()
                && circuit.num_qubits <= limits.statevector_qubits.value
                && dispatch::exact_mps_bond_bound(circuit, *max_bond_dim)
                    .is_some_and(|b| b <= *max_bond_dim);
            if !exact_auto {
                p.exactness = PlannedExactness::Approximate {
                    bound_reported: true,
                };
            }
        }
        BackendPlan::Mpo { .. } if !circuit.is_sparse_friendly() => {
            p.exactness = PlannedExactness::Approximate {
                bound_reported: false,
            }
        }
        BackendPlan::Camps { .. }
            if !(circuit.is_clifford_only() || circuit.is_sparse_friendly()) =>
        {
            p.exactness = PlannedExactness::Approximate {
                bound_reported: true,
            }
        }
        BackendPlan::TensorNetwork { tolerance: Some(_) } => {
            p.exactness = PlannedExactness::Approximate {
                bound_reported: true,
            }
        }
        BackendPlan::TensorNetworkBp { .. } if !circuit.is_sparse_friendly() => {
            p.exactness = PlannedExactness::Approximate {
                bound_reported: false,
            }
        }
        _ => {}
    }
    use crate::limits::LimitKnob;
    let allocation = match backend {
        BackendPlan::Statevector { .. } if !backend.is_gpu() => {
            Some((limits.statevector_qubits, LimitKnob::StatevectorQubits))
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
    if let BackendPlan::Distributed(context) = backend {
        let size = context.size();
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
            }
        }
    }
    #[cfg(feature = "gpu")]
    if matches!(
        backend,
        BackendPlan::Statevector {
            accel: dispatch::Accel::Gpu { soft: true, .. }
        } | BackendPlan::Stabilizer {
            accel: dispatch::Accel::Gpu { soft: true, .. },
            ..
        } | BackendPlan::DensityMatrix {
            accel: dispatch::Accel::Gpu { soft: true, .. }
        }
    ) {
        p.fallbacks.push(PlanFallback {
            backend: p.backend,
            rule: RouteRule::DeviceInitializationFallback,
            exactness: p.exactness,
            placement: Placement::Host,
            would_fail: None,
        });
    }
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

fn inspect_expectation(
    route: ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    let rule = expectation_rule(&route, kind);
    Ok(match route {
        ExpectationRoute::Stochastic(samples) => {
            let mut p = Plan::new(ResolvedBackend::StochasticPauli, rule);
            p.exactness = PlannedExactness::Estimated { samples };
            p.would_fail =
                unified_pauli::validate_pauli_circuit(circuit, "StochasticPauli", false).err();
            p
        }
        ExpectationRoute::Deterministic(truncation) => {
            let mut p = pauli_plan(truncation, rule);
            p.would_fail =
                unified_pauli::validate_pauli_circuit(circuit, "DeterministicPauli", true).err();
            p
        }
        ExpectationRoute::Register(_) => Plan::new(ResolvedBackend::StabilizerRank, rule),
        ExpectationRoute::Tensor(planned, _) => {
            let mut plan = Plan::new(ResolvedBackend::TensorNetwork, rule);
            plan.would_fail = planned.failure().cloned();
            plan
        }
        ExpectationRoute::Statevector => backend_plan(
            &plan_for_family(kind, Family::Statevector, circuit.num_qubits, limits),
            kind,
            circuit,
            limits,
            rule,
        ),
        ExpectationRoute::Native(backend) => backend_plan(&backend, kind, circuit, limits, rule),
    })
}

fn inspect_marginal(
    route: MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<Plan> {
    match route {
        MarginalRoute::Stochastic(samples) => {
            let mut p = Plan::new(ResolvedBackend::StochasticPauli, RouteRule::ExplicitBackend);
            p.exactness = PlannedExactness::Estimated { samples };
            p.would_fail =
                unified_pauli::validate_pauli_circuit(circuit, "StochasticPauli", false).err();
            Ok(p)
        }
        MarginalRoute::Deterministic(truncation) => {
            let mut p = pauli_plan(truncation, RouteRule::ExplicitBackend);
            p.would_fail =
                unified_pauli::validate_pauli_circuit(circuit, "DeterministicPauli", true).err();
            Ok(p)
        }
        MarginalRoute::Register(_) => Ok(Plan::new(
            ResolvedBackend::StabilizerRank,
            RouteRule::CliffordRegister,
        )),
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
        MarginalRoute::Tensor(planned, rule) => {
            let mut plan = Plan::new(ResolvedBackend::TensorNetwork, rule);
            plan.would_fail = planned.failure().cloned();
            Ok(plan)
        }
        MarginalRoute::Native(backend) => Ok(backend_plan(
            &backend,
            kind,
            circuit,
            limits,
            backend_rule(kind, circuit, &backend),
        )),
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

pub(super) fn require_exact_expectation(
    route: &ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    let approximate = match route {
        ExpectationRoute::Stochastic(_) => true,
        ExpectationRoute::Deterministic(t) => t.can_discard(),
        ExpectationRoute::Native(b) => {
            backend_plan(b, kind, circuit, limits, RouteRule::Default).exactness
                != PlannedExactness::Exact
        }
        _ => false,
    };
    let backend = match route {
        ExpectationRoute::Stochastic(_) => "StochasticPauli".into(),
        ExpectationRoute::Deterministic(_) => "DeterministicPauli".into(),
        ExpectationRoute::Native(b) => approximation_name(kind, b.resolved()),
        _ => String::new(),
    };
    reject_predicted_route(approximate.then_some(backend.as_str()))
}

pub(super) fn require_exact_marginal(
    route: &MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    let approximate = match route {
        MarginalRoute::Stochastic(_) => true,
        MarginalRoute::Deterministic(t) => t.can_discard(),
        MarginalRoute::Native(b) => {
            backend_plan(b, kind, circuit, limits, RouteRule::Default).exactness
                != PlannedExactness::Exact
        }
        MarginalRoute::Probabilities => approximate_route_name(kind, circuit, limits).is_some(),

        _ => false,
    };
    let backend = match route {
        MarginalRoute::Stochastic(_) => "StochasticPauli".into(),
        MarginalRoute::Deterministic(_) => "DeterministicPauli".into(),
        MarginalRoute::Native(b) => approximation_name(kind, b.resolved()),
        MarginalRoute::Probabilities => approximate_route_name(kind, circuit, limits)
            .unwrap_or_default()
            .into(),
        _ => String::new(),
    };
    reject_predicted_route(approximate.then_some(backend.as_str()))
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
        prepared_route(&request.kind, request.circuit, request.limits.as_ref())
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

pub(super) fn approximation_name(kind: &BackendKind, backend: ResolvedBackend) -> String {
    if backend == ResolvedBackend::TensorNetwork
        && matches!(kind, BackendKind::TensorNetworkBounded { .. })
    {
        "TensorNetworkBounded".into()
    } else {
        format!("{backend:?}")
    }
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
