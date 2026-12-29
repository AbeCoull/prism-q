//! Core single-run execution pipeline, save recording, and route dispatch helpers.

use super::*;

pub(super) fn require_exact_mixture(kind: &BackendKind, terminal: &str) -> Result<()> {
    if kind.is_density_matrix() {
        return Ok(());
    }
    let reason = if terminal == "entanglement entropy" {
        "entanglement entropy requires a pure state without noise; a noisy circuit evolves a \
         mixed state, which has no Schmidt decomposition"
            .into()
    } else {
        format!(
            "{terminal} under a noise model reads the exact mixed state, which only the \
             density-matrix backend holds; select it, or average trajectories through `shots` \
             or `sample_counts`"
        )
    };
    Err(PrismError::IncompatibleBackend {
        backend: format!("{kind:?}"),
        reason,
    })
}

/// Gate for the terminals that answer from the state, mixed or pure, which
/// readout error is not part of.
///
/// The condition is the one under which a draw would actually differ. Entries
/// past the circuit's bit count never apply, matching what
/// `sample_exact_noisy_shots` consumes, so a model built for a wider circuit is
/// not rejected on bits this one does not have, and a zero-rate entry flips
/// nothing, so a sweep that starts at zero is not rejected at its first point.
pub(super) fn reject_readout_at(
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    terminal: &str,
) -> Result<()> {
    let inert = noise_model
        .readout
        .iter()
        .take(circuit.num_classical_bits)
        .all(|entry| entry.as_ref().is_none_or(|readout| readout.is_inert()));
    if inert {
        return Ok(());
    }
    Err(PrismError::InvalidParameter {
        message: format!(
            "{terminal} answers from the mixed state, which readout error is not part of: it \
             acts on the measurement record and is indexed by classical bit, not qubit. Drop \
             it from the model, or use `shots` or `sample_counts`, which apply it"
        ),
    })
}

pub(crate) use crate::backend::{expand_for_backend, fuse_for_backend};

/// Build the statevector `kind` selects, fuse `circuit` for it, initialize it, run
/// `before_apply`, then evolve the state. The hook sits after the `init` that rejects an
/// oversized register and before the `2^n` evolution. The flag reports whether a device
/// was requested.
pub(super) fn evolved_statevector<T>(
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
    limits: &ResolvedLimits,
    before_apply: impl FnOnce() -> Result<T>,
) -> Result<(StatevectorBackend, bool, T)> {
    let accel = accel_for(kind, Family::Statevector, circuit.num_qubits);
    let mut backend = build_statevector(&accel, seed, limits);
    let expanded = expand_for_backend(&backend, circuit);
    let fused = fuse_for_backend(&backend, &expanded);
    backend.init(fused.num_qubits, fused.num_classical_bits)?;
    let hooked = before_apply()?;
    backend.apply_instructions(&fused.instructions)?;
    Ok((backend, !matches!(accel, dispatch::Accel::Cpu), hooked))
}

/// [`apply_fused_circuit`] for a terminal that has nowhere to put a save.
///
/// Only [`Simulate::run`] returns save records, so every other terminal
/// declines a circuit carrying a save point rather than running it and
/// discarding what the points recorded.
pub(super) fn apply_fused_without_saves(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    terminal: &str,
) -> Result<()> {
    decline_saves(circuit, backend.name(), terminal)?;
    apply_fused_circuit(backend, circuit).map(|_| ())
}

/// Fuse `circuit` for `backend` and apply it, leaving initialization to the
/// caller. The start-state analogue of [`execute`], which owns the |0...0⟩ init.
pub(super) fn apply_fused_circuit(
    backend: &mut dyn Backend,
    circuit: &Circuit,
) -> Result<Vec<SaveRecord>> {
    let expanded = expand_for_backend(&*backend, circuit);
    let fused = fuse_for_backend(&*backend, &expanded);
    backend.check_stream_agreement(
        &circuit.instructions,
        &fused.instructions,
        circuit.num_qubits,
    )?;
    apply_recording_saves(backend, &fused.instructions)
}

/// Reject a result that turned out approximate, for a caller that opted out.
///
/// The backstop behind [`reject_if_inexact`], which decides from the
/// route before execution. Sparse Pauli dynamics truncates on coefficient
/// magnitudes it only learns while propagating, so whether it stayed exact is
/// not knowable before the run.
pub(super) fn ensure_exact_result(require_exact: bool, metadata: &RunMetadata) -> Result<()> {
    if require_exact && !metadata.is_exact() {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{:?}", metadata.backend),
            reason: "require_exact rejects an approximate result; this engine discarded state \
                     weight while running, which the route could not predict"
                .into(),
        });
    }
    Ok(())
}

/// The engine is named in the error, since a caller who asked for exactness
/// wants to know which one would have answered.
pub(super) fn reject_predicted_route(engine: Option<&str>) -> Result<()> {
    match engine {
        Some(engine) => Err(PrismError::IncompatibleBackend {
            backend: engine.into(),
            reason: "require_exact rejects a route that can discard state weight; drop the \
                     requirement to accept the approximation, which the result reports, or \
                     select a backend that represents this circuit exactly"
                .into(),
        }),
        None => Ok(()),
    }
}

/// `subject` names what needs the unitary circuit with its verb, so the
/// sentence reads for a plural terminal ("expectation values require") and for
/// a singular one ("a reduced density matrix requires").
pub(super) fn require_unitary_circuit(
    kind: &BackendKind,
    circuit: &Circuit,
    subject: &str,
) -> Result<()> {
    if has_nonunitary_or_classical_ops(circuit) {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: format!(
                "{subject} a unitary circuit without measurements, resets, or conditionals"
            ),
        });
    }
    Ok(())
}

/// [`require_unitary_circuit`] for the expectation terminals. When resets are the
/// only obstacle on another backend, the error names the density matrix, which
/// evolves them as channels.
pub(super) fn require_unitary_expectation_circuit(
    kind: &BackendKind,
    circuit: &Circuit,
) -> Result<()> {
    let checked = require_unitary_circuit(kind, circuit, "expectation values require");
    if checked.is_err()
        && !kind.is_density_matrix()
        && evolves_resets_as_channels(&BackendKind::DensityMatrix, circuit)
    {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "expectation values require a unitary circuit without measurements, \
                     resets, or conditionals; `BackendKind::DensityMatrix` evolves resets as \
                     channels"
                .into(),
        });
    }
    checked
}

/// Whether the expectation terminals evolve `circuit` on the density matrix with
/// its resets as channels: a density-matrix `kind`, a reset, and no measurement,
/// conditional, or region, each of which the unitary check still rejects.
pub(super) fn has_only_unitary_or_resets(circuit: &Circuit) -> bool {
    !circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Measure { .. } | Instruction::Conditional { .. } | Instruction::Region(_)
        )
    })
}

pub(super) fn evolves_resets_as_channels(kind: &BackendKind, circuit: &Circuit) -> bool {
    kind.is_density_matrix() && circuit.has_resets() && has_only_unitary_or_resets(circuit)
}

/// Provenance of a result read off the exact mixture: the density matrix,
/// placed wherever `kind` holds it.
pub(super) fn exact_mixture_metadata(kind: &BackendKind) -> RunMetadata {
    let metadata =
        RunMetadata::exact(ResolvedBackend::DensityMatrix).with_reason(RouteRule::ExactMixture);
    #[cfg(feature = "gpu")]
    if matches!(kind, BackendKind::DensityMatrixGpu { .. }) {
        let mut on_device = metadata;
        on_device.placement = Placement::Device;
        return on_device;
    }
    #[cfg(not(feature = "gpu"))]
    let _ = kind;
    metadata
}

/// Exact output distribution of `circuit` under `noise_model`, evolved once on
/// the density matrix. The mixture carries every measurement branch at once,
/// so it answers for a whole shot only when the measurements are terminal.
pub(super) fn exact_noisy_probabilities(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    initial_state: Option<StartState<'_>>,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Probabilities> {
    Ok(Probabilities::Dense(noise::density_matrix_probabilities(
        kind,
        circuit,
        noise_model,
        initial_state,
        seed,
        limits,
    )?))
}

/// Draw classical bits from the exact noisy distribution, then apply readout
/// error. Readout acts on the outcome rather than on the state, so it is not
/// carried by the distribution and has to be applied per draw, on a stream of
/// its own so it does not track the state draws.
pub(super) fn sample_exact_noisy_shots(
    probs: &Probabilities,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    num_shots: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    let bits = circuit.num_classical_bits;
    let mut shots = sample_shots(probs, &circuit.measurement_map(), bits, num_shots, seed);
    if noise_model.readout.iter().any(Option::is_some) {
        let readout = trajectory::written_readout(circuit, &noise_model.readout);
        let mut rng = trajectory::noise_rng(seed);
        for shot in &mut shots {
            trajectory::apply_readout_errors(shot, &readout, &mut rng);
        }
    }
    shots
}

#[inline]
pub(super) fn probs_only_result(
    probs: Vec<f64>,
    num_classical_bits: usize,
    metadata: RunMetadata,
) -> RunOutcome {
    RunOutcome {
        probabilities: Some(Probabilities::Dense(probs)),
        classical_bits: vec![false; num_classical_bits],
        metadata,
        saves: Vec::new(),
    }
}

use crate::circuit::decline_saves;

pub(super) fn try_backend_probabilities(backend: &dyn Backend) -> Result<Option<Probabilities>> {
    if let Some(factored) = backend.block_probabilities() {
        return Ok(Some(factored));
    }
    match backend.probabilities() {
        Ok(probs) => Ok(Some(Probabilities::Dense(probs))),
        Err(PrismError::BackendUnsupported { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Core execution: init, fuse, apply, extract.
pub(super) fn execute(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    opts: &SimOptions,
) -> Result<RunOutcome> {
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    let saves = apply_fused_circuit(backend, circuit)?;

    let probabilities = if opts.probabilities {
        try_backend_probabilities(backend)?
    } else {
        None
    };

    Ok(RunOutcome {
        classical_bits: backend.classical_results().to_vec(),
        probabilities,
        metadata: backend_metadata(backend),
        saves,
    })
}

/// Shared init → apply → extract logic.
pub(super) fn execute_circuit(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    opts: &SimOptions,
) -> Result<RunOutcome> {
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    let saves = apply_recording_saves(backend, &circuit.instructions)?;

    let probabilities = if opts.probabilities {
        try_backend_probabilities(backend)?
    } else {
        None
    };

    Ok(RunOutcome {
        classical_bits: backend.classical_results().to_vec(),
        probabilities,
        metadata: backend_metadata(backend),
        saves,
    })
}

/// Apply `instructions`, reading the state at each save point.
///
/// The stream is handed to the backend in the segments between save points, so
/// no backend implements a save and none can batch across one. A circuit with
/// no save points takes one call.
pub(super) fn apply_recording_saves(
    backend: &mut dyn Backend,
    instructions: &[Instruction],
) -> Result<Vec<SaveRecord>> {
    let first = instructions
        .iter()
        .position(|i| matches!(i, Instruction::Save { .. }));
    let Some(first) = first else {
        backend.apply_instructions(instructions)?;
        return Ok(Vec::new());
    };

    let mut saves = Vec::new();
    let mut start = 0;
    for (i, inst) in instructions.iter().enumerate().skip(first) {
        let Instruction::Save { spec, label, .. } = inst else {
            continue;
        };
        backend.apply_instructions(&instructions[start..i])?;
        saves.push(SaveRecord {
            label: label.clone(),
            value: read_save(backend, *spec, label)?,
        });
        start = i + 1;
    }
    backend.apply_instructions(&instructions[start..])?;
    Ok(saves)
}

/// Read one save off the backend that is mid-circuit.
///
/// Every spec maps to an export the backend already offers, so a backend that
/// cannot produce the requested form fails here with its own message rather
/// than needing a save implementation of its own.
pub(super) fn read_save(
    backend: &mut dyn Backend,
    spec: SaveSpec,
    label: &str,
) -> Result<SavedValue> {
    match spec {
        SaveSpec::StateVector => backend.export_statevector().map(SavedValue::StateVector),
        SaveSpec::Probabilities => backend.probabilities().map(SavedValue::Probabilities),
        SaveSpec::DensityMatrix => {
            let whole: Vec<usize> = (0..backend.num_qubits()).collect();
            backend
                .reduced_density_matrix(&whole)
                .map(SavedValue::DensityMatrix)
        }
    }
    .map_err(|err| name_save_error(err, label))
}

pub(super) fn name_save_error(mut error: PrismError, label: &str) -> PrismError {
    let text = match &mut error {
        PrismError::InvalidParameter { message } => message,
        PrismError::IncompatibleBackend { reason, .. } => reason,
        PrismError::BackendUnsupported { operation, .. } => operation,
        PrismError::ResourceLimit(limit) => &mut limit.operation,
        _ => return error,
    };
    *text = format!("save point `{label}`: {text}");
    error
}

/// Provenance read off the engine that ran, after it ran. Exactness and
/// placement are reports rather than predictions: the MPS bound reflects what
/// this run discarded, and the placement reflects where the amplitudes ended up
/// after any device fallback.
pub(super) fn route_metadata(
    backend: &dyn Backend,
    expected_device: bool,
    reason: RouteRule,
) -> RunMetadata {
    let mut metadata = backend_metadata(backend);
    metadata.reason = if expected_device && metadata.placement == Placement::Host {
        RouteRule::DeviceInitializationFallback
    } else {
        reason
    };
    metadata
}

pub(crate) use crate::backend::backend_metadata;

/// Build the backend `kind` selects and run the circuit on it. For a
/// pre-constructed backend, use [`run_on`].
pub(crate) fn run_with(
    kind: BackendKind,
    circuit: &Circuit,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    run_with_internal(kind, circuit, seed, SimOptions::default(), limits)
}

pub(super) fn run_with_internal(
    kind: BackendKind,
    circuit: &Circuit,
    seed: u64,
    opts: SimOptions,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    run_with_internal_checked(kind, circuit, seed, opts, limits, false)
}

pub(super) fn run_with_internal_checked(
    kind: BackendKind,
    circuit: &Circuit,
    seed: u64,
    opts: SimOptions,
    limits: &ResolvedLimits,
    require_exact: bool,
) -> Result<RunOutcome> {
    validate_explicit_backend(&kind, circuit, limits)?;
    // The distributed backend runs the whole circuit across ranks in lockstep.
    // Subsystem decomposition, Clifford+T, and temporal-Clifford shortcuts all
    // reshape execution per sub-block, which would desynchronize the collective
    // calls every rank must issue in the same order. Dispatch directly.
    #[cfg(feature = "distributed")]
    if let Some(target) = kind.distributed_target() {
        let mut backend = target.build(seed, limits);
        if opts.probabilities {
            // The gather cap follows from the register width alone, so a
            // register past it is rejected here rather than after the run has
            // been paid for. Same check `probabilities()` applies, so the
            // message does not depend on where it surfaced.
            let cap =
                crate::backend::dense_probability_len(backend.name(), circuit.num_qubits, limits)
                    .map(|_| ());
            backend.fail_together_local(cap)?;
        }
        return execute(&mut backend, circuit, &opts).map(|mut result| {
            result.metadata.reason = RouteRule::ExplicitBackend;
            result
        });
    }
    let route = plan_probability_route(&kind, circuit, limits);
    run_route_checked(&kind, circuit, seed, opts, &route, limits, require_exact)
}

/// Execute one seed of a planned probability route. Shot loops plan once and
/// call this per seed.
pub(super) fn run_route(
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
    opts: SimOptions,
    route: &ProbabilityRoute,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    run_route_checked(kind, circuit, seed, opts, route, limits, false)
}

pub(super) fn run_route_checked(
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
    opts: SimOptions,
    route: &ProbabilityRoute,
    limits: &ResolvedLimits,
    require_exact: bool,
) -> Result<RunOutcome> {
    match route {
        ProbabilityRoute::FactoredStabilizer => {
            let mut backend =
                crate::backend::factored_stabilizer::FactoredStabilizerBackend::with_limits(
                    seed, limits,
                );
            let fs_opts = if circuit.num_qubits >= usize::BITS as usize {
                SimOptions {
                    probabilities: false,
                }
            } else {
                opts
            };
            execute(&mut backend, circuit, &fs_opts).map(|mut r| {
                r.metadata.reason = backend_rule(kind, circuit, &BackendPlan::FactoredStabilizer);
                r
            })
        }
        ProbabilityRoute::Decomposed(components) => {
            reject_if_inexact(require_exact, kind, || {
                probability_route_exactness(kind, circuit, limits)
            })?;
            run_decomposed(kind, components, circuit, seed, &opts, limits).map(|mut r| {
                r.metadata.reason = RouteRule::IndependentBlocks;
                r
            })
        }
        ProbabilityRoute::TemporalClifford {
            has_partial_independence,
        } => match plan_temporal_clifford(kind, circuit, limits) {
            Some(tc) => run_temporal_clifford(&tc, seed, opts.probabilities).map(|mut r| {
                r.metadata.reason = RouteRule::TemporalCliffordPrefix;
                r
            }),
            None => run_direct(
                kind,
                circuit,
                seed,
                opts,
                *has_partial_independence,
                limits,
                require_exact,
            ),
        },
        ProbabilityRoute::Direct {
            has_partial_independence,
        } => run_direct(
            kind,
            circuit,
            seed,
            opts,
            *has_partial_independence,
            limits,
            require_exact,
        ),
    }
}

pub(super) fn run_direct(
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
    opts: SimOptions,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
    require_exact: bool,
) -> Result<RunOutcome> {
    let (route, sparse_probe) = resolve_with_probe(kind, circuit, has_partial_independence, limits);
    reject_if_inexact(require_exact, kind, || {
        execution_planned_exactness(&route, kind, circuit, limits)
    })?;
    if !matches!(route, ExecutionPlan::Backend(_)) {
        decline_saves(circuit, format_args!("{kind:?}"), "a probability-only run")?;
    }
    match route {
            ExecutionPlan::Backend(plan) => {
                if let Some(mut probe) = sparse_probe {
                    probe.finish_probe_measurements(circuit, seed)?;
                    let probabilities = if opts.probabilities {
                        try_backend_probabilities(&probe)?
                    } else {
                        None
                    };
                    let metadata =
                        route_metadata(&probe, plan.is_gpu(), backend_rule(kind, circuit, &plan));
                    return Ok(RunOutcome {
                        classical_bits: probe.classical_results().to_vec(),
                        probabilities,
                        metadata,
                        saves: Vec::new(),
                    });
                }
                let mut backend = plan.build(seed, limits);
                execute(&mut *backend, circuit, &opts).map(|mut r| {
                    r.metadata.reason = if plan.is_gpu() && r.metadata.placement == Placement::Host { RouteRule::DeviceInitializationFallback } else { backend_rule(kind, circuit, &plan) }; r
                })
            }
            ExecutionPlan::StabilizerRank => {
                if opts.probabilities {
                    crate::backend::statevector_probability_len(
                        "stabilizer_rank",
                        circuit.num_qubits,
                        limits,
                    )?;
                }
                let sr = stabilizer_rank::run_stabilizer_rank(circuit, seed)?;
                Ok(probs_only_result(
                    sr.probabilities,
                    circuit.num_classical_bits,
                    RunMetadata::exact(ResolvedBackend::StabilizerRank)
                        .with_reason(RouteRule::ExplicitBackend),
                ))
            }
            ExecutionPlan::FermionicGaussian { max_rank } => {
                let rule = if kind.is_auto() {
                    RouteRule::FermionicGaussian
                } else {
                    RouteRule::ExplicitBackend
                };
                fermionic::run_fermionic_gaussian(circuit, max_rank, seed, &opts, rule, limits)
            }
            ExecutionPlan::StochasticPauli { num_samples } => {
                Err(crate::error::PrismError::IncompatibleBackend {
                    backend: format!(
                        "{:?}",
                        BackendKind::StochasticPauli { num_samples }
                    ),
                    reason: "StochasticPauli produces marginal estimates only; use `simulate(...).marginals()`".into(),
                })
            }
            ExecutionPlan::DeterministicPauli { truncation } => {
                Err(crate::error::PrismError::IncompatibleBackend {
                    backend: format!(
                        "{:?}",
                        BackendKind::DeterministicPauli { truncation }
                    ),
                    reason: "DeterministicPauli produces marginals only; use `simulate(...).marginals()`".into(),
                })
            }
            ExecutionPlan::PauliPath => Err(reject_pauli_path("a single run")),
    }
}

/// Components to decompose with, and whether every gate is Clifford.
pub(super) type Decomposition = (Vec<Vec<usize>>, bool);

/// Independence analysis shared by the routing prelude in
/// `run_with_internal`, the shots slow path, and the terminal fast-path
/// candidacy. Returns the decomposition when full decomposition should fire,
/// plus the partial-independence flag otherwise.
pub(super) fn analyze_independence(circuit: &Circuit) -> (Option<Decomposition>, bool) {
    if circuit.num_qubits >= MIN_DECOMPOSITION_QUBITS {
        let subsystems = circuit.subsystems_and_clifford();
        let partial = subsystems.interaction.len() > 1;
        let components = subsystems.closed.unwrap_or(subsystems.interaction);
        if components.len() > 1 && should_decompose(&components, circuit.num_qubits) {
            return (Some((components, subsystems.clifford_only)), false);
        }
        return (None, partial);
    }
    (None, false)
}

/// T count after lowering of a Clifford+T circuit holding a T gate, guarded ones included.
pub(super) fn auto_clifford_t_count(circuit: &Circuit) -> Option<usize> {
    (circuit.is_clifford_plus_t() && circuit.has_t_gates()).then(|| circuit.t_count())
}

/// The named-gate form of a Clifford circuit that spells some gate as a matrix or an
/// angle, `U(pi/2, 0, pi)` or `Rz(pi/2)`. `None` when every gate is named already or
/// some gate is not Clifford, and on the narrow circuits `Auto` keeps on a dense run, by
/// the width rule its Clifford+T register follows.
///
/// Equal to `circuit` up to a global phase, so only a caller whose answer cannot show
/// one may run it in place of `circuit`.
pub(super) fn named_clifford_form(circuit: &Circuit, limits: &ResolvedLimits) -> Option<Circuit> {
    let n = circuit.num_qubits;
    if n < MIN_AUTO_CLIFFORD_REGISTER_QUBITS && n <= limits.statevector_qubits.value {
        return None;
    }
    if circuit.is_clifford_only() || !circuit.is_clifford_plus_t() || circuit.has_t_gates() {
        return None;
    }
    // The lowering reads a matrix as unitary and nothing before it checks that one is, so
    // a scaled matrix would lose its scale here.
    if crate::circuit::any_gate(&circuit.instructions, &mut |gate| !gate.has_unitary_2x2()) {
        return None;
    }
    crate::engines::stabilizer_rank::lower_clifford_t_circuit(circuit)
        .ok()
        .map(std::borrow::Cow::into_owned)
}
