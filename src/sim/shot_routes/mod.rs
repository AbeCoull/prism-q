//! Shot and count sampling dispatch across compiled, terminal, and per-shot paths.

pub(super) mod per_shot;
pub(super) mod terminal;

use super::*;
pub(super) use per_shot::{
    ShotRows, collect_shots, execute_noisy_shots, general_noise_plan, run_shots_per_shot,
};
#[cfg(feature = "distributed")]
pub(super) use per_shot::{run_noisy_shots_distributed, run_shots_distributed};
pub(super) use terminal::{
    prepare_terminal_statevector_backend, run_counts_for_route, run_shots_for_route,
    sample_counts_from_real_sv_backend, sample_counts_from_sv_backend,
    sample_shots_from_real_sv_backend, sample_shots_from_sv_backend,
};

pub(crate) use crate::engines::compiled::supports_compiled_measurement_sampling;
pub(super) use crate::engines::shots::fold_shots;

pub(super) fn supports_deferred_measurement_sampling(circuit: &Circuit) -> bool {
    circuit.is_clifford_only()
        && (circuit.has_resets() || !circuit.has_terminal_measurements_only())
        && circuit
            .instructions
            .iter()
            .any(|inst| matches!(inst, Instruction::Measure { .. }))
}

pub(super) fn is_clifford_sampler_kind(kind: &BackendKind) -> bool {
    if kind.is_auto() {
        return true;
    }
    match kind {
        BackendKind::Stabilizer | BackendKind::FactoredStabilizer => true,
        #[cfg(feature = "gpu")]
        BackendKind::StabilizerGpu { .. } => true,
        _ => false,
    }
}

pub(super) fn should_use_compiled_clifford_sampling(
    kind: &BackendKind,
    circuit: &Circuit,
    num_shots: usize,
) -> bool {
    num_shots >= 1
        && supports_compiled_measurement_sampling(circuit)
        && is_clifford_sampler_kind(kind)
}

pub(super) fn should_use_deferred_clifford_sampling(
    kind: &BackendKind,
    circuit: &Circuit,
    num_shots: usize,
) -> bool {
    num_shots >= 2
        && supports_deferred_measurement_sampling(circuit)
        && is_clifford_sampler_kind(kind)
}

pub(super) fn compile_measurements_for_kind(
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
) -> Result<compiled::CompiledSampler> {
    #[cfg(not(feature = "gpu"))]
    let _ = kind;

    let sampler = compiled::compile_measurements(circuit, seed)?;

    #[cfg(feature = "gpu")]
    if let BackendKind::StabilizerGpu { context } | BackendKind::AutoGpu { context } = kind {
        return Ok(sampler.with_gpu(context.clone()));
    }

    Ok(sampler)
}

/// The circuit an `Auto` per-shot run walks in place of `circuit`, once every route
/// ahead of the walk has declined: its parity ancillas folded into parity measurements
/// on the data qubits ([`rewrite_parity_ancillas`]).
pub(super) fn parity_rewrite(kind: &BackendKind, circuit: &Circuit) -> Option<Circuit> {
    if !kind.is_auto() {
        return None;
    }
    rewrite_parity_ancillas(circuit)
}

/// A source that answers every measurement in a circuit from a single state,
/// in the precedence [`prepare_shot_source`] applies. Shots and counts both
/// consume it, so the two cannot disagree about which shortcut applies.
pub(super) enum ShotSource {
    /// `deferred` marks a sampler built from the measure/reset-deferred
    /// rewrite, whose renumbered measurements only read through `meas_map`.
    Compiled {
        sampler: Box<compiled::CompiledSampler>,
        meas_map: Vec<(usize, usize)>,
        deferred: bool,
    },
    /// The deferred rewrite whose guarded Paulis land after the compiled sample.
    Guarded(Box<compiled::DeferredCircuit>),
    TeleportedCompiled {
        sampler: Box<compiled::CompiledSampler>,
        meas_map: Vec<(usize, usize)>,
    },
    OrbitQuotient {
        state: Box<crate::engines::orbit::OrbitState>,
        meas_map: Vec<(usize, usize)>,
    },
    Subspace {
        engine: Box<crate::engines::subspace::SubspaceEngine>,
        meas_map: Vec<(usize, usize)>,
    },
    FermionicGaussian {
        state: Box<crate::engines::fermionic_gaussian::AsSfgsState>,
        meas_map: Vec<(usize, usize)>,
        rule: RouteRule,
    },
    TerminalStatevector {
        backend: Box<StatevectorBackend>,
        expected_device: bool,
        meas_map: Vec<(usize, usize)>,
    },
    /// A backend that draws basis states from its own representation.
    Native {
        backend: Box<dyn Backend>,
        expected_device: bool,
        meas_map: Vec<(usize, usize)>,
    },
    /// Dense output distribution of the measurement-stripped circuit, with the
    /// provenance of the run that produced it.
    TerminalProbabilities {
        probs: Probabilities,
        meas_map: Vec<(usize, usize)>,
        metadata: RunMetadata,
    },
    /// Clifford register shots on the original circuit (`None`) or a rewrite from ZX phase
    /// teleportation.
    StabilizerRank(Option<Box<Circuit>>),
    PerShot,
}

impl ShotSource {
    /// Which engine will answer, decided by `prepare_shot_source` and read here
    /// so the shot and count entry points do not re-derive it. `None` for the
    /// per-shot route, which builds one backend per shot and stamps its own.
    fn metadata(&self) -> Option<RunMetadata> {
        match self {
            ShotSource::Compiled { .. } => Some(compiled_metadata()),
            ShotSource::Guarded(_) => Some(
                RunMetadata::exact(ResolvedBackend::CompiledStabilizer)
                    .with_engine(Engine::NoisyCompiledSampler)
                    .with_reason(RouteRule::CompiledCliffordSampler),
            ),
            ShotSource::TeleportedCompiled { .. } => Some(
                RunMetadata::exact(ResolvedBackend::CompiledStabilizer)
                    .with_engine(Engine::CompiledSampler)
                    .with_reason(RouteRule::ZxPhaseTeleport),
            ),
            ShotSource::OrbitQuotient { .. } => Some(
                RunMetadata::exact(ResolvedBackend::OrbitQuotient)
                    .with_reason(RouteRule::OrbitSymmetry),
            ),
            ShotSource::Subspace { .. } => Some(
                RunMetadata::exact(ResolvedBackend::Statevector)
                    .with_reason(RouteRule::TerminalStatevector),
            ),
            ShotSource::FermionicGaussian { state, rule, .. } => {
                Some(fermionic::state_metadata(state, *rule))
            }
            ShotSource::TerminalStatevector {
                backend,
                expected_device,
                ..
            } => Some(route_metadata(
                &**backend,
                *expected_device,
                RouteRule::TerminalStatevector,
            )),
            ShotSource::Native {
                backend,
                expected_device,
                ..
            } => Some(native_metadata(&**backend, *expected_device)),
            ShotSource::TerminalProbabilities { metadata, .. } => Some(metadata.clone()),
            ShotSource::StabilizerRank(rewritten) => Some(
                RunMetadata::exact(ResolvedBackend::StabilizerRank).with_reason(
                    if rewritten.is_some() {
                        RouteRule::ZxPhaseTeleport
                    } else {
                        RouteRule::CliffordRegister
                    },
                ),
            ),
            ShotSource::PerShot => None,
        }
    }
}

pub(super) fn compiled_metadata() -> RunMetadata {
    RunMetadata::exact(ResolvedBackend::CompiledStabilizer)
        .with_engine(Engine::CompiledSampler)
        .with_reason(RouteRule::CompiledCliffordSampler)
}

/// Provenance of a native sampler, read again after it samples: a tensor
/// network defers every contraction, so its truncation lands in that call.
fn native_metadata(backend: &dyn Backend, expected_device: bool) -> RunMetadata {
    route_metadata(backend, expected_device, RouteRule::NativeSampling)
}

#[cfg(test)]
thread_local! {
    pub(super) static NATIVE_SHOT_SOURCE_EXECUTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Select and prepare the sampling source for `circuit`.
///
/// Preparation is real work: compiling a sampler, building and running a
/// backend, or executing the stripped circuit once. Call once per entry point
/// and match on the result rather than re-deriving the choice.
#[cfg(test)]
pub(super) fn prepare_shot_source(
    kind: &BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotSource> {
    let (route, sparse_probe) = decide_shots_with_probe(kind, circuit, num_shots, limits)?;
    prepare_shot_source_for_route(
        kind,
        circuit,
        route,
        sparse_probe.map(Box::new),
        seed,
        limits,
    )
}

pub(super) fn prepare_shot_source_for_route(
    kind: &BackendKind,
    circuit: &Circuit,
    route: ShotRoute,
    sparse_probe: Option<Box<crate::backend::sparse::SparseBackend>>,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotSource> {
    match (route, sparse_probe) {
        (ShotRoute::Compiled(deferred), _) => {
            let source = deferred.as_ref().unwrap_or(circuit);
            Ok(ShotSource::Compiled {
                sampler: Box::new(compile_measurements_for_kind(kind, source, seed)?),
                meas_map: source.measurement_map(),
                deferred: deferred.is_some(),
            })
        }
        (ShotRoute::Guarded(deferred), _) => Ok(ShotSource::Guarded(deferred)),
        (ShotRoute::TeleportedCompiled(rewritten), _) => Ok(ShotSource::TeleportedCompiled {
            sampler: Box::new(compile_measurements_for_kind(kind, &rewritten, seed)?),
            meas_map: rewritten.measurement_map(),
        }),
        (ShotRoute::TeleportedRegister(rewritten), _) => {
            Ok(ShotSource::StabilizerRank(Some(rewritten)))
        }
        (ShotRoute::OrbitQuotient(terminal, probe), _) => {
            let state = crate::engines::orbit::OrbitState::simulate_from_probe(
                *probe,
                &crate::engines::orbit::OrbitOptions::default(),
            )?;
            Ok(ShotSource::OrbitQuotient {
                state: Box::new(state),
                meas_map: terminal.meas_map,
            })
        }
        (ShotRoute::Subspace(terminal, plan), _) => {
            let engine = crate::engines::subspace::SubspaceEngine::simulate(&plan)?;
            Ok(ShotSource::Subspace {
                engine: Box::new(engine),
                meas_map: terminal.meas_map,
            })
        }
        (
            ShotRoute::FermionicGaussian {
                max_rank,
                terminal,
                rule,
            },
            _,
        ) => {
            let state = crate::engines::fermionic_gaussian::AsSfgsState::simulate_for_sim(
                &terminal.circuit,
                max_rank,
                limits.min_fidelity_estimate,
            )?;
            Ok(ShotSource::FermionicGaussian {
                state: Box::new(state),
                meas_map: terminal.meas_map,
                rule,
            })
        }
        (ShotRoute::StabilizerRank, _) => Ok(ShotSource::StabilizerRank(None)),
        (ShotRoute::TerminalStatevector(terminal), _) => {
            let (backend, meas_map, expected_device) =
                prepare_terminal_statevector_backend(kind, terminal, seed, limits)?;
            Ok(ShotSource::TerminalStatevector {
                backend: Box::new(backend),
                expected_device,
                meas_map,
            })
        }
        (ShotRoute::Native(plan, terminal), sparse_probe) => {
            let expected_device = plan.is_gpu();
            let backend: Box<dyn Backend> = match sparse_probe {
                Some(sparse) => sparse,
                None => {
                    #[cfg(test)]
                    NATIVE_SHOT_SOURCE_EXECUTIONS.with(|c| c.set(c.get() + 1));
                    let mut backend = plan.build(seed, limits);
                    execute(
                        &mut *backend,
                        &terminal.circuit,
                        &SimOptions::classical_only(),
                    )?;
                    backend
                }
            };
            Ok(ShotSource::Native {
                backend,
                expected_device,
                meas_map: terminal.meas_map,
            })
        }
        (ShotRoute::TerminalProbabilities(terminal), _) => {
            let result = run_with_internal(
                kind.clone(),
                &terminal.circuit,
                seed,
                SimOptions::default(),
                limits,
            )?;
            Ok(match result.probabilities {
                Some(probs) => ShotSource::TerminalProbabilities {
                    probs,
                    meas_map: terminal.meas_map,
                    metadata: result.metadata,
                },
                None => ShotSource::PerShot,
            })
        }
        (ShotRoute::PerShot, _) => Ok(ShotSource::PerShot),
    }
}
