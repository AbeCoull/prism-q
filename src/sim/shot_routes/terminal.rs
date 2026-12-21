//! Terminal statevector, real statevector, and compiled-route shot/count sampling.

use super::*;
use crate::sim::*;

pub(in crate::sim) type TerminalStatevector = (StatevectorBackend, Vec<(usize, usize)>, bool);

pub(in crate::sim) fn prepare_terminal_statevector_backend(
    kind: &BackendKind,
    terminal: TerminalCircuit,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<TerminalStatevector> {
    let TerminalCircuit {
        circuit: stripped,
        meas_map,
    } = terminal;
    let (backend, expected_device, ()) =
        evolved_statevector(kind, &stripped, seed, limits, || Ok(()))?;
    Ok((backend, meas_map, expected_device))
}

pub(in crate::sim) fn sample_counts_from_sv_backend(
    backend: &StatevectorBackend,
    meas_map: &[(usize, usize)],
    bits: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<HashMap<Vec<u64>, u64>> {
    if backend.is_gpu_resident() {
        let walked = if meas_map.is_empty() || backend.walks_on_device(num_shots) {
            sample_counts_from_walk(meas_map, bits, num_shots, seed, |sorted| {
                backend.sample_sorted_on_device(sorted)
            })?
        } else {
            None
        };
        match walked {
            Some(counts) => Ok(counts),
            None => {
                let probs = backend.probabilities()?;
                Ok(sample_counts_from_probs(
                    &probs, meas_map, bits, num_shots, seed, limits,
                ))
            }
        }
    } else {
        Ok(sample_counts_from_state(
            backend.state_vector(),
            backend.probability_scale(),
            meas_map,
            bits,
            num_shots,
            seed,
            limits,
        ))
    }
}

pub(in crate::sim) fn sample_shots_from_sv_backend(
    backend: &StatevectorBackend,
    meas_map: &[(usize, usize)],
    bits: usize,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    let shots = if backend.is_gpu_resident() {
        let walked = if meas_map.is_empty() || backend.walks_on_device(num_shots) {
            sample_shots_from_walk(meas_map, bits, num_shots, seed, |sorted| {
                backend.sample_sorted_on_device(sorted)
            })?
        } else {
            None
        };
        match walked {
            Some(shots) => shots,
            None => {
                let probs = backend.probabilities()?;
                sample_shots_from_probs(&probs, meas_map, bits, num_shots, seed)
            }
        }
    } else {
        sample_shots_from_state(
            backend.state_vector(),
            backend.probability_scale(),
            meas_map,
            bits,
            num_shots,
            seed,
        )
    };
    Ok(ShotsResult::from_shots(shots, bits))
}

pub(in crate::sim) fn sample_counts_from_real_sv_backend(
    rsv: &crate::backend::real_statevector::RealStatevectorBackend,
    meas_map: &[(usize, usize)],
    bits: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<HashMap<Vec<u64>, u64>> {
    if rsv.is_gpu_resident() {
        let walked = if meas_map.is_empty() || rsv.walks_on_device(num_shots) {
            sample_counts_from_walk(meas_map, bits, num_shots, seed, |sorted| {
                rsv.sample_sorted_on_device(sorted)
            })?
        } else {
            None
        };
        match walked {
            Some(counts) => Ok(counts),
            None => {
                let probs = rsv.probabilities()?;
                Ok(sample_counts_from_probs(
                    &probs, meas_map, bits, num_shots, seed, limits,
                ))
            }
        }
    } else {
        Ok(sample_counts_from_real_state(
            rsv.real_state_vector(),
            meas_map,
            bits,
            num_shots,
            seed,
            limits,
        ))
    }
}

pub(in crate::sim) fn sample_shots_from_real_sv_backend(
    rsv: &crate::backend::real_statevector::RealStatevectorBackend,
    meas_map: &[(usize, usize)],
    bits: usize,
    num_shots: usize,
    seed: u64,
) -> ShotsResult {
    ShotsResult::from_shots(
        sample_shots_from_real_state(rsv.real_state_vector(), meas_map, bits, num_shots, seed),
        bits,
    )
}

/// Execute a circuit multiple times with explicit backend selection and return counts.
///
/// For Clifford circuits with terminal measurements and no resets, Auto,
/// Stabilizer, FactoredStabilizer, and explicit `StabilizerGpu` route through
/// the compiled sampler's optimized counting path. Explicit `StabilizerGpu`
/// carries its GPU context into the compiled sampler so large shot runs avoid
/// the raw tableau measurement round-trips. Other circuits fall back to
/// per-shot simulation with counting.
///
/// Optimized terminal statevector paths sample counts directly from the output
/// distribution. The distribution is equivalent to materializing shots first,
/// but finite seeded counts may differ from `run_shots_with(..., limits).counts()`.
pub(crate) fn run_counts_with(
    kind: BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<(HashMap<Vec<u64>, u64>, RunMetadata)> {
    #[cfg(feature = "distributed")]
    if kind.distributed_target().is_some() {
        let shots = run_shots_with(kind, circuit, num_shots, seed, limits)?;
        return Ok((shots.counts(), shots.metadata));
    }

    let folded = circuit.fold_static_guards();
    let circuit = folded.as_ref();
    let (route, probe) = decide_shots_with_probe(&kind, circuit, num_shots, limits)?;
    run_counts_for_route(
        kind,
        circuit,
        route,
        probe.map(Box::new),
        num_shots,
        seed,
        limits,
    )
}

pub(in crate::sim) fn run_counts_for_route(
    kind: BackendKind,
    circuit: &Circuit,
    route: ShotRoute,
    probe: Option<Box<crate::backend::sparse::SparseBackend>>,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<(HashMap<Vec<u64>, u64>, RunMetadata)> {
    let bits = circuit.num_classical_bits;
    let source = prepare_shot_source_for_route(&kind, circuit, route, probe, seed, limits)?;
    let Some(mut metadata) = source.metadata() else {
        let shots = run_shots_per_shot(
            kind,
            circuit,
            num_shots,
            seed,
            ShotRows::CountedOnly,
            limits,
        )?;
        return Ok((
            shots.counts(),
            shots.metadata.with_reason(RouteRule::PerShot),
        ));
    };
    let counts = match source {
        ShotSource::Compiled {
            mut sampler,
            meas_map,
            deferred,
        } => {
            if deferred {
                let packed = sampler.try_sample_bulk_packed(num_shots)?;
                let cbits: Vec<usize> = meas_map.iter().map(|&(_, c)| c).collect();
                shots::packed_shots_to_classical_counts(&packed, &cbits, bits, sampler.rank())
            } else {
                record_counts_to_classical_bits(
                    sampler.try_sample_counts(num_shots)?,
                    &meas_map,
                    bits,
                )
            }
        }
        ShotSource::TerminalStatevector {
            backend, meas_map, ..
        } => sample_counts_from_sv_backend(&backend, &meas_map, bits, num_shots, seed, limits)?,
        ShotSource::Native {
            mut backend,
            expected_device,
            meas_map,
        } => {
            if let crate::backend::BackendRef::RealStatevector(rsv) = backend.backend_ref() {
                metadata = native_metadata(&*backend, expected_device);
                sample_counts_from_real_sv_backend(rsv, &meas_map, bits, num_shots, seed, limits)?
            } else {
                let samples = backend.sample_basis_states(num_shots, seed)?;
                metadata = native_metadata(&*backend, expected_device);
                counts_from_basis_samples(&samples, &meas_map, bits)
            }
        }
        ShotSource::TerminalProbabilities {
            probs, meas_map, ..
        } => counts_of(sample_shots(&probs, &meas_map, bits, num_shots, seed), bits),
        ShotSource::Guarded(deferred) => {
            noise::run_counts_noisy_guarded(&deferred, num_shots, seed)?
        }
        ShotSource::TeleportedCompiled {
            mut sampler,
            meas_map,
        } => {
            record_counts_to_classical_bits(sampler.try_sample_counts(num_shots)?, &meas_map, bits)
        }
        ShotSource::OrbitQuotient { state, meas_map } => {
            let samples = state.sample_basis_states(num_shots, seed);
            counts_from_basis_samples(&samples, &meas_map, bits)
        }
        ShotSource::Subspace { engine, meas_map } => {
            let samples = engine.sample_basis_states(num_shots, seed);
            counts_from_basis_samples(&samples, &meas_map, bits)
        }
        ShotSource::FermionicGaussian {
            state, meas_map, ..
        } => fermionic::sample_counts(&state, &meas_map, bits, num_shots, seed),
        ShotSource::StabilizerRank(rewritten) => {
            let target = rewritten.as_deref().unwrap_or(circuit);
            let reason = if rewritten.is_some() {
                RouteRule::ZxPhaseTeleport
            } else {
                RouteRule::CliffordRegister
            };
            let result = stabilizer_rank::run_stabilizer_rank_shots_with_limits(
                target, num_shots, seed, limits,
            )?;
            metadata = result.metadata.clone().with_reason(reason);
            result.counts()
        }
        ShotSource::PerShot => unreachable!("handled above"),
    };
    Ok((counts, metadata.with_shots(num_shots)))
}

pub(in crate::sim) fn counts_of(
    shots: Vec<Vec<bool>>,
    num_classical_bits: usize,
) -> HashMap<Vec<u64>, u64> {
    ShotsResult::from_shots(shots, num_classical_bits).counts()
}

/// Execute a circuit multiple times with explicit backend selection.
pub(crate) fn run_shots_with(
    kind: BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    // The distributed backend runs every rank in lockstep, so shot execution
    // must not route through shortcuts that reshape the collective call
    // sequence. Dispatch directly.
    #[cfg(feature = "distributed")]
    if let Some(target) = kind.distributed_target() {
        return run_shots_distributed(target, circuit, num_shots, seed, limits).map(
            |mut result| {
                result.metadata.reason = RouteRule::ExplicitBackend;
                result
            },
        );
    }

    // Once per shots call, not per shot: a guard that cannot depend on a
    // measurement is resolved here so the sampling predicates below see the
    // circuit that actually runs. A circuit with no guard borrows through.
    let folded = circuit.fold_static_guards();
    let circuit = folded.as_ref();
    let (route, probe) = decide_shots_with_probe(&kind, circuit, num_shots, limits)?;
    run_shots_for_route(
        kind,
        circuit,
        route,
        probe.map(Box::new),
        num_shots,
        seed,
        limits,
    )
}

pub(in crate::sim) fn run_shots_for_route(
    kind: BackendKind,
    circuit: &Circuit,
    route: ShotRoute,
    probe: Option<Box<crate::backend::sparse::SparseBackend>>,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let bits = circuit.num_classical_bits;
    let source = prepare_shot_source_for_route(&kind, circuit, route, probe, seed, limits)?;
    let Some(mut metadata) = source.metadata() else {
        return run_shots_per_shot(
            kind,
            circuit,
            num_shots,
            seed,
            ShotRows::Exchangeable,
            limits,
        )
        .map(|mut result| {
            result.metadata.reason = RouteRule::PerShot;
            result
        });
    };
    let result = match source {
        ShotSource::Compiled {
            mut sampler,
            meas_map,
            ..
        } => {
            let packed = sampler.try_sample_bulk_packed(num_shots)?;
            ShotsResult::from_shots(
                packed_shots_to_classical_bits(&packed, &meas_map, bits),
                bits,
            )
        }
        ShotSource::TerminalStatevector {
            backend, meas_map, ..
        } => sample_shots_from_sv_backend(&backend, &meas_map, bits, num_shots, seed)?,
        ShotSource::Native {
            mut backend,
            expected_device,
            meas_map,
        } => {
            if let crate::backend::BackendRef::RealStatevector(rsv) = backend.backend_ref()
                && !rsv.is_gpu_resident()
            {
                metadata = native_metadata(&*backend, expected_device);
                sample_shots_from_real_sv_backend(rsv, &meas_map, bits, num_shots, seed)
            } else {
                let samples = backend.sample_basis_states(num_shots, seed)?;
                metadata = native_metadata(&*backend, expected_device);
                ShotsResult::from_shots(shots_from_basis_samples(&samples, &meas_map, bits), bits)
            }
        }
        ShotSource::TerminalProbabilities {
            probs, meas_map, ..
        } => ShotsResult::from_shots(sample_shots(&probs, &meas_map, bits, num_shots, seed), bits),
        ShotSource::Guarded(deferred) => {
            noise::run_shots_noisy_guarded(&deferred, num_shots, seed)?
        }
        ShotSource::TeleportedCompiled {
            mut sampler,
            meas_map,
        } => {
            let packed = sampler.try_sample_bulk_packed(num_shots)?;
            ShotsResult::from_shots(
                packed_shots_to_classical_bits(&packed, &meas_map, bits),
                bits,
            )
        }
        ShotSource::OrbitQuotient { state, meas_map } => {
            let samples = state.sample_basis_states(num_shots, seed);
            ShotsResult::from_shots(shots_from_basis_samples(&samples, &meas_map, bits), bits)
        }
        ShotSource::Subspace { engine, meas_map } => {
            let samples = engine.sample_basis_states(num_shots, seed);
            ShotsResult::from_shots(shots_from_basis_samples(&samples, &meas_map, bits), bits)
        }
        ShotSource::FermionicGaussian {
            state, meas_map, ..
        } => ShotsResult::from_shots(
            fermionic::sample_shots(&state, &meas_map, bits, num_shots, seed),
            bits,
        ),
        ShotSource::StabilizerRank(rewritten) => {
            let target = rewritten.as_deref().unwrap_or(circuit);
            let reason = if rewritten.is_some() {
                RouteRule::ZxPhaseTeleport
            } else {
                RouteRule::CliffordRegister
            };
            let result = stabilizer_rank::run_stabilizer_rank_shots_with_limits(
                target, num_shots, seed, limits,
            )?;
            metadata = result.metadata.clone().with_reason(reason);
            result
        }
        ShotSource::PerShot => unreachable!("handled above"),
    };
    Ok(result.with_metadata(metadata))
}
