//! Monte Carlo trajectory execution for noisy circuits: one pure-state
//! simulation per shot, sampling a noise branch after each instruction, or one
//! per distinct error pattern when every shot's Pauli errors can be drawn first.

mod channels;
mod evolve;
mod grouped;
mod prefix;
mod prepared;

#[cfg(test)]
mod tests;

use num_complex::Complex64;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::Backend;
use crate::circuit::Circuit;
#[cfg(feature = "bench-internal")]
use crate::circuit::noise::NoiseChannel;
use crate::circuit::noise::NoiseModel;
use crate::engines::shots::ShotsResult;
use crate::error::Result;

use channels::FrameEvents;
pub(crate) use channels::ShotMemory;
#[cfg(test)]
pub(crate) use channels::standard_normals;
#[cfg(feature = "bench-internal")]
use channels::{
    NoiseEvents, apply_noise_event, damping_host_decided, kraus_host_decided, thermal_host_decided,
};
#[cfg(test)]
pub(crate) use evolve::run_trajectory_shot;
pub(crate) use evolve::{apply_and_fire, evolve_noisy, evolve_with_memory};
use evolve::{evolve_noisy_eager, evolve_noisy_with_clean, pre_fuse_clean, run_shot};
#[cfg(feature = "gpu")]
pub(crate) use grouped::{GpuGroupRun, run_gpu_statevector_groups};
pub(crate) use grouped::{GroupBackendFactory, PauliGroups, run_pauli_groups, run_replayed_groups};
use grouped::{GroupRunCtx, run_pauli_groups_expectations};
pub(crate) use prefix::run_shared_prefix;
#[cfg(test)]
pub(crate) use prepared::{Kraus1q, ThermalBranches};
pub(crate) use prepared::{
    MemorySpec, PreparedNoise, ShotReadout, apply_readout_errors, flippable_readout, noise_rng,
    written_readout,
};
#[cfg(feature = "bench-internal")]
use prepared::{PreparedChannel, PreparedEvent};

/// Apply each `(qubit, channel)` site in turn on `backend` as a trajectory does, drawing
/// from the noise stream of `seed`. `host_decided` reads every damping, thermal and
/// one-qubit Kraus branch back to the host as a backend without device decisions does,
/// so the two runs can be compared bit for bit.
#[cfg(feature = "bench-internal")]
#[doc(hidden)]
pub fn apply_noise_sites(
    backend: &mut dyn Backend,
    sites: &[(usize, NoiseChannel)],
    seed: u64,
    host_decided: bool,
) -> Result<()> {
    let mut rng = noise_rng(seed);
    for (qubit, channel) in sites {
        let event = PreparedEvent {
            channel: PreparedChannel::new(channel),
            qubits: [*qubit; 2],
        };
        if !host_decided {
            apply_noise_event(backend, &event, &mut rng)?;
            continue;
        }
        match &event.channel {
            PreparedChannel::AmplitudeDamping(damping) => damping_host_decided(
                backend,
                *qubit,
                *damping,
                true,
                rand::RngExt::random(&mut rng),
            )?,
            PreparedChannel::PhaseDamping(damping) => damping_host_decided(
                backend,
                *qubit,
                *damping,
                false,
                rand::RngExt::random(&mut rng),
            )?,
            PreparedChannel::Thermal(branches) => {
                let r: f64 = rand::RngExt::random(&mut rng);
                thermal_host_decided(backend, *qubit, branches, r)?
            }
            PreparedChannel::Custom(kraus) => kraus_host_decided(backend, *qubit, kraus, &mut rng)?,
            _ => apply_noise_event(backend, &event, &mut rng)?,
        }
    }
    Ok(())
}

/// Run one trajectory shot of `circuit` under `noise` on `backend` from shot seed `seed`
/// and return its record. `defer` keeps measurement outcomes on the device between the
/// reads that need them, as a trajectory does; without it each outcome reads back as its
/// measurement lands, so the two runs can be compared bit for bit.
#[cfg(feature = "bench-internal")]
#[doc(hidden)]
pub fn run_noisy_shot(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    noise: &NoiseModel,
    seed: u64,
    defer: bool,
) -> Result<Vec<bool>> {
    let prepared = PreparedNoise::new(noise);
    let readout = ShotReadout::new(circuit, &noise.readout);
    let mut rng = noise_rng(seed);
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    if defer {
        evolve_noisy(backend, circuit, &prepared, 0, &readout.at_write, &mut rng)?;
    } else {
        evolve_noisy_eager::<NoiseEvents>(
            backend,
            circuit,
            &prepared,
            0,
            &readout.at_write,
            &mut rng,
        )?;
    }
    let mut results = backend.classical_results().to_vec();
    apply_readout_errors(&mut results, &readout.record, &mut rng);
    Ok(results)
}

/// Trajectories split across Rayon workers when `sim::state_splits_across_workers`
/// accepts `route` at the circuit's width. Otherwise they run serially, one live
/// backend at a time, and the backend's own `init` cap is the only limit.
///
/// `force_serial` keeps every trajectory on one thread. Device-resident
/// backends set it: parallel trajectories would allocate one device state per
/// Rayon thread against a single-state VRAM verdict, and concurrent launches
/// on one device serialize anyway.
pub(crate) fn run_trajectories(
    backend_factory: impl Fn(u64) -> Box<dyn Backend> + Sync,
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
    force_serial: bool,
    route: crate::metadata::ResolvedBackend,
) -> Result<ShotsResult> {
    let (prepared, memory) = PreparedNoise::with_memory(noise);
    #[cfg(not(feature = "parallel"))]
    let _ = force_serial;
    #[cfg(feature = "parallel")]
    {
        if !force_serial && num_shots >= 4 && trajectories_split(route, circuit.num_qubits) {
            return run_trajectories_par(
                &backend_factory,
                circuit,
                noise,
                (&prepared, memory),
                num_shots,
                seed,
                route,
            );
        }
    }

    let readout = ShotReadout::new(circuit, &noise.readout);
    let serial = || {
        let mut held = (num_shots > 0).then(|| backend_factory(crate::rng::mix_seed(seed, 0)));
        let fused_clean = held
            .as_ref()
            .and_then(|b| pre_fuse_clean(b.as_ref(), circuit));
        run_serial(circuit, memory, num_shots, seed, route, |shot_seed, rng| {
            let reusable = held.as_mut().is_some_and(|b| b.reseed_for_shot(shot_seed));
            if reusable {
                let backend = held.as_mut().unwrap();
                let (result, leaked) = run_shot(
                    backend.as_mut(),
                    circuit,
                    &prepared,
                    &readout,
                    memory,
                    fused_clean.as_ref(),
                    rng,
                )?;
                return Ok((
                    result,
                    leaked,
                    crate::backend::backend_metadata(backend.as_ref()),
                ));
            }
            held = None;
            let mut backend = backend_factory(shot_seed);
            let (result, leaked) = run_shot(
                backend.as_mut(),
                circuit,
                &prepared,
                &readout,
                memory,
                fused_clean.as_ref(),
                rng,
            )?;
            Ok((
                result,
                leaked,
                crate::backend::backend_metadata(backend.as_ref()),
            ))
        })
    };
    #[cfg(feature = "parallel")]
    return crate::backend::hybrid::on_narrow_pool(
        !force_serial && crate::backend::hybrid::route_wants_narrow_pool(route, circuit.num_qubits),
        serial,
    );
    #[cfg(not(feature = "parallel"))]
    serial()
}

/// Estimate Pauli expectation values by averaging `backend.pauli_expectations` across
/// `trajectories` pure-state noise trajectories, accumulating means and standard errors
/// for each observable via Welford's update in trajectory order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_trajectory_expectations(
    backend_factory: impl Fn(u64) -> Box<dyn Backend> + Sync,
    circuit: &Circuit,
    noise: &NoiseModel,
    initial_state: Option<&[Complex64]>,
    observables: &[Vec<crate::engines::unified_pauli::PauliTerm>],
    trajectories: usize,
    seed: u64,
    force_serial: bool,
    route: crate::metadata::ResolvedBackend,
) -> Result<crate::metadata::ExpectationResult> {
    let (prepared, memory) = PreparedNoise::with_memory(noise);
    let probe = backend_factory(crate::rng::mix_seed(seed, 0));

    if !force_serial
        && memory.is_none()
        && matches!(route, crate::metadata::ResolvedBackend::Statevector)
        && matches!(
            probe.backend_ref(),
            crate::backend::BackendRef::Statevector(sv) if !sv.is_gpu_configured()
        )
        && let Some(groups) = PauliGroups::sample_unitary(circuit, noise, trajectories, seed)
    {
        let limits = probe.limits();
        return run_pauli_groups_expectations(
            GroupRunCtx {
                groups: &groups,
                circuit,
                noise,
                seed,
            },
            initial_state,
            observables,
            trajectories,
            route,
            &limits,
        );
    }

    let fused_clean = pre_fuse_clean(probe.as_ref(), circuit);
    drop(probe);

    let eval_on =
        |backend: &mut dyn Backend, i: usize| -> Result<(Vec<f64>, crate::metadata::RunMetadata)> {
            let shot_seed = crate::rng::mix_seed(seed, i);
            let mut rng = noise_rng(shot_seed);
            match initial_state {
                Some(amps) => {
                    backend.init_from_amplitudes(amps.to_vec(), circuit.num_classical_bits)?;
                }
                None => {
                    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
                }
            }
            match memory {
                None => evolve_noisy_with_clean(
                    backend,
                    circuit,
                    &prepared,
                    0,
                    &[],
                    fused_clean.as_ref(),
                    &mut rng,
                )?,
                Some(spec) => {
                    let mut shot_mem = ShotMemory::new(circuit.num_qubits, spec, &mut rng);
                    evolve_with_memory(backend, circuit, &prepared, &mut shot_mem, &[], &mut rng)?;
                }
            }
            let values = if observables.is_empty() {
                Vec::new()
            } else {
                backend.pauli_expectations(observables)?
            };
            let meta = crate::backend::backend_metadata(backend);
            Ok((values, meta))
        };
    let run_serial_trajectories = || -> Result<Vec<(Vec<f64>, crate::metadata::RunMetadata)>> {
        if !circuit.has_resets() {
            let mut held = backend_factory(crate::rng::mix_seed(seed, 0));
            return (0..trajectories)
                .map(|i| eval_on(held.as_mut(), i))
                .collect();
        }
        if trajectories > 0 {
            let mut held = Some(backend_factory(crate::rng::mix_seed(seed, 0)));
            return (0..trajectories)
                .map(|i| {
                    let shot_seed = crate::rng::mix_seed(seed, i);
                    if held.as_mut().is_some_and(|b| b.reseed_for_shot(shot_seed)) {
                        eval_on(held.as_mut().unwrap().as_mut(), i)
                    } else {
                        held = None;
                        let mut backend = backend_factory(shot_seed);
                        eval_on(backend.as_mut(), i)
                    }
                })
                .collect();
        }
        Ok(Vec::new())
    };

    #[cfg(not(feature = "parallel"))]
    let _ = force_serial;

    #[cfg(feature = "parallel")]
    let runs: Vec<(Vec<f64>, crate::metadata::RunMetadata)> =
        if !force_serial && trajectories >= 4 && trajectories_split(route, circuit.num_qubits) {
            let no_resets = !circuit.has_resets();
            (0..trajectories)
                .into_par_iter()
                .map_init(
                    || Some(backend_factory(crate::rng::mix_seed(seed, 0))),
                    |held, i| {
                        crate::backend::with_serial_kernels(|| {
                            let shot_seed = crate::rng::mix_seed(seed, i);
                            if no_resets
                                || held.as_mut().is_some_and(|b| b.reseed_for_shot(shot_seed))
                            {
                                eval_on(held.as_mut().unwrap().as_mut(), i)
                            } else {
                                *held = None;
                                let mut backend = backend_factory(shot_seed);
                                eval_on(backend.as_mut(), i)
                            }
                        })
                    },
                )
                .collect::<Result<Vec<_>>>()?
        } else {
            crate::backend::hybrid::on_narrow_pool(
                !force_serial
                    && crate::backend::hybrid::route_wants_narrow_pool(route, circuit.num_qubits),
                run_serial_trajectories,
            )?
        };
    #[cfg(not(feature = "parallel"))]
    let runs: Vec<(Vec<f64>, crate::metadata::RunMetadata)> = run_serial_trajectories()?;

    let mut stats = vec![crate::engines::unified_pauli::Welford::default(); observables.len()];
    let mut placement = crate::metadata::Placement::Host;
    let mut bond: Option<crate::metadata::BondReport> = None;
    for (vals, meta) in runs {
        if meta.placement == crate::metadata::Placement::Device {
            placement = crate::metadata::Placement::Device;
        }
        if let Some(b) = meta.bond {
            bond = Some(match bond {
                Some(prev) => crate::metadata::BondReport {
                    peak: prev.peak.max(b.peak),
                    cap: prev.cap.min(b.cap),
                },
                None => b,
            });
        }
        for (stat, val) in stats.iter_mut().zip(vals) {
            stat.push(val);
        }
    }

    let values: Vec<f64> = stats.iter().map(|s| s.mean()).collect();
    let std_errors: Vec<f64> = stats.iter().map(|s| s.std_error()).collect();
    let mut metadata = crate::metadata::RunMetadata::approximate(route)
        .with_shots(trajectories)
        .with_reason(crate::metadata::RouteRule::PerShot);
    metadata.placement = placement;
    metadata.bond = bond;
    Ok(crate::metadata::ExpectationResult {
        values,
        std_errors: Some(std_errors),
        metadata,
    })
}

/// Serial trajectories on one held `backend`, which `reseed` hands each shot's seed
/// before the shot's `init` returns it to |0...0>. Records match
/// [`run_trajectories`] with `force_serial` on a factory building the same backend
/// from that seed.
#[cfg(feature = "distributed")]
pub(crate) fn run_trajectories_held<B: Backend>(
    backend: &mut B,
    mut reseed: impl FnMut(&mut B, u64),
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
    route: crate::metadata::ResolvedBackend,
) -> Result<ShotsResult> {
    let (prepared, memory) = PreparedNoise::with_memory(noise);
    let readout = ShotReadout::new(circuit, &noise.readout);
    run_serial(circuit, memory, num_shots, seed, route, |shot_seed, rng| {
        reseed(backend, shot_seed);
        let (result, leaked) = run_shot(backend, circuit, &prepared, &readout, memory, None, rng)?;
        Ok((result, leaked, crate::backend::backend_metadata(backend)))
    })
}

/// Replay a Pauli `noise` model shot by shot on the backend `backend_factory` builds
/// from each shot's seed, drawing pair events as the frame sampler does.
pub(crate) fn run_shots_noisy_brute_with(
    backend_factory: impl Fn(u64) -> Box<dyn Backend>,
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    let readout = ShotReadout::new(circuit, &noise.readout);
    let prepared = PreparedNoise::new(noise);
    let route = crate::metadata::ResolvedBackend::Stabilizer;
    run_serial(circuit, None, num_shots, seed, route, |shot_seed, rng| {
        let mut backend = backend_factory(shot_seed);
        backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
        evolve_noisy_eager::<FrameEvents>(
            backend.as_mut(),
            circuit,
            &prepared,
            0,
            &readout.at_write,
            rng,
        )?;
        let mut results = backend.classical_results().to_vec();
        apply_readout_errors(&mut results, &readout.record, rng);
        Ok((
            results,
            Vec::new(),
            crate::backend::backend_metadata(backend.as_ref()),
        ))
    })
}

/// Run shot `i` for every `i` in order, `shot` taking its seed and noise stream and
/// returning its record, leak flags and metadata.
fn run_serial(
    circuit: &Circuit,
    memory: Option<MemorySpec>,
    num_shots: usize,
    seed: u64,
    route: crate::metadata::ResolvedBackend,
    mut shot: impl FnMut(
        u64,
        &mut ChaCha8Rng,
    ) -> Result<(Vec<bool>, Vec<bool>, crate::metadata::RunMetadata)>,
) -> Result<ShotsResult> {
    collect_trajectory_shots(
        circuit.num_classical_bits,
        memory,
        route,
        (0..num_shots).map(|i| {
            let shot_seed = crate::rng::mix_seed(seed, i);
            let mut rng = noise_rng(shot_seed);
            shot(shot_seed, &mut rng)
        }),
    )
}

/// Gather each shot's record, leak flags and metadata, in shot order, into a result
/// over `num_bits` classical bits, returning the first shot error.
pub(crate) fn collect_trajectory_shots(
    num_bits: usize,
    memory: Option<MemorySpec>,
    route: crate::metadata::ResolvedBackend,
    runs: impl IntoIterator<Item = Result<(Vec<bool>, Vec<bool>, crate::metadata::RunMetadata)>>,
) -> Result<ShotsResult> {
    let runs = runs.into_iter();
    let mut shots = Vec::with_capacity(runs.size_hint().0);
    let mut leaked = Vec::with_capacity(runs.size_hint().0);
    let mut metadata = crate::metadata::RunMetadata::exact(route);
    for (i, run) in runs.enumerate() {
        let (result, shot_leaked, shot_metadata) = run?;
        metadata.fold(i, shot_metadata);
        shots.push(result);
        leaked.push(shot_leaked);
    }
    Ok(with_leak_record(
        ShotsResult::from_shots(shots, num_bits).with_metadata(metadata),
        memory,
        leaked,
    ))
}

fn with_leak_record(
    result: ShotsResult,
    memory: Option<MemorySpec>,
    leaked: Vec<Vec<bool>>,
) -> ShotsResult {
    match memory {
        Some(spec) if spec.leakage => result.with_leaked(leaked),
        _ => result,
    }
}

/// Width below which trajectory runs on the host statevector split across workers, each
/// shot or group with its kernels serial: on an 8P+16E host, 512 shots split one task per
/// worker took 17% of the unsplit time at 16 qubits, 78% at 18 and 159% at 20.
/// Bracketed by `noisy_sampling/trajectory_pauli/non_clifford_{16,18,20}q_512`.
#[cfg(not(miri))]
pub(crate) const SPLIT_STATEVECTOR_QUBITS: usize = 19;
#[cfg(miri)]
pub(crate) const SPLIT_STATEVECTOR_QUBITS: usize = crate::backend::PARALLEL_THRESHOLD_QUBITS;

/// Whether trajectory runs of `width` qubits on `route` split across workers: below
/// [`SPLIT_STATEVECTOR_QUBITS`] on the host statevector, on MPS trajectories (whose
/// small bond states run serial inside each worker), and by
/// [`crate::backend::state_splits_across_workers`] on every other route.
#[cfg(feature = "parallel")]
fn trajectories_split(route: crate::metadata::ResolvedBackend, width: usize) -> bool {
    match route {
        crate::metadata::ResolvedBackend::Statevector => width < SPLIT_STATEVECTOR_QUBITS,
        crate::metadata::ResolvedBackend::Mps => true,
        _ => crate::backend::state_splits_across_workers(route, width),
    }
}

#[cfg(feature = "parallel")]
fn run_trajectories_par(
    backend_factory: &(impl Fn(u64) -> Box<dyn Backend> + Sync),
    circuit: &Circuit,
    noise: &NoiseModel,
    (prepared, memory): (&PreparedNoise, Option<MemorySpec>),
    num_shots: usize,
    seed: u64,
    route: crate::metadata::ResolvedBackend,
) -> Result<ShotsResult> {
    let readout = ShotReadout::new(circuit, &noise.readout);
    let fused_clean = {
        let probe = backend_factory(crate::rng::mix_seed(seed, 0));
        pre_fuse_clean(probe.as_ref(), circuit)
    };
    type ParShot = (Vec<bool>, Vec<bool>, crate::metadata::RunMetadata);
    let results: Result<Vec<ParShot>> = (0..num_shots)
        .into_par_iter()
        .map_init(
            || Some(backend_factory(crate::rng::mix_seed(seed, 0))),
            |held, i| {
                crate::backend::with_serial_kernels(|| {
                    let shot_seed = crate::rng::mix_seed(seed, i);
                    let mut rng = noise_rng(shot_seed);
                    if held.as_mut().is_some_and(|b| b.reseed_for_shot(shot_seed)) {
                        let backend = held.as_mut().unwrap();
                        let (bits, leaked) = run_shot(
                            backend.as_mut(),
                            circuit,
                            prepared,
                            &readout,
                            memory,
                            fused_clean.as_ref(),
                            &mut rng,
                        )?;
                        return Ok((
                            bits,
                            leaked,
                            crate::backend::backend_metadata(backend.as_ref()),
                        ));
                    }
                    *held = None;
                    let mut backend = backend_factory(shot_seed);
                    let (bits, leaked) = run_shot(
                        backend.as_mut(),
                        circuit,
                        prepared,
                        &readout,
                        memory,
                        fused_clean.as_ref(),
                        &mut rng,
                    )?;
                    Ok((
                        bits,
                        leaked,
                        crate::backend::backend_metadata(backend.as_ref()),
                    ))
                })
            },
        )
        .collect();
    collect_trajectory_shots(
        circuit.num_classical_bits,
        memory,
        route,
        results?.into_iter().map(Ok),
    )
}
