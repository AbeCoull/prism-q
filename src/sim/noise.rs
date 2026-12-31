//! Noise channels, noise models, noisy samplers, and density-matrix evolution.

#[cfg(feature = "gpu")]
pub(crate) use crate::engines::noise::run_shots_noisy_with_gpu;
pub use crate::engines::noise::*;
pub(crate) use crate::engines::noise::{
    AnalyticalPauliChannel, analytical_pauli_channel, apply_noise_event_dm, kraus_1q,
    noisy_sampler_metadata, run_counts_noisy_compiled, run_counts_noisy_guarded,
    run_shots_noisy_guarded, run_validated_shots_noisy, takes_compiled_sampler, use_frame_sampler,
};

use crate::backend::Backend;
use crate::backend::density_matrix::{
    DeferredSuperoperators, DensityMatrixBackend, MIN_DEFERRED_QUBITS, PairChannel,
};
use crate::backend::ptm_density_matrix::{PtmDensityMatrixBackend, ops::lower_circuit_to_ptm};
use crate::circuit::noise::settle_measured_qubits;
use crate::circuit::{Circuit, Instruction};
use crate::error::Result;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::sim::BackendKind;

pub(crate) use super::thresholds::MIN_PTM_CPU_QUBITS;
#[cfg(feature = "gpu")]
use super::thresholds::MIN_PTM_GPU_QUBITS;

#[cfg(test)]
thread_local! {
    pub(in crate::sim) static PTM_ROUTED_EXECUTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn ptm_routed_executions() -> usize {
    PTM_ROUTED_EXECUTIONS.with(std::cell::Cell::get)
}

pub(in crate::sim) fn validate_mixture_inputs(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    initial_state: Option<crate::sim::StartState<'_>>,
) -> Result<()> {
    if !circuit.has_terminal_measurements_under_reset_channel() {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: "density_matrix".into(),
            reason: "the mixture holds every measurement branch at once, so mid-circuit \
                     measurement and classical conditioning cannot be replayed from it; move the \
                     measurements to the end of the circuit, or run trajectories on a backend \
                     with a per-shot pure state"
                .into(),
        });
    }
    if let Some(noise) = noise {
        noise.validate_for(circuit)?;
        noise.ensure_memoryless("density_matrix")?;
        settle_measured_qubits(circuit, noise)?;
    }

    if let Some(state) = initial_state {
        crate::sim::check_initial_state_len(state, circuit.num_qubits)?;
        match state {
            crate::sim::StartState::Amplitudes(a) => {
                crate::backend::validate_initial_amplitudes(a)?
            }
            crate::sim::StartState::DensityMatrix(rho) => {
                crate::backend::validate_initial_density_matrix(rho)?;
            }
        }
    }
    Ok(())
}

/// Evolve a density-matrix backend through `circuit` and optional `noise`,
/// starting from `initial_state` when one is given and |0...0> otherwise.
///
/// Measurements are not collapsed; observables and marginals are read off the
/// final mixed state, so the circuit must carry terminal measurements only and
/// no classical conditionals, which
/// [`Circuit::has_terminal_measurements_under_reset_channel`] decides and this
/// function rejects. The circuit is checked against the
/// density-matrix qubit cap and the noise model is validated before any
/// allocation.
pub(crate) fn evolve_density_matrix(
    kind: &BackendKind,
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    initial_state: Option<crate::sim::StartState<'_>>,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<DensityMatrixBackend> {
    use crate::sim::dispatch::{Accel, Family, accel_for, build_density_matrix};

    limits.validate()?;
    let accel = accel_for(kind, Family::DensityMatrix, circuit.num_qubits);
    if matches!(accel, Accel::Cpu) {
        crate::backend::check_state_allocation(
            "density_matrix",
            circuit.num_qubits,
            limits.density_matrix_qubits,
            crate::limits::LimitKnob::DensityMatrixQubits,
        )?;
    }
    validate_mixture_inputs(circuit, noise, None)?;

    let mut dm = build_density_matrix(&accel, seed, limits);
    match initial_state {
        Some(state) => {
            crate::sim::check_initial_state_len(state, circuit.num_qubits)?;
            state.load(&mut dm, circuit.num_classical_bits)?;
        }
        None => dm.init(circuit.num_qubits, circuit.num_classical_bits)?,
    }
    let Some(noise) = noise else {
        let expanded = crate::backend::expand_for_backend(&dm, circuit);
        let fused = crate::backend::fuse_for_backend(&dm, &expanded);
        for inst in &fused.instructions {
            if !matches!(inst, Instruction::Measure { .. }) {
                dm.apply(inst)?;
            }
        }
        return Ok(dm);
    };

    let evolve = move || -> Result<DensityMatrixBackend> {
        let on_gpu = dm.placement() == crate::metadata::Placement::Device;
        let tile_noisy = !on_gpu
            && crate::backend::density_matrix::past_llc(circuit.num_qubits)
            && crate::backend::statevector::schedule::enabled(2 * circuit.num_qubits);
        evolve_noisy_dm(dm, circuit, noise, tile_noisy)
    };
    #[cfg(feature = "parallel")]
    {
        let narrow = matches!(accel, Accel::Cpu)
            && crate::backend::hybrid::route_wants_narrow_pool(
                crate::metadata::ResolvedBackend::DensityMatrix,
                circuit.num_qubits,
            );
        crate::backend::hybrid::on_narrow_pool(narrow, evolve)
    }
    #[cfg(not(feature = "parallel"))]
    evolve()
}

/// Core noisy density-matrix evolution loop, separated so tests can exercise
/// tiled spans deterministically regardless of host L3 cache size.
pub(crate) fn evolve_noisy_dm(
    mut dm: DensityMatrixBackend,
    circuit: &Circuit,
    noise: &NoiseModel,
    tile_noisy: bool,
) -> Result<DensityMatrixBackend> {
    let n = circuit.num_qubits;
    let defer = n >= MIN_DEFERRED_QUBITS;
    let tile_noisy = tile_noisy && defer;
    let on_gpu = dm.placement() == crate::metadata::Placement::Device;
    let mut deferred = DeferredSuperoperators::new(n, on_gpu);
    let mut span_ops: Vec<Instruction> = Vec::new();
    for (inst, events) in circuit.instructions.iter().zip(&noise.after_gate) {
        let mut trailing: &[NoiseEvent] = events;
        let mut folded_pair = None;
        let has_2q_noise = events.iter().any(|e| e.channel.num_qubits() > 1);
        match inst {
            Instruction::Gate { gate, targets } => match *targets.as_slice() {
                [q] if (defer || events.iter().any(|e| e.qubits[..] == [q]))
                    && deferred.defer_gate(gate, q) => {}
                [q0, q1]
                    if tile_noisy && !has_2q_noise && dm.can_tile_2q_unitary(gate, targets) =>
                {
                    if let Some(s0) = deferred.take_pending(q0) {
                        span_ops.push(Instruction::Gate {
                            gate: Gate::Fused2q(Box::new(s0)),
                            targets: smallvec::smallvec![q0 + n, q0],
                        });
                    }
                    if let Some(s1) = deferred.take_pending(q1) {
                        span_ops.push(Instruction::Gate {
                            gate: Gate::Fused2q(Box::new(s1)),
                            targets: smallvec::smallvec![q1 + n, q1],
                        });
                    }
                    dm.push_tiled_2q_unitary(gate, targets, &mut span_ops);
                }
                [q0, q1] if defer => {
                    if !span_ops.is_empty() {
                        dm.apply_tiled_2n(&span_ops)?;
                        span_ops.clear();
                    }
                    if fold_2q(&mut dm, &mut deferred, gate, q0, q1, events) {
                        folded_pair = Some((q0, q1));
                    } else {
                        deferred.flush_qubits(&mut dm, targets);
                        dm.apply(inst)?;
                    }
                }
                _ => {
                    if !span_ops.is_empty() {
                        dm.apply_tiled_2n(&span_ops)?;
                        span_ops.clear();
                    }
                    deferred.flush_qubits(&mut dm, targets);
                    dm.apply(inst)?;
                }
            },
            Instruction::Measure { .. } | Instruction::Barrier { .. } => {}
            _ => {
                if !span_ops.is_empty() {
                    deferred.drain_pending_into(n, &mut span_ops);
                    dm.apply_tiled_2n(&span_ops)?;
                    span_ops.clear();
                }
                deferred.flush(&mut dm);
                dm.apply(inst)?;
            }
        }
        if let Some((q0, q1)) = folded_pair {
            let split = events
                .iter()
                .position(|e| straddles(e, q0, q1))
                .unwrap_or(events.len());
            for event in events[..split]
                .iter()
                .filter(|e| e.qubits.iter().all(|&q| q != q0 && q != q1))
            {
                defer_event(&mut dm, &mut deferred, &mut span_ops, event)?;
            }
            trailing = &events[split..];
        }
        for event in trailing {
            defer_event(&mut dm, &mut deferred, &mut span_ops, event)?;
        }
        if !defer {
            deferred.flush(&mut dm);
        }
    }
    if !span_ops.is_empty() {
        deferred.drain_pending_into(n, &mut span_ops);
        dm.apply_tiled_2n(&span_ops)?;
        span_ops.clear();
    }
    deferred.flush(&mut dm);
    Ok(dm)
}

/// Whether `event` touches exactly one qubit of `(q0, q1)` along with one
/// outside it, which a sweep over the pair can neither absorb nor commute past.
fn straddles(event: &NoiseEvent, q0: usize, q1: usize) -> bool {
    let inside = event.qubits.iter().filter(|&&q| q == q0 || q == q1).count();
    inside > 0 && inside < event.qubits.len()
}

/// Fold the two-qubit `gate` on `(q0, q1)` and the channels in `events` that
/// act on the pair, up to the first that straddles it, into one sweep. False,
/// with nothing applied, when [`DeferredSuperoperators::apply_2q`] declines.
fn fold_2q(
    dm: &mut DensityMatrixBackend,
    deferred: &mut DeferredSuperoperators,
    gate: &Gate,
    q0: usize,
    q1: usize,
    events: &[NoiseEvent],
) -> bool {
    let channels: Vec<PairChannel> = events
        .iter()
        .take_while(|e| !straddles(e, q0, q1))
        .filter(|e| e.qubits.iter().all(|&q| q == q0 || q == q1))
        .map(|e| match &e.channel {
            NoiseChannel::TwoQubitDepolarizing { p } => PairChannel::depolarizing_2q(*p),
            NoiseChannel::Kraus2q { kraus } => PairChannel::kraus_2q(kraus, e.qubits[0] != q0),
            other => PairChannel::block(e.qubits[0], &kraus_1q(other)),
        })
        .collect();
    deferred.apply_2q(dm, gate, q0, q1, &channels)
}

/// Hold a one-qubit channel on its qubit's pending map, or sweep a two-qubit
/// one after flushing any open tiled span and both its qubits.
fn defer_event(
    dm: &mut DensityMatrixBackend,
    deferred: &mut DeferredSuperoperators,
    span_ops: &mut Vec<Instruction>,
    event: &NoiseEvent,
) -> Result<()> {
    if event.channel.num_qubits() == 1 {
        deferred.defer_channel(event.qubits[0], &kraus_1q(&event.channel));
    } else {
        if !span_ops.is_empty() {
            dm.apply_tiled_2n(span_ops)?;
            span_ops.clear();
        }
        deferred.flush_qubits(dm, &event.qubits);
        apply_noise_event_dm(dm, event);
    }
    Ok(())
}

/// Try evolving a noisy density-matrix request on the real Pauli-transfer matrix
/// engine, returning `Ok(None)` when the circuit, start state, or width should
/// stay on `DensityMatrixBackend`.
pub(crate) fn try_evolve_ptm_density_matrix(
    kind: &BackendKind,
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    initial_state: Option<crate::sim::StartState<'_>>,
    limits: &ResolvedLimits,
) -> Result<Option<PtmDensityMatrixBackend>> {
    use crate::sim::dispatch::{Accel, Family, accel_for};

    let Some(noise) = noise else {
        return Ok(None);
    };
    if initial_state.is_some() {
        return Ok(None);
    }

    limits.validate()?;
    let accel = accel_for(kind, Family::DensityMatrix, circuit.num_qubits);
    let min_qubits = match &accel {
        Accel::Cpu => MIN_PTM_CPU_QUBITS,
        #[cfg(feature = "gpu")]
        Accel::Gpu { .. } => MIN_PTM_GPU_QUBITS,
    };
    if circuit.num_qubits < min_qubits || circuit.num_qubits > 24 {
        return Ok(None);
    }

    if matches!(accel, Accel::Cpu) {
        crate::backend::check_state_allocation(
            "density_matrix",
            circuit.num_qubits,
            limits.density_matrix_qubits,
            crate::limits::LimitKnob::DensityMatrixQubits,
        )?;
    }
    validate_mixture_inputs(circuit, Some(noise), None)?;

    let ops = match lower_circuit_to_ptm(circuit, Some(noise)) {
        Ok(ops) => ops,
        Err(crate::error::PrismError::BackendUnsupported { .. }) => return Ok(None),
        Err(err) => return Err(err),
    };

    #[cfg(feature = "gpu")]
    if let Accel::Gpu { context, soft } = accel {
        let mut ptm = PtmDensityMatrixBackend::new().with_gpu(context);
        if let Err(err) = ptm.init(circuit.num_qubits) {
            if soft {
                return Ok(None);
            }
            return Err(err);
        }
        ptm.execute_ops(&ops)?;
        #[cfg(test)]
        PTM_ROUTED_EXECUTIONS.with(|c| c.set(c.get() + 1));
        return Ok(Some(ptm));
    }

    let evolve = move || -> Result<PtmDensityMatrixBackend> {
        let mut ptm = PtmDensityMatrixBackend::new();
        ptm.init(circuit.num_qubits)?;
        ptm.execute_ops(&ops)?;
        Ok(ptm)
    };
    #[cfg(feature = "parallel")]
    let ptm = {
        let narrow = crate::backend::hybrid::route_wants_narrow_pool(
            crate::metadata::ResolvedBackend::DensityMatrix,
            circuit.num_qubits,
        );
        crate::backend::hybrid::on_narrow_pool(narrow, evolve)?
    };
    #[cfg(not(feature = "parallel"))]
    let ptm = evolve()?;
    #[cfg(test)]
    PTM_ROUTED_EXECUTIONS.with(|c| c.set(c.get() + 1));
    Ok(Some(ptm))
}

/// Exact output distribution of `circuit` under `noise`, read off the diagonal
/// of the evolved mixture. Measurements are not collapsed during evolution, so
/// the distribution answers for a whole shot only when every measurement is
/// terminal; callers gate on that shape. Events past the last measurement of
/// every qubit they touch are dropped, see [`settle_measured_qubits`].
pub(crate) fn density_matrix_probabilities(
    kind: &BackendKind,
    circuit: &Circuit,
    noise: &NoiseModel,
    initial_state: Option<crate::sim::StartState<'_>>,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Vec<f64>> {
    let noise = if circuit.has_terminal_measurements_under_reset_channel() {
        settle_measured_qubits(circuit, noise)?
    } else {
        std::borrow::Cow::Borrowed(noise)
    };
    if let Some(ptm) =
        try_evolve_ptm_density_matrix(kind, circuit, Some(&noise), initial_state, limits)?
    {
        return ptm.probabilities();
    }
    evolve_density_matrix(kind, circuit, Some(&noise), initial_state, seed, limits)?.probabilities()
}

/// Exact `Tr(rho P_k)` for each joint Pauli `P_k`, evolving the density-matrix
/// backend through `circuit` and (optionally) `noise`: the exact (zero-variance)
/// analogue of trajectory-averaged expectation values. The circuit must fit the
/// density-matrix qubit cap and contain no measurement, which returns
/// `IncompatibleBackend`; resets are applied as channels. Observables reuse the same
/// Pauli-mask reduction as [`run_expectation_values`](crate::sim::run_expectation_values).
pub fn density_matrix_expectation_values(
    circuit: &Circuit,
    observables: &[Vec<crate::pauli::PauliTerm>],
    noise: Option<&NoiseModel>,
    seed: u64,
) -> Result<Vec<f64>> {
    dm_expectation_values(
        &BackendKind::DensityMatrix,
        circuit,
        observables,
        noise,
        None,
        seed,
        &ResolvedLimits::process_default(),
    )
}

/// [`density_matrix_expectation_values`] with a caller-supplied start state,
/// which `Simulate::expectation_values` carries and the public entry point
/// leaves at |0...0>.
pub(crate) fn dm_expectation_values(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<crate::pauli::PauliTerm>],
    noise: Option<&NoiseModel>,
    initial_state: Option<crate::sim::StartState<'_>>,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Vec<f64>> {
    limits.validate()?;
    if circuit
        .instructions
        .iter()
        .any(|inst| matches!(inst, Instruction::Measure { .. }))
    {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: "density_matrix".into(),
            reason: "density-matrix expectation values require a circuit without \
                     measurements, since the evolution skips them and a measured qubit would \
                     report its pre-measurement value; remove the measurements"
                .into(),
        });
    }
    crate::observable::validate_observables(observables, circuit.num_qubits)?;
    if let Some(ptm) = try_evolve_ptm_density_matrix(kind, circuit, noise, initial_state, limits)? {
        return ptm.pauli_expectations(observables);
    }
    let dm = evolve_density_matrix(kind, circuit, noise, initial_state, seed, limits)?;
    let masks = observables
        .iter()
        .map(|obs| crate::observable::pauli_masks(obs, circuit.num_qubits))
        .collect::<Result<Vec<_>>>()?;
    Ok(dm.expectations_pauli(&masks))
}

/// Single-pass `(Tr(rho T), Tr(rho T^2))` for `observable_variance` when the noisy circuit
/// evolves on `PtmDensityMatrixBackend`; returns `Ok(None)` when PTM does not apply.
pub(crate) fn try_ptm_operator_variance(
    kind: &BackendKind,
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    initial_state: Option<crate::sim::StartState<'_>>,
    observable: &crate::observable::PauliObservable,
    limits: &ResolvedLimits,
) -> Result<Option<crate::sim::ObservableVariance>> {
    limits.validate()?;
    if circuit
        .instructions
        .iter()
        .any(|inst| matches!(inst, Instruction::Measure { .. }))
    {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: "density_matrix".into(),
            reason: "density-matrix expectation values require a circuit without \
                     measurements, since the evolution skips them and a measured qubit would \
                     report its pre-measurement value; remove the measurements"
                .into(),
        });
    }
    let Some(ptm) = try_evolve_ptm_density_matrix(kind, circuit, noise, initial_state, limits)?
    else {
        return Ok(None);
    };
    let (offset, traceless) = observable.split_identity();
    let (first, second) = ptm.operator_moments(traceless.terms())?;
    #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
    let mut metadata =
        crate::metadata::RunMetadata::exact(crate::metadata::ResolvedBackend::DensityMatrix)
            .with_reason(crate::metadata::RouteRule::ExactMixture);
    #[cfg(feature = "gpu")]
    if ptm.is_gpu() {
        metadata.placement = crate::metadata::Placement::Device;
    }
    Ok(Some(crate::sim::ObservableVariance {
        variance: second - first * first,
        mean: first + offset,
        metadata,
    }))
}
