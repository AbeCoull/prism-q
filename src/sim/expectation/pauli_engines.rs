//! Pauli-path, MPO, TN-BP noisy, and reset-channel expectation helpers.

use super::*;
use crate::sim::*;

/// Rejection naming the terminals the Pauli path engine serves.
pub(in crate::sim) fn reject_pauli_path(terminal: &str) -> PrismError {
    PrismError::IncompatibleBackend {
        backend: "PauliPath".into(),
        reason: format!(
            "{terminal} is not served by Pauli path propagation, which answers \
             `marginals`, `expectation_values`, and `observable_expectation` only"
        ),
    }
}

pub(in crate::sim) fn reject_pauli_path_initial_state(state: Option<StartState<'_>>) -> Result<()> {
    match state {
        Some(_) => Err(reject_pauli_path("a start state")),
        None => Ok(()),
    }
}

/// One Pauli path evaluation per observable, sharing one hoisted circuit/noise
/// preparation and running across observables in parallel.
///
/// The route is exact only when nothing was truncated, so exactness is decided
/// by the discarded mass the run reports rather than by the parameters it was
/// given: a budget that never binds still returns an exact value.
pub(in crate::sim) fn pauli_path_expectations(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observables: &[Vec<PauliTerm>],
    epsilon: f64,
    max_terms: usize,
) -> Result<ExpectationResult> {
    validate_observables(observables, circuit.num_qubits)?;
    let empty;
    let noise = match noise {
        Some(model) => model,
        None => {
            empty = NoiseModel::noiseless_for(circuit);
            &empty
        }
    };
    let truncation = SpdTruncation::Threshold { epsilon, max_terms };
    let results =
        unified_pauli::run_pauli_path_observables_with(circuit, noise, observables, &truncation)?;
    let mut values = Vec::with_capacity(results.len());
    let mut discarded = 0.0f64;
    for result in results {
        discarded = discarded.max(result.total_discarded);
        values.push(result.mean);
    }
    Ok(analytic_expectations(
        values,
        pauli_path_metadata(discarded),
    ))
}

/// Per-qubit `(P(0), P(1))` marginals via hoisted parallel Pauli path `<Z_q>` evaluation.
pub(in crate::sim) fn pauli_path_marginals(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    epsilon: f64,
    max_terms: usize,
) -> Result<MarginalsResult> {
    let empty;
    let noise = match noise {
        Some(model) => model,
        None => {
            empty = NoiseModel::noiseless_for(circuit);
            &empty
        }
    };
    let truncation = SpdTruncation::Threshold { epsilon, max_terms };
    let res = unified_pauli::run_pauli_path_marginals(circuit, noise, &truncation)?;
    Ok(MarginalsResult {
        marginals: res.marginals,
        metadata: pauli_path_metadata(res.total_discarded),
    })
}

/// Joint `2^k` marginal probabilities over `qubits` via Pauli path expectation expansion.
pub(in crate::sim) fn pauli_path_probabilities_of(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    qubits: &[usize],
    epsilon: f64,
    max_terms: usize,
) -> Result<Vec<f64>> {
    let empty;
    let noise = match noise {
        Some(model) => model,
        None => {
            empty = NoiseModel::noiseless_for(circuit);
            &empty
        }
    };
    let truncation = SpdTruncation::Threshold { epsilon, max_terms };
    Ok(
        unified_pauli::run_pauli_path_subset_probabilities(circuit, noise, qubits, &truncation)?
            .probabilities,
    )
}

/// [`pauli_path_expectations`] for a weighted observable, propagated as one sum.
pub(in crate::sim) fn pauli_path_observable(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observable: &PauliObservable,
    epsilon: f64,
    max_terms: usize,
) -> Result<ObservableExpectation> {
    let empty;
    let noise = match noise {
        Some(model) => model,
        None => {
            empty = NoiseModel::noiseless_for(circuit);
            &empty
        }
    };
    let result = unified_pauli::run_pauli_path_weighted_observable(
        circuit,
        noise,
        &weighted_terms(observable),
        epsilon,
        max_terms,
    )?;
    Ok(analytic_observable(
        result.mean,
        pauli_path_metadata(result.total_discarded),
    ))
}

/// Metadata for a Pauli path run, approximate once any term was discarded.
pub(in crate::sim) fn pauli_path_metadata(total_discarded: f64) -> RunMetadata {
    pauli_path_metadata_with_rule(total_discarded, RouteRule::ExplicitBackend)
}

pub(in crate::sim) fn pauli_path_metadata_with_rule(
    total_discarded: f64,
    rule: RouteRule,
) -> RunMetadata {
    let metadata = if total_discarded > 0.0 {
        RunMetadata::approximate(ResolvedBackend::PauliPath)
    } else {
        RunMetadata::exact(ResolvedBackend::PauliPath)
    };
    metadata.with_reason(rule)
}

/// Evaluate noisy expectations through automatic `PauliPath` with an L1 error certificate,
/// returning `None` if the certified L1 discard exceeds `max_l1_discard`.
pub(in crate::sim) fn try_auto_pauli_path_expectations(
    circuit: &Circuit,
    noise: &NoiseModel,
    observables: &[Vec<PauliTerm>],
    max_terms: usize,
    max_l1_discard: f64,
) -> Result<Option<ExpectationResult>> {
    let Some((values, discarded)) = unified_pauli::run_pauli_path_observables_certified(
        circuit,
        noise,
        observables,
        max_terms,
        max_l1_discard,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(analytic_expectations(
        values,
        pauli_path_metadata_with_rule(discarded, RouteRule::NoisyPauliPath),
    )))
}

/// Evaluate a noisy weighted observable through automatic `PauliPath` with an L1 error
/// certificate, returning `None` if the certified L1 discard exceeds `max_l1_discard`.
pub(in crate::sim) fn try_auto_pauli_path_observable(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &PauliObservable,
    max_terms: usize,
    max_l1_discard: f64,
) -> Result<Option<ObservableExpectation>> {
    let Some(result) = unified_pauli::run_pauli_path_weighted_certified(
        circuit,
        noise,
        &weighted_terms(observable),
        max_terms,
        max_l1_discard,
    )?
    else {
        return Ok(None);
    };
    Ok(Some(analytic_observable(
        result.mean,
        pauli_path_metadata_with_rule(result.total_discarded, RouteRule::NoisyPauliPath),
    )))
}

pub(in crate::sim) fn reject_mpo_initial_state(state: Option<StartState<'_>>) -> Result<()> {
    match state {
        Some(_) => Err(PrismError::IncompatibleBackend {
            backend: "Mpo".into(),
            reason: "MPO evolution starts from |0...0><0...0| and does not accept a start state"
                .into(),
        }),
        None => Ok(()),
    }
}

pub(in crate::sim) fn reject_tn_bp_initial_state(state: Option<StartState<'_>>) -> Result<()> {
    match state {
        Some(_) => Err(PrismError::IncompatibleBackend {
            backend: "TensorNetworkBp".into(),
            reason: "mixed-state TensorNetworkBp evolution starts from |0...0><0...0| and does \
                     not accept a start state"
                .into(),
        }),
        None => Ok(()),
    }
}

pub(in crate::sim) fn evolve_tn_bp_noisy(
    circuit: &Circuit,
    noise: &NoiseModel,
    max_bond_dim: usize,
    limits: &ResolvedLimits,
) -> Result<crate::backend::tn_bp::PepoBp> {
    let mut pepo = crate::backend::tn_bp::PepoBp::with_limits(max_bond_dim, limits);
    pepo.evolve_with_noise(circuit, noise)?;
    Ok(pepo)
}

pub(in crate::sim) fn tn_bp_noisy_expectations(
    circuit: &Circuit,
    noise: &NoiseModel,
    observables: &[Vec<PauliTerm>],
    max_bond_dim: usize,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    validate_observables(observables, circuit.num_qubits)?;
    let mut pepo = evolve_tn_bp_noisy(circuit, noise, max_bond_dim, limits)?;
    let values = pepo.pauli_expectations(observables)?;
    Ok(analytic_expectations(values, pepo.metadata()))
}

pub(in crate::sim) fn tn_bp_noisy_observable(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &PauliObservable,
    max_bond_dim: usize,
    limits: &ResolvedLimits,
) -> Result<ObservableExpectation> {
    let result = tn_bp_noisy_expectations(
        circuit,
        noise,
        &observable_vecs(observable),
        max_bond_dim,
        limits,
    )?;
    Ok(weighted_observable_result(
        observable,
        &result.values,
        None,
        result.metadata,
    ))
}

pub(in crate::sim) fn evolve_mpo(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    max_bond_dim: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<crate::backend::mpo::MpoBackend> {
    let mut mpo = crate::backend::mpo::MpoBackend::with_limits(seed, max_bond_dim, limits);
    mpo.evolve_with_noise(circuit, noise)?;
    Ok(mpo)
}

pub(in crate::sim) fn mpo_metadata(mpo: &crate::backend::mpo::MpoBackend) -> RunMetadata {
    backend_metadata(mpo).with_reason(RouteRule::ExplicitBackend)
}

pub(in crate::sim) fn mpo_expectations(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observables: &[Vec<PauliTerm>],
    max_bond_dim: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    validate_observables(observables, circuit.num_qubits)?;
    let mpo = evolve_mpo(circuit, noise, max_bond_dim, seed, limits)?;
    let values = mpo.pauli_expectations(observables)?;
    Ok(analytic_expectations(values, mpo_metadata(&mpo)))
}

pub(in crate::sim) fn mpo_observable(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observable: &PauliObservable,
    max_bond_dim: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableExpectation> {
    let result = mpo_expectations(
        circuit,
        noise,
        &observable_vecs(observable),
        max_bond_dim,
        seed,
        limits,
    )?;
    Ok(weighted_observable_result(
        observable,
        &result.values,
        None,
        result.metadata,
    ))
}

pub(in crate::sim) fn mpo_shots_noisy(
    circuit: &Circuit,
    noise: &NoiseModel,
    max_bond_dim: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut mpo = evolve_mpo(circuit, Some(noise), max_bond_dim, seed, limits)?;
    let metadata = mpo_metadata(&mpo);
    let basis = mpo.sample_basis_states(num_shots, seed)?;
    let readout = trajectory::written_readout(circuit, &noise.readout);
    let has_readout = readout.iter().any(Option::is_some);
    let mut ro_rng = ChaCha8Rng::seed_from_u64(seed);
    ro_rng.set_stream(1);

    let mut shots = shots_from_basis_samples(
        &basis,
        &circuit.measurement_map(),
        circuit.num_classical_bits,
    );
    if has_readout {
        for bits in &mut shots {
            trajectory::apply_readout_errors(bits, &readout, &mut ro_rng);
        }
    }
    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits).with_metadata(metadata))
}

/// Expectation values on the evolved density matrix of a circuit with resets,
/// with the provenance the same circuit without its resets reports: the exact
/// mixture's with noise, otherwise the start state's or the explicit backend's.
pub(in crate::sim) fn reset_channel_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    noise_model: Option<&noise::NoiseModel>,
    initial_state: Option<StartState<'_>>,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    let masks = observables
        .iter()
        .map(|obs| pauli_masks(obs, circuit.num_qubits))
        .collect::<Result<Vec<_>>>()?;
    if let Some(ptm) =
        noise::try_evolve_ptm_density_matrix(kind, circuit, noise_model, initial_state, limits)?
    {
        return Ok(analytic_expectations(
            ptm.pauli_expectations(observables)?,
            exact_mixture_metadata(kind),
        ));
    }
    let rule = if initial_state.is_some() {
        RouteRule::StartState
    } else {
        RouteRule::ExplicitBackend
    };
    let dm = noise::evolve_density_matrix(kind, circuit, noise_model, initial_state, seed, limits)?;
    let metadata = match noise_model {
        Some(_) => exact_mixture_metadata(kind),
        None => {
            let expected_device = !matches!(
                accel_for(kind, Family::DensityMatrix, circuit.num_qubits),
                dispatch::Accel::Cpu
            );
            route_metadata(&dm, expected_device, rule)
        }
    };
    Ok(analytic_expectations(
        dm.expectations_pauli(&masks),
        metadata,
    ))
}

/// Per-qubit marginals from native single-qubit Z expectations, for a backend
/// whose own representation answers them without a dense probability vector.
pub(in crate::sim) fn marginals_from_pauli_expectations(
    backend: &dyn Backend,
    num_qubits: usize,
) -> Result<MarginalsResult> {
    let observables: Vec<Vec<PauliTerm>> = (0..num_qubits).map(|q| vec![PauliTerm::z(q)]).collect();
    let expectations = backend.pauli_expectations(&observables)?;
    Ok(MarginalsResult {
        marginals: expectations_to_marginals(&expectations),
        metadata: backend_metadata(backend),
    })
}

/// Route-level exactness per the [`Exactness`] convention: a policy that can
/// discard marks the route approximate even on a run that discarded nothing.
/// Only a zero-threshold policy stays exact, since it overflows into an error
/// instead of an approximation; a budget always drops once the sum passes it.
/// The realized bound is a coefficient magnitude rather than a state overlap,
/// so it stays `total_discarded` on the engine result and never a fidelity
/// bound.
pub(in crate::sim) fn spd_metadata(truncation: &SpdTruncation) -> RunMetadata {
    if truncation.can_discard() {
        RunMetadata::approximate(ResolvedBackend::DeterministicPauli)
    } else {
        RunMetadata::exact(ResolvedBackend::DeterministicPauli)
    }
}

/// Joint distribution from `<Z_S>` over every nonempty subset `S` in bitmask order from 1:
/// `P(o) = 2^-k sum_S (-1)^|o & S| <Z_S>`, rounding below zero clamped.
pub(in crate::sim) fn subset_probabilities(subset_values: Vec<f64>) -> Vec<f64> {
    let mut table = Vec::with_capacity(subset_values.len() + 1);
    table.push(1.0);
    table.extend(subset_values);
    let mut half = 1;
    while half < table.len() {
        for block in table.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let scale = 1.0 / table.len() as f64;
    table.iter().map(|v| (v * scale).max(0.0)).collect()
}
