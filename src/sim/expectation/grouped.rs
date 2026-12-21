//! Commuting-group expectation, operator variance, and statevector expectation paths.

use crate::sim::*;

/// Evaluate a weighted observable on the statevector: small groups from one
/// shared batched traversal, each large group's mean and variance from a
/// dedicated moments pass.
///
/// `Var(H_g) = <H_g^2> - <H_g>^2` per commuting group. For a small group the
/// square expands into pairwise product strings appended to the same
/// traversal that serves its term means; a group past the pair budget takes a
/// single-pass moment accumulation instead, on the state as run when the
/// group is Z-only and on a basis-rotated copy otherwise.
pub(in crate::sim) fn grouped_expectation_statevector(
    kind: &BackendKind,
    circuit: &Circuit,
    observable: &PauliObservable,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableExpectation> {
    require_unitary_expectation_circuit(kind, circuit)?;
    // Validate before the 2^n simulation so bad observables fail cheaply. The
    // mask reduction shifts by qubit index, so it follows the `init` that
    // rejects a width no mask can address.
    validate_weighted_observable(observable.terms(), circuit.num_qubits)?;

    let (backend, expected_device, ()) =
        evolved_statevector(kind, circuit, seed, limits, || Ok(()))?;
    let mut result = grouped_expectation_on_state(&backend, observable)?;
    result.metadata.reason = statevector_route_reason(kind, &backend, expected_device);
    Ok(result)
}

/// The reason a statevector route reports: the default or explicit rule for `kind`, or
/// the device fallback when a requested device did not take the state.
fn statevector_route_reason(
    kind: &BackendKind,
    backend: &StatevectorBackend,
    expected_device: bool,
) -> RouteRule {
    let reason = if kind.is_auto() {
        RouteRule::Default
    } else {
        RouteRule::ExplicitBackend
    };
    route_metadata(backend, expected_device, reason).reason
}

/// `observable_variance` on the statevector route: the circuit runs once and `<T>` and
/// `<T^2>` of the traceless part come out of one pass over `(T psi)[k]`, in place of a
/// second run over the expanded square.
pub(in crate::sim) fn operator_variance_statevector(
    kind: &BackendKind,
    circuit: &Circuit,
    observable: &PauliObservable,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableVariance> {
    require_unitary_expectation_circuit(kind, circuit)?;
    validate_weighted_observable(observable.terms(), circuit.num_qubits)?;
    let (offset, traceless) = observable.split_identity();
    let terms = traceless
        .terms()
        .iter()
        .map(|(c, factors)| Ok((*c, pauli_masks(factors, circuit.num_qubits)?)))
        .collect::<Result<Vec<_>>>()?;
    let table = observable::OperatorTable::new(&terms);

    let (backend, expected_device, ()) =
        evolved_statevector(kind, circuit, seed, limits, || Ok(()))?;
    let (first, second) = backend.operator_moments(&table)?;
    let mut metadata = backend_metadata(&backend);
    metadata.reason = statevector_route_reason(kind, &backend, expected_device);
    Ok(ObservableVariance {
        variance: second - first * first,
        mean: first + offset,
        metadata,
    })
}

/// `observable_variance` on the real statevector route (CPU or GPU): the circuit runs once
/// and `<T>` and `<T^2>` come out of one real pass (or two real passes when `T` contains
/// odd-Y terms), avoiding a second circuit execution and `O(T^2)` `traceless.square()`.
pub(in crate::sim) fn operator_variance_real_statevector(
    kind: &BackendKind,
    accel: &dispatch::Accel,
    circuit: &Circuit,
    observable: &PauliObservable,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableVariance> {
    require_unitary_expectation_circuit(kind, circuit)?;
    validate_weighted_observable(observable.terms(), circuit.num_qubits)?;
    let (offset, traceless) = observable.split_identity();
    let terms = traceless
        .terms()
        .iter()
        .map(|(c, factors)| Ok((*c, pauli_masks(factors, circuit.num_qubits)?)))
        .collect::<Result<Vec<_>>>()?;
    let table = observable::OperatorTable::new(&terms);

    let plan = BackendPlan::RealStatevector {
        accel: accel.clone(),
    };
    let rule = backend_rule(kind, circuit, &plan);
    let mut backend = dispatch::build_real_statevector(accel, seed, limits);
    execute(&mut backend, circuit, &SimOptions::classical_only())?;
    let (first, second) = backend.operator_moments(&table)?;
    let metadata = route_metadata(&backend, plan.is_gpu(), rule);
    Ok(ObservableVariance {
        variance: second - first * first,
        mean: first + offset,
        metadata,
    })
}

/// Weighted `observable_expectation` on the real statevector route (CPU or GPU), using
/// high-bit-tiled WHT evaluation for large Hamiltonians instead of term-by-term readout.
pub(in crate::sim) fn observable_expectation_real_statevector(
    kind: &BackendKind,
    accel: &dispatch::Accel,
    circuit: &Circuit,
    observable: &PauliObservable,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableExpectation> {
    require_unitary_expectation_circuit(kind, circuit)?;
    validate_weighted_observable(observable.terms(), circuit.num_qubits)?;
    let plan = BackendPlan::RealStatevector {
        accel: accel.clone(),
    };
    let rule = backend_rule(kind, circuit, &plan);
    let mut backend = dispatch::build_real_statevector(accel, seed, limits);
    execute(&mut backend, circuit, &SimOptions::classical_only())?;
    let mean = backend.observable_expectation_weighted(observable.terms())?;
    let metadata = route_metadata(&backend, plan.is_gpu(), rule);
    Ok(analytic_observable(mean, metadata))
}

/// `observable_variance` on the distributed statevector route: the circuit runs
/// once across ranks and `<T>` and `<T^2>` come from grouped partner exchanges
/// without expanding `T^2`.
#[cfg(feature = "distributed")]
pub(in crate::sim) fn operator_variance_distributed(
    target: &super::dispatch::DistributedTarget,
    circuit: &Circuit,
    initial_state: Option<StartState<'_>>,
    observable: &PauliObservable,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableVariance> {
    let (offset, traceless) = observable.split_identity();
    let terms = traceless
        .terms()
        .iter()
        .map(|(c, factors)| Ok((*c, pauli_masks(factors, circuit.num_qubits)?)))
        .collect::<Result<Vec<_>>>()?;

    let mut backend = target.build(seed, limits);
    let reason = match initial_state {
        Some(StartState::Amplitudes(amps)) => {
            backend.init_from_amplitudes(amps.to_vec(), circuit.num_classical_bits)?;
            apply_fused_without_saves(&mut backend, circuit, "observable_variance")?;
            RouteRule::StartState
        }
        Some(StartState::DensityMatrix(_)) => {
            unreachable!(
                "decide_expectation_request rejects initial density matrix for distributed"
            )
        }
        None => {
            execute(&mut backend, circuit, &SimOptions::classical_only())?;
            RouteRule::ExplicitBackend
        }
    };
    let (first, second) = backend.operator_moments(&terms)?;
    let metadata = backend_metadata(&backend).with_reason(reason);
    Ok(ObservableVariance {
        variance: second - first * first,
        mean: first + offset,
        metadata,
    })
}

/// Grouped `observable_expectation` on the distributed statevector route: runs
/// the circuit once, batches small commuting groups' terms and pairwise products
/// through one partner-grouped evaluation, and evaluates large groups via
/// distributed operator moments.
#[cfg(feature = "distributed")]
pub(in crate::sim) fn grouped_expectation_distributed(
    target: &super::dispatch::DistributedTarget,
    circuit: &Circuit,
    observable: &PauliObservable,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableExpectation> {
    let terms = observable.terms();
    let masks = terms
        .iter()
        .map(|(_, factors)| pauli_masks(factors, circuit.num_qubits))
        .collect::<Result<Vec<_>>>()?;

    let mut backend = target.build(seed, limits);
    execute(&mut backend, circuit, &SimOptions::classical_only())?;
    let metadata = backend_metadata(&backend).with_reason(RouteRule::ExplicitBackend);
    let grouping = observable.grouping();

    let mut combined = Vec::with_capacity(masks.len());
    let mut pair_blocks: Vec<(usize, usize, usize, Vec<f64>)> = Vec::new();
    let mut deferred: Vec<usize> = Vec::new();
    for (gi, group) in grouping.groups.iter().enumerate() {
        let members = &group.term_indices;
        if members.len() * (members.len() - 1) / 2 > MAX_PAIR_MASKS_PER_GROUP {
            deferred.push(gi);
            continue;
        }
        let first_term = combined.len();
        combined.extend(members.iter().map(|&i| masks[i]));
        let first_pair = combined.len();
        let mut pair_coefficients = Vec::with_capacity(members.len() * (members.len() - 1) / 2);
        for (pos, &i) in members.iter().enumerate() {
            for &j in &members[pos + 1..] {
                let product_x = masks[i].0 ^ masks[j].0;
                let product_z = masks[i].1 ^ masks[j].1;
                combined.push((product_x, product_z, (product_x & product_z).count_ones()));
                pair_coefficients.push(2.0 * terms[i].0 * terms[j].0);
            }
        }
        pair_blocks.push((gi, first_term, first_pair, pair_coefficients));
    }

    let values = if combined.is_empty() {
        Vec::new()
    } else {
        backend.pauli_expectations_from_masks(&combined)?
    };

    let mut mean: f64 = terms
        .iter()
        .filter(|(_, factors)| factors.is_empty())
        .map(|(c, _)| c)
        .sum();
    let mut group_variances = vec![0.0; grouping.groups.len()];

    for (gi, first_term, first_pair, pair_coefficients) in &pair_blocks {
        let group = &grouping.groups[*gi];
        let m1: f64 = group
            .term_indices
            .iter()
            .zip(&values[*first_term..])
            .map(|(&i, v)| terms[i].0 * v)
            .sum();
        let square_diag: f64 = group
            .term_indices
            .iter()
            .map(|&i| terms[i].0 * terms[i].0)
            .sum();
        let square_cross: f64 = pair_coefficients
            .iter()
            .zip(&values[*first_pair..])
            .map(|(c, v)| c * v)
            .sum();
        mean += m1;
        group_variances[*gi] = (square_diag + square_cross - m1 * m1).max(0.0);
    }

    for &gi in &deferred {
        let group = &grouping.groups[gi];
        let group_terms: Vec<(f64, (usize, usize, u32))> = group
            .term_indices
            .iter()
            .map(|&i| (terms[i].0, masks[i]))
            .collect();
        let (m1, m2) = backend.operator_moments(&group_terms)?;
        mean += m1;
        group_variances[gi] = (m2 - m1 * m1).max(0.0);
    }

    let variance = group_variances.iter().sum();
    Ok(ObservableExpectation {
        mean,
        variance: Some(variance),
        group_variances: Some(group_variances),
        std_error: None,
        metadata,
    })
}

/// The reduction half of [`grouped_expectation_statevector`], on a backend
/// that has already run the circuit.
pub(in crate::sim) fn grouped_expectation_on_state(
    backend: &StatevectorBackend,
    observable: &PauliObservable,
) -> Result<ObservableExpectation> {
    let num_qubits = backend.num_qubits();
    let terms = observable.terms();
    let masks = terms
        .iter()
        .map(|(_, factors)| pauli_masks(factors, num_qubits))
        .collect::<Result<Vec<_>>>()?;
    let metadata = backend_metadata(backend);

    let grouping = observable.grouping();

    // Small groups get `<H_g^2>` from pairwise product strings appended to the
    // shared traversal: qubit-wise-commuting strings multiply phase-free
    // (shared qubits carry equal axes and cancel to identity), so each pair is
    // one more mask. Large groups fall back to a dedicated moments pass, which
    // costs a fixed number of state sweeps where the pair expansion grows
    // quadratically. Each group's mean comes out of whichever pass serves its
    // variance, so a large group's terms stay out of the shared traversal.
    let mut combined = Vec::with_capacity(masks.len());
    let mut pair_blocks: Vec<(usize, usize, usize, Vec<f64>)> = Vec::new();
    let mut deferred: Vec<usize> = Vec::new();
    for (gi, group) in grouping.groups.iter().enumerate() {
        let members = &group.term_indices;
        if members.len() * (members.len() - 1) / 2 > MAX_PAIR_MASKS_PER_GROUP {
            deferred.push(gi);
            continue;
        }
        let first_term = combined.len();
        combined.extend(members.iter().map(|&i| masks[i]));
        let first_pair = combined.len();
        let mut pair_coefficients = Vec::with_capacity(members.len() * (members.len() - 1) / 2);
        for (pos, &i) in members.iter().enumerate() {
            for &j in &members[pos + 1..] {
                let product_x = masks[i].0 ^ masks[j].0;
                let product_z = masks[i].1 ^ masks[j].1;
                combined.push((product_x, product_z, (product_x & product_z).count_ones()));
                pair_coefficients.push(2.0 * terms[i].0 * terms[j].0);
            }
        }
        pair_blocks.push((gi, first_term, first_pair, pair_coefficients));
    }

    // A device-resident state reduces every mask on the card; the host keeps
    // its state and norm for the moments pass below.
    let (values, host) = match backend.pauli_expectations_on_device(&combined) {
        Some(values) => (values?, None),
        None => {
            let state = backend.state_vector();
            let (values, norm) = pauli_expectations_from_masks(state, &combined);
            (values, Some((state, norm)))
        }
    };

    let mut mean: f64 = terms
        .iter()
        .filter(|(_, factors)| factors.is_empty())
        .map(|(c, _)| c)
        .sum();
    let mut group_variances = vec![0.0; grouping.groups.len()];

    for (gi, first_term, first_pair, pair_coefficients) in &pair_blocks {
        let group = &grouping.groups[*gi];
        let m1: f64 = group
            .term_indices
            .iter()
            .zip(&values[*first_term..])
            .map(|(&i, v)| terms[i].0 * v)
            .sum();
        let square_diag: f64 = group
            .term_indices
            .iter()
            .map(|&i| terms[i].0 * terms[i].0)
            .sum();
        let square_cross: f64 = pair_coefficients
            .iter()
            .zip(&values[*first_pair..])
            .map(|(c, v)| c * v)
            .sum();
        mean += m1;
        group_variances[*gi] = (square_diag + square_cross - m1 * m1).max(0.0);
    }

    // A Z-only group reads the state as run, any other group a copy rotated so
    // its terms read as Z strings (`x | z` per term). A device-resident state
    // takes both on the card and is exported only when the rotated copy does
    // not fit there.
    if !deferred.is_empty() {
        let requests: Vec<(Vec<u64>, Vec<f64>, u64, u64)> = deferred
            .iter()
            .map(|&gi| {
                let group = &grouping.groups[gi];
                let (x_bits, y_bits) = if group.is_z_only() {
                    (0, 0)
                } else {
                    group.rotation_masks()
                };
                (
                    group
                        .term_indices
                        .iter()
                        .map(|&i| (masks[i].0 | masks[i].1) as u64)
                        .collect(),
                    group.term_indices.iter().map(|&i| terms[i].0).collect(),
                    x_bits as u64,
                    y_bits as u64,
                )
            })
            .collect();
        let on_device = match host {
            Some(_) => None,
            None => backend.group_moments_on_device(&requests).transpose()?,
        };
        let moments = match on_device {
            Some(moments) => moments,
            None => {
                let exported;
                let (state, norm): (&[Complex64], f64) = match host {
                    Some(host) => host,
                    None => {
                        exported = backend.export_statevector()?;
                        (&exported, crate::backend::state_norm_sqr(&exported))
                    }
                };
                host_group_moments(state, norm, &requests)
            }
        };
        for (&gi, (m1, m2)) in deferred.iter().zip(moments) {
            mean += m1;
            group_variances[gi] = (m2 - m1 * m1).max(0.0);
        }
    }

    let variance = group_variances.iter().sum();
    Ok(ObservableExpectation {
        mean,
        variance: Some(variance),
        group_variances: Some(group_variances),
        std_error: None,
        metadata,
    })
}

/// The host moments pass over each `(zmasks, coefficients, x_bits, y_bits)`
/// request of [`grouped_expectation_on_state`].
pub(crate) fn host_group_moments(
    state: &[Complex64],
    norm: f64,
    requests: &[(Vec<u64>, Vec<f64>, u64, u64)],
) -> Vec<(f64, f64)> {
    let mut rotated = Vec::new();
    requests
        .iter()
        .map(|(zmasks, coefficients, x_bits, y_bits)| {
            let zmasks: Vec<usize> = zmasks.iter().map(|&z| z as usize).collect();
            let rotation = x_bits | y_bits;
            if rotation == 0 {
                return observable::weighted_group_moments(state, &zmasks, coefficients, norm);
            }
            observable::rotate_to_z_basis(state, &mut rotated, *x_bits as usize, *y_bits as usize);
            let growth = 2f64.powi(rotation.count_ones() as i32);
            observable::weighted_group_moments(&rotated, &zmasks, coefficients, norm * growth)
        })
        .collect()
}

/// Values from a route that evaluates rather than samples, so there is no
/// interval to report.
pub(in crate::sim) fn analytic_expectations(
    values: Vec<f64>,
    metadata: RunMetadata,
) -> ExpectationResult {
    ExpectationResult {
        values,
        std_errors: None,
        metadata,
    }
}

pub(in crate::sim) fn expectation_values_statevector(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    // Validate before the 2^n simulation so bad observables fail cheaply. The
    // mask reduction shifts by qubit index, so it follows the `init` that
    // rejects a width no mask can address.
    validate_observables(observables, circuit.num_qubits)?;

    let (backend, expected_device, masks) =
        evolved_statevector(kind, circuit, seed, limits, || {
            observables
                .iter()
                .map(|obs| pauli_masks(obs, circuit.num_qubits))
                .collect::<Result<Vec<_>>>()
        })?;

    let values = match backend.pauli_expectations_on_device(&masks) {
        Some(values) => values?,
        None => pauli_expectations_from_masks(backend.state_vector(), &masks).0,
    };
    let mut metadata = backend_metadata(&backend);
    if expected_device && metadata.placement == Placement::Host {
        metadata.reason = RouteRule::DeviceInitializationFallback;
    }
    Ok(analytic_expectations(values, metadata))
}
