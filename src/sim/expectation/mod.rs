//! Expectation-value, marginal, and observable execution.

pub(super) mod grouped;
mod pauli_engines;

use super::*;
pub(super) use grouped::{
    analytic_expectations, expectation_values_statevector, grouped_expectation_on_state,
    grouped_expectation_statevector, observable_expectation_real_statevector,
    operator_variance_real_statevector, operator_variance_statevector,
};
#[cfg(feature = "distributed")]
pub(super) use grouped::{grouped_expectation_distributed, operator_variance_distributed};
pub(super) use pauli_engines::*;

pub(crate) fn expectations_to_marginals(expectations: &[f64]) -> Vec<(f64, f64)> {
    expectations
        .iter()
        .map(|ez| {
            let p0 = ((1.0 + ez) / 2.0).clamp(0.0, 1.0);
            (p0, 1.0 - p0)
        })
        .collect()
}

pub(super) fn supports_pauli_marginal_backend(circuit: &Circuit) -> bool {
    circuit.is_clifford_plus_t() && !has_nonunitary_or_classical_ops(circuit)
}

/// Gate-set support is left to the engines, which accept Clifford gates and
/// Pauli rotations and report the offending gate by name.
pub(super) fn validate_pauli_marginal_backend(kind: &BackendKind, circuit: &Circuit) -> Result<()> {
    if has_nonunitary_or_classical_ops(circuit) {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "Pauli marginal backends require a unitary circuit without measurements, resets, or conditionals".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    pub(super) static NATIVE_EXPECTATION_EXECUTIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    pub(super) static NATIVE_MARGINAL_EXECUTIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

pub(super) fn execute_marginals(
    route: MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
    limits: &ResolvedLimits,
    require_exact: bool,
) -> Result<MarginalsResult> {
    match route {
        MarginalRoute::Common(common) => match common {
            CommonObservableRoute::Stochastic(num_samples) => {
                let spp = unified_pauli::run_spp(circuit, num_samples, seed)?;
                Ok(MarginalsResult {
                    marginals: expectations_to_marginals(&spp.expectations),
                    metadata: RunMetadata::approximate(ResolvedBackend::StochasticPauli)
                        .with_shots(num_samples)
                        .with_reason(RouteRule::ExplicitBackend),
                })
            }
            CommonObservableRoute::Deterministic(truncation) => {
                let spd = unified_pauli::run_spd_with(circuit, &truncation)?;
                Ok(MarginalsResult {
                    marginals: expectations_to_marginals(&spd.expectations),
                    metadata: spd_metadata(&truncation).with_reason(RouteRule::ExplicitBackend),
                })
            }
            CommonObservableRoute::Register(plan) => Ok(MarginalsResult {
                marginals: expectations_to_marginals(&plan.values()),
                metadata: RunMetadata::exact(ResolvedBackend::StabilizerRank)
                    .with_reason(RouteRule::CliffordRegister),
            }),
            CommonObservableRoute::TeleportedClifford(rewritten) => {
                let exact = SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0,
                };
                let spd = unified_pauli::run_spd_with(&rewritten, &exact)?;
                Ok(MarginalsResult {
                    marginals: expectations_to_marginals(&spd.expectations),
                    metadata: spd_metadata(&exact).with_reason(RouteRule::ZxPhaseTeleport),
                })
            }
            CommonObservableRoute::TeleportedRegister(plan) => Ok(MarginalsResult {
                marginals: expectations_to_marginals(&plan.values()),
                metadata: RunMetadata::exact(ResolvedBackend::StabilizerRank)
                    .with_reason(RouteRule::ZxPhaseTeleport),
            }),
            CommonObservableRoute::HypergraphC3(hg) => {
                specialized::execute_hypergraph_marginals(&hg)
            }
            CommonObservableRoute::OrbitQuotient(probe) => {
                specialized::execute_orbit_marginals(*probe)
            }
            CommonObservableRoute::Subspace(plan) => specialized::execute_subspace_marginals(&plan),
            CommonObservableRoute::FermionicGaussian { max_rank, rule } => {
                fermionic::execute_marginals(circuit, max_rank, rule, limits)
            }
            CommonObservableRoute::SparseProbed(sparse) => {
                let rule = backend_rule(kind, circuit, &BackendPlan::Sparse);
                let mut result = marginals_from_pauli_expectations(&*sparse, circuit.num_qubits)?;
                result.metadata.reason = route_metadata(&*sparse, false, rule).reason;
                Ok(result)
            }
            CommonObservableRoute::Tensor(planned, rule) => {
                let values = planned.contract(limits)?;
                Ok(MarginalsResult {
                    marginals: expectations_to_marginals(&values),
                    metadata: RunMetadata::exact(ResolvedBackend::TensorNetwork).with_reason(rule),
                })
            }
            CommonObservableRoute::Native(plan) => {
                #[cfg(test)]
                NATIVE_MARGINAL_EXECUTIONS.with(|c| c.set(c.get() + 1));
                let rule = backend_rule(kind, circuit, &plan);
                let mut backend = plan.build(seed, limits);
                execute(&mut *backend, circuit, &SimOptions::classical_only())?;
                let mut result = marginals_from_pauli_expectations(&*backend, circuit.num_qubits)?;
                result.metadata.reason = route_metadata(&*backend, plan.is_gpu(), rule).reason;
                Ok(result)
            }
        },
        MarginalRoute::Spd { budget } => {
            let exact = SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            };
            let result = match budget {
                Some(budget) => unified_pauli::run_spd_exact_within(circuit, budget)?,
                None => Some(unified_pauli::run_spd_with(circuit, &exact)?),
            };
            if let Some(spd) = result {
                return Ok(MarginalsResult {
                    marginals: expectations_to_marginals(&spd.expectations),
                    metadata: spd_metadata(&exact).with_reason(RouteRule::SpdExact),
                });
            }
            let fallback = decide_marginals_after_spd(kind, circuit, limits)?;
            if require_exact {
                require_exact_marginal(&fallback, kind, circuit, limits)?;
            }
            let mut result =
                execute_marginals(fallback, kind, circuit, seed, limits, require_exact)?;
            result.metadata.reason = RouteRule::SpdBudgetFallback;
            Ok(result)
        }
        MarginalRoute::Probabilities => {
            let result = run_with(kind.clone(), circuit, seed, limits)?;
            match result.probabilities {
                Some(probs) => Ok(MarginalsResult {
                    marginals: probs.marginals(),
                    metadata: result.metadata,
                }),
                None => Err(PrismError::BackendUnsupported {
                    backend: "simulate".into(),
                    operation: format!(
                        "marginals for {} qubits without backend probability output",
                        circuit.num_qubits
                    ),
                }),
            }
        }
    }
}

/// Compute `⟨ψ|P|ψ⟩` for each joint Pauli observable on a unitary circuit's
/// output state, using automatic backend selection. See
/// [`Simulate::expectation_values`] for explicit backend control.
///
/// # Examples
///
/// ```
/// use prism_q::sim::run_expectation_values;
/// use prism_q::{Circuit, Gate, PauliTerm};
///
/// let mut bell = Circuit::new(2, 0);
/// bell.add_gate(Gate::H, &[0]);
/// bell.add_gate(Gate::Cx, &[0, 1]);
///
/// let observables = vec![
///     vec![PauliTerm::z(0)],
///     vec![PauliTerm::z(0), PauliTerm::z(1)],
/// ];
/// let values = run_expectation_values(&bell, &observables, 42)?;
/// assert!(values[0].abs() < 1e-10); // <Z0> = 0
/// assert!((values[1] - 1.0).abs() < 1e-10); // <Z0 Z1> = 1
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_expectation_values(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    seed: u64,
) -> Result<Vec<f64>> {
    simulate(circuit).seed(seed).expectation_values(observables)
}

pub(super) fn run_expectation_values_with(
    kind: BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Vec<f64>> {
    run_expectation_values_reported(kind, circuit, observables, seed, limits)
        .map(ExpectationResult::into_values)
}

pub(super) fn run_expectation_values_reported(
    kind: BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    let route = decide_expectations(&kind, circuit, observables, limits)?;
    execute_expectations(route, &kind, circuit, observables, seed, limits)
}

pub(super) fn execute_expectations(
    route: ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    let rule = expectation_rule(&route, kind);
    let mut result = match route {
        ExpectationRoute::Common(common) => match common {
            CommonObservableRoute::Stochastic(num_samples) => {
                let results =
                    unified_pauli::run_spp_observables(circuit, observables, num_samples, seed)?;
                let mut values = Vec::with_capacity(results.len());
                let mut std_errors = Vec::with_capacity(results.len());
                for r in results {
                    values.push(r.mean);
                    std_errors.push(r.std_error);
                }
                Ok(ExpectationResult {
                    values,
                    std_errors: Some(std_errors),
                    metadata: RunMetadata::approximate(ResolvedBackend::StochasticPauli)
                        .with_shots(num_samples),
                })
            }
            CommonObservableRoute::Deterministic(truncation) => {
                let results =
                    unified_pauli::run_spd_observables_with(circuit, observables, &truncation)?;
                let values = results.into_iter().map(|r| r.mean).collect();
                Ok(analytic_expectations(values, spd_metadata(&truncation)))
            }
            CommonObservableRoute::Register(plan) => Ok(analytic_expectations(
                plan.values(),
                RunMetadata::exact(ResolvedBackend::StabilizerRank),
            )),
            CommonObservableRoute::TeleportedClifford(rewritten) => {
                let exact = SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0,
                };
                let results =
                    unified_pauli::run_spd_observables_with(&rewritten, observables, &exact)?;
                let values = results.into_iter().map(|r| r.mean).collect();
                Ok(analytic_expectations(values, spd_metadata(&exact)))
            }
            CommonObservableRoute::TeleportedRegister(plan) => Ok(analytic_expectations(
                plan.values(),
                RunMetadata::exact(ResolvedBackend::StabilizerRank),
            )),
            CommonObservableRoute::HypergraphC3(hg) => {
                specialized::execute_hypergraph_expectations(&hg, observables)
            }
            CommonObservableRoute::OrbitQuotient(probe) => {
                specialized::execute_orbit_expectations(*probe, observables)
            }
            CommonObservableRoute::Subspace(plan) => {
                specialized::execute_subspace_expectations(&plan, observables)
            }
            CommonObservableRoute::FermionicGaussian { max_rank, rule } => {
                fermionic::execute_expectations(circuit, observables, max_rank, rule, limits)
            }
            CommonObservableRoute::SparseProbed(sparse) => {
                let values = sparse.pauli_expectations(observables)?;
                Ok(analytic_expectations(
                    values,
                    route_metadata(&*sparse, false, rule),
                ))
            }
            CommonObservableRoute::Tensor(planned, _) => contract_tensor(planned, limits),
            CommonObservableRoute::Native(plan) => {
                #[cfg(test)]
                NATIVE_EXPECTATION_EXECUTIONS.with(|c| c.set(c.get() + 1));
                let mut backend = plan.build(seed, limits);
                execute(&mut *backend, circuit, &SimOptions::classical_only())?;
                let values = backend.pauli_expectations(observables)?;
                Ok(analytic_expectations(
                    values,
                    route_metadata(&*backend, plan.is_gpu(), rule),
                ))
            }
        },
        ExpectationRoute::Statevector => {
            expectation_values_statevector(kind, circuit, observables, seed, limits)
        }
        ExpectationRoute::Tapered(tr) => {
            use crate::circuit::tapering::TaperedTerm;
            let mut active_obs = Vec::with_capacity(observables.len());
            let mut mapping: Vec<Option<(f64, Option<usize>)>> =
                Vec::with_capacity(observables.len());
            for obs in observables {
                match tr.tapered.taper_pauli_term(obs) {
                    TaperedTerm::Zero => mapping.push(None),
                    TaperedTerm::Identity(sign) => mapping.push(Some((sign, None))),
                    TaperedTerm::Projected { sign, terms } => {
                        let idx = active_obs.len();
                        active_obs.push(terms);
                        mapping.push(Some((sign, Some(idx))));
                    }
                }
            }
            let inner_res = execute_expectations(
                tr.inner,
                kind,
                &tr.tapered.circuit,
                &active_obs,
                seed,
                limits,
            )?;
            let mut values = Vec::with_capacity(observables.len());
            let mut std_errors = inner_res
                .std_errors
                .as_ref()
                .map(|_| Vec::with_capacity(observables.len()));
            for entry in mapping {
                match entry {
                    None => {
                        values.push(0.0);
                        if let Some(errs) = &mut std_errors {
                            errs.push(0.0);
                        }
                    }
                    Some((sign, None)) => {
                        values.push(sign);
                        if let Some(errs) = &mut std_errors {
                            errs.push(0.0);
                        }
                    }
                    Some((sign, Some(idx))) => {
                        values.push(sign * inner_res.values[idx]);
                        if let (Some(errs), Some(inner_errs)) =
                            (&mut std_errors, &inner_res.std_errors)
                        {
                            errs.push(inner_errs[idx]);
                        }
                    }
                }
            }
            Ok(ExpectationResult {
                values,
                std_errors,
                metadata: inner_res.metadata,
            })
        }
    }?;
    if result.metadata.reason != RouteRule::DeviceInitializationFallback {
        result.metadata.reason = rule;
    }
    Ok(result)
}

/// Compute `⟨H⟩` and its grouped-measurement variance for a weighted Pauli
/// observable, using automatic backend selection. See
/// [`Simulate::observable_expectation`] for explicit backend control and
/// [`ObservableExpectation::variance`] for the variance contract.
///
/// # Examples
///
/// ```
/// use prism_q::sim::run_observable_expectation;
/// use prism_q::{Circuit, Gate, PauliObservable, PauliTerm};
///
/// let mut circuit = Circuit::new(2, 0);
/// circuit.add_gate(Gate::H, &[0]);
/// circuit.add_gate(Gate::Cx, &[0, 1]);
/// circuit.add_gate(Gate::T, &[0]);
///
/// let hamiltonian = PauliObservable::from_terms([
///     (1.0, vec![PauliTerm::z(0)]),
///     (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
/// ])?;
///
/// // The T phase moves nothing here: both terms are Z-only, one commuting
/// // group covers them, and the variance is exactly Var(H) with outcomes
/// // 2 and 0 at probability 1/2 each.
/// let result = run_observable_expectation(&circuit, &hamiltonian, 42)?;
/// assert!((result.mean - 1.0).abs() < 1e-10);
/// assert!((result.variance.unwrap() - 1.0).abs() < 1e-10);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_observable_expectation(
    circuit: &Circuit,
    observable: &PauliObservable,
    seed: u64,
) -> Result<ObservableExpectation> {
    simulate(circuit)
        .seed(seed)
        .observable_expectation(observable)
}

/// Evaluate a weighted observable on its expectation route. The deterministic
/// Pauli route propagates the whole sum once; every other route evaluates each
/// term and folds the values.
pub(super) fn execute_observable(
    route: ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    observable: &PauliObservable,
    observables: &[Vec<PauliTerm>],
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ObservableExpectation> {
    if let ExpectationRoute::Common(CommonObservableRoute::Deterministic(truncation)) = &route {
        let result = unified_pauli::run_spd_weighted_observable_with(
            circuit,
            &weighted_terms(observable),
            truncation,
        )?;
        let metadata = spd_metadata(truncation).with_reason(expectation_rule(&route, kind));
        return Ok(analytic_observable(result.mean, metadata));
    }
    if let ExpectationRoute::Common(CommonObservableRoute::TeleportedClifford(rewritten)) = &route {
        let exact = SpdTruncation::Threshold {
            epsilon: 0.0,
            max_terms: 0,
        };
        let result = unified_pauli::run_spd_weighted_observable_with(
            rewritten,
            &weighted_terms(observable),
            &exact,
        )?;
        let metadata = spd_metadata(&exact).with_reason(RouteRule::ZxPhaseTeleport);
        return Ok(analytic_observable(result.mean, metadata));
    }
    if let ExpectationRoute::Common(CommonObservableRoute::Subspace(plan)) = route {
        return specialized::execute_subspace_observable(&plan, observable);
    }
    if let ExpectationRoute::Common(CommonObservableRoute::Native(BackendPlan::RealStatevector {
        accel,
    })) = route
    {
        return observable_expectation_real_statevector(
            kind, &accel, circuit, observable, seed, limits,
        );
    }
    if let ExpectationRoute::Tapered(tr) = route {
        let tapered_obs = tr.tapered.taper_observable(observable);
        if matches!(tr.inner, ExpectationRoute::Statevector) {
            return grouped_expectation_statevector(
                kind,
                &tr.tapered.circuit,
                &tapered_obs,
                seed,
                limits,
            );
        }
        let t_vecs = observable_vecs(&tapered_obs);
        return execute_observable(
            tr.inner,
            kind,
            &tr.tapered.circuit,
            &tapered_obs,
            &t_vecs,
            seed,
            limits,
        );
    }
    let result = execute_expectations(route, kind, circuit, observables, seed, limits)?;
    Ok(weighted_observable_result(
        observable,
        &result.values,
        result.std_errors.as_deref(),
        result.metadata,
    ))
}

pub(super) fn weighted_terms(observable: &PauliObservable) -> Vec<(f64, &[PauliTerm])> {
    observable
        .terms()
        .iter()
        .map(|(weight, factors)| (*weight, factors.as_slice()))
        .collect()
}

pub(super) fn analytic_observable(mean: f64, metadata: RunMetadata) -> ObservableExpectation {
    ObservableExpectation {
        mean,
        variance: None,
        group_variances: None,
        std_error: None,
        metadata,
    }
}

pub(super) fn observable_vecs(observable: &PauliObservable) -> Vec<Vec<PauliTerm>> {
    observable
        .terms()
        .iter()
        .map(|(_, factors)| factors.clone())
        .collect()
}

/// Fold per-term values into the weighted mean; no grouped traversal ran, so
/// there is no variance to report. Independent per-term estimates combine
/// into the weighted-sum standard error.
pub(super) fn weighted_observable_result(
    observable: &PauliObservable,
    values: &[f64],
    std_errors: Option<&[f64]>,
    metadata: RunMetadata,
) -> ObservableExpectation {
    let coefficients = observable.terms().iter().map(|(c, _)| *c);
    let mean = coefficients.clone().zip(values).map(|(c, v)| c * v).sum();
    let std_error = std_errors.map(|errors| {
        coefficients
            .zip(errors)
            .map(|(c, e)| (c * e).powi(2))
            .sum::<f64>()
            .sqrt()
    });
    ObservableExpectation {
        mean,
        variance: None,
        group_variances: None,
        std_error,
        metadata,
    }
}
