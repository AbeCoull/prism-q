//! Expectation-value, weighted observable, and operator variance terminals for [`Simulate`].

use super::*;

impl<'c> Simulate<'c, Seeded> {
    /// Compute `⟨ψ|P|ψ⟩` for each joint Pauli observable on the circuit's
    /// output state, honoring the selected backend.
    ///
    /// Each observable is a product of single-qubit Paulis (identity factors
    /// omitted). The circuit must be unitary, except that the density-matrix
    /// backends evolve a reset as a channel. Clifford circuits propagate each
    /// observable exactly. Non-Clifford circuits use the state vector while they
    /// fit it; above that cap the selected backend evaluates the observable on
    /// its own representation, and a backend without one reports
    /// `BackendUnsupported` naming itself.
    ///
    /// With a noise model attached the value is the exact `Tr(rho P)` on the
    /// evolved mixture, which needs the density-matrix backend. A model
    /// carrying readout error is rejected: readout acts on the measurement
    /// record, which no observable sees, and `shots` on the same model would
    /// disagree by the readout rate.
    #[inline]
    pub fn expectation_values(self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        self.reject_saves("expectation_values")?;
        self.expectation_values_reported(observables)
            .map(ExpectationResult::into_values)
    }

    /// [`Simulate::expectation_values`] with the provenance of the run and, for
    /// a route that estimates rather than evaluates, a standard error per value.
    pub fn expectation_values_reported(
        self,
        observables: &[Vec<PauliTerm>],
    ) -> Result<ExpectationResult> {
        self.reject_saves("expectation_values_reported")?;
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .expectation_values_reported(observables);
        }
        validate_observables(observables, self.circuit.num_qubits)?;
        if let Some(mask) = self.s_gauge_real_mask() {
            let conj =
                crate::backend::real_statevector::conjugate_circuit_by_s_gauge(self.circuit, mask);
            let mut mapped = Vec::with_capacity(observables.len());
            let mut signs = Vec::with_capacity(observables.len());
            for obs in observables {
                let (m, s) =
                    crate::backend::real_statevector::conjugate_pauli_by_s_gauge(obs, mask);
                mapped.push(m);
                signs.push(s);
            }
            let mut res = self
                .over(&conj)
                .seed(self.seed_value())
                .expectation_values_reported(&mapped)?;
            for (val, sign) in res.values.iter_mut().zip(signs) {
                *val *= sign;
            }
            return Ok(res);
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        if should_run_prepass_upfront(req)
            && let Some(prepass) = try_prepass_expectations(req, observables, false)
        {
            return self.execute_prepass_expectation_values(
                req,
                prepass,
                observables.len(),
                seed,
                limits,
            );
        }
        let decision = decide_expectation_request(
            req,
            || std::borrow::Cow::Borrowed(observables),
            observables.len(),
            false,
            "expectation values",
        )?;
        if !should_run_prepass_upfront(req)
            && let Some(mode) = prepass_mode_for_expectation_decision(&decision, req)
            && let Some(prepass) = try_prepass_expectations_for_mode(req, observables, false, mode)
        {
            return self.execute_prepass_expectation_values(
                req,
                prepass,
                observables.len(),
                seed,
                limits,
            );
        }
        self.execute_expectation_decision_for(req, decision, observables, seed, limits)
    }

    fn execute_prepass_expectation_values(
        &self,
        req: RouteRequest<'_>,
        prepass: PrepassExpectation,
        total_observables: usize,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ExpectationResult> {
        match prepass {
            PrepassExpectation::Single(comp) => {
                let Some((comp_c, comp_n)) = comp.subcircuit else {
                    return Ok(constant_expectation_result(
                        &self.kind,
                        self.noise_model.is_some(),
                        &comp.observables,
                    ));
                };
                let mapped_obs: Vec<Vec<PauliTerm>> =
                    comp.observables.iter().map(|(_, ts)| ts.clone()).collect();
                let comp_req = RouteRequest {
                    circuit: &comp_c,
                    noise_model: comp_n.as_ref(),
                    ..req
                };
                let decision = if compacted_uses_direct_statevector(comp_req) {
                    ExpectationDecision::Standard(ExpectationRoute::Statevector)
                } else {
                    decide_expectation_request(
                        comp_req,
                        || std::borrow::Cow::Borrowed(&mapped_obs),
                        mapped_obs.len(),
                        false,
                        "expectation values",
                    )?
                };
                let mut res = self.execute_expectation_decision_for(
                    comp_req,
                    decision,
                    &mapped_obs,
                    seed,
                    limits,
                )?;
                scale_expectation_values(&mut res, &comp.observables);
                Ok(res)
            }
            PrepassExpectation::Clustered(clustered) => {
                let res = execute_clustered_expectations(
                    &self.kind,
                    &clustered,
                    total_observables,
                    self.noise_model.is_some(),
                    seed,
                    limits,
                )?;
                ensure_exact_result(self.require_exact, &res.metadata)?;
                Ok(res)
            }
        }
    }

    fn execute_expectation_decision_for(
        &self,
        req: RouteRequest<'_>,
        decision: ExpectationDecision,
        observables: &[Vec<PauliTerm>],
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ExpectationResult> {
        reject_if_inexact(self.require_exact, req.kind, || decision.exactness(req))?;
        let result = match decision {
            ExpectationDecision::PauliPath { epsilon, max_terms } => pauli_path_expectations(
                req.circuit,
                req.noise_model,
                observables,
                epsilon,
                max_terms,
            )?,
            ExpectationDecision::NoisyMpo { max_bond_dim } => mpo_expectations(
                req.circuit,
                req.noise_model,
                observables,
                max_bond_dim,
                seed,
                limits,
            )?,
            ExpectationDecision::NoisyTensorNetworkBp { max_bond_dim } => tn_bp_noisy_expectations(
                req.circuit,
                req.noise_model
                    .expect("NoisyTensorNetworkBp requires noise"),
                observables,
                max_bond_dim,
                limits,
            )?,
            ExpectationDecision::ResetChannelMixture => reset_channel_expectations(
                req.kind,
                req.circuit,
                observables,
                req.noise_model,
                req.initial_state,
                seed,
                limits,
            )?,
            ExpectationDecision::AutoNoisyPauliPath => {
                let noise_model = req.noise_model.expect("AutoNoisyPauliPath requires noise");
                if let Some(result) = try_auto_pauli_path_expectations(
                    req.circuit,
                    noise_model,
                    observables,
                    fingerprint::AUTO_PAULI_PATH_MAX_TERMS,
                    fingerprint::AUTO_PAULI_PATH_ANALYTIC_L1_TOL,
                )? {
                    return Ok(result);
                }
                require_exact_mixture(req.kind, "expectation values")?;
                let values = noise::dm_expectation_values(
                    req.kind,
                    req.circuit,
                    observables,
                    Some(noise_model),
                    req.initial_state,
                    seed,
                    limits,
                )?;
                analytic_expectations(values, exact_mixture_metadata(req.kind))
            }
            ExpectationDecision::ExactMixture => {
                let noise_model = req.noise_model.expect("ExactMixture requires noise");
                let values = noise::dm_expectation_values(
                    req.kind,
                    req.circuit,
                    observables,
                    Some(noise_model),
                    req.initial_state,
                    seed,
                    limits,
                )?;
                analytic_expectations(values, exact_mixture_metadata(req.kind))
            }
            ExpectationDecision::InitialState(_) => expectation_values_from_initial_state(
                req.kind,
                req.circuit,
                req.initial_state.expect("InitialState requires state"),
                observables,
                seed,
                limits,
            )?,
            ExpectationDecision::GroupedStatevector => {
                unreachable!("grouped_ok is false for expectation_values_reported")
            }
            ExpectationDecision::Standard(route) => {
                execute_expectations(route, req.kind, req.circuit, observables, seed, limits)?
            }
        };
        ensure_exact_result(self.require_exact, &result.metadata)?;
        Ok(result)
    }

    /// Estimate `Tr(rho P)` for each joint Pauli observable by averaging
    /// `Backend::pauli_expectations` across `trajectories` pure-state noise
    /// trajectories.
    ///
    /// Serves noisy expectation values on pure-state backends (`Statevector`,
    /// `StatevectorGpu`, `StatevectorDistributed`, `Mps`, `Factored`, `Sparse`,
    /// `TensorNetwork`, `ProductState`, and Clifford tableaux under Pauli noise)
    /// past the `DensityMatrix` qubit ceiling, including circuits with resets.
    /// Returns sample means and standard errors for each observable. Rejects
    /// `require_exact()`, readout error, leakage channels, measurements,
    /// conditionals, saves, `initial_density_matrix`, and density-matrix
    /// backends (which evaluate the exact mixture via
    /// [`Simulate::expectation_values_reported`]). Pre-execution [`Simulate::plan`]
    /// models this terminal through [`Query::ExpectationSampled`].
    pub fn expectation_values_sampled(
        self,
        observables: &[Vec<PauliTerm>],
        trajectories: usize,
    ) -> Result<ExpectationResult> {
        self.reject_saves("expectation_values_sampled")?;
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .expectation_values_sampled(observables, trajectories);
        }
        if trajectories == 0 {
            return Err(PrismError::InvalidParameter {
                message: "trajectories must be at least 1".into(),
            });
        }
        if self.require_exact {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", self.kind),
                reason: "sampled trajectory expectation values are approximate; drop \
                         require_exact() or evaluate the exact mixture on DensityMatrix"
                    .into(),
            });
        }
        validate_observables(observables, self.circuit.num_qubits)?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        let (plan, initial_amps, empty_noise) =
            match decide_sampled_expectation_request(req, observables.len(), trajectories)? {
                SampledExpectationDecision::AutoPauliPath {
                    noise_model,
                    trajectories,
                } => {
                    let l1_tol = fingerprint::auto_pauli_path_sampled_l1_tol(trajectories);
                    if let Some(result) = try_auto_pauli_path_expectations(
                        self.circuit,
                        noise_model,
                        observables,
                        fingerprint::AUTO_PAULI_PATH_MAX_TERMS,
                        l1_tol,
                    )? {
                        return Ok(result);
                    }
                    let plan = decide_noisy_program(&self.kind, self.circuit, noise_model, limits)?;
                    (plan, None, None)
                }
                SampledExpectationDecision::Trajectory {
                    plan, initial_amps, ..
                } => {
                    let empty_noise = self
                        .noise_model
                        .is_none()
                        .then(|| NoiseModel::noiseless_for(self.circuit));
                    (plan, initial_amps, empty_noise)
                }
            };
        let noise_model = self
            .noise_model
            .or(empty_noise.as_ref())
            .expect("empty_noise constructed when noise_model is None");
        #[cfg(feature = "distributed")]
        let is_distributed = matches!(plan, BackendPlan::Distributed(_));
        #[cfg(not(feature = "distributed"))]
        let is_distributed = false;
        let force_serial = plan.is_gpu() || is_distributed;
        let run = |plan: &BackendPlan, limits: &ResolvedLimits| {
            let site_order = plan.trajectory_site_order(self.circuit);
            trajectory::run_trajectory_expectations(
                |s| plan.build_in_order(s, limits, site_order.as_ref()),
                self.circuit,
                noise_model,
                initial_amps,
                observables,
                trajectories,
                seed,
                force_serial,
                plan.resolved(),
            )
        };
        let width = self.circuit.num_qubits;
        dispatch::with_low_bond_fallback(&self.kind, &plan, width, limits, run).map(|mut result| {
            if plan.is_gpu() && result.metadata.placement == Placement::Host {
                result.metadata.reason = RouteRule::DeviceInitializationFallback;
            }
            result
        })
    }

    /// Compute `⟨H⟩` and its grouped-measurement variance for a weighted
    /// Pauli observable on the circuit's output state.
    ///
    /// The statevector family evaluates one traversal per qubit-wise-commuting
    /// group and reports the variance; see [`ObservableExpectation::variance`]
    /// for what the number means. The deterministic Pauli and Pauli path routes
    /// propagate the weighted sum once, so their truncation applies to the
    /// merged sum. Every other route, including runs with a noise model or
    /// start state attached, evaluates term by term through
    /// [`Simulate::expectation_values`] semantics. Neither reports a variance.
    /// A noise model carrying readout error is rejected for the same reason as
    /// there.
    pub fn observable_expectation(
        self,
        observable: &PauliObservable,
    ) -> Result<ObservableExpectation> {
        self.reject_saves("observable_expectation")?;
        if let Some(named) = self.named_clifford_past_dense() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .observable_expectation(observable);
        }
        self.observable_expectation_ref(observable)
    }

    /// [`Simulate::observable_expectation`] without consuming the builder, so
    /// [`Simulate::observable_variance`] can evaluate `H` and `H^2` on one
    /// request.
    fn observable_expectation_ref(
        &self,
        observable: &PauliObservable,
    ) -> Result<ObservableExpectation> {
        validate_weighted_observable(observable.terms(), self.circuit.num_qubits)?;
        if let Some(mask) = self.s_gauge_real_mask() {
            let conj =
                crate::backend::real_statevector::conjugate_circuit_by_s_gauge(self.circuit, mask);
            let mapped_terms = observable.terms().iter().map(|(coeff, factors)| {
                let (m, sign) =
                    crate::backend::real_statevector::conjugate_pauli_by_s_gauge(factors, mask);
                (*coeff * sign, m)
            });
            let mapped_obs = PauliObservable::from_terms(mapped_terms)?;
            return self
                .over(&conj)
                .seed(self.seed_value())
                .observable_expectation_ref(&mapped_obs);
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        let obs_vecs = observable_vecs(observable);
        if should_run_prepass_upfront(req)
            && let Some(prepass) = try_prepass_expectations(req, &obs_vecs, true)
        {
            return self.execute_prepass_observable(
                req,
                prepass,
                observable,
                obs_vecs.len(),
                seed,
                limits,
            );
        }
        let mut materialized = Some(obs_vecs);
        let decision = decide_expectation_request(
            req,
            || {
                std::borrow::Cow::Owned(
                    materialized
                        .clone()
                        .unwrap_or_else(|| observable_vecs(observable)),
                )
            },
            observable.terms().len(),
            true,
            "observable expectation",
        )?;
        if !should_run_prepass_upfront(req)
            && let Some(mode) = prepass_mode_for_expectation_decision(&decision, req)
        {
            let vecs = materialized.as_deref().unwrap();
            if let Some(prepass) = try_prepass_expectations_for_mode(req, vecs, true, mode) {
                return self.execute_prepass_observable(
                    req,
                    prepass,
                    observable,
                    vecs.len(),
                    seed,
                    limits,
                );
            }
        }
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        self.execute_observable_decision_for(
            req,
            decision,
            observable,
            materialized.take(),
            seed,
            limits,
        )
    }

    fn execute_prepass_observable(
        &self,
        req: RouteRequest<'_>,
        prepass: PrepassExpectation,
        observable: &PauliObservable,
        num_terms: usize,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ObservableExpectation> {
        match prepass {
            PrepassExpectation::Single(comp) => {
                let Some((comp_c, comp_n)) = comp.subcircuit else {
                    let res = constant_expectation_result(
                        &self.kind,
                        self.noise_model.is_some(),
                        &comp.observables,
                    );
                    return Ok(weighted_observable_result(
                        observable,
                        &res.values,
                        None,
                        res.metadata,
                    ));
                };
                let comp_terms: Vec<(f64, Vec<PauliTerm>)> = observable
                    .terms()
                    .iter()
                    .zip(comp.observables)
                    .map(|((c, _), (scale, ts))| (c * scale, ts))
                    .collect();
                let comp_obs = PauliObservable::from_terms(comp_terms)?;
                let comp_req = RouteRequest {
                    circuit: &comp_c,
                    noise_model: comp_n.as_ref(),
                    ..req
                };
                let mut comp_mat: Option<Vec<Vec<PauliTerm>>> = None;
                let decision = if compacted_uses_direct_statevector(comp_req) {
                    ExpectationDecision::GroupedStatevector
                } else {
                    decide_expectation_request(
                        comp_req,
                        || {
                            let vecs = observable_vecs(&comp_obs);
                            comp_mat = Some(vecs.clone());
                            std::borrow::Cow::Owned(vecs)
                        },
                        comp_obs.terms().len(),
                        true,
                        "observable expectation",
                    )?
                };
                reject_if_inexact(self.require_exact, comp_req.kind, || {
                    decision.exactness(comp_req)
                })?;
                self.execute_observable_decision_for(
                    comp_req, decision, &comp_obs, comp_mat, seed, limits,
                )
            }
            PrepassExpectation::Clustered(clustered) => {
                let res = execute_clustered_expectations(
                    &self.kind,
                    &clustered,
                    num_terms,
                    self.noise_model.is_some(),
                    seed,
                    limits,
                )?;
                ensure_exact_result(self.require_exact, &res.metadata)?;
                Ok(weighted_observable_result(
                    observable,
                    &res.values,
                    None,
                    res.metadata,
                ))
            }
        }
    }

    fn execute_observable_decision(
        &self,
        decision: ExpectationDecision,
        observable: &PauliObservable,
        materialized: Option<Vec<Vec<PauliTerm>>>,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ObservableExpectation> {
        let req = self.route_request(limits);
        self.execute_observable_decision_for(req, decision, observable, materialized, seed, limits)
    }

    fn execute_observable_decision_for(
        &self,
        req: RouteRequest<'_>,
        decision: ExpectationDecision,
        observable: &PauliObservable,
        materialized: Option<Vec<Vec<PauliTerm>>>,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ObservableExpectation> {
        let result = match decision {
            ExpectationDecision::PauliPath { epsilon, max_terms } => {
                pauli_path_observable(req.circuit, req.noise_model, observable, epsilon, max_terms)?
            }
            ExpectationDecision::NoisyMpo { max_bond_dim } => mpo_observable(
                req.circuit,
                req.noise_model,
                observable,
                max_bond_dim,
                seed,
                limits,
            )?,
            ExpectationDecision::NoisyTensorNetworkBp { max_bond_dim } => tn_bp_noisy_observable(
                req.circuit,
                req.noise_model
                    .expect("NoisyTensorNetworkBp requires noise"),
                observable,
                max_bond_dim,
                limits,
            )?,
            ExpectationDecision::ResetChannelMixture => {
                let result = reset_channel_expectations(
                    req.kind,
                    req.circuit,
                    &observable_vecs(observable),
                    req.noise_model,
                    req.initial_state,
                    seed,
                    limits,
                )?;
                weighted_observable_result(observable, &result.values, None, result.metadata)
            }
            ExpectationDecision::AutoNoisyPauliPath => {
                let noise_model = req.noise_model.expect("AutoNoisyPauliPath requires noise");
                if let Some(result) = try_auto_pauli_path_observable(
                    req.circuit,
                    noise_model,
                    observable,
                    fingerprint::AUTO_PAULI_PATH_MAX_TERMS,
                    fingerprint::AUTO_PAULI_PATH_ANALYTIC_L1_TOL,
                )? {
                    return Ok(result);
                }
                require_exact_mixture(req.kind, "expectation values")?;
                let values = noise::dm_expectation_values(
                    req.kind,
                    req.circuit,
                    &observable_vecs(observable),
                    Some(noise_model),
                    req.initial_state,
                    seed,
                    limits,
                )?;
                weighted_observable_result(
                    observable,
                    &values,
                    None,
                    exact_mixture_metadata(req.kind),
                )
            }
            ExpectationDecision::ExactMixture => {
                let noise_model = req.noise_model.expect("ExactMixture requires noise");
                let values = noise::dm_expectation_values(
                    req.kind,
                    req.circuit,
                    &observable_vecs(observable),
                    Some(noise_model),
                    req.initial_state,
                    seed,
                    limits,
                )?;
                weighted_observable_result(
                    observable,
                    &values,
                    None,
                    exact_mixture_metadata(req.kind),
                )
            }
            ExpectationDecision::InitialState(_) => {
                let result = expectation_values_from_initial_state(
                    req.kind,
                    req.circuit,
                    req.initial_state.expect("InitialState requires state"),
                    &observable_vecs(observable),
                    seed,
                    limits,
                )?;
                weighted_observable_result(
                    observable,
                    &result.values,
                    result.std_errors.as_deref(),
                    result.metadata,
                )
            }
            ExpectationDecision::GroupedStatevector => {
                grouped_expectation_statevector(req.kind, req.circuit, observable, seed, limits)?
            }
            ExpectationDecision::Standard(route) => {
                #[cfg(feature = "distributed")]
                if let Some(target) = req.kind.distributed_target() {
                    return grouped_expectation_distributed(
                        &target,
                        req.circuit,
                        observable,
                        seed,
                        limits,
                    );
                }
                let observables = materialized.unwrap_or_else(|| observable_vecs(observable));
                execute_observable(
                    route,
                    req.kind,
                    req.circuit,
                    observable,
                    &observables,
                    seed,
                    limits,
                )?
            }
        };
        ensure_exact_result(self.require_exact, &result.metadata)?;
        Ok(result)
    }

    /// `Var(H) = <H^2> - <H>^2` for a weighted Pauli observable on the
    /// circuit's output state.
    ///
    /// This is the spread of the operator itself, the number a shot-based
    /// estimate of `<H>` converges on dividing by the shot count. It is not
    /// [`ObservableExpectation::variance`], which sums per-group variances and
    /// so drops the covariance between measurement groups.
    ///
    /// Evaluates `H` and the square of its traceless part through
    /// [`Simulate::observable_expectation`], so backend routing, noise, and
    /// start states behave as they do there. The constant term is held out of
    /// the square rather than cancelled inside it; see
    /// splitting the identity term out first. The square carries up to `T^2`
    /// terms over `H`'s `T` terms.
    pub fn observable_variance(self, observable: &PauliObservable) -> Result<ObservableVariance> {
        self.reject_saves("observable_variance")?;
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .observable_variance(observable);
        }
        validate_weighted_observable(observable.terms(), self.circuit.num_qubits)?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        let mut materialized: Option<Vec<Vec<PauliTerm>>> = None;
        let decision = decide_expectation_request(
            req,
            || {
                let vecs = observable_vecs(observable);
                materialized = Some(vecs.clone());
                std::borrow::Cow::Owned(vecs)
            },
            observable.terms().len(),
            true,
            "observable expectation",
        )?;
        if matches!(decision, ExpectationDecision::GroupedStatevector) {
            return operator_variance_statevector(
                &self.kind,
                self.circuit,
                observable,
                seed,
                limits,
            );
        }
        if let ExpectationDecision::Standard(ExpectationRoute::Common(
            CommonObservableRoute::Native(BackendPlan::RealStatevector { ref accel }),
        )) = decision
        {
            return operator_variance_real_statevector(
                &self.kind,
                accel,
                self.circuit,
                observable,
                seed,
                limits,
            );
        }
        if let ExpectationDecision::Standard(ExpectationRoute::Common(
            CommonObservableRoute::Subspace(ref plan),
        )) = decision
            && let Some(var) = specialized::try_execute_subspace_variance(plan, observable)?
        {
            return Ok(var);
        }
        if matches!(
            decision,
            ExpectationDecision::ExactMixture | ExpectationDecision::ResetChannelMixture
        ) && let Some(var) = noise::try_ptm_operator_variance(
            &self.kind,
            self.circuit,
            self.noise_model,
            self.initial_state,
            observable,
            limits,
        )? {
            return Ok(var);
        }
        if let ExpectationDecision::Standard(ExpectationRoute::Tapered(ref tr)) = decision
            && matches!(
                tr.inner,
                ExpectationRoute::Statevector
                    | ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::RealStatevector { .. }
                    ))
            )
        {
            let obs_vecs = materialized
                .as_deref()
                .map(std::borrow::Cow::Borrowed)
                .unwrap_or_else(|| std::borrow::Cow::Owned(observable_vecs(observable)));
            let is_real_inner = matches!(
                tr.inner,
                ExpectationRoute::Common(CommonObservableRoute::Native(
                    BackendPlan::RealStatevector { .. }
                ))
            );
            if let Some((var_taper, _)) = crate::circuit::tapering::taper_circuit(
                self.circuit,
                None,
                Some(&obs_vecs),
                crate::circuit::tapering::TaperOptions::for_statevector(
                    limits.statevector_qubits.value,
                ),
            ) {
                let var_obs = var_taper.taper_observable(observable);
                if is_real_inner {
                    if let Some(BackendPlan::RealStatevector { accel }) =
                        dispatch::try_auto_gpu_real_plan(
                            &self.kind,
                            &var_taper.circuit,
                            false,
                            limits,
                        )
                    {
                        return operator_variance_real_statevector(
                            &self.kind,
                            &accel,
                            &var_taper.circuit,
                            &var_obs,
                            seed,
                            limits,
                        );
                    }
                    if specialized::auto_below_cap_cpu_real_eligible(&var_taper.circuit) {
                        return operator_variance_real_statevector(
                            &self.kind,
                            &dispatch::Accel::Cpu,
                            &var_taper.circuit,
                            &var_obs,
                            seed,
                            limits,
                        );
                    }
                }
                return operator_variance_statevector(
                    &self.kind,
                    &var_taper.circuit,
                    &var_obs,
                    seed,
                    limits,
                );
            }
            if let ExpectationRoute::Common(CommonObservableRoute::Native(
                BackendPlan::RealStatevector { ref accel },
            )) = tr.inner
            {
                return operator_variance_real_statevector(
                    &self.kind,
                    accel,
                    self.circuit,
                    observable,
                    seed,
                    limits,
                );
            }
            return operator_variance_statevector(
                &self.kind,
                self.circuit,
                observable,
                seed,
                limits,
            );
        }
        #[cfg(feature = "distributed")]
        if let Some(target) = self.kind.distributed_target()
            && self.noise_model.is_none()
        {
            return operator_variance_distributed(
                &target,
                self.circuit,
                self.initial_state,
                observable,
                seed,
                limits,
            );
        }
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        let (offset, traceless) = observable.split_identity();
        let mean =
            self.execute_observable_decision(decision, observable, materialized, seed, limits)?;
        let second = self.observable_expectation_ref(&traceless.square())?;
        let centered = mean.mean - offset;
        Ok(ObservableVariance {
            variance: second.mean - centered * centered,
            mean: mean.mean,
            metadata: mean.metadata,
        })
    }
}
