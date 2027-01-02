//! Execution terminals for [`Simulate`]: `run`, `shots`, `sample_counts`,
//! `marginals`, `probabilities_of`, and `state_vector`.

use super::*;

impl<'c> Simulate<'c, Seeded> {
    /// Execute the circuit once.
    ///
    /// With a noise model attached the probabilities are the exact noisy
    /// distribution rather than one trajectory, so the run needs the
    /// density-matrix backend; the classical bits are one draw, matching
    /// `shots(1)`. Readout error reaches the draw and not the state, so a
    /// model carrying it is rejected rather than answered with two fields from
    /// different distributions; `shots` and `sample_counts` apply it.
    #[inline]
    pub fn run(self) -> Result<RunOutcome> {
        if let Some(named) = self.named_clifford() {
            return self.over(&named).seed(self.seed_value()).run();
        }
        validate_kind_parameters(&self.kind)?;
        if let Some(mask) = self.s_gauge_real_mask() {
            let conj =
                crate::backend::real_statevector::conjugate_circuit_by_s_gauge(self.circuit, mask);
            return self.over(&conj).seed(self.seed_value()).run();
        }
        if self.noise_model.is_some() {
            self.reject_saves("a noisy run")?;
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        let decision = decide_run(req)?;
        let defer_exact = matches!(decision, RunDecision::Standard) && self.kind.is_auto();
        if !defer_exact {
            reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        }
        match decision {
            RunDecision::NoisyMpo { max_bond_dim } => {
                let noise_model = self.noise_model.expect("NoisyMpo requires noise");
                let mpo = evolve_mpo(self.circuit, Some(noise_model), max_bond_dim, seed, limits)?;
                let probabilities = Probabilities::Dense(mpo.probabilities()?);
                let classical_bits =
                    sample_exact_noisy_shots(&probabilities, self.circuit, noise_model, 1, seed)
                        .swap_remove(0);
                let metadata = mpo_metadata(&mpo);
                ensure_exact_result(self.require_exact, &metadata)?;
                Ok(RunOutcome {
                    classical_bits,
                    probabilities: Some(probabilities),
                    metadata,
                    saves: Vec::new(),
                })
            }
            RunDecision::ExactMixture => {
                let noise_model = self.noise_model.expect("ExactMixture requires noise");
                let probabilities = exact_noisy_probabilities(
                    &self.kind,
                    self.circuit,
                    noise_model,
                    self.initial_state,
                    seed,
                    limits,
                )?;
                let classical_bits =
                    sample_exact_noisy_shots(&probabilities, self.circuit, noise_model, 1, seed)
                        .swap_remove(0);
                Ok(RunOutcome {
                    classical_bits,
                    probabilities: Some(probabilities),
                    metadata: exact_mixture_metadata(&self.kind),
                    saves: Vec::new(),
                })
            }
            RunDecision::InitialState(_) => run_from_initial_state(
                &self.kind,
                self.circuit,
                self.initial_state.expect("InitialState requires state"),
                seed,
                &SimOptions::default(),
                limits,
            ),
            RunDecision::Standard => {
                let outcome = run_with_internal_checked(
                    self.kind,
                    self.circuit,
                    seed,
                    SimOptions::default(),
                    limits,
                    defer_exact && self.require_exact,
                )?;
                ensure_exact_result(self.require_exact, &outcome.metadata)?;
                Ok(outcome)
            }
        }
    }

    /// Refuse a circuit carrying save points on a terminal that cannot return
    /// them. Only [`Simulate::run`] has a place to put the records.
    pub(in crate::sim) fn reject_saves(&self, terminal: &str) -> Result<()> {
        validate_kind_parameters(&self.kind)?;
        decline_saves(self.circuit, format_args!("{:?}", self.kind), terminal)
    }

    fn execute_non_standard_shots(
        self,
        decision: ShotDecision,
        num_shots: usize,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ShotsResult> {
        match decision {
            ShotDecision::NoisyMpo { max_bond_dim } => mpo_shots_noisy(
                self.circuit,
                self.noise_model.expect("NoisyMpo requires noise"),
                max_bond_dim,
                num_shots,
                seed,
                limits,
            ),
            #[cfg(feature = "distributed")]
            ShotDecision::NoisyDistributed => {
                let Some(target) = self.kind.distributed_target() else {
                    unreachable!("NoisyDistributed requires a distributed backend kind");
                };
                run_noisy_shots_distributed(
                    &self.kind,
                    target,
                    self.circuit,
                    self.noise_model.expect("NoisyDistributed requires noise"),
                    num_shots,
                    seed,
                    limits,
                )
            }
            ShotDecision::Noisy(route) => {
                let mut limits = *limits;
                // The low-bond trial repeats on the statevector below its floor, so a floor
                // of one keeps the result exact.
                if self.require_exact
                    && self.kind.is_auto()
                    && self.circuit.num_qubits <= limits.statevector_qubits.value
                {
                    limits.min_fidelity_estimate = Some(1.0);
                }
                execute_noisy_shots(
                    self.kind,
                    self.circuit,
                    self.noise_model.expect("Noisy requires noise"),
                    route,
                    num_shots,
                    seed,
                    &limits,
                )
            }
            ShotDecision::InitialState(_) => shots_from_initial_state(
                &self.kind,
                self.circuit,
                self.initial_state.expect("InitialState requires state"),
                num_shots,
                seed,
                limits,
            ),
            #[cfg(feature = "distributed")]
            ShotDecision::Distributed(_) => {
                let Some(target) = self.kind.distributed_target() else {
                    unreachable!("Distributed requires a distributed backend kind");
                };
                run_shots_distributed(target, self.circuit, num_shots, seed, limits).map(
                    |mut result| {
                        result.metadata.reason = RouteRule::ExplicitBackend;
                        result
                    },
                )
            }
            ShotDecision::Standard { .. } => {
                unreachable!("Standard shot decisions are handled by caller")
            }
        }
    }

    /// Execute `num_shots` times, collecting per-shot classical bits. Accepts
    /// an attached noise model.
    #[inline]
    pub fn shots(self, num_shots: usize) -> Result<ShotsResult> {
        self.reject_saves("shots")?;
        if let Some(named) = self.named_clifford() {
            return self.over(&named).seed(self.seed_value()).shots(num_shots);
        }
        if let Some(mask) = self.s_gauge_real_mask() {
            let conj =
                crate::backend::real_statevector::conjugate_circuit_by_s_gauge(self.circuit, mask);
            return self.over(&conj).seed(self.seed_value()).shots(num_shots);
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let require_exact = self.require_exact;
        let req = self.route_request(limits);
        let decision = decide_shots_request(req, num_shots, "shot sampling")?;
        reject_if_inexact(require_exact, &self.kind, || decision.exactness(req))?;
        let result = match decision {
            ShotDecision::Standard {
                folded,
                route,
                probe,
            } => {
                let target = folded.as_ref().unwrap_or(self.circuit);
                run_shots_for_route(self.kind, target, route, probe, num_shots, seed, limits)?
            }
            other => self.execute_non_standard_shots(other, num_shots, seed, limits)?,
        };
        ensure_exact_result(require_exact, &result.metadata)?;
        Ok(result)
    }

    /// Sample a frequency histogram over `num_shots` executions. Accepts an
    /// attached noise model.
    ///
    /// Counts may be sampled directly from the output distribution, so seeded
    /// counts can differ from [`Simulate::shots`] plus [`ShotsResult::counts`]
    /// while drawing from the identical distribution.
    #[inline]
    pub fn sample_counts(self, num_shots: usize) -> Result<CountsResult> {
        self.reject_saves("sample_counts")?;
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .sample_counts(num_shots);
        }
        if let Some(mask) = self.s_gauge_real_mask() {
            let conj =
                crate::backend::real_statevector::conjugate_circuit_by_s_gauge(self.circuit, mask);
            return self
                .over(&conj)
                .seed(self.seed_value())
                .sample_counts(num_shots);
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let require_exact = self.require_exact;
        let req = self.route_request(limits);
        let decision = decide_shots_request(req, num_shots, "count sampling")?;
        reject_if_inexact(require_exact, &self.kind, || decision.exactness(req))?;
        let num_classical_bits = self.circuit.num_classical_bits;
        let (counts, metadata) = match decision {
            ShotDecision::Standard {
                folded,
                route,
                probe,
            } => {
                let target = folded.as_ref().unwrap_or(self.circuit);
                run_counts_for_route(self.kind, target, route, probe, num_shots, seed, limits)?
            }
            ShotDecision::Noisy(NoisyRoute::Compiled(deferred)) => compiled_noisy_counts(
                &self.kind,
                self.circuit,
                self.noise_model.expect("Noisy requires noise"),
                deferred.as_deref(),
                num_shots,
                seed,
            )?,
            other => {
                let shots = self.execute_non_standard_shots(other, num_shots, seed, limits)?;
                (shots.counts(), shots.metadata)
            }
        };
        ensure_exact_result(require_exact, &metadata)?;
        Ok(CountsResult {
            counts,
            num_classical_bits,
            metadata,
        })
    }

    /// Per-qubit marginal probabilities as `(P(0), P(1))` pairs. Rejects
    /// backends without probability output, and with a noise model attached
    /// answers exactly from the mixture, which needs the density-matrix
    /// backend, and rejects a model carrying readout error, since
    /// `sample_counts` is the terminal that applies it.
    #[inline]
    pub fn marginals(self) -> Result<MarginalsResult> {
        self.reject_saves("marginals")?;
        if let Some(named) = self.named_clifford() {
            return self.over(&named).seed(self.seed_value()).marginals();
        }
        if let Some(mask) = self.s_gauge_real_mask() {
            let conj =
                crate::backend::real_statevector::conjugate_circuit_by_s_gauge(self.circuit, mask);
            return self.over(&conj).seed(self.seed_value()).marginals();
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        if should_run_prepass_upfront(req)
            && let Some(clustered) = try_prepass_marginals(req)
        {
            let result = execute_clustered_expectations(
                &self.kind,
                &clustered,
                self.circuit.num_qubits,
                self.noise_model.is_some(),
                seed,
                limits,
            )?;
            ensure_exact_result(self.require_exact, &result.metadata)?;
            return Ok(MarginalsResult {
                marginals: expectations_to_marginals(&result.values),
                metadata: result.metadata,
            });
        }
        let decision = decide_marginals_request(req)?;
        if !should_run_prepass_upfront(req)
            && is_prepass_target_marginal_decision(&decision, req)
            && let Some(clustered) = try_prepass_marginals(req)
        {
            let result = execute_clustered_expectations(
                &self.kind,
                &clustered,
                self.circuit.num_qubits,
                false,
                seed,
                limits,
            )?;
            ensure_exact_result(self.require_exact, &result.metadata)?;
            return Ok(MarginalsResult {
                marginals: expectations_to_marginals(&result.values),
                metadata: result.metadata,
            });
        }
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        let result = match decision {
            MarginalDecision::PauliPath { epsilon, max_terms } => {
                pauli_path_marginals(self.circuit, self.noise_model, epsilon, max_terms)?
            }
            MarginalDecision::NoisyMpo { max_bond_dim } => {
                let noise_model = self.noise_model.expect("NoisyMpo requires noise");
                let mpo = evolve_mpo(self.circuit, Some(noise_model), max_bond_dim, seed, limits)?;
                let metadata = mpo_metadata(&mpo);
                MarginalsResult {
                    marginals: mpo.marginals(),
                    metadata,
                }
            }
            MarginalDecision::NoisyTensorNetworkBp { max_bond_dim } => {
                let noise_model = self
                    .noise_model
                    .expect("NoisyTensorNetworkBp requires noise");
                let mut pepo = evolve_tn_bp_noisy(self.circuit, noise_model, max_bond_dim, limits)?;
                let metadata = pepo.metadata();
                MarginalsResult {
                    marginals: pepo.marginals(),
                    metadata,
                }
            }
            MarginalDecision::ExactMixture => {
                let noise_model = self.noise_model.expect("ExactMixture requires noise");
                let probs = exact_noisy_probabilities(
                    &self.kind,
                    self.circuit,
                    noise_model,
                    self.initial_state,
                    seed,
                    limits,
                )?;
                MarginalsResult {
                    marginals: probs.marginals(),
                    metadata: exact_mixture_metadata(&self.kind),
                }
            }
            MarginalDecision::InitialState(_) => marginals_from_initial_state(
                &self.kind,
                self.circuit,
                self.initial_state.expect("InitialState requires state"),
                seed,
                limits,
            )?,
            MarginalDecision::Standard(route) => execute_marginals(
                route,
                &self.kind,
                self.circuit,
                seed,
                limits,
                self.require_exact,
            )?,
        };
        ensure_exact_result(self.require_exact, &result.metadata)?;
        Ok(result)
    }

    /// Joint probability distribution over `qubits`, `2^k` entries with
    /// `qubits[0]` in the lowest bit.
    ///
    /// The subset generalizes [`Simulate::marginals`], which reports each
    /// qubit on its own and so cannot show correlation: a Bell pair reads
    /// `(0.5, 0.5)` twice there and `[0.5, 0, 0, 0.5]` here. Routing follows
    /// [`Simulate::run`], including the exact mixture a noise model asks for
    /// and its rejection of readout error, which acts on the measurement
    /// record rather than on the state.
    ///
    /// A backend that exposes no distribution for the circuit reports
    /// `BackendUnsupported` naming itself.
    pub fn probabilities_of(self, qubits: &[usize]) -> Result<Vec<f64>> {
        self.reject_saves("probabilities_of")?;
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .probabilities_of(qubits);
        }
        crate::backend::schmidt::validate_qubit_set(qubits, self.circuit.num_qubits)?;
        if let BackendKind::PauliPath { epsilon, max_terms } = self.kind {
            if let Some(model) = self.noise_model {
                model.validate_for(self.circuit)?;
                reject_readout_at(self.circuit, model, "probabilities_of")?;
            }
            reject_pauli_path_initial_state(self.initial_state)?;
            if self.require_exact && (SpdTruncation::Threshold { epsilon, max_terms }).can_discard()
            {
                reject_predicted_route(Some("PauliPath"))?;
            }
            return pauli_path_probabilities_of(
                self.circuit,
                self.noise_model,
                qubits,
                epsilon,
                max_terms,
            );
        }
        if self.kind.is_auto()
            && self.noise_model.is_none()
            && self.initial_state.is_none()
            && let Some(plan) =
                decide_register_subset(self.circuit, qubits, &self.resolved_limits()?)
        {
            return Ok(subset_probabilities(plan.values()));
        }
        if matches!(
            self.kind,
            BackendKind::TensorNetwork
                | BackendKind::TensorNetworkBounded { .. }
                | BackendKind::TensorNetworkTci { .. }
        ) && self.noise_model.is_none()
            && self.initial_state.is_none()
        {
            let limits = self.resolved_limits()?;
            let req = self.route_request(&limits);
            let decision = decide_run(req)?;
            reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
            let tolerance = match self.kind {
                BackendKind::TensorNetworkBounded { tolerance } => Some(tolerance),
                _ => None,
            };
            let mut tn = crate::backend::tensornetwork::TensorNetworkBackend::with_limits(
                self.seed_value(),
                tolerance,
                &limits,
            );
            execute(&mut tn, self.circuit, &SimOptions::classical_only())?;
            let probs = tn.subset_probabilities(qubits)?;
            ensure_exact_result(self.require_exact, &backend_metadata(&tn))?;
            return Ok(probs);
        }
        let kind = format!("{:?}", self.kind);
        let outcome = self.run()?;
        let probabilities = outcome
            .probabilities
            .ok_or(PrismError::BackendUnsupported {
                backend: kind,
                operation: "a probability distribution to marginalize".into(),
            })?;
        Ok(probabilities.subset_marginal(qubits))
    }

    /// Full amplitude vector of the circuit's output state, honoring the
    /// selected backend.
    ///
    /// Indexed with qubit 0 in the least significant bit, so `x q[0]` puts the
    /// amplitude at index 1. The circuit must be unitary, for the reason
    /// [`Simulate::reduced_density_matrix`] gives.
    ///
    /// A noise model declines: a mixture has no single amplitude vector, and
    /// [`Simulate::reduced_density_matrix`] over the whole register is the
    /// terminal that answers there. The density-matrix backend declines for
    /// the same reason whether or not noise is attached.
    ///
    /// The vector holds `2^n` amplitudes, so a register past the dense export
    /// cap reports `IncompatibleBackend` before allocating rather than after.
    pub fn state_vector(self) -> Result<Vec<Complex64>> {
        self.reject_saves("state_vector")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let diagnostic = Diagnostic::StateVector;
        let req = self.route_request(limits);
        let decision = decide_diagnostic_request(req, diagnostic)?;
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        match decision {
            DiagnosticDecision::FermionicGaussian { max_rank, rule } => {
                fermionic::execute_state_vector(
                    self.circuit,
                    max_rank,
                    rule,
                    limits,
                    self.require_exact,
                )
            }
            DiagnosticDecision::Backend(plan, rule) => {
                let (backend, _) = diagnostic_backend_for_plan(
                    plan,
                    rule,
                    req,
                    seed,
                    diagnostic,
                    self.circuit.num_qubits,
                )?;
                ensure_exact_result(self.require_exact, &backend_metadata(&*backend))?;
                backend.export_statevector()
            }
            DiagnosticDecision::NoisyMpo { .. } | DiagnosticDecision::ExactMixture => {
                unreachable!("StateVector rejects noise in decide_diagnostic_request");
            }
        }
    }
}
