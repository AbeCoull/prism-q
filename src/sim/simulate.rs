//! The [`Simulate`] request builder and its terminals.

use super::*;

/// Typestate marker: [`Simulate`] builder with no seed chosen yet.
#[derive(Debug, Clone, Copy)]
pub struct Unseeded;

/// Typestate marker: [`Simulate`] builder with its RNG seed fixed.
#[derive(Debug, Clone, Copy)]
pub struct Seeded {
    pub(super) seed: u64,
}

/// Builder for query-aware simulation requests.
pub struct Simulate<'c, SeedState> {
    pub(super) circuit: &'c Circuit,
    pub(super) kind: BackendKind,
    pub(super) seed: SeedState,
    pub(super) noise_model: Option<&'c noise::NoiseModel>,
    pub(super) shadow_noise_builder: Option<&'c noise::NoiseBuilder>,
    pub(super) initial_state: Option<StartState<'c>>,
    pub(super) require_exact: bool,
    pub(super) limits: Option<Limits>,
}

impl<'c, SeedState> Simulate<'c, SeedState> {
    /// Select an explicit backend kind instead of [`BackendKind::Auto`] routing.
    #[inline]
    pub fn backend(mut self, kind: BackendKind) -> Self {
        self.kind = kind;
        self
    }

    /// Reject a route that could return an approximate answer, rather than
    /// taking it and saying so in the result.
    ///
    /// [`BackendKind::Auto`] sends a circuit past the statevector cap to an MPS
    /// at a bounded bond dimension, which is the only route those circuits have.
    /// Its result reports [`Exactness::Exact`] when no cut discarded weight, but
    /// that is known only after the run, so this rejects the route beforehand.
    /// Call this when an approximate answer is worse than no answer, and the run
    /// returns `IncompatibleBackend` naming the engine it would have used.
    ///
    /// A circuit whose gates all preserve computational basis states is the
    /// exception: it stays on one basis state, so that route holds it at bond 1
    /// and answers exactly.
    ///
    /// Routes that can be decided from the circuit are rejected before any state
    /// is allocated; sparse Pauli dynamics only learns that it truncated while
    /// propagating, so that one is caught on the finished result instead.
    #[inline]
    pub fn require_exact(mut self) -> Self {
        self.require_exact = true;
        self
    }

    /// Run under `limits` instead of the process default ([`set_default_limits`]).
    ///
    /// Values `limits` leaves unset come from the process default, then the
    /// `PRISM_MAX_*` variables, then detection; see [`Limits`] for how a memory
    /// budget interacts with the per-cap values below it. A cap the run exceeds
    /// reports [`PrismError::ResourceLimit`] naming the field to raise.
    ///
    /// [`set_default_limits`]: crate::set_default_limits
    #[inline]
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = Some(limits);
        self
    }

    /// Attach a noise model.
    ///
    /// [`Simulate::shots`] and [`Simulate::sample_counts`] accept one on any
    /// backend with a per-shot pure state, averaging trajectories.
    /// [`Simulate::run`], [`Simulate::marginals`],
    /// [`Simulate::expectation_values`] and
    /// [`Simulate::reduced_density_matrix`] answer from the exact mixture
    /// instead, which only [`BackendKind::DensityMatrix`] and its device
    /// sibling hold, so they require one of those, as does
    /// [`Simulate::expectation_gradient_shift`].
    /// [`Simulate::entanglement_entropy`] and [`Simulate::expectation_gradient`]
    /// reject a noise model on every backend.
    #[inline]
    pub fn noise(mut self, model: &'c noise::NoiseModel) -> Self {
        self.noise_model = Some(model);
        self
    }

    /// Attach rule-based gate and readout noise applied to the random shadow
    /// measurement unitaries `V_i` during [`Simulate::classical_shadows`].
    #[inline]
    pub fn shadow_noise(mut self, builder: &'c noise::NoiseBuilder) -> Self {
        self.shadow_noise_builder = Some(builder);
        self
    }

    /// Start from `amplitudes` instead of |0...0⟩.
    ///
    /// Indexed with qubit 0 in the least significant bit, length `2^n` for the
    /// circuit's `n` qubits, and normalized. A vector failing any of those is
    /// rejected with `InvalidParameter` before the run.
    ///
    /// A start state also constrains the route, because shape-based dispatch
    /// reads the circuit alone and its shortcuts hold only from |0...0⟩:
    /// [`BackendKind::Auto`] resolves to the statevector, and every backend
    /// other than the statevector (dense, device, or distributed) and
    /// [`BackendKind::DensityMatrix`] reports `IncompatibleBackend`.
    /// [`Simulate::expectation_gradient`] declines a start
    /// state, as do [`Simulate::shots`] and [`Simulate::sample_counts`] with a
    /// noise model attached, since trajectory replay has no start-state path.
    #[inline]
    pub fn initial_state(mut self, amplitudes: &'c [Complex64]) -> Self {
        self.initial_state = Some(StartState::Amplitudes(amplitudes));
        self
    }

    /// Start from the mixture `rho` instead of |0...0⟩.
    ///
    /// Row-major `2^n x 2^n` in the layout
    /// [`DensityMatrixBackend::density_matrix`] exports, qubit 0 in the least
    /// significant bit of both indices, so entry `(r << n) | c` is `<r|rho|c>`.
    /// The buffer must be Hermitian, each entry pair agreeing to 1e-12, and
    /// have unit trace to 1e-9; one failing either check, or of a length other
    /// than `4^n`, is rejected with `InvalidParameter` naming the check.
    /// Positive semidefiniteness is not checked, because the backend carries no
    /// eigendecomposition to check it with.
    ///
    /// Only [`BackendKind::DensityMatrix`] and its device sibling hold a
    /// mixture, so every other kind, [`BackendKind::Auto`] included, reports
    /// `IncompatibleBackend`. The terminals that decline a start state decline
    /// this one for the same reasons. Replaces an earlier
    /// [`Simulate::initial_state`], as that call replaces this one.
    ///
    /// [`DensityMatrixBackend::density_matrix`]: crate::backend::density_matrix::DensityMatrixBackend::density_matrix
    #[inline]
    pub fn initial_density_matrix(mut self, rho: &'c [Complex64]) -> Self {
        self.initial_state = Some(StartState::DensityMatrix(rho));
        self
    }

    /// Shortcut for [`Simulate::backend`] with [`BackendKind::StatevectorGpu`].
    #[cfg(feature = "gpu")]
    #[inline]
    pub fn gpu(self, context: std::sync::Arc<crate::gpu::GpuContext>) -> Self {
        self.backend(BackendKind::StatevectorGpu { context })
    }

    /// Automatic backend selection with GPU acceleration opted in via `context`.
    ///
    /// Routes like [`BackendKind::Auto`], but a selected statevector or
    /// stabilizer block that clears the qubit crossover with VRAM to spare runs
    /// on the device. Unsupported cases fall back to the identical CPU path.
    #[cfg(feature = "gpu")]
    #[inline]
    pub fn gpu_auto(self, context: std::sync::Arc<crate::gpu::GpuContext>) -> Self {
        self.backend(BackendKind::AutoGpu { context })
    }

    /// Distribute the exact state vector across the ranks of `context`.
    ///
    /// With a single rank this behaves like [`Simulate::backend`] with
    /// [`BackendKind::Statevector`].
    #[cfg(feature = "distributed")]
    pub fn distributed(
        self,
        context: std::sync::Arc<crate::distributed::DistributedContext>,
    ) -> Self {
        self.backend(BackendKind::StatevectorDistributed { context })
    }

    /// Distribute the exact state vector across the ranks of `context`, keeping
    /// each rank's local shard resident on the CUDA device in `gpu`.
    #[cfg(all(feature = "distributed", feature = "gpu"))]
    pub fn distributed_gpu(
        self,
        context: std::sync::Arc<crate::distributed::DistributedContext>,
        gpu: std::sync::Arc<crate::gpu::GpuContext>,
    ) -> Self {
        self.backend(BackendKind::StatevectorDistributedGpu { context, gpu })
    }

    pub(super) fn resolved_limits(&self) -> Result<ResolvedLimits> {
        let limits = ResolvedLimits::resolve(self.limits.as_ref());
        limits.validate()?;
        Ok(limits)
    }

    pub(super) fn route_request<'a>(&'a self, limits: &'a ResolvedLimits) -> RouteRequest<'a> {
        RouteRequest {
            circuit: self.circuit,
            kind: &self.kind,
            noise_model: self.noise_model,
            shadow_noise: self.shadow_noise_builder,
            initial_state: self.initial_state,
            limits,
        }
    }
}

impl<'c> Simulate<'c, Unseeded> {
    /// Query methods exist only on the seeded builder.
    #[inline]
    pub fn seed(self, seed: u64) -> Simulate<'c, Seeded> {
        Simulate {
            circuit: self.circuit,
            kind: self.kind,
            seed: Seeded { seed },
            noise_model: self.noise_model,
            shadow_noise_builder: self.shadow_noise_builder,
            initial_state: self.initial_state,
            require_exact: self.require_exact,
            limits: self.limits,
        }
    }
}

impl<'c> Simulate<'c, Seeded> {
    #[inline]
    fn seed_value(&self) -> u64 {
        self.seed.seed
    }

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
        validate_kind_parameters(&self.kind)?;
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
    pub(super) fn reject_saves(&self, terminal: &str) -> Result<()> {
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
            ShotDecision::Noisy(route) => execute_noisy_shots(
                self.kind,
                self.circuit,
                self.noise_model.expect("Noisy requires noise"),
                route,
                num_shots,
                seed,
                limits,
            ),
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
        validate_observables(observables, self.circuit.num_qubits)?;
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
            && is_prepass_target_expectation_decision(&decision, req)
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
        trajectory::run_trajectory_expectations(
            |s| plan.build(s, limits),
            self.circuit,
            noise_model,
            initial_amps,
            observables,
            trajectories,
            seed,
            force_serial,
            plan.resolved(),
        )
        .map(|mut result| {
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
            && is_prepass_target_expectation_decision(&decision, req)
        {
            let vecs = materialized.as_deref().unwrap();
            if let Some(prepass) = try_prepass_expectations(req, vecs, true) {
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
    /// [`PauliObservable::split_identity`]. The square carries up to `T^2`
    /// terms over `H`'s `T`; see [`PauliObservable::square`].
    pub fn observable_variance(self, observable: &PauliObservable) -> Result<ObservableVariance> {
        self.reject_saves("observable_variance")?;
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
        if let ExpectationDecision::Standard(ExpectationRoute::Tapered(ref tr)) = decision
            && matches!(tr.inner, ExpectationRoute::Statevector)
        {
            let obs_vecs = materialized
                .as_deref()
                .map(std::borrow::Cow::Borrowed)
                .unwrap_or_else(|| std::borrow::Cow::Owned(observable_vecs(observable)));
            if let Some((var_taper, _)) = crate::circuit::tapering::taper_circuit(
                self.circuit,
                None,
                Some(&obs_vecs),
                crate::circuit::tapering::TaperOptions::for_statevector(
                    limits.statevector_qubits.value,
                ),
            ) {
                let var_obs = var_taper.taper_observable(observable);
                return operator_variance_statevector(
                    &self.kind,
                    &var_taper.circuit,
                    &var_obs,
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
            BackendKind::TensorNetwork | BackendKind::TensorNetworkBounded { .. }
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
        let DiagnosticDecision::Backend(plan, rule) = decision else {
            unreachable!("StateVector rejects noise in decide_diagnostic_request");
        };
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

    /// Reduced density matrix of `qubits` on the circuit's output state,
    /// honoring the selected backend.
    ///
    /// Row major with side `2^k`; [`ReducedDensityMatrix::data`] states the
    /// index order. The subsystem is named once and may be the whole register.
    /// The circuit must be unitary: the answer is read off one state, and a
    /// measurement, reset or conditional leaves one seeded branch of several.
    ///
    /// An explicitly selected backend that holds no partial trace reports
    /// `BackendUnsupported` naming itself. Under [`BackendKind::Auto`] a route
    /// that cannot answer falls back to the statevector while the circuit fits
    /// its cap, so the diagnostic is served rather than declined by a choice
    /// the caller did not make. With a noise model attached the answer is the
    /// marginal of the exact mixture, which needs the density-matrix backend.
    pub fn reduced_density_matrix(self, qubits: &[usize]) -> Result<ReducedDensityMatrix> {
        self.reject_saves("reduced_density_matrix")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        crate::backend::schmidt::validate_qubit_set(qubits, self.circuit.num_qubits)?;
        let req = self.route_request(limits);
        if should_run_prepass_upfront(req)
            && let Some(comp) = try_prepass_rdm(req, qubits)
        {
            let comp_req = RouteRequest {
                circuit: &comp.circuit,
                noise_model: comp.noise.as_ref(),
                ..req
            };
            let decision = decide_diagnostic_request(comp_req, Diagnostic::ReducedDensityMatrix)?;
            let mut rdm = self.execute_reduced_density_matrix_decision(
                comp_req,
                decision,
                &comp.mapped_qubits,
                seed,
                limits,
            )?;
            rdm.qubits = qubits.to_vec();
            return Ok(rdm);
        }
        let decision = decide_diagnostic_request(req, Diagnostic::ReducedDensityMatrix)?;
        if !should_run_prepass_upfront(req)
            && is_prepass_target_diagnostic_decision(&decision, req)
            && let Some(comp) = try_prepass_rdm(req, qubits)
        {
            let comp_req = RouteRequest {
                circuit: &comp.circuit,
                noise_model: comp.noise.as_ref(),
                ..req
            };
            let comp_dec = decide_diagnostic_request(comp_req, Diagnostic::ReducedDensityMatrix)?;
            let mut rdm = self.execute_reduced_density_matrix_decision(
                comp_req,
                comp_dec,
                &comp.mapped_qubits,
                seed,
                limits,
            )?;
            rdm.qubits = qubits.to_vec();
            return Ok(rdm);
        }
        self.execute_reduced_density_matrix_decision(req, decision, qubits, seed, limits)
    }

    fn execute_reduced_density_matrix_decision(
        &self,
        req: RouteRequest<'_>,
        decision: DiagnosticDecision,
        qubits: &[usize],
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Result<ReducedDensityMatrix> {
        let diagnostic = Diagnostic::ReducedDensityMatrix;
        reject_if_inexact(self.require_exact, req.kind, || decision.exactness(req))?;
        match decision {
            DiagnosticDecision::NoisyMpo { max_bond_dim } => {
                let noise_model = req.noise_model.expect("NoisyMpo requires noise");
                let mut mpo =
                    evolve_mpo(req.circuit, Some(noise_model), max_bond_dim, seed, limits)?;
                let data = mpo.reduced_density_matrix(qubits)?;
                let metadata = mpo_metadata(&mpo);
                ensure_exact_result(self.require_exact, &metadata)?;
                Ok(ReducedDensityMatrix {
                    qubits: qubits.to_vec(),
                    data,
                    metadata,
                })
            }
            DiagnosticDecision::ExactMixture => {
                let noise_model = req.noise_model.expect("ExactMixture requires noise");
                let mut mixture = noise::evolve_density_matrix(
                    req.kind,
                    req.circuit,
                    Some(noise_model),
                    req.initial_state,
                    seed,
                    limits,
                )?;
                Ok(ReducedDensityMatrix {
                    qubits: qubits.to_vec(),
                    data: mixture.reduced_density_matrix(qubits)?,
                    metadata: exact_mixture_metadata(req.kind),
                })
            }
            DiagnosticDecision::Backend(plan, rule) => {
                let (mut backend, reason) =
                    diagnostic_backend_for_plan(plan, rule, req, seed, diagnostic, qubits.len())?;
                ensure_exact_result(
                    self.require_exact,
                    &backend_metadata(&*backend).with_reason(reason),
                )?;
                let data = backend.reduced_density_matrix(qubits)?;
                // A tensor network truncates while contracting the query itself, so the
                // bound is read after it.
                Ok(ReducedDensityMatrix {
                    qubits: qubits.to_vec(),
                    data,
                    metadata: backend_metadata(&*backend).with_reason(reason),
                })
            }
        }
    }

    /// Entanglement entropy of `subsystem` across its cut with the rest of the
    /// register, in nats, honoring the selected backend.
    ///
    /// `subsystem` must leave both sides of the cut non-empty, and the circuit
    /// must be unitary, for the reason [`Simulate::reduced_density_matrix`]
    /// gives. The Schmidt values come back with the entropy, descending and
    /// normalized.
    ///
    /// A backend that holds the entropy without the spectrum behind it, a
    /// stabilizer or factored cut past the export cap, answers with
    /// [`EntropyResult::schmidt_values`] set to `None`.
    /// An explicitly selected backend that holds neither reports
    /// `BackendUnsupported` naming itself; under [`BackendKind::Auto`] such a
    /// route falls back to the statevector while the circuit fits its cap. A
    /// noise model declines outright on every backend because a mixed state
    /// has no Schmidt decomposition.
    pub fn entanglement_entropy(self, subsystem: &[usize]) -> Result<EntropyResult> {
        self.reject_saves("entanglement_entropy")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let diagnostic = Diagnostic::Entropy;
        crate::backend::schmidt::validate_subsystem(subsystem, self.circuit.num_qubits)?;
        let req = self.route_request(limits);
        let decision = decide_diagnostic_request(req, diagnostic)?;
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        let DiagnosticDecision::Backend(plan, rule) = decision else {
            unreachable!("Entropy rejects noise in decide_diagnostic_request");
        };
        let (mut backend, reason) =
            diagnostic_backend_for_plan(plan, rule, req, seed, diagnostic, subsystem.len())?;
        let metadata = backend_metadata(&*backend).with_reason(reason);
        ensure_exact_result(self.require_exact, &metadata)?;
        // A tableau past the export cap holds the entropy as a rank while its
        // `2^r` equal values do not fit, so the spectrum declining is not the
        // terminal declining. A backend holding neither reports the spectrum's
        // own error, which is what its entropy raises too.
        let (entropy, schmidt_values) = match backend.schmidt_values(subsystem) {
            Ok(values) => (
                crate::backend::schmidt::entropy_of_schmidt_values(&values),
                Some(values),
            ),
            Err(declined) => match backend.entanglement_entropy(subsystem) {
                Ok(entropy) => (entropy, None),
                Err(_) => return Err(declined),
            },
        };
        Ok(EntropyResult {
            subsystem: subsystem.to_vec(),
            entropy,
            schmidt_values,
            metadata,
        })
    }

    /// `|<a|b>|^2` between this circuit's output state and `other`'s, honoring
    /// the backend each side selected.
    ///
    /// The two circuits must declare the same width, and both must be unitary
    /// for the reason [`Simulate::reduced_density_matrix`] gives. Each side
    /// carries its own backend, seed and start state, and each resolves to a
    /// single backend rather than the decomposed route, since two circuits
    /// need not split into the same independent blocks.
    ///
    /// A pair of unlike representations is served by a dense export of both
    /// states, so it reaches as far as the export cap does. A pair that shares
    /// one answers natively at any width: two chains in the same site order,
    /// two tableaux, two product states, or two sparse maps. A noise model on
    /// either side is rejected, since the fidelity of two mixtures is not an
    /// inner product.
    pub fn overlap(self, other: Simulate<'_, Seeded>) -> Result<OverlapResult> {
        self.reject_saves("overlap")?;
        other.reject_saves("overlap")?;
        let diagnostic = Diagnostic::Overlap;
        if self.circuit.num_qubits != other.circuit.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "{} needs two circuits of the same width; got {} and {} qubits",
                    diagnostic.terminal(),
                    self.circuit.num_qubits,
                    other.circuit.num_qubits
                ),
            });
        }
        let (left_backend, left_reason) = self.overlap_side(diagnostic)?;
        let (right_backend, right_reason) = other.overlap_side(diagnostic)?;
        let fidelity = left_backend.overlap_sq(&*right_backend)?;
        // Metadata is read after the work it describes. No export is known to
        // truncate today, but a bounded tensor network books its cuts there.
        Ok(OverlapResult {
            fidelity,
            left: backend_metadata(&*left_backend).with_reason(left_reason),
            right: backend_metadata(&*right_backend).with_reason(right_reason),
        })
    }

    /// Acquire `num_snapshots` randomized classical shadow snapshots using `ensemble`.
    ///
    /// Prepares the circuit state once and samples `num_snapshots` random measurement
    /// bases via backend-specific prefix reuse (zero circuit re-simulation per snapshot).
    pub fn classical_shadows(
        self,
        ensemble: shadow::ShadowEnsemble,
        num_snapshots: usize,
    ) -> Result<shadow::ClassicalShadow> {
        self.reject_saves("classical_shadows")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        validate_kind_parameters(&self.kind)?;
        let req = self.route_request(limits);
        let decision = decide_shadow_request(req, &ensemble, num_snapshots)?;
        if self.require_exact {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", self.kind),
                reason: "require_exact declines classical_shadows because shadow estimation is stochastic".into(),
            });
        }
        shadow::execute_classical_shadows(decision, req, &ensemble, num_snapshots, seed)
    }

    /// One side of [`Simulate::overlap`]: the guards both sides answer to,
    /// then the backend this side's kind resolves to, run and handed back with
    /// the rule that chose it.
    fn overlap_side(self, diagnostic: Diagnostic) -> Result<(Box<dyn Backend>, RouteRule)> {
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        let decision = decide_diagnostic_request(req, diagnostic)?;
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        let DiagnosticDecision::Backend(plan, rule) = decision else {
            unreachable!("Overlap rejects noise in decide_diagnostic_request");
        };
        let (backend, reason) = diagnostic_backend_for_plan(plan, rule, req, seed, diagnostic, 0)?;
        ensure_exact_result(
            self.require_exact,
            &backend_metadata(&*backend).with_reason(reason),
        )?;
        Ok((backend, reason))
    }

    /// Compute `⟨H⟩` and its exact gradient with respect to the bound
    /// parameters using the adjoint method.
    ///
    /// `params` declares which gate instructions carry parameters.
    /// Runs on the statevector backend (or its CUDA GPU sibling when `StatevectorGpu`
    /// or `AutoGpu` is selected). The circuit must be unitary. See
    /// [`gradient::run_expectation_gradient`].
    #[inline]
    pub fn expectation_gradient(
        self,
        hamiltonian: &PauliObservable,
        params: &crate::circuit::Parameters,
    ) -> Result<gradient::ExpectationGradient> {
        self.reject_saves("expectation_gradient")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        validate_weighted_observable(hamiltonian.terms(), self.circuit.num_qubits)?;
        validate_adjoint_gradient_request(self.route_request(limits))?;
        let initial_amps = match self.initial_state {
            Some(StartState::Amplitudes(amps)) => Some(amps),
            Some(StartState::DensityMatrix(_)) => unreachable!("rejected above"),
            None => None,
        };
        #[cfg(feature = "distributed")]
        if let Some(target) = self.kind.distributed_target() {
            return gradient::expectation_gradient_distributed(
                target.build(seed, limits),
                self.circuit,
                hamiltonian.terms(),
                params,
                limits,
                initial_amps,
            );
        }
        #[cfg(feature = "gpu")]
        match &self.kind {
            BackendKind::StatevectorGpu { context } => {
                return gradient::expectation_gradient_with_gpu(
                    context,
                    false,
                    self.circuit,
                    hamiltonian.terms(),
                    params,
                    seed,
                    limits,
                    initial_amps,
                );
            }
            BackendKind::AutoGpu { context } => {
                return gradient::expectation_gradient_with_gpu(
                    context,
                    true,
                    self.circuit,
                    hamiltonian.terms(),
                    params,
                    seed,
                    limits,
                    initial_amps,
                );
            }
            _ => {}
        }
        gradient::expectation_gradient_within(
            self.circuit,
            hamiltonian.terms(),
            params,
            seed,
            limits,
            None,
            initial_amps,
        )
    }

    /// Compute `<O_k>` for each observable and the vector-Jacobian product
    /// `sum_k cotangents[k] * d<O_k>/dtheta` in one forward pass and one adjoint backward
    /// sweep.
    pub fn expectation_vjp(
        self,
        observables: &[PauliObservable],
        cotangents: &[f64],
        params: &crate::circuit::Parameters,
    ) -> Result<gradient::ExpectationVjp> {
        self.reject_saves("expectation_vjp")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        for obs in observables {
            validate_weighted_observable(obs.terms(), self.circuit.num_qubits)?;
        }
        validate_adjoint_gradient_request(self.route_request(limits))?;
        #[cfg(feature = "distributed")]
        if self.kind.distributed_target().is_some() {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", self.kind),
                reason: "expectation_vjp runs on Auto, Statevector, AutoGpu, or StatevectorGpu"
                    .into(),
            });
        }
        let initial_amps = match self.initial_state {
            Some(StartState::Amplitudes(amps)) => Some(amps),
            Some(StartState::DensityMatrix(_)) => unreachable!("rejected above"),
            None => None,
        };
        #[cfg(feature = "gpu")]
        match &self.kind {
            BackendKind::StatevectorGpu { context } => {
                return gradient::expectation_vjp_with_gpu(
                    context,
                    false,
                    self.circuit,
                    observables,
                    cotangents,
                    params,
                    seed,
                    limits,
                    initial_amps,
                );
            }
            BackendKind::AutoGpu { context } => {
                return gradient::expectation_vjp_with_gpu(
                    context,
                    true,
                    self.circuit,
                    observables,
                    cotangents,
                    params,
                    seed,
                    limits,
                    initial_amps,
                );
            }
            _ => {}
        }
        gradient::expectation_vjp_within(
            self.circuit,
            observables,
            cotangents,
            params,
            seed,
            limits,
            initial_amps,
        )
    }

    /// Compute `<O_k>` and the full Jacobian `d<O_k>/dtheta` across `observables` from one
    /// shared forward pass.
    pub fn expectation_jacobian(
        self,
        observables: &[PauliObservable],
        params: &crate::circuit::Parameters,
    ) -> Result<gradient::ExpectationJacobian> {
        self.reject_saves("expectation_jacobian")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        for obs in observables {
            validate_weighted_observable(obs.terms(), self.circuit.num_qubits)?;
        }
        validate_adjoint_gradient_request(self.route_request(limits))?;
        #[cfg(feature = "distributed")]
        if self.kind.distributed_target().is_some() {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{:?}", self.kind),
                reason:
                    "expectation_jacobian runs on Auto, Statevector, AutoGpu, or StatevectorGpu"
                        .into(),
            });
        }
        let initial_amps = match self.initial_state {
            Some(StartState::Amplitudes(amps)) => Some(amps),
            Some(StartState::DensityMatrix(_)) => unreachable!("rejected above"),
            None => None,
        };
        #[cfg(feature = "gpu")]
        match &self.kind {
            BackendKind::StatevectorGpu { context } => {
                return gradient::expectation_jacobian_with_gpu(
                    context,
                    false,
                    self.circuit,
                    observables,
                    params,
                    seed,
                    limits,
                    initial_amps,
                );
            }
            BackendKind::AutoGpu { context } => {
                return gradient::expectation_jacobian_with_gpu(
                    context,
                    true,
                    self.circuit,
                    observables,
                    params,
                    seed,
                    limits,
                    initial_amps,
                );
            }
            _ => {}
        }
        gradient::expectation_jacobian_within(
            self.circuit,
            observables,
            params,
            seed,
            limits,
            initial_amps,
        )
    }

    /// Compute `⟨H⟩` and its gradient by the parameter-shift rule on the
    /// selected backend.
    ///
    /// Serves the cases [`Simulate::expectation_gradient`] declines: any
    /// backend with a native observable path, circuits containing `QftBlock`,
    /// widths past the statevector cap, and a noise model. It differentiates the
    /// same gate set (`Rx`, `Ry`, `Rz`, `Rzz`, `P`, `PauliRot`) at `1 + 2 * links`
    /// circuit evaluations against the adjoint's one, so the adjoint stays the
    /// better choice where it applies. A backend with no native observable path
    /// reports `BackendUnsupported` naming itself. Under a noise model the
    /// backend must be [`BackendKind::DensityMatrix`] or its device sibling,
    /// where every evaluation reads the exact mixture, [`BackendKind::Mpo`],
    /// which evolves the mixed state as an MPO, or [`BackendKind::PauliPath`],
    /// which carries the channels through its truncated Pauli sum. The shift
    /// rule holds because the channels do not depend on the shifted angle. See
    /// [`gradient::run_expectation_gradient_shift`].
    #[inline]
    pub fn expectation_gradient_shift(
        self,
        hamiltonian: &PauliObservable,
        params: &crate::circuit::Parameters,
    ) -> Result<gradient::ExpectationGradient> {
        self.reject_saves("expectation_gradient_shift")?;
        validate_weighted_observable(hamiltonian.terms(), self.circuit.num_qubits)?;
        let seed = self.seed_value();
        gradient::validate_shift_noise(&self.kind, self.circuit, self.noise_model)?;
        gradient::shift_gradient(
            &self.kind,
            self.circuit,
            hamiltonian.terms(),
            params,
            self.noise_model,
            self.initial_state,
            seed,
            self.limits.as_ref(),
            self.require_exact,
        )
    }
}

/// Start a query-aware simulation request for `circuit`.
///
/// The returned builder defaults to automatic backend selection; chain
/// [`Simulate::seed`] to unlock the query methods.
///
/// # Examples
///
/// ```
/// use prism_q::{Circuit, Gate, simulate};
///
/// let mut circuit = Circuit::new(2, 0);
/// circuit.add_gate(Gate::H, &[0]);
/// circuit.add_gate(Gate::Cx, &[0, 1]);
///
/// let result = simulate(&circuit).seed(42).run()?;
/// let probs = result.probabilities.expect("no probabilities").to_vec();
/// // Bell state: ~50% |00>, ~50% |11>
/// assert!((probs[0] - 0.5).abs() < 1e-10);
/// assert!((probs[3] - 0.5).abs() < 1e-10);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[inline]
pub fn simulate(circuit: &Circuit) -> Simulate<'_, Unseeded> {
    Simulate {
        circuit,
        kind: BackendKind::Auto,
        seed: Unseeded,
        noise_model: None,
        shadow_noise_builder: None,
        initial_state: None,
        require_exact: false,
        limits: None,
    }
}

impl crate::circuit::builder::CircuitBuilder {
    /// Execute with automatic backend selection.
    pub fn run(&self, seed: u64) -> Result<RunOutcome> {
        simulate(self.circuit()).seed(seed).run()
    }

    pub fn run_with(&self, kind: BackendKind, seed: u64) -> Result<RunOutcome> {
        simulate(self.circuit()).backend(kind).seed(seed).run()
    }

    pub fn run_shots(&self, num_shots: usize, seed: u64) -> Result<ShotsResult> {
        simulate(self.circuit()).seed(seed).shots(num_shots)
    }
}
