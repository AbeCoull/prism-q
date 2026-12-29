//! State diagnostic terminals for [`Simulate`]: reduced density matrix,
//! entanglement entropy, state overlap, and classical shadows.

use super::*;

enum OverlapSide {
    Backend(Box<dyn Backend>, RouteRule),
    FermionicGaussian(
        Box<crate::engines::fermionic_gaussian::AsSfgsState>,
        RouteRule,
        Box<ResolvedLimits>,
    ),
}

impl<'c> Simulate<'c, Seeded> {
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
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .reduced_density_matrix(qubits);
        }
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
            DiagnosticDecision::FermionicGaussian { .. } => {
                unreachable!(
                    "ReducedDensityMatrix rejects FermionicGaussian in decide_diagnostic_request"
                )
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
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .entanglement_entropy(subsystem);
        }
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        let diagnostic = Diagnostic::Entropy;
        crate::backend::schmidt::validate_subsystem(subsystem, self.circuit.num_qubits)?;
        let req = self.route_request(limits);
        let decision = decide_diagnostic_request(req, diagnostic)?;
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        let DiagnosticDecision::Backend(plan, rule) = decision else {
            unreachable!(
                "Entropy rejects noise and FermionicGaussian in decide_diagnostic_request"
            );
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
        let left_side = self.overlap_side(diagnostic)?;
        let right_side = other.overlap_side(diagnostic)?;
        let (fidelity, left_meta, right_meta) = match (left_side, right_side) {
            (OverlapSide::Backend(l, lr), OverlapSide::Backend(r, rr)) => {
                let fidelity = l.overlap_sq(&*r)?;
                (
                    fidelity,
                    backend_metadata(&*l).with_reason(lr),
                    backend_metadata(&*r).with_reason(rr),
                )
            }
            (
                OverlapSide::FermionicGaussian(mut l, lr, _),
                OverlapSide::FermionicGaussian(mut r, rr, _),
            ) => {
                let fidelity = l.fidelity_with(&mut r);
                (
                    fidelity,
                    fermionic::state_metadata(&l, lr),
                    fermionic::state_metadata(&r, rr),
                )
            }
            (OverlapSide::FermionicGaussian(l, lr, l_lim), OverlapSide::Backend(r, rr)) => {
                check_diagnostic_width("fermionic_gaussian", Diagnostic::StateVector, l.n, &l_lim)?;
                if l.n > 20 {
                    return Err(crate::backend::schmidt::export_cap_exceeded(
                        "fermionic_gaussian",
                        "a dense statevector".to_string(),
                        l.n,
                        &l_lim,
                    ));
                }
                let la = l.to_statevector();
                let ra = r.export_statevector()?;
                let fidelity = fermionic::dense_overlap_sq(&la, &ra);
                (
                    fidelity,
                    fermionic::state_metadata(&l, lr),
                    backend_metadata(&*r).with_reason(rr),
                )
            }
            (OverlapSide::Backend(l, lr), OverlapSide::FermionicGaussian(r, rr, r_lim)) => {
                check_diagnostic_width("fermionic_gaussian", Diagnostic::StateVector, r.n, &r_lim)?;
                if r.n > 20 {
                    return Err(crate::backend::schmidt::export_cap_exceeded(
                        "fermionic_gaussian",
                        "a dense statevector".to_string(),
                        r.n,
                        &r_lim,
                    ));
                }
                let la = l.export_statevector()?;
                let ra = r.to_statevector();
                let fidelity = fermionic::dense_overlap_sq(&la, &ra);
                (
                    fidelity,
                    backend_metadata(&*l).with_reason(lr),
                    fermionic::state_metadata(&r, rr),
                )
            }
        };
        Ok(OverlapResult {
            fidelity,
            left: left_meta,
            right: right_meta,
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
        if let Some(named) = self.named_clifford() {
            return self
                .over(&named)
                .seed(self.seed_value())
                .classical_shadows(ensemble, num_snapshots);
        }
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
    fn overlap_side(self, diagnostic: Diagnostic) -> Result<OverlapSide> {
        let seed = self.seed_value();
        let limits = self.resolved_limits()?;
        let req = self.route_request(&limits);
        let decision = decide_diagnostic_request(req, diagnostic)?;
        reject_if_inexact(self.require_exact, &self.kind, || decision.exactness(req))?;
        match decision {
            DiagnosticDecision::FermionicGaussian { max_rank, rule } => {
                let state = crate::engines::fermionic_gaussian::AsSfgsState::simulate_for_sim(
                    self.circuit,
                    max_rank,
                    limits.min_fidelity_estimate,
                )?;
                let metadata = fermionic::state_metadata(&state, rule);
                ensure_exact_result(self.require_exact, &metadata)?;
                Ok(OverlapSide::FermionicGaussian(
                    Box::new(state),
                    rule,
                    Box::new(limits),
                ))
            }
            DiagnosticDecision::Backend(plan, rule) => {
                let (backend, reason) =
                    diagnostic_backend_for_plan(plan, rule, req, seed, diagnostic, 0)?;
                ensure_exact_result(
                    self.require_exact,
                    &backend_metadata(&*backend).with_reason(reason),
                )?;
                Ok(OverlapSide::Backend(backend, reason))
            }
            DiagnosticDecision::NoisyMpo { .. } | DiagnosticDecision::ExactMixture => {
                unreachable!("Overlap rejects noise in decide_diagnostic_request");
            }
        }
    }

    /// Compute `⟨H⟩` and its exact gradient with respect to the bound
    /// parameters using the adjoint method.
    ///
    /// `params` declares which gate instructions carry parameters.
    /// Runs on the statevector backend (or its CUDA GPU sibling when `StatevectorGpu`
    /// or `AutoGpu` is selected). The circuit must be unitary. See
    /// [`gradient::run_expectation_gradient`].
    #[inline]
    pub(in crate::sim) fn validated_initial_amplitudes(&self) -> Option<&[Complex64]> {
        match self.initial_state {
            Some(StartState::Amplitudes(amps)) => Some(amps),
            Some(StartState::DensityMatrix(_)) => unreachable!("rejected above"),
            None => None,
        }
    }
}
