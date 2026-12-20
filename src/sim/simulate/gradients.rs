//! Gradient, VJP, Jacobian, and parameter-shift terminals for [`Simulate`].

use super::*;

impl<'c> Simulate<'c, Seeded> {
    pub fn expectation_gradient(
        self,
        hamiltonian: &PauliObservable,
        params: &crate::circuit::Parameters,
    ) -> Result<gradient::ExpectationGradient> {
        self.reject_saves("expectation_gradient")?;
        let seed = self.seed_value();
        let limits = &self.resolved_limits()?;
        validate_weighted_observable(hamiltonian.terms(), self.circuit.num_qubits)?;
        let req = self.route_request(limits);
        let decision = decide_adjoint_gradient_request(req, hamiltonian, params)?;
        let initial_amps = self.validated_initial_amplitudes();
        match decision {
            #[cfg(feature = "distributed")]
            AdjointGradientDecision::Distributed(target) => {
                gradient::expectation_gradient_distributed(
                    target.build(seed, limits),
                    self.circuit,
                    hamiltonian.terms(),
                    params,
                    limits,
                    initial_amps,
                )
            }
            AdjointGradientDecision::Subspace => {
                if let Some(grad) = crate::engines::subspace::try_subspace_adjoint_gradient(
                    self.circuit,
                    hamiltonian.terms(),
                    params,
                    limits,
                )? {
                    return Ok(grad);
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
            #[cfg(feature = "gpu")]
            AdjointGradientDecision::Gpu {
                context,
                soft,
                real,
                tapered,
            } => {
                let (circuit, ham, params) = match &tapered {
                    Some(t) => (&t.circuit, t.hamiltonian.as_slice(), &t.params),
                    None => (self.circuit, hamiltonian.terms(), params),
                };
                gradient::expectation_gradient_gpu_decided(
                    &context,
                    soft,
                    real,
                    circuit,
                    ham,
                    params,
                    seed,
                    limits,
                    initial_amps,
                )
            }
            AdjointGradientDecision::Host { real, tapered } => {
                let (circuit, ham, params) = match &tapered {
                    Some(t) => (&t.circuit, t.hamiltonian.as_slice(), &t.params),
                    None => (self.circuit, hamiltonian.terms(), params),
                };
                gradient::expectation_gradient_within(
                    circuit,
                    ham,
                    params,
                    seed,
                    limits,
                    Some(real),
                    initial_amps,
                )
            }
        }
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
        let initial_amps = self.validated_initial_amplitudes();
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
        let initial_amps = self.validated_initial_amplitudes();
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
        let limits = &self.resolved_limits()?;
        let req = self.route_request(limits);
        let decision = decide_shift_gradient_request(req)?;
        gradient::shift_gradient_with_decision(
            decision,
            req,
            hamiltonian.terms(),
            params,
            seed,
            self.require_exact,
        )
    }
}
