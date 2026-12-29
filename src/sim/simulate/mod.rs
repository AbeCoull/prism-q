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
            raw_limits: self.limits.as_ref(),
        }
    }

    /// The circuit `Auto` routes in place of this request's, when that one is Clifford
    /// but not written in named gates (see [`named_clifford_form`]). For queries no
    /// global phase can change. Noise is placed by instruction and save points export
    /// amplitudes, so a request carrying either keeps its own circuit.
    pub(super) fn named_clifford(&self) -> Option<Circuit> {
        if !self.kind.is_auto()
            || self.noise_model.is_some()
            || self.shadow_noise_builder.is_some()
            || self.initial_state.is_some()
            || self.circuit.save_count() > 0
        {
            return None;
        }
        named_clifford_form(self.circuit, &ResolvedLimits::resolve(self.limits.as_ref()))
    }

    /// [`Self::named_clifford`] for the weighted observable, whose dense route reports a
    /// variance the Clifford one does not: only where no dense run fits.
    pub(super) fn named_clifford_past_dense(&self) -> Option<Circuit> {
        let limits = ResolvedLimits::resolve(self.limits.as_ref());
        (self.circuit.num_qubits > limits.statevector_qubits.value)
            .then(|| self.named_clifford())
            .flatten()
    }

    /// This request's kind, limits and exactness over `circuit`.
    pub(super) fn over<'d>(&self, circuit: &'d Circuit) -> Simulate<'d, Unseeded> {
        Simulate {
            circuit,
            kind: self.kind.clone(),
            seed: Unseeded,
            noise_model: None,
            shadow_noise_builder: None,
            initial_state: None,
            require_exact: self.require_exact,
            limits: self.limits,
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

mod diagnostics;
mod gradients;
mod observables;
mod terminals;

impl<'c> Simulate<'c, Seeded> {
    #[inline]
    pub(super) fn seed_value(&self) -> u64 {
        self.seed.seed
    }

    /// Return the local S-gauge qubit mask when `Auto` or `AutoGpu` can promote this
    /// noiseless circuit to `RealStatevector` by conjugating masked qubits with `S`.
    pub(super) fn s_gauge_real_mask(&self) -> Option<u64> {
        if !self.kind.is_auto()
            || self.noise_model.is_some()
            || self.shadow_noise_builder.is_some()
            || self.initial_state.is_some()
            || self.circuit.save_count() > 0
        {
            return None;
        }
        let min_qubits = match &self.kind {
            #[cfg(feature = "gpu")]
            BackendKind::AutoGpu { .. } => crate::gpu::real_min_qubits(),
            _ => super::specialized::MIN_BELOW_CAP_CPU_REAL_QUBITS,
        };
        if self.circuit.num_qubits < min_qubits {
            return None;
        }
        crate::backend::real_statevector::detect_s_gauge_real(self.circuit)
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
