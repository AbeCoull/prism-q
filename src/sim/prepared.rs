//! A circuit held across many parameter bindings, reusing the fusion plan its
//! structure implies.

use std::sync::Arc;

use num_complex::Complex64;

use crate::circuit::Circuit;
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_backend};
use crate::circuit::noise::NoiseModel;
use crate::circuit::parameter::{Parameters, angle_mut};
use crate::circuit::replay::FusionPlan;
use crate::engines::surrogate::{
    SurrogateOptions, TrigonometricSurrogate, compile_prepared_surrogate,
};
use crate::engines::unified_pauli::CompiledPauliGradient;
use crate::engines::unified_pauli::quotient::{CompiledPauliQuotient, PauliQuotientOptions};
use crate::error::{PrismError, Result};
use crate::limits::{Limits, ResolvedLimits};
use crate::observable::{
    ObservableExpectation, PauliObservable, validate_observables, validate_weighted_observable,
};
use crate::pauli::PauliTerm;
use crate::sim::gradient::{
    self, ExpectationGradient, ExpectationJacobian, ExpectationVjp, PreparedAdjoint, ShiftReuse,
};
use crate::sim::{
    BackendKind, CountsResult, ExpectationResult, PreparedRoute, PreparedTerminalShots, RunOutcome,
    ShotsResult, Simulate, Unseeded, prepared_route_with_params, simulate,
};

struct CachedAdjoint {
    terms: Vec<(f64, Vec<PauliTerm>)>,
    adjoint: PreparedAdjoint,
}

/// The compiled shift gradient of one Hamiltonian, or the verdict that running the
/// shifted evaluations is cheaper.
#[derive(Clone)]
struct CachedShift {
    terms: Vec<(f64, Vec<PauliTerm>)>,
    compiled: Option<Arc<CompiledPauliGradient>>,
}

/// One observable's quotient compile, or the limit it ran into. Both follow from the
/// template, the observable and the options alone.
#[derive(Clone)]
struct CachedQuotient {
    terms: Vec<(f64, Vec<PauliTerm>)>,
    options: PauliQuotientOptions,
    outcome: Result<Arc<CompiledPauliQuotient>>,
}

/// A parameter template plus the fusion and dispatch work its structure
/// implies, held across bindings.
///
/// [`new`](Self::new) settles the fused block structure and the backend once, and
/// [`run`](Self::run) rebuilds only the block matrices the angles change. A binding that
/// collapses a block to the identity or a named gate, or flips its diagonality, falls
/// back to the full pass pipeline, so the result matches an independently fused circuit.
///
/// Each terminal answers what the [`Simulate`] terminal of the same name answers on the
/// bound circuit under the same backend kind and seed. Where the held
/// backend would answer differently, such as a route that bypasses backends or a
/// template the terminal rejects, the call binds and hands the circuit to `simulate`.
pub struct PreparedCircuit {
    template: Circuit,
    params: Parameters,
    kind: BackendKind,
    /// A request's own limits, when it set them; `None` runs under the process default.
    limits: Option<Limits>,
    noise: Option<NoiseModel>,
    initial_state: Option<Vec<Complex64>>,
    plan: Option<FusionPlan>,
    route: Option<PreparedRoute>,
    terminal_shots: Option<PreparedTerminalShots>,
    skeleton: Circuit,
    bound: Circuit,
    fused: Circuit,
    /// Set when `fused` last held a fallback stream rather than the skeleton,
    /// so the next replay restores the recorded structure before patching it.
    fused_off_plan: bool,
    /// Cached adjoint handle reused across repeated `expectation_gradient` calls with the
    /// same Hamiltonian.
    cached_adjoint: Option<CachedAdjoint>,
    /// Same for repeated `expectation_gradient_shift` calls.
    cached_shift: Option<CachedShift>,
    /// Same for repeated `compile_pauli_quotient` calls.
    cached_quotient: Option<CachedQuotient>,
    /// Persistent worker copies reused across parallel batch calls.
    #[cfg(feature = "parallel")]
    workers: Vec<PreparedCircuit>,
}

impl Clone for PreparedCircuit {
    fn clone(&self) -> Self {
        Self {
            template: self.template.clone(),
            params: self.params.clone(),
            kind: self.kind.clone(),
            limits: self.limits,
            noise: self.noise.clone(),
            initial_state: self.initial_state.clone(),
            plan: self.plan.clone(),
            route: self.route.as_ref().map(PreparedRoute::clone_shell),
            terminal_shots: self
                .terminal_shots
                .as_ref()
                .map(PreparedTerminalShots::clone_shell),
            skeleton: self.skeleton.clone(),
            bound: self.bound.clone(),
            fused: self.fused.clone(),
            fused_off_plan: self.fused_off_plan,
            cached_adjoint: None,
            cached_shift: self.cached_shift.clone(),
            cached_quotient: self.cached_quotient.clone(),
            #[cfg(feature = "parallel")]
            workers: Vec::new(),
        }
    }
}

impl PreparedCircuit {
    /// Settle the fused structure and the backend choice for `template` under
    /// `params`, with automatic backend selection.
    ///
    /// # Errors
    /// Returns [`PrismError::InvalidParameter`](crate::PrismError::InvalidParameter)
    /// when `params` does not validate against `template`.
    pub fn new(template: Circuit, params: Parameters) -> Result<Self> {
        Self::with_backend(template, params, BackendKind::Auto)
    }

    /// Settle against an explicit backend.
    ///
    /// # Errors
    /// Same conditions as [`new`](Self::new).
    pub fn with_backend(template: Circuit, params: Parameters, kind: BackendKind) -> Result<Self> {
        Self::with_limits_opt(template, params, kind, None)
    }

    /// Settle against an explicit backend under a request's own [`Limits`].
    ///
    /// # Errors
    /// Same conditions as [`new`](Self::new), plus [`Limits`] validation errors.
    pub fn with_limits(
        template: Circuit,
        params: Parameters,
        kind: BackendKind,
        limits: Limits,
    ) -> Result<Self> {
        Self::with_limits_opt(template, params, kind, Some(limits))
    }

    pub(crate) fn with_limits_opt(
        template: Circuit,
        params: Parameters,
        kind: BackendKind,
        limits: Option<Limits>,
    ) -> Result<Self> {
        params.validate(&template)?;
        ResolvedLimits::resolve(limits.as_ref()).validate()?;
        let route = prepared_route_with_params(&kind, &template, Some(&params), limits.as_ref());
        let terminal_shots =
            PreparedTerminalShots::capture(&kind, &template, &params, limits.as_ref());
        let (skeleton, plan) = FusionPlan::capture_with_params(
            &template,
            &params,
            fusion_state_qubits(route.as_ref(), &template),
            fusion_profile(route.as_ref()),
            uses_statevector_batching(route.as_ref()),
        );
        Ok(Self::assemble(
            template,
            params,
            kind,
            limits,
            None,
            None,
            route,
            terminal_shots,
            plan,
            skeleton,
        ))
    }

    /// Attach a noise model validated against the template circuit.
    ///
    /// # Errors
    /// Returns [`PrismError::InvalidParameter`](crate::PrismError::InvalidParameter)
    /// when `model` does not match the template's slot count or fails validation.
    pub fn noise(mut self, model: NoiseModel) -> Result<Self> {
        model.validate_for(&self.template)?;
        self.noise = Some(model);
        self.route = None;
        self.terminal_shots = None;
        self.cached_adjoint = None;
        #[cfg(feature = "parallel")]
        self.workers.clear();
        Ok(self)
    }

    /// Start every binding from `amplitudes` instead of `|0...0>`.
    ///
    /// # Errors
    /// Rejects an amplitude slice whose length differs from `2^num_qubits`, contains
    /// non-finite entries, or is not unit-normalized.
    pub fn initial_state(mut self, amplitudes: &[Complex64]) -> Result<Self> {
        let want = (self.template.num_qubits < usize::BITS as usize)
            .then(|| 1usize << self.template.num_qubits);
        if want != Some(amplitudes.len()) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "start state has {} amplitudes, but a {}-qubit circuit needs 2^{}",
                    amplitudes.len(),
                    self.template.num_qubits,
                    self.template.num_qubits
                ),
            });
        }
        crate::backend::validate_initial_amplitudes(amplitudes)?;
        self.initial_state = Some(amplitudes.to_vec());
        self.route = None;
        self.terminal_shots = None;
        self.cached_adjoint = None;
        #[cfg(feature = "parallel")]
        self.workers.clear();
        Ok(self)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        template: Circuit,
        params: Parameters,
        kind: BackendKind,
        limits: Option<Limits>,
        noise: Option<NoiseModel>,
        initial_state: Option<Vec<Complex64>>,
        route: Option<PreparedRoute>,
        terminal_shots: Option<PreparedTerminalShots>,
        plan: Option<FusionPlan>,
        skeleton: Circuit,
    ) -> Self {
        let bound = template.clone();
        let fused = skeleton.clone();
        Self {
            template,
            params,
            kind,
            limits,
            noise,
            initial_state,
            plan,
            route,
            terminal_shots,
            skeleton,
            bound,
            fused,
            fused_off_plan: false,
            cached_adjoint: None,
            cached_shift: None,
            cached_quotient: None,
            #[cfg(feature = "parallel")]
            workers: Vec::new(),
        }
    }

    pub fn template(&self) -> &Circuit {
        &self.template
    }

    pub fn parameters(&self) -> &Parameters {
        &self.params
    }

    /// True when bindings reuse the captured fused structure, false when every binding
    /// re-runs the pass pipeline. Results agree either way.
    pub fn reuses_fusion_plan(&self) -> bool {
        self.plan.is_some()
    }

    /// Bind `values` and return the unfused circuit.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`].
    pub fn bind(&mut self, values: &[f64]) -> Result<&Circuit> {
        self.params.check_values(values)?;
        self.params.write_angles(&mut self.bound, values);
        Ok(&self.bound)
    }

    /// Bind `values` and return the circuit fused for a backend that accepts
    /// fused gates, at the buffer width of the backend [`run`](Self::run) holds.
    ///
    /// The result is legal only on such a backend: a fused Clifford circuit no
    /// longer reads as Clifford, so handing this to an explicit stabilizer run
    /// fails. Prefer [`run`](Self::run), which picks the right form.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`].
    pub fn bind_fused(&mut self, values: &[f64]) -> Result<&Circuit> {
        self.params.check_values(values)?;
        self.params.write_angles(&mut self.bound, values);
        self.fuse_bound();
        Ok(&self.fused)
    }

    /// Rebuild `fused` from `bound`, replaying the plan where its guards hold.
    fn fuse_bound(&mut self) {
        if let Some(plan) = &self.plan {
            if self.fused_off_plan {
                self.fused.clone_from(&self.skeleton);
                self.fused_off_plan = false;
            }
            if plan.replay(&self.bound, &mut self.fused) {
                return;
            }
            self.fused_off_plan = true;
        }
        let width = fusion_state_qubits(self.route.as_ref(), &self.template);
        let profile = fusion_profile(self.route.as_ref());
        let batching = uses_statevector_batching(self.route.as_ref());
        self.fused =
            fuse_circuit_for_backend(&self.bound, true, width, profile, batching).into_owned();
    }

    /// Bind `values` and execute, reusing the settled backend choice and, where
    /// the backend accepts fused gates, the fusion plan.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever the
    /// backend reports.
    pub fn run(&mut self, values: &[f64], seed: u64) -> Result<RunOutcome> {
        let fused = self.bind_for_route(values)?;
        let named = self.bound_request().named_clifford().is_some();
        let Self {
            kind,
            limits,
            noise,
            initial_state,
            route,
            bound,
            fused: fused_circuit,
            ..
        } = self;
        let circuit = if fused && !named {
            &*fused_circuit
        } else {
            &*bound
        };
        match route {
            Some(route) if !named => route.run(circuit, seed),
            _ => request(
                circuit,
                kind,
                *limits,
                noise.as_ref(),
                initial_state.as_deref(),
            )
            .seed(seed)
            .run(),
        }
    }

    /// Bind `values` and collect `num_shots` measurement records, as
    /// [`Simulate::shots`](crate::sim::Simulate::shots) does.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn shots(&mut self, values: &[f64], num_shots: usize, seed: u64) -> Result<ShotsResult> {
        self.params.check_values(values)?;
        self.params.write_angles(&mut self.bound, values);
        let named = self.bound_request().named_clifford().is_some();
        if !named
            && let Some(terminal) = self.terminal_shots.as_mut()
            && let Some(result) = terminal.shots(values, num_shots, seed)
        {
            return result;
        }
        request(
            &self.bound,
            &self.kind,
            self.limits,
            self.noise.as_ref(),
            self.initial_state.as_deref(),
        )
        .seed(seed)
        .shots(num_shots)
    }

    /// Bind `values` and count distinct measurement outcomes across `num_shots`,
    /// as [`Simulate::sample_counts`](crate::sim::Simulate::sample_counts) does.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn sample_counts(
        &mut self,
        values: &[f64],
        num_shots: usize,
        seed: u64,
    ) -> Result<CountsResult> {
        self.params.check_values(values)?;
        self.params.write_angles(&mut self.bound, values);
        let named = self.bound_request().named_clifford().is_some();
        if !named
            && let Some(terminal) = self.terminal_shots.as_mut()
            && let Some(result) = terminal.sample_counts(values, num_shots, seed)
        {
            return result;
        }
        request(
            &self.bound,
            &self.kind,
            self.limits,
            self.noise.as_ref(),
            self.initial_state.as_deref(),
        )
        .seed(seed)
        .sample_counts(num_shots)
    }

    /// Bind `values` and estimate Pauli expectation values across `trajectories`
    /// noise trajectories, as
    /// [`Simulate::expectation_values_sampled`](crate::sim::Simulate::expectation_values_sampled)
    /// does.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn expectation_values_sampled(
        &mut self,
        values: &[f64],
        observables: &[Vec<PauliTerm>],
        trajectories: usize,
        seed: u64,
    ) -> Result<ExpectationResult> {
        validate_observables(observables, self.template.num_qubits)?;
        self.bind(values)?;
        request(
            &self.bound,
            &self.kind,
            self.limits,
            self.noise.as_ref(),
            self.initial_state.as_deref(),
        )
        .seed(seed)
        .expectation_values_sampled(observables, trajectories)
    }

    /// Bind `values` and compute `⟨ψ|P|ψ⟩` for each joint Pauli observable, as
    /// [`Simulate::expectation_values`](crate::sim::Simulate::expectation_values) does.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn expectation_values(
        &mut self,
        values: &[f64],
        observables: &[Vec<PauliTerm>],
        seed: u64,
    ) -> Result<Vec<f64>> {
        self.expectation_values_shifted(values, None, observables, seed, false)
    }

    /// [`expectation_values`](Self::expectation_values) with the angle of one
    /// linked instruction moved by a delta after binding.
    pub(crate) fn expectation_values_shifted(
        &mut self,
        values: &[f64],
        shift: Option<(usize, f64)>,
        observables: &[Vec<PauliTerm>],
        seed: u64,
        require_exact: bool,
    ) -> Result<Vec<f64>> {
        validate_observables(observables, self.template.num_qubits)?;
        let fused = self.bind_shifted_for_route(values, shift)?;
        let named = self.bound_request().named_clifford().is_some();
        let Self {
            kind,
            limits,
            noise,
            initial_state,
            route,
            bound,
            fused: fused_circuit,
            ..
        } = self;
        let applied = if fused { &*fused_circuit } else { &*bound };
        if let Some(result) = route.as_mut().filter(|_| !named).and_then(|route| {
            route.expectation_values(bound, applied, observables, seed, require_exact)
        }) {
            return result;
        }
        let mut simulation = request(
            bound,
            kind,
            *limits,
            noise.as_ref(),
            initial_state.as_deref(),
        )
        .seed(seed);
        if require_exact {
            simulation = simulation.require_exact();
        }
        simulation.expectation_values(observables)
    }

    /// Bind `values` and compute `⟨H⟩` for a weighted Pauli observable, as
    /// [`Simulate::observable_expectation`](crate::sim::Simulate::observable_expectation)
    /// does, variance included.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn observable_expectation(
        &mut self,
        values: &[f64],
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<ObservableExpectation> {
        validate_weighted_observable(observable.terms(), self.template.num_qubits)?;
        let fused = self.bind_for_route(values)?;
        let named = self.bound_request().named_clifford_past_dense().is_some();
        let Self {
            kind,
            limits,
            noise,
            initial_state,
            route,
            bound,
            fused: fused_circuit,
            ..
        } = self;
        let applied = if fused { &*fused_circuit } else { &*bound };
        if let Some(result) = route
            .as_mut()
            .filter(|_| !named)
            .and_then(|route| route.observable_expectation(bound, applied, observable, seed))
        {
            return result;
        }
        request(
            bound,
            kind,
            *limits,
            noise.as_ref(),
            initial_state.as_deref(),
        )
        .seed(seed)
        .observable_expectation(observable)
    }

    /// [`run`](Self::run) on each binding in order, under one seed.
    ///
    /// Under the `parallel` feature the bindings split across Rayon workers, each on a
    /// copy of this circuit, at the widths where [`run_batch`](crate::sim::run_batch)
    /// splits. Results are identical to calling `run` in a loop either way.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn run_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        seed: u64,
    ) -> Result<Vec<RunOutcome>> {
        self.map_split(bindings, |prepared, values| {
            prepared.run(values.as_ref(), seed)
        })
    }

    /// [`shots`](Self::shots) on each binding in order, split as
    /// [`run_many`](Self::run_many) splits, except in order where `num_shots` is enough
    /// for a GPU kind's Clifford sampler to use the device.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn shots_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        num_shots: usize,
        seed: u64,
    ) -> Result<Vec<ShotsResult>> {
        let split = self.splits_shots(num_shots);
        self.map_split_if(split, bindings, |prepared, values| {
            prepared.shots(values.as_ref(), num_shots, seed)
        })
    }

    /// [`sample_counts`](Self::sample_counts) on each binding in order, split as
    /// [`shots_many`](Self::shots_many) splits.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn sample_counts_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        num_shots: usize,
        seed: u64,
    ) -> Result<Vec<CountsResult>> {
        let split = self.splits_shots(num_shots);
        self.map_split_if(split, bindings, |prepared, values| {
            prepared.sample_counts(values.as_ref(), num_shots, seed)
        })
    }

    /// [`expectation_values_sampled`](Self::expectation_values_sampled) on each
    /// binding in order, split as [`run_many`](Self::run_many) splits.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn expectation_values_sampled_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        observables: &[Vec<PauliTerm>],
        trajectories: usize,
        seed: u64,
    ) -> Result<Vec<ExpectationResult>> {
        validate_observables(observables, self.template.num_qubits)?;
        self.map_split(bindings, |prepared, values| {
            prepared.expectation_values_sampled(values.as_ref(), observables, trajectories, seed)
        })
    }

    /// [`expectation_values`](Self::expectation_values) on each binding in order,
    /// split as [`run_many`](Self::run_many) splits.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn expectation_values_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        observables: &[Vec<PauliTerm>],
        seed: u64,
    ) -> Result<Vec<Vec<f64>>> {
        self.map_split(bindings, |prepared, values| {
            prepared.expectation_values(values.as_ref(), observables, seed)
        })
    }

    /// [`observable_expectation`](Self::observable_expectation) on each binding in
    /// order, split as [`run_many`](Self::run_many) splits.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn observable_expectation_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<Vec<ObservableExpectation>> {
        self.map_split(bindings, |prepared, values| {
            prepared.observable_expectation(values.as_ref(), observable, seed)
        })
    }

    /// Precompile a reusable reverse-mode adjoint gradient handle for `observable`.
    ///
    /// Keeps statevector buffers, any frozen non-trainable prefix state, forward and
    /// backward fusion plans, and Hamiltonian operator tables resident across bindings.
    ///
    /// # Errors
    /// Rejects noisy circuits, saves, non-unitary circuits, `QftBlock`, out of range
    /// observable qubits, or backends without a statevector adjoint route.
    pub fn prepare_adjoint(&self, observable: &PauliObservable) -> Result<PreparedAdjoint> {
        if self.noise.is_some() {
            return Err(crate::error::PrismError::IncompatibleBackend {
                backend: format!("{:?}", self.kind),
                reason: "the adjoint method backpropagates through a pure state, so no backend \
                         has a noisy adjoint path; drop the noise model, or take \
                         `expectation_gradient_shift` on the density-matrix backend"
                    .into(),
            });
        }
        let target = match &self.kind {
            BackendKind::Statevector => {
                crate::engines::prepared_adjoint::PreparedAdjointTarget::Cpu
            }
            #[cfg(feature = "gpu")]
            BackendKind::StatevectorGpu { context } => {
                crate::engines::prepared_adjoint::PreparedAdjointTarget::Gpu {
                    context: context.clone(),
                    soft: false,
                }
            }
            #[cfg(feature = "gpu")]
            BackendKind::AutoGpu { context } => {
                crate::engines::prepared_adjoint::PreparedAdjointTarget::Gpu {
                    context: context.clone(),
                    soft: true,
                }
            }
            kind if kind.is_auto() => crate::engines::prepared_adjoint::PreparedAdjointTarget::Cpu,
            kind => {
                return Err(crate::error::PrismError::IncompatibleBackend {
                    backend: format!("{kind:?}"),
                    reason: "prepared adjoint gradients run on Auto, Statevector, AutoGpu, or \
                             StatevectorGpu"
                        .into(),
                });
            }
        };
        PreparedAdjoint::build(
            &self.template,
            &self.params,
            observable,
            target,
            self.limits.as_ref(),
            self.initial_state.as_deref(),
        )
    }

    /// Bind `values` and compute `⟨H⟩` and its exact gradient by the adjoint method, as
    /// [`Simulate::expectation_gradient`](crate::sim::Simulate::expectation_gradient)
    /// does on the bound circuit with the held parameters.
    ///
    /// Reuses a cached [`PreparedAdjoint`] across repeated calls with the same observable,
    /// keeping state buffers, any frozen prefix state, fusion plans, and Hamiltonian tables
    /// resident.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn expectation_gradient(
        &mut self,
        values: &[f64],
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<ExpectationGradient> {
        validate_weighted_observable(observable.terms(), self.template.num_qubits)?;
        let supports_prepared = match &self.kind {
            BackendKind::Auto | BackendKind::Statevector => true,
            #[cfg(feature = "gpu")]
            BackendKind::AutoGpu { .. } | BackendKind::StatevectorGpu { .. } => true,
            _ => false,
        };
        if self.noise.is_some() || self.template.save_count() != 0 || !supports_prepared {
            self.bind(values)?;
            return request(
                &self.bound,
                &self.kind,
                self.limits,
                self.noise.as_ref(),
                self.initial_state.as_deref(),
            )
            .seed(seed)
            .expectation_gradient(observable, &self.params);
        }
        self.params.check_values(values)?;
        let hit = self
            .cached_adjoint
            .as_ref()
            .is_some_and(|cached| cached.terms.as_slice() == observable.terms());
        if !hit {
            let adjoint = self.prepare_adjoint(observable)?;
            self.cached_adjoint = Some(CachedAdjoint {
                terms: observable.terms().to_vec(),
                adjoint,
            });
        }
        self.cached_adjoint
            .as_mut()
            .expect("cached adjoint populated above")
            .adjoint
            .evaluate(values)
    }

    /// Bind `values` and compute `<O_k>` and the vector-Jacobian product
    /// `sum_k cotangents[k] * d<O_k>/dtheta` in one forward pass and one backward sweep.
    pub fn expectation_vjp(
        &mut self,
        values: &[f64],
        observables: &[PauliObservable],
        cotangents: &[f64],
        seed: u64,
    ) -> Result<ExpectationVjp> {
        self.bind(values)?;
        request(
            &self.bound,
            &self.kind,
            self.limits,
            self.noise.as_ref(),
            self.initial_state.as_deref(),
        )
        .seed(seed)
        .expectation_vjp(observables, cotangents, &self.params)
    }

    /// Bind `values` and compute `<O_k>` and the full Jacobian `d<O_k>/dtheta` across
    /// `observables` from one shared forward pass.
    pub fn expectation_jacobian(
        &mut self,
        values: &[f64],
        observables: &[PauliObservable],
        seed: u64,
    ) -> Result<ExpectationJacobian> {
        self.bind(values)?;
        request(
            &self.bound,
            &self.kind,
            self.limits,
            self.noise.as_ref(),
            self.initial_state.as_deref(),
        )
        .seed(seed)
        .expectation_jacobian(observables, &self.params)
    }

    /// Bind `values` and compute `⟨H⟩` and its gradient by the parameter-shift rule, as
    /// [`Simulate::expectation_gradient_shift`](crate::sim::Simulate::expectation_gradient_shift)
    /// does on the bound circuit with the held parameters. Every shifted evaluation
    /// reuses the held route and fusion plan. Where `Auto` compiles the gradient instead,
    /// later calls with the same observable reuse the compiled form.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`Parameters::bind`], plus whatever that
    /// terminal reports.
    pub fn expectation_gradient_shift(
        &mut self,
        values: &[f64],
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<ExpectationGradient> {
        if let Some(compiled) = self.compiled_shift(observable)? {
            return self.evaluate_compiled_shift(&compiled, values);
        }
        let split = self.splits_runs();
        self.shift_gradient(values, observable, seed, split)
    }

    /// Compile a trigonometric tensor cross interpolation surrogate for `observable`
    /// over this circuit's parameter space.
    ///
    /// Evaluates `observable` on batched periodic grids using this circuit's held backend
    /// and noise model, automatically ordering parameters spatially and inferring causal
    /// cone harmonic degrees. Returns a [`TrigonometricSurrogate`] whose evaluation and
    /// analytic gradient cost microseconds without rerunning the simulator.
    ///
    /// # Errors
    /// Rejects invalid observables, stochastic backends, fractional parameter scales,
    /// inferred harmonic degrees past `options.max_degree_per_param`, or circuits that
    /// exceed `options.max_oracle_calls` or fail to reach `options.tolerance` unless
    /// `options.allow_unconverged` is set.
    ///
    /// # Examples
    /// ```
    /// use prism_q::engines::surrogate::SurrogateOptions;
    /// use prism_q::{CircuitBuilder, PauliObservable, PauliTerm, PreparedCircuit};
    ///
    /// let mut b = CircuitBuilder::new(2);
    /// b.ry(0.0, 0).param(0).ry(0.0, 1).param(1).cx(0, 1);
    /// let (circuit, params) = b.build_parametric();
    /// let mut prepared = PreparedCircuit::new(circuit, params).unwrap();
    /// let obs = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(1)])]).unwrap();
    ///
    /// let surr = prepared
    ///     .compile_surrogate(&obs, &SurrogateOptions::default(), 42)
    ///     .unwrap();
    /// let (val, grad) = surr.eval_and_grad(&[0.5, 0.7]).unwrap();
    /// assert!(val.is_finite() && grad.len() == 2);
    /// ```
    pub fn compile_surrogate(
        &mut self,
        observable: &PauliObservable,
        options: &SurrogateOptions,
        seed: u64,
    ) -> Result<TrigonometricSurrogate> {
        if matches!(self.kind, BackendKind::StochasticPauli { .. }) {
            return Err(crate::error::PrismError::IncompatibleBackend {
                backend: "StochasticPauli".to_string(),
                reason: "trigonometric surrogate compilation requires a deterministic \
                         expectation oracle"
                    .to_string(),
            });
        }
        let template = self.template.clone();
        let params = self.params.clone();
        let noise = self.noise.clone();
        compile_prepared_surrogate(
            &template,
            &params,
            noise.as_ref(),
            observable,
            options,
            seed,
            |orig_batch| {
                let results = self.observable_expectation_many(orig_batch, observable, seed)?;
                if results.iter().any(|r| r.std_error.is_some()) {
                    return Err(crate::error::PrismError::IncompatibleBackend {
                        backend: "stochastic".to_string(),
                        reason: "trigonometric surrogate compilation requires a deterministic \
                                 expectation oracle"
                            .to_string(),
                    });
                }
                Ok(results.into_iter().map(|r| r.mean).collect())
            },
        )
    }

    /// Compile `observable` to a graph over the parameters by Pauli quotient propagation.
    ///
    /// The graph answers any binding exactly and without this circuit. The latest one is
    /// held, so asking again for the same observable and options costs no compile, and a
    /// compile that ran into a limit reports it again without repeating the work. The
    /// backend this circuit was prepared for plays no part.
    ///
    /// # Errors
    /// The errors of [`CompiledPauliQuotient::compile`], and
    /// [`PrismError::IncompatibleBackend`] under a noise model or a start state.
    ///
    /// # Examples
    ///
    /// ```
    /// use prism_q::engines::unified_pauli::quotient::PauliQuotientOptions;
    /// use prism_q::{CircuitBuilder, PauliObservable, PauliTerm, PreparedCircuit};
    ///
    /// let mut b = CircuitBuilder::new(2);
    /// b.ry(0.0, 0).param(0).cx(0, 1);
    /// let (template, params) = b.build_parametric();
    /// let h = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(1)])])?;
    ///
    /// let mut prepared = PreparedCircuit::new(template, params)?;
    /// let compiled = prepared.compile_pauli_quotient(&h, &PauliQuotientOptions::default())?;
    /// let (value, gradient) = compiled.eval_and_grad(&[0.3])?;
    /// assert!((value - 0.3_f64.cos()).abs() < 1e-12);
    /// assert!((gradient[0] + 0.3_f64.sin()).abs() < 1e-12);
    /// # Ok::<(), prism_q::PrismError>(())
    /// ```
    pub fn compile_pauli_quotient(
        &mut self,
        observable: &PauliObservable,
        options: &PauliQuotientOptions,
    ) -> Result<Arc<CompiledPauliQuotient>> {
        let start = match (&self.noise, &self.initial_state) {
            (Some(_), _) => Some("a noise model"),
            (None, Some(_)) => Some("a start state"),
            (None, None) => None,
        };
        if let Some(start) = start {
            return Err(PrismError::IncompatibleBackend {
                backend: "PauliQuotient".into(),
                reason: format!(
                    "Pauli quotient propagation reads the circuit from |0...0> without noise, \
                     but this one carries {start}"
                ),
            });
        }
        if let Some(cached) = &self.cached_quotient
            && cached.terms.as_slice() == observable.terms()
            && cached.options == *options
        {
            return cached.outcome.clone();
        }
        let outcome =
            CompiledPauliQuotient::compile(&self.template, observable, &self.params, options)
                .map(Arc::new);
        if matches!(outcome, Ok(_) | Err(PrismError::ResourceLimit(_))) {
            self.cached_quotient = Some(CachedQuotient {
                terms: observable.terms().to_vec(),
                options: options.clone(),
                outcome: outcome.clone(),
            });
        }
        outcome
    }

    /// [`expectation_gradient`](Self::expectation_gradient) on each binding in order,
    /// under one seed.
    ///
    /// Under the `parallel` feature the bindings split across Rayon workers below the
    /// width where the statevector kernels parallelize on their own, and run in order
    /// from it. Results are identical to calling `expectation_gradient` in a loop
    /// either way.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn expectation_gradient_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<Vec<ExpectationGradient>> {
        let split = self.splits_gradient_rows();
        self.map_split_if(split, bindings, |prepared, values| {
            prepared.expectation_gradient(values.as_ref(), observable, seed)
        })
    }

    /// [`expectation_gradient_shift`](Self::expectation_gradient_shift) on each binding
    /// in order, split as [`expectation_gradient_many`](Self::expectation_gradient_many)
    /// splits. Bindings that run in order spread their shifted evaluations instead.
    ///
    /// # Errors
    /// The error of the first failing binding in list order.
    pub fn expectation_gradient_shift_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<Vec<ExpectationGradient>> {
        if !bindings.is_empty()
            && let Some(compiled) = self.compiled_shift(observable)?
        {
            for values in bindings {
                self.params.check_values(values.as_ref())?;
            }
            let rows = compiled.evaluate_many(bindings);
            return Ok(rows
                .into_iter()
                .map(|(value, gradient)| ExpectationGradient { value, gradient })
                .collect());
        }
        let rows = self.splits_gradient_rows() && bindings.len() > 1;
        let links = !rows && self.splits_runs();
        self.map_split_if(rows, bindings, |prepared, values| {
            prepared.shift_gradient(values.as_ref(), observable, seed, links)
        })
    }

    /// The compiled shift gradient of `observable`, settled on its first use and held
    /// until another observable asks. `None` where the shifted evaluations run instead.
    fn compiled_shift(
        &mut self,
        observable: &PauliObservable,
    ) -> Result<Option<Arc<CompiledPauliGradient>>> {
        if self.noise.is_some() || self.initial_state.is_some() {
            return Ok(None);
        }
        let hit = self
            .cached_shift
            .as_ref()
            .filter(|cached| cached.terms.as_slice() == observable.terms());
        if let Some(cached) = hit {
            return Ok(cached.compiled.clone());
        }
        validate_weighted_observable(observable.terms(), self.template.num_qubits)?;
        let compiled = gradient::compile_shift(
            &self.kind,
            &self.template,
            observable.terms(),
            &self.params,
            ShiftReuse::Held,
        )
        .map(Arc::new);
        self.cached_shift = Some(CachedShift {
            terms: observable.terms().to_vec(),
            compiled: compiled.clone(),
        });
        Ok(compiled)
    }

    fn evaluate_compiled_shift(
        &self,
        compiled: &CompiledPauliGradient,
        values: &[f64],
    ) -> Result<ExpectationGradient> {
        self.params.check_values(values)?;
        let (value, gradient) = compiled.evaluate(Some(values));
        Ok(ExpectationGradient { value, gradient })
    }

    fn shift_gradient(
        &mut self,
        values: &[f64],
        observable: &PauliObservable,
        seed: u64,
        split: bool,
    ) -> Result<ExpectationGradient> {
        validate_weighted_observable(observable.terms(), self.template.num_qubits)?;
        if self.noise.is_some() || self.initial_state.is_some() || self.template.save_count() != 0 {
            self.bind(values)?;
            return request(
                &self.bound,
                &self.kind,
                self.limits,
                self.noise.as_ref(),
                self.initial_state.as_deref(),
            )
            .seed(seed)
            .expectation_gradient_shift(observable, &self.params);
        }
        self.params.check_values(values)?;
        let links = self.params.links().to_vec();
        let num_slots = self.params.num_slots();
        gradient::prepared_shift(
            self,
            values,
            &links,
            num_slots,
            observable.terms(),
            seed,
            false,
            split,
        )
    }

    /// The circuit at its latest binding, unfused.
    pub(crate) fn bound(&self) -> &Circuit {
        &self.bound
    }

    /// Whether an expectation query pays for each observable on its own, so asking for
    /// fewer costs less. `tensor_chosen` is the scalar tensor route's verdict on this
    /// template, where one was reached.
    pub(crate) fn evaluates_terms_apart(&self, tensor_chosen: bool) -> bool {
        super::batch::evaluates_terms_apart(&self.kind, self.route.as_ref(), tensor_chosen)
    }

    /// The request `simulate` would answer for the current binding, which leaves the held
    /// route when `Auto` reads the binding as a Clifford circuit.
    fn bound_request(&self) -> Simulate<'_, Unseeded> {
        request(
            &self.bound,
            &self.kind,
            self.limits,
            self.noise.as_ref(),
            self.initial_state.as_deref(),
        )
    }

    /// Bind `values` in the form the held route applies, returning true when that
    /// is the fused stream.
    fn bind_for_route(&mut self, values: &[f64]) -> Result<bool> {
        self.bind_shifted_for_route(values, None)
    }

    /// [`bind_for_route`](Self::bind_for_route), moving the angle of the instruction
    /// `shift` names by its delta before fusing. That instruction must be linked, so
    /// the next binding restores it.
    fn bind_shifted_for_route(
        &mut self,
        values: &[f64],
        shift: Option<(usize, f64)>,
    ) -> Result<bool> {
        self.params.check_values(values)?;
        self.params.write_angles(&mut self.bound, values);
        if let Some((instruction, delta)) = shift {
            *angle_mut(&mut self.bound.instructions[instruction]) += delta;
        }
        let fused = self
            .route
            .as_ref()
            .is_some_and(PreparedRoute::supports_fused);
        if fused {
            self.fuse_bound();
        }
        Ok(fused)
    }

    /// Whether a batch of runs splits across Rayon workers, as
    /// [`run_many`](Self::run_many) splits it.
    pub(crate) fn splits_runs(&self) -> bool {
        #[cfg(feature = "parallel")]
        {
            crate::sim::runs_split_across_workers(&self.kind, self.template.num_qubits)
        }
        #[cfg(not(feature = "parallel"))]
        {
            false
        }
    }

    /// [`splits_runs`](Self::splits_runs) for a batch that samples `num_shots` per run.
    pub(crate) fn splits_shots(&self, num_shots: usize) -> bool {
        self.splits_runs() && !super::batch::may_sample_on_device(&self.kind, num_shots)
    }

    /// Whether gradient rows split across Rayon workers: where runs split, and only
    /// below the width where the kernels inside one row parallelize.
    fn splits_gradient_rows(&self) -> bool {
        self.splits_runs() && self.template.num_qubits < crate::platform::PARALLEL_THRESHOLD_QUBITS
    }

    /// Evaluate `eval` per item, in order, splitting the items across Rayon workers
    /// where [`run_many`](Self::run_many) splits.
    fn map_split<I, T, F>(&mut self, items: &[I], eval: F) -> Result<Vec<T>>
    where
        I: Sync,
        T: Send,
        F: Fn(&mut Self, &I) -> Result<T> + Sync,
    {
        let split = self.splits_runs();
        self.map_split_if(split, items, eval)
    }

    /// Evaluate `eval` per item, in order, splitting the items across Rayon workers
    /// when `split` is set. A worker copy starts from the settled parts rather than
    /// from `self`, whose held backend is not `Sync`; results do not depend on binding
    /// history, so the copy answers as `self` would.
    pub(crate) fn map_split_if<I, T, F>(
        &mut self,
        split: bool,
        items: &[I],
        eval: F,
    ) -> Result<Vec<T>>
    where
        I: Sync,
        T: Send,
        F: Fn(&mut Self, &I) -> Result<T> + Sync,
    {
        #[cfg(not(feature = "parallel"))]
        let _ = split;
        #[cfg(feature = "parallel")]
        if split && items.len() > 1 {
            use rayon::prelude::*;
            use std::sync::atomic::{AtomicUsize, Ordering};
            #[cfg(test)]
            super::batch::WORKER_SPLITS.with(|c| c.set(c.get() + 1));
            let num_workers = rayon::current_num_threads().max(1).min(items.len());
            if self.workers.len() < num_workers {
                let Self {
                    template,
                    params,
                    kind,
                    limits,
                    noise,
                    initial_state,
                    route,
                    terminal_shots,
                    plan,
                    skeleton,
                    workers,
                    ..
                } = self;
                workers.reserve(num_workers - workers.len());
                while workers.len() < num_workers {
                    workers.push(Self::assemble(
                        template.clone(),
                        params.clone(),
                        kind.clone(),
                        *limits,
                        noise.clone(),
                        initial_state.clone(),
                        route.as_ref().map(PreparedRoute::clone_shell),
                        terminal_shots
                            .as_ref()
                            .map(PreparedTerminalShots::clone_shell),
                        plan.clone(),
                        skeleton.clone(),
                    ));
                }
            }
            let next = AtomicUsize::new(0);
            let claimed: Vec<Vec<(usize, Result<T>)>> = self.workers[..num_workers]
                .par_iter_mut()
                .map(|worker| {
                    let mut claimed = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k) else {
                            return claimed;
                        };
                        let res = crate::backend::with_serial_kernels(|| eval(worker, item));
                        claimed.push((k, res));
                    }
                })
                .collect();
            let mut results: Vec<(usize, Result<T>)> = claimed.into_iter().flatten().collect();
            results.sort_unstable_by_key(|&(k, _)| k);
            return results.into_iter().map(|(_, result)| result).collect();
        }
        items.iter().map(|item| eval(self, item)).collect()
    }
}

/// The width the held route's backend fuses at, or the template width when no
/// backend is held.
fn fusion_state_qubits(route: Option<&PreparedRoute>, template: &Circuit) -> usize {
    route.map_or(template.num_qubits, PreparedRoute::fusion_state_qubits)
}

fn fusion_profile(route: Option<&PreparedRoute>) -> FusionProfile {
    route.map_or(FusionProfile::Host, PreparedRoute::fusion_profile)
}

fn uses_statevector_batching(route: Option<&PreparedRoute>) -> bool {
    route.is_none_or(PreparedRoute::uses_statevector_batching)
}

/// The `Simulate` request a binding falls back to when no route was settled.
fn request<'c>(
    circuit: &'c Circuit,
    kind: &BackendKind,
    limits: Option<Limits>,
    noise: Option<&'c NoiseModel>,
    initial_state: Option<&'c [Complex64]>,
) -> Simulate<'c, Unseeded> {
    let mut sim = simulate(circuit).backend(kind.clone());
    if let Some(limits) = limits {
        sim = sim.limits(limits);
    }
    if let Some(model) = noise {
        sim = sim.noise(model);
    }
    if let Some(state) = initial_state {
        sim = sim.initial_state(state);
    }
    sim
}
