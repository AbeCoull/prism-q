//! Routes held across many runs: prepared templates and [`run_batch`].

use super::*;

/// The execution route a template settles on, for a caller that holds one
/// circuit across many bindings and fuses it itself.
///
/// Resolving the route from the template rather than from a bound circuit
/// matters twice over: it is the work being amortized, and a fused stream
/// misreports the circuit to dispatch (a fused Clifford circuit no longer
/// looks Clifford).
pub(crate) struct PreparedRoute {
    kind: BackendKind,
    pub(super) plan: BackendPlan,
    /// Resolved when the route was settled; every point runs under them.
    limits: ResolvedLimits,
    supports_fused: bool,
    fusion_state_qubits: usize,
    fusion_profile: crate::circuit::fusion::FusionProfile,
    uses_statevector_batching: bool,
    /// Backend held across points. `init` reuses its state buffer when the
    /// width matches, so a sweep pays one `2^n` allocation rather than one per
    /// point. Rebuilt when the seed changes, since the seed feeds its RNG.
    held: Option<(u64, Box<dyn Backend + Send>)>,
    /// Set when the template reads the RNG, so every point gets a fresh backend
    /// and measures what a solo run with its seed measures.
    draws_randomness: bool,
    pub(super) values: PreparedValues,
    pub(super) observable: PreparedObservable,
}

/// Who answers [`Simulate::expectation_values`] for a prepared template.
#[derive(Clone, Copy)]
pub(super) enum PreparedValues {
    Held,
    /// `Auto` from [`TENSOR_ROUTE_MIN_QUBITS`]: the bound circuit is offered to
    /// the scalar tensor route first, as `Simulate` offers it.
    TensorFirst,
    /// `Simulate` would take a route the held backend does not reproduce.
    Simulate,
}

/// Who answers [`Simulate::observable_expectation`] for a prepared template.
#[derive(Clone, Copy)]
pub(super) enum PreparedObservable {
    /// Term by term on the held backend, with no variance.
    Held,
    /// The grouped evaluator on the held statevector, with its variance.
    Grouped,
    /// `Simulate` would take a route the held backend does not reproduce.
    Simulate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ShiftTensorVerdict {
    Undecided,
    UseTensor,
    UseHeld,
}

thread_local! {
    static SHIFT_TENSOR_VERDICT: std::cell::Cell<Option<ShiftTensorVerdict>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    pub(super) static TENSOR_EXPECTATION_DECISIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Times this thread handed a batch, binding sweep, shot loop or set of independent
    /// blocks to Rayon workers. A split nested in a worker counts on the worker's thread.
    pub(super) static WORKER_SPLITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct ShiftTensorScope {
    previous: Option<ShiftTensorVerdict>,
}

impl ShiftTensorScope {
    pub(super) fn enter() -> Self {
        Self::enter_with(Some(ShiftTensorVerdict::Undecided))
    }

    pub(super) fn enter_with(verdict: Option<ShiftTensorVerdict>) -> Self {
        let previous = SHIFT_TENSOR_VERDICT.with(|cell| cell.replace(verdict));
        Self { previous }
    }

    pub(super) fn current() -> Option<ShiftTensorVerdict> {
        SHIFT_TENSOR_VERDICT.with(|cell| cell.get())
    }
}

impl Drop for ShiftTensorScope {
    fn drop(&mut self) {
        SHIFT_TENSOR_VERDICT.with(|cell| cell.set(self.previous));
    }
}

impl PreparedRoute {
    /// Clone the settled route metadata and backend plan without carrying over a held
    /// backend buffer, so worker copies and `PreparedCircuit::clone` skip route probing.
    pub(crate) fn clone_shell(&self) -> Self {
        Self {
            kind: self.kind.clone(),
            plan: self.plan.clone(),
            limits: self.limits,
            supports_fused: self.supports_fused,
            fusion_state_qubits: self.fusion_state_qubits,
            fusion_profile: self.fusion_profile,
            uses_statevector_batching: self.uses_statevector_batching,
            held: None,
            draws_randomness: self.draws_randomness,
            values: self.values,
            observable: self.observable,
        }
    }

    /// True when the chosen backend accepts fused gates, so the caller should
    /// hand `run` a fused stream rather than the bound template.
    pub(crate) fn supports_fused(&self) -> bool {
        self.supports_fused
    }

    /// The width `simulate` fuses at for the held backend, so a stream fused
    /// here matches the one a direct run applies.
    pub(crate) fn fusion_state_qubits(&self) -> usize {
        self.fusion_state_qubits
    }

    pub(crate) fn fusion_profile(&self) -> crate::circuit::fusion::FusionProfile {
        self.fusion_profile
    }

    pub(crate) fn uses_statevector_batching(&self) -> bool {
        self.uses_statevector_batching
    }

    /// Apply `circuit` verbatim, with no further fusion.
    pub(crate) fn run(&mut self, circuit: &Circuit, seed: u64) -> Result<RunOutcome> {
        let narrow = plan_wants_narrow_pool(&self.plan, circuit.num_qubits);
        if self.draws_randomness {
            let mut backend = self.plan.build(seed, &self.limits);
            return on_narrow_pool_if(narrow, || {
                execute_circuit(&mut *backend, circuit, &SimOptions::default())
            });
        }
        let backend = self.held_backend(seed);
        on_narrow_pool_if(narrow, || {
            execute_circuit(backend, circuit, &SimOptions::default())
        })
    }

    /// [`Simulate::expectation_values`] on `bound`, evaluated by applying
    /// `applied` verbatim, or `None` when the caller should ask `Simulate`.
    pub(crate) fn expectation_values(
        &mut self,
        bound: &Circuit,
        applied: &Circuit,
        observables: &[Vec<PauliTerm>],
        seed: u64,
        require_exact: bool,
    ) -> Option<Result<Vec<f64>>> {
        match self.values {
            PreparedValues::Simulate => return None,
            PreparedValues::TensorFirst => {
                if let Some(result) = try_tensor_expectations(bound, observables, &self.limits) {
                    return Some(result);
                }
            }
            PreparedValues::Held => {}
        }
        if require_exact {
            let route = ExpectationRoute::Common(CommonObservableRoute::Native(self.plan.clone()));
            if let Err(error) = require_exact_expectation(&route, &self.kind, bound, &self.limits) {
                return Some(Err(error));
            }
        }
        Some(
            self.held_expectation_values(applied, observables, seed)
                .and_then(|(values, metadata)| {
                    ensure_exact_result(require_exact, &metadata)?;
                    Ok(values)
                }),
        )
    }

    /// [`Simulate::observable_expectation`] on the circuit `applied` was bound
    /// from, or `None` when the caller should ask `Simulate`.
    pub(crate) fn observable_expectation(
        &mut self,
        bound: &Circuit,
        applied: &Circuit,
        observable: &PauliObservable,
        seed: u64,
    ) -> Option<Result<ObservableExpectation>> {
        match self.observable {
            PreparedObservable::Simulate => None,
            PreparedObservable::Held => {
                let vecs = observable_vecs(observable);
                if matches!(self.values, PreparedValues::TensorFirst)
                    && let Some(result) = try_tensor_expectations(bound, &vecs, &self.limits)
                {
                    return Some(result.map(|values| {
                        let metadata = RunMetadata::exact(ResolvedBackend::TensorNetwork)
                            .with_reason(RouteRule::TensorExpectation);
                        weighted_observable_result(observable, &values, None, metadata)
                    }));
                }
                Some(self.held_expectation_values(applied, &vecs, seed).map(
                    |(values, metadata)| {
                        weighted_observable_result(observable, &values, None, metadata)
                    },
                ))
            }
            PreparedObservable::Grouped => Some(self.held_grouped(applied, observable, seed)),
        }
    }

    fn held_backend(&mut self, seed: u64) -> &mut (dyn Backend + Send) {
        if !matches!(&self.held, Some((s, _)) if *s == seed) {
            self.held = Some((seed, self.plan.build(seed, &self.limits)));
        }
        let (_, backend) = self.held.as_mut().expect("just built");
        &mut **backend
    }

    fn held_expectation_values(
        &mut self,
        circuit: &Circuit,
        observables: &[Vec<PauliTerm>],
        seed: u64,
    ) -> Result<(Vec<f64>, RunMetadata)> {
        validate_observables(observables, circuit.num_qubits)?;
        let narrow = plan_wants_narrow_pool(&self.plan, circuit.num_qubits);
        let expected_device = self.plan.is_gpu();
        let reason = backend_rule(&self.kind, circuit, &self.plan);
        let backend = self.held_backend(seed);
        on_narrow_pool_if(narrow, || {
            execute_circuit(&mut *backend, circuit, &SimOptions::classical_only())?;
            let metadata = route_metadata(backend, expected_device, reason);
            Ok((backend.pauli_expectations(observables)?, metadata))
        })
    }

    fn held_grouped(
        &mut self,
        circuit: &Circuit,
        observable: &PauliObservable,
        seed: u64,
    ) -> Result<ObservableExpectation> {
        validate_weighted_observable(observable.terms(), circuit.num_qubits)?;
        let narrow = plan_wants_narrow_pool(&self.plan, circuit.num_qubits);
        let backend = self.held_backend(seed);
        on_narrow_pool_if(narrow, || {
            execute_circuit(&mut *backend, circuit, &SimOptions::classical_only())?;
            let crate::backend::BackendRef::Statevector(statevector) = backend.backend_ref() else {
                panic!("a grouped answer is settled only on a statevector plan");
            };
            grouped_expectation_on_state(statevector, observable)
        })
    }
}

fn plan_wants_narrow_pool(plan: &BackendPlan, num_qubits: usize) -> bool {
    #[cfg(feature = "parallel")]
    {
        !plan.is_gpu()
            && crate::backend::hybrid::route_wants_narrow_pool(plan.resolved(), num_qubits)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = (plan, num_qubits);
        false
    }
}

fn try_tensor_expectations(
    bound: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<Result<Vec<f64>>> {
    let cached = ShiftTensorScope::current();
    if cached == Some(ShiftTensorVerdict::UseHeld) {
        return None;
    }
    #[cfg(test)]
    TENSOR_EXPECTATION_DECISIONS.with(|c| c.set(c.get() + 1));
    if let Some(result) = decide_tensor_expectations(bound, observables, limits) {
        if cached == Some(ShiftTensorVerdict::Undecided) {
            SHIFT_TENSOR_VERDICT.with(|c| c.set(Some(ShiftTensorVerdict::UseTensor)));
        }
        return Some(result.and_then(|planned| planned.contract(limits)));
    }
    if cached == Some(ShiftTensorVerdict::Undecided) {
        SHIFT_TENSOR_VERDICT.with(|c| c.set(Some(ShiftTensorVerdict::UseHeld)));
    }
    None
}

fn probe_route_circuit<'a>(
    kind: &BackendKind,
    template: &'a Circuit,
    params: Option<&crate::circuit::Parameters>,
) -> std::borrow::Cow<'a, Circuit> {
    if kind.is_auto()
        && let Some(params) = params
        && !params.is_empty()
        && let Ok(bound) = params.bind(
            template,
            &crate::circuit::parameter::probe_binding_values(params.num_slots()),
        )
    {
        return std::borrow::Cow::Owned(bound);
    }
    std::borrow::Cow::Borrowed(template)
}

fn backend_supports_circuit_gates(probe: &dyn Backend, circuit: &Circuit) -> bool {
    let has_qft_block = crate::circuit::any_gate(&circuit.instructions, &mut |gate| {
        matches!(gate, crate::gates::Gate::QftBlock { .. })
    });
    if has_qft_block && !probe.supports_qft_block() {
        return false;
    }
    let has_pauli_rot = crate::circuit::any_gate(&circuit.instructions, &mut |gate| {
        matches!(gate, crate::gates::Gate::PauliRot(_))
    });
    !(has_pauli_rot && !probe.supports_pauli_rotation())
}

#[inline]
fn on_narrow_pool_if<R: Send>(narrow: bool, f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    {
        crate::backend::hybrid::on_narrow_pool(narrow, f)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = narrow;
        f()
    }
}

/// Settled route for terminal measurements on a [`PreparedCircuit`]: holds the unitary
/// body without measurements, its fusion plan, and a reusable statevector backend so
/// `shots` and `sample_counts` skip routing, fusion, and buffer allocation across bindings.
pub(crate) struct PreparedTerminalShots {
    body_params: crate::circuit::Parameters,
    body_skeleton: Circuit,
    body_bound: Circuit,
    body_fused: Circuit,
    body_plan: Option<crate::circuit::replay::FusionPlan>,
    body_fused_off_plan: bool,
    plan: BackendPlan,
    limits: ResolvedLimits,
    supports_fused: bool,
    fusion_state_qubits: usize,
    fusion_profile: crate::circuit::fusion::FusionProfile,
    uses_statevector_batching: bool,
    expected_device: bool,
    rule: RouteRule,
    meas_map: Vec<(usize, usize)>,
    num_classical_bits: usize,
    held: Option<Box<dyn Backend + Send>>,
}

type TerminalShotTarget<'a> = (&'a mut dyn Backend, &'a [(usize, usize)]);

impl PreparedTerminalShots {
    pub(crate) fn capture(
        kind: &BackendKind,
        template: &Circuit,
        params: &crate::circuit::Parameters,
        request: Option<&Limits>,
    ) -> Option<Self> {
        if template.save_count() != 0 || !template.has_terminal_measurements_only() {
            return None;
        }
        let meas_map = template.measurement_map();
        if meas_map.is_empty() {
            return None;
        }
        let limits = ResolvedLimits::resolve(request);
        if limits.validate().is_err() {
            return None;
        }
        let route_circuit = probe_route_circuit(kind, template, Some(params));
        let req = RouteRequest {
            kind,
            circuit: &route_circuit,
            noise_model: None,
            shadow_noise: None,
            initial_state: None,
            limits: &limits,
            raw_limits: request,
        };
        let Ok(ShotDecision::Standard {
            folded: None,
            route,
            probe: None,
        }) = decide_shots_request(req, 1, "shot sampling")
        else {
            return None;
        };
        let (plan, expected_device, rule) = match route {
            ShotRoute::TerminalStatevector(_) => {
                let accel = accel_for(kind, Family::Statevector, template.num_qubits);
                let expected_device = !matches!(accel, dispatch::Accel::Cpu);
                (
                    BackendPlan::Statevector { accel },
                    expected_device,
                    RouteRule::TerminalStatevector,
                )
            }
            ShotRoute::Native(plan @ BackendPlan::RealStatevector { .. }, _) => {
                let expected_device = plan.is_gpu();
                (plan, expected_device, RouteRule::NativeSampling)
            }
            _ => return None,
        };

        let body_template = template.without_measurements();
        if crate::circuit::has_nonunitary_or_classical_ops(&body_template) {
            return None;
        }
        let probe = plan.build(0, &limits);
        if !backend_supports_circuit_gates(&*probe, &body_template) {
            return None;
        }

        let mut index_map = vec![usize::MAX; template.instructions.len()];
        let mut next_idx = 0usize;
        for (old_idx, inst) in template.instructions.iter().enumerate() {
            if !matches!(inst, Instruction::Measure { .. }) {
                index_map[old_idx] = next_idx;
                next_idx += 1;
            }
        }
        let mut links = Vec::with_capacity(params.links().len());
        for link in params.links() {
            let mapped = index_map[link.instruction];
            if mapped == usize::MAX {
                return None;
            }
            links.push(crate::circuit::ParamLink {
                instruction: mapped,
                slot: link.slot,
                scale: link.scale,
                offset: link.offset,
            });
        }
        let body_params = crate::circuit::Parameters::from_links(links, params.num_slots());

        let supports_fused = probe.supports_fused_gates();
        let fusion_state_qubits = probe.fusion_state_qubits(body_template.num_qubits);
        let fusion_profile = probe.fusion_profile(body_template.num_qubits);
        let uses_statevector_batching = probe.uses_statevector_batching();
        let (body_skeleton, body_plan) = crate::circuit::replay::FusionPlan::capture_with_params(
            &body_template,
            &body_params,
            fusion_state_qubits,
            fusion_profile,
            uses_statevector_batching,
        );
        let body_bound = body_template;
        let body_fused = body_skeleton.clone();

        Some(Self {
            body_params,
            body_skeleton,
            body_bound,
            body_fused,
            body_plan,
            body_fused_off_plan: false,
            plan,
            limits,
            supports_fused,
            fusion_state_qubits,
            fusion_profile,
            uses_statevector_batching,
            expected_device,
            rule,
            meas_map,
            num_classical_bits: template.num_classical_bits,
            held: None,
        })
    }

    pub(crate) fn clone_shell(&self) -> Self {
        Self {
            body_params: self.body_params.clone(),
            body_skeleton: self.body_skeleton.clone(),
            body_bound: self.body_bound.clone(),
            body_fused: self.body_fused.clone(),
            body_plan: self.body_plan.clone(),
            body_fused_off_plan: self.body_fused_off_plan,
            plan: self.plan.clone(),
            limits: self.limits,
            supports_fused: self.supports_fused,
            fusion_state_qubits: self.fusion_state_qubits,
            fusion_profile: self.fusion_profile,
            uses_statevector_batching: self.uses_statevector_batching,
            expected_device: self.expected_device,
            rule: self.rule,
            meas_map: self.meas_map.clone(),
            num_classical_bits: self.num_classical_bits,
            held: None,
        }
    }

    fn prepare_and_evolve(&mut self, values: &[f64], seed: u64) -> Result<TerminalShotTarget<'_>> {
        let Self {
            body_params,
            body_skeleton,
            body_bound,
            body_fused,
            body_plan,
            body_fused_off_plan,
            plan,
            limits,
            supports_fused,
            fusion_state_qubits,
            fusion_profile,
            uses_statevector_batching,
            meas_map,
            held,
            ..
        } = self;
        body_params.write_angles(body_bound, values);
        if *supports_fused {
            let replayed = if let Some(fplan) = body_plan {
                if *body_fused_off_plan {
                    body_fused.clone_from(body_skeleton);
                    *body_fused_off_plan = false;
                }
                if fplan.replay(body_bound, body_fused) {
                    true
                } else {
                    *body_fused_off_plan = true;
                    false
                }
            } else {
                false
            };
            if !replayed {
                *body_fused = crate::circuit::fusion::fuse_circuit_for_backend(
                    body_bound,
                    true,
                    *fusion_state_qubits,
                    *fusion_profile,
                    *uses_statevector_batching,
                )
                .into_owned();
            }
        }
        let circuit = if *supports_fused {
            &*body_fused
        } else {
            &*body_bound
        };
        let narrow = plan_wants_narrow_pool(plan, circuit.num_qubits);
        let backend: &mut (dyn Backend + Send) =
            &mut **held.get_or_insert_with(|| plan.build(seed, limits));
        on_narrow_pool_if(narrow, || {
            execute_circuit(&mut *backend, circuit, &SimOptions::classical_only())
        })?;
        Ok((backend, meas_map.as_slice()))
    }

    pub(crate) fn shots(
        &mut self,
        values: &[f64],
        num_shots: usize,
        seed: u64,
    ) -> Option<Result<ShotsResult>> {
        if num_shots == 0 {
            return None;
        }
        let bits = self.num_classical_bits;
        let expected_device = self.expected_device;
        let rule = self.rule;
        let (backend, meas_map) = match self.prepare_and_evolve(values, seed) {
            Ok(pair) => pair,
            Err(err) => return Some(Err(err)),
        };
        let metadata = route_metadata(backend, expected_device, rule).with_shots(num_shots);
        let result = match backend.backend_ref() {
            crate::backend::BackendRef::Statevector(sv) => {
                shot_routes::sample_shots_from_sv_backend(sv, meas_map, bits, num_shots, seed)
            }
            crate::backend::BackendRef::RealStatevector(rsv) if !rsv.is_gpu_resident() => {
                Ok(shot_routes::sample_shots_from_real_sv_backend(
                    rsv, meas_map, bits, num_shots, seed,
                ))
            }
            _ => backend.sample_basis_states(num_shots, seed).map(|samples| {
                ShotsResult::from_shots(shots_from_basis_samples(&samples, meas_map, bits), bits)
            }),
        };
        Some(result.map(|r| r.with_metadata(metadata)))
    }

    pub(crate) fn sample_counts(
        &mut self,
        values: &[f64],
        num_shots: usize,
        seed: u64,
    ) -> Option<Result<CountsResult>> {
        if num_shots == 0 {
            return None;
        }
        let bits = self.num_classical_bits;
        let expected_device = self.expected_device;
        let rule = self.rule;
        let limits = self.limits;
        let (backend, meas_map) = match self.prepare_and_evolve(values, seed) {
            Ok(pair) => pair,
            Err(err) => return Some(Err(err)),
        };
        let metadata = route_metadata(backend, expected_device, rule).with_shots(num_shots);
        let counts = match backend.backend_ref() {
            crate::backend::BackendRef::Statevector(sv) => {
                shot_routes::sample_counts_from_sv_backend(
                    sv, meas_map, bits, num_shots, seed, &limits,
                )
            }
            crate::backend::BackendRef::RealStatevector(rsv) => {
                shot_routes::sample_counts_from_real_sv_backend(
                    rsv, meas_map, bits, num_shots, seed, &limits,
                )
            }
            _ => backend
                .sample_basis_states(num_shots, seed)
                .map(|samples| counts_from_basis_samples(&samples, meas_map, bits)),
        };
        Some(counts.map(|counts| CountsResult {
            counts,
            num_classical_bits: bits,
            metadata,
        }))
    }
}

/// Settle the route for `template`, or `None` when it takes one that reshapes
/// execution (decomposition, stabilizer rank, temporal Clifford) or expands
/// `QftBlock`, where a caller-supplied stream has nowhere to go.
#[cfg(test)]
pub(crate) fn prepared_route(
    kind: &BackendKind,
    template: &Circuit,
    request: Option<&Limits>,
) -> Option<PreparedRoute> {
    prepared_route_with_params(kind, template, None, request)
}

/// [`prepared_route`] for a parameterized template: under `Auto` with non-empty
/// `params`, resolves the route on a probed non-zero binding so zero-initialized
/// template angles do not lock `BackendPlan::Sparse` when generic bindings are dense.
pub(crate) fn prepared_route_with_params(
    kind: &BackendKind,
    template: &Circuit,
    params: Option<&crate::circuit::Parameters>,
    request: Option<&Limits>,
) -> Option<PreparedRoute> {
    let limits = &ResolvedLimits::resolve(request);
    if limits.validate().is_err() {
        return None;
    }
    let route_circuit = probe_route_circuit(kind, template, params);
    let route_circuit: &Circuit = &route_circuit;
    if validate_explicit_backend(kind, route_circuit, limits).is_err() {
        return None;
    }
    let ProbabilityRoute::Direct {
        has_partial_independence,
    } = plan_probability_route(kind, route_circuit, limits)
    else {
        return None;
    };
    let ExecutionPlan::Backend(plan) =
        resolve(kind, route_circuit, has_partial_independence, limits)
    else {
        return None;
    };
    let probe = plan.build(0, limits);
    if !backend_supports_circuit_gates(&*probe, route_circuit) {
        return None;
    }
    let (values, observable) = prepared_expectations(kind, route_circuit, &*probe, limits);
    Some(PreparedRoute {
        kind: kind.clone(),
        supports_fused: probe.supports_fused_gates(),
        fusion_state_qubits: probe.fusion_state_qubits(route_circuit.num_qubits),
        fusion_profile: probe.fusion_profile(route_circuit.num_qubits),
        uses_statevector_batching: probe.uses_statevector_batching(),
        plan,
        limits: *limits,
        held: None,
        draws_randomness: draws_randomness(route_circuit),
        values,
        observable,
    })
}

/// Whether an expectation query on a prepared template pays for each observable on its
/// own, so asking for fewer costs less. A held state answers any number of them from one
/// evolution, except the tensor network, which contracts per support. `StochasticPauli`
/// stays out because its samples depend on the query.
pub(super) fn evaluates_terms_apart(
    kind: &BackendKind,
    route: Option<&PreparedRoute>,
    tensor_chosen: bool,
) -> bool {
    match kind {
        BackendKind::TensorNetwork | BackendKind::DeterministicPauli { .. } => true,
        BackendKind::Auto => match route.map(|route| route.values) {
            None | Some(PreparedValues::Simulate) => true,
            Some(PreparedValues::TensorFirst) => tensor_chosen,
            Some(PreparedValues::Held) => false,
        },
        _ => false,
    }
}

/// Settle which expectation terminals the held backend `probe` answers the
/// way `Simulate` answers them.
///
/// Both decline a template the terminals reject, whose error `Simulate`
/// reports, and a Clifford template under `Auto` or a stabilizer kind, which
/// `Simulate` propagates through the Pauli route rather than a backend. They also
/// decline where `Auto` settled on MPS past the statevector cap: `Simulate` weighs
/// the scalar tensor network against it per query, and that MPS truncates. The
/// weighted observable takes the grouped evaluator wherever `Simulate` would,
/// so its variance survives, and declines when the held backend is not the
/// statevector that evaluator reads.
pub(super) fn prepared_expectations(
    kind: &BackendKind,
    template: &Circuit,
    probe: &dyn Backend,
    limits: &ResolvedLimits,
) -> (PreparedValues, PreparedObservable) {
    let clifford_route =
        (kind.is_auto() || kind.is_stabilizer_family()) && template.is_clifford_only();
    let fits_dense = template.num_qubits <= limits.statevector_qubits.value;
    let mps_past_dense = kind.is_auto()
        && !fits_dense
        && matches!(probe.backend_ref(), crate::backend::BackendRef::Mps(_));
    if draws_randomness(template)
        || template.save_count() > 0
        || clifford_route
        || mps_past_dense
        || !probe.supports_pauli_expectation()
    {
        return (PreparedValues::Simulate, PreparedObservable::Simulate);
    }
    let values = if kind.is_auto() && fits_dense && template.num_qubits >= TENSOR_ROUTE_MIN_QUBITS {
        PreparedValues::TensorFirst
    } else {
        PreparedValues::Held
    };
    let grouped = match kind {
        BackendKind::Statevector => true,
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => true,
        _ => kind.is_auto() && fits_dense,
    };
    let holds_statevector = matches!(
        probe.backend_ref(),
        crate::backend::BackendRef::Statevector(_)
    );
    let holds_real_statevector = matches!(
        probe.backend_ref(),
        crate::backend::BackendRef::RealStatevector(_)
    );
    let observable = match (grouped, holds_statevector, holds_real_statevector) {
        (false, _, _) | (_, _, true) => PreparedObservable::Held,
        (true, true, false) => PreparedObservable::Grouped,
        (true, false, false) => PreparedObservable::Simulate,
    };
    (values, observable)
}

/// Run several circuits, holding one backend across those that can share it.
///
/// Under the `parallel` feature, a batch whose circuits all sit at 16 qubits or
/// fewer splits across Rayon workers, each holding its own backend: a 200-point
/// sweep of a two-layer hardware-efficient ansatz ran 3.2x to 4.8x faster than a
/// loop over [`simulate`] at 4 to 12 qubits on a four-core i7-6700K, and one circuit
/// per core beat the kernels' own threads at 14 and 16. A wider circuit, a density
/// matrix from 9 qubits, an explicit GPU or distributed kind, or `AutoGpu` from its
/// lowest device crossover (14 qubits by default) keeps the whole batch on one thread.
///
/// On one thread the saving is the backend construction and its `2^n`
/// allocation, which `init` reuses when the next circuit has the same width;
/// route analysis is planned per circuit either way. On the same sweep that read
/// within about 10% of the loop, in both directions.
///
/// Results are identical to running each circuit on its own with the same seed.
/// A circuit that draws randomness (a measurement, a reset, or a classical
/// condition) gets a backend of its own, because a held backend would carry its
/// RNG forward into the next circuit and change what the next one measures.
///
/// # Errors
/// Returns the error of the first failing circuit in list order. A caller that
/// wants every circuit's result should call this per circuit.
pub fn run_batch(circuits: &[Circuit], kind: BackendKind, seed: u64) -> Result<Vec<RunOutcome>> {
    let limits = &ResolvedLimits::process_default();
    limits.validate()?;
    #[cfg(feature = "parallel")]
    if circuits.len() > 1
        && circuits
            .iter()
            .all(|c| runs_split_across_workers(&kind, c.num_qubits))
    {
        use rayon::prelude::*;
        #[cfg(test)]
        WORKER_SPLITS.with(|c| c.set(c.get() + 1));
        let outcomes: Vec<Result<RunOutcome>> = circuits
            .par_iter()
            .map_init(
                || None,
                |held, circuit| {
                    crate::backend::with_serial_kernels(|| {
                        run_batch_entry(&kind, circuit, seed, held, limits)
                    })
                },
            )
            .collect();
        return outcomes.into_iter().collect();
    }

    let mut held = None;
    circuits
        .iter()
        .map(|circuit| run_batch_entry(&kind, circuit, seed, &mut held, limits))
        .collect()
}

pub(super) type HeldBackend = Option<(dispatch::BackendPlan, usize, Box<dyn Backend + Send>)>;

pub(super) fn run_batch_entry(
    kind: &BackendKind,
    circuit: &Circuit,
    seed: u64,
    held: &mut HeldBackend,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    let named = (kind.is_auto() && circuit.save_count() == 0)
        .then(|| named_clifford_form(circuit, limits))
        .flatten();
    let circuit = named.as_ref().unwrap_or(circuit);
    let Some(plan) = batch_plan(kind, circuit, limits) else {
        *held = None;
        return run_with_internal(kind.clone(), circuit, seed, SimOptions::default(), limits);
    };
    validate_explicit_backend(kind, circuit, limits)?;

    let reusable = matches!(
        &*held,
        Some((p, width, _)) if *width == circuit.num_qubits && dispatch::same_plan(p, &plan)
    );
    if !reusable {
        *held = Some((plan.clone(), circuit.num_qubits, plan.build(seed, limits)));
    }
    let (_, _, backend) = held.as_mut().expect("just built");
    execute(&mut **backend, circuit, &SimOptions::default()).map(|mut r| {
        r.metadata.reason = if plan.is_gpu() && r.metadata.placement == Placement::Host {
            RouteRule::DeviceInitializationFallback
        } else {
            backend_rule(kind, circuit, &plan)
        };
        r
    })
}

/// Whether separate runs of `num_qubits`-wide circuits on `kind` should split across
/// Rayon workers: only below `RUN_SPLIT_QUBITS`, counting a density matrix at
/// twice its width since each worker holds a state, and never where a run could execute
/// on a device or rank context the workers would share. A caller that samples shots also
/// asks [`may_sample_on_device`].
#[cfg(feature = "parallel")]
pub(crate) fn runs_split_across_workers(kind: &BackendKind, num_qubits: usize) -> bool {
    if bound_to_one_context(kind, num_qubits) {
        return false;
    }
    let width = if kind.is_density_matrix() {
        2 * num_qubits
    } else {
        num_qubits
    };
    width < RUN_SPLIT_QUBITS
}

/// Whether per-shot runs on `kind` should split across Rayon workers, given the
/// resolved family and width of each state one shot holds. See
/// [`state_splits_across_workers`] for the per-state rule.
#[cfg(feature = "parallel")]
pub(super) fn shots_split_across_workers(
    kind: &BackendKind,
    states: &[(ResolvedBackend, usize)],
) -> bool {
    states.iter().all(|&(family, width)| {
        !bound_to_one_context(kind, width) && state_splits_across_workers(family, width)
    })
}

/// Whether sampling `num_shots` on `kind` could launch on a device at any circuit width:
/// the compiled Clifford samplers take their crossover from the shot count.
pub(super) fn may_sample_on_device(kind: &BackendKind, num_shots: usize) -> bool {
    #[cfg(not(feature = "gpu"))]
    let _ = num_shots;
    match kind {
        #[cfg(feature = "gpu")]
        BackendKind::AutoGpu { .. } | BackendKind::StabilizerGpu { .. } => {
            num_shots >= crate::gpu::bts_min_shots()
        }
        _ => false,
    }
}

#[cfg(feature = "parallel")]
use super::thresholds::STABILIZER_SMALL_SHOT_SERIAL_QUBITS;

/// Whether host stabilizer shots should split across Rayon workers under
/// [`crate::backend::with_serial_kernels`], keeping tableau memory per worker within
/// `limits`.
#[cfg(feature = "parallel")]
pub(super) fn stabilizer_shots_split_across_workers(
    num_qubits: usize,
    num_shots: usize,
    limits: &ResolvedLimits,
) -> bool {
    if num_shots <= 1 {
        return false;
    }
    if num_qubits < crate::backend::MIN_QUBITS_FOR_PAR_GATES {
        return true;
    }
    let threads = rayon::current_num_threads().max(1);
    if num_qubits >= STABILIZER_SMALL_SHOT_SERIAL_QUBITS && num_shots < threads {
        return false;
    }
    let workers = threads.min(num_shots) as u128;
    let words = num_qubits.div_ceil(64) as u128;
    // Tableau `xz` + `phase` plus matching headroom for `ColumnScratch` on batched paths.
    let per_worker_bytes = (2 * num_qubits as u128 + 1) * (4 * words * 8 + 1);
    let budget_bytes = if limits.statevector_qubits.value >= 124 {
        u128::MAX
    } else {
        16u128 << limits.statevector_qubits.value
    };
    workers.saturating_mul(per_worker_bytes) <= budget_bytes
}

#[cfg(feature = "parallel")]
pub(crate) use crate::backend::state_splits_across_workers;

/// Whether a run on `kind` holding states of up to `num_qubits` could execute on a
/// context that takes one thread at a time. `AutoGpu` is bound from its lowest crossover.
#[cfg(feature = "parallel")]
pub(super) fn bound_to_one_context(kind: &BackendKind, num_qubits: usize) -> bool {
    #[cfg(not(feature = "gpu"))]
    let _ = num_qubits;
    match kind {
        #[cfg(feature = "gpu")]
        BackendKind::AutoGpu { .. } => dispatch::may_resolve_to_gpu(kind, num_qubits),
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. }
        | BackendKind::DensityMatrixGpu { .. }
        | BackendKind::StabilizerGpu { .. } => true,
        #[cfg(feature = "distributed")]
        BackendKind::StatevectorDistributed { .. } => true,
        #[cfg(all(feature = "distributed", feature = "gpu"))]
        BackendKind::StatevectorDistributedGpu { .. } => true,
        _ => false,
    }
}

/// The plan a circuit can share, or `None` when it must run on its own.
///
/// A circuit that draws randomness needs a fresh RNG to match its solo run, and
/// anything that is not a direct backend route has no single plan to hold.
pub(super) fn batch_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Option<dispatch::BackendPlan> {
    if draws_randomness(circuit) {
        return None;
    }
    let ProbabilityRoute::Direct {
        has_partial_independence,
    } = plan_probability_route(kind, circuit, limits)
    else {
        return None;
    };
    match resolve(kind, circuit, has_partial_independence, limits) {
        ExecutionPlan::Backend(plan) => Some(plan),
        _ => None,
    }
}

/// True when a run of `circuit` reads the backend RNG, so a backend carried over
/// from an earlier run would change its outcome.
pub(super) fn draws_randomness(circuit: &Circuit) -> bool {
    circuit.instructions.iter().any(|i| {
        matches!(
            i,
            Instruction::Measure { .. }
                | Instruction::Reset { .. }
                | Instruction::Conditional { .. }
                | Instruction::Region(_)
        )
    })
}
