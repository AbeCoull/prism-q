//! Observable, marginal, register, tensor-over-MPS, and diagnostic route decisions.

use super::*;
use crate::sim::*;

/// The scalar tensor route for an `Auto` expectation terminal under the
/// statevector cap: `None` below [`TENSOR_ROUTE_MIN_QUBITS`], on a circuit the
/// scalar network cannot hold, or when any observable's bounded greedy plan
/// crosses the peak bound, so the caller takes its dense route. Observables
/// are validated first, so a bad one errors before any dry run.
pub(in crate::sim) fn decide_tensor_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<Result<crate::backend::tensornetwork::BoundedExpectations>> {
    if circuit.num_qubits < TENSOR_ROUTE_MIN_QUBITS || observables.is_empty() {
        return None;
    }
    if let Err(e) = validate_observables(observables, circuit.num_qubits) {
        return Some(Err(e));
    }
    let planned = match crate::backend::tensornetwork::plan_bounded_expectations(
        circuit,
        observables,
        crate::backend::tensornetwork::AUTO_EXPECTATION_PEAK_BOUND,
        usize::MAX,
    )? {
        Ok(planned) => planned,
        Err(e) => return Some(Err(e)),
    };
    Some(Ok(planned.with_limits(limits)))
}

/// Planned tensor-network elements that cost as much as an MPS run of `mps_cost` units.
fn tensor_element_budget(mps_cost: f64) -> usize {
    let shallow = mps_cost.min(TENSOR_DEEP_MPS_COST);
    (shallow / TENSOR_ELEMENT_MPS_COST + (mps_cost - shallow) / TENSOR_ELEMENT_DEEP_MPS_COST)
        as usize
}

/// The scalar tensor route for an `Auto` expectation above the statevector cap,
/// where the alternative is the MPS `Auto` resolves to rather than a dense run.
/// `None` when `Auto` resolves to another backend, when the MPS estimate is
/// under [`TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE`] per observable and the block count
/// either under [`TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE`] per observable or under
/// [`TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE`] per cone gate, when planning overhead
/// exceeds the MPS estimate, or when the planned contraction would cost more than
/// the remaining MPS estimate or hold an intermediate over the tensor peak cap. The
/// dry run stops as soon as the planned elements overspend, so a declined plan costs
/// a fraction of the MPS run.
pub(in crate::sim) fn decide_tensor_over_mps_for_plan(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    plan: &BackendPlan,
    limits: &ResolvedLimits,
) -> Option<Result<crate::backend::tensornetwork::BoundedExpectations>> {
    let BackendPlan::Mps { max_bond_dim, .. } = plan else {
        return None;
    };
    if observables.is_empty() {
        return None;
    }
    let eff_bond = (*max_bond_dim).min(limits.auto_mps_bond_dim.value);
    let (mps_cost, block_cuts) = mps_apply_cost(circuit, eff_bond);
    let over_cost = mps_cost >= TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE * observables.len() as f64;
    if !over_cost && block_cuts < TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE * observables.len() {
        return None;
    }
    if let Err(e) = validate_observables(observables, circuit.num_qubits) {
        return Some(Err(e));
    }
    let remaining_mps_cost =
        mps_cost - TENSOR_PLAN_MPS_COST_PER_OBSERVABLE * observables.len() as f64;
    if remaining_mps_cost <= 0.0 {
        return None;
    }
    let cone_limit = block_cuts / TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE;
    if !over_cost
        && crate::backend::tensornetwork::cone_entangling_gates(circuit, observables, cone_limit)
            > cone_limit
    {
        return None;
    }
    let planned = match crate::backend::tensornetwork::plan_bounded_expectations(
        circuit,
        observables,
        limits.tn_peak_elements(),
        tensor_element_budget(remaining_mps_cost),
    )? {
        Ok(planned) => planned,
        Err(e) => return Some(Err(e)),
    };
    Some(Ok(planned.with_limits(limits)))
}

#[cfg(test)]
pub(in crate::sim) fn decide_tensor_over_mps(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<Result<crate::backend::tensornetwork::BoundedExpectations>> {
    if observables.is_empty() {
        return None;
    }
    let (mps_cost, block_cuts) = mps_apply_cost(circuit, limits.auto_mps_bond_dim.value);
    let over_cost = mps_cost >= TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE * observables.len() as f64;
    if !over_cost && block_cuts < TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE * observables.len() {
        return None;
    }
    let (_, has_partial_independence) = analyze_independence(circuit);
    let ExecutionPlan::Backend(plan) = resolve(
        &BackendKind::Auto,
        circuit,
        has_partial_independence,
        limits,
    ) else {
        return None;
    };
    decide_tensor_over_mps_for_plan(circuit, observables, &plan, limits)
}

#[cfg(test)]
thread_local! {
    pub(in crate::sim) static REGISTER_DRY_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Register work in statevector instruction-amplitudes: `rotation_work` amplitudes swept
/// by the T rotations plus about `3 (min(width, measured) + 1)` passes over `2^width`
/// amplitudes to diagonalize the measured rows.
pub(in crate::sim) fn clifford_register_work(
    width: usize,
    rotation_work: f64,
    measured: usize,
) -> f64 {
    let passes = 3 * (width.min(measured) + 1);
    REGISTER_PASS_STATEVECTOR_AMPLITUDES * (rotation_work + (passes << width) as f64)
}

/// Whether `Auto` samples the terminal measurements of `circuit` from the Clifford
/// register: a unitary Clifford+T circuit from [`MIN_AUTO_CLIFFORD_REGISTER_QUBITS`]
/// qubits whose register splits into parts the sampler takes. Within the statevector cap
/// the register must also cost less than the dense run over each independent block. When
/// a block passes the cap no dense run is exact, so a register that splits is taken
/// whatever the cap.
pub(in crate::sim) fn below_cap_sparse_cap(n: usize) -> usize {
    (1usize << n.saturating_sub(10)).clamp(fingerprint::SMALL_SPARSE_SUPPORT_CAP, 4_096)
}

pub(in crate::sim) fn auto_sparse_beats_clifford_register(
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> bool {
    let n = circuit.num_qubits;
    if n < fingerprint::MIN_BELOW_CAP_SPARSE_QUBITS
        || !circuit.has_entangling_gates()
        || circuit.is_clifford_only()
        || !circuit.has_terminal_measurements_only()
        || circuit.save_points().next().is_some()
    {
        return false;
    }
    let fp = fingerprint::CircuitFingerprint::analyze(circuit, 0);
    fp.has_exact_small_support() && fp.log2_support_bound <= limits.sparse_qubits.value
}

/// True when the Clifford plus T register route should handle `circuit` under `Auto`.
///
/// A bound from the T count decides most circuits. The rest take a tableau dry run that
/// plans the split.
pub(in crate::sim) fn decide_clifford_register(circuit: &Circuit, limits: &ResolvedLimits) -> bool {
    let n = circuit.num_qubits;
    if n < MIN_AUTO_CLIFFORD_REGISTER_QUBITS
        || !circuit.has_terminal_measurements_only()
        || circuit.has_resets()
    {
        return false;
    }
    let Some(t) = auto_clifford_t_count(circuit) else {
        return false;
    };
    let blocks = analyze_independence(circuit).0.map(|(blocks, _)| blocks);
    let widest_block = blocks.as_ref().map_or(n, |blocks| {
        blocks.iter().map(|block| block.len()).max().unwrap_or(0)
    });
    let instructions = circuit.instructions.len();
    let dense = (widest_block <= limits.statevector_qubits.value).then(|| {
        let work = match &blocks {
            Some(blocks) => blocks.iter().fold(0usize, |work, block| {
                work.saturating_add(statevector_work(instructions, block.len()))
            }),
            None => statevector_work(instructions, n),
        };
        work as f64
    });
    register_wins(t, n, measured_qubits(circuit), dense, || {
        stabilizer_rank::terminal_split_work(circuit)
    })
}

pub(in crate::sim) fn measured_qubits(circuit: &Circuit) -> usize {
    let mut is_measured = vec![false; circuit.num_qubits];
    for (q, _) in circuit.measurement_map() {
        is_measured[q] = true;
    }
    is_measured.iter().filter(|&&m| m).count()
}

/// Whether a register on `qubits` qubits under `t` T gates, `measured` of them read, costs
/// less than `dense` statevector work, or splits when `dense` is `None` because no dense
/// run is exact. Up to [`clifford_register::MAX_REGISTER_QUBITS`] register qubits every
/// part is held whole, so the bound `min(t, qubits)` prices the register unsplit. Past
/// it, `split` plans the split on the tableau and returns its work in register amplitude
/// updates, `None` when the split declines.
pub(in crate::sim) fn register_wins(
    t: usize,
    qubits: usize,
    measured: usize,
    dense: Option<f64>,
    split: impl FnOnce() -> Option<f64>,
) -> bool {
    let max_width = clifford_register::MAX_REGISTER_QUBITS;
    let bound = t.min(qubits);
    let Some(dense) = dense else {
        if bound <= max_width {
            return true;
        }
        #[cfg(test)]
        REGISTER_DRY_RUNS.with(|runs| runs.set(runs.get() + 1));
        return split().is_some();
    };
    if bound <= max_width
        && clifford_register_work(bound, ((t - bound + 2) << bound) as f64, measured) < dense
    {
        return true;
    }
    #[cfg(test)]
    REGISTER_DRY_RUNS.with(|runs| runs.set(runs.get() + 1));
    split().is_some_and(|work| REGISTER_PASS_STATEVECTOR_AMPLITUDES * work < dense)
}

/// The product-gauge register plan for `Auto` expectation values of `observables` on a
/// unitary Clifford+T circuit holding a T gate. Above the statevector cap any exact plan is
/// taken. Under it the circuit must reach [`MIN_AUTO_REGISTER_EXPECTATION_QUBITS`] and the
/// tableau plus the parts must cost less than the dense run; the tableau is priced from
/// the circuit size before it is built, at about `(instructions + t n) n` letter updates.
pub(in crate::sim) fn decide_register_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<RegisterExpectations> {
    let t = auto_clifford_t_count(circuit)?;
    let n = circuit.num_qubits;
    let instructions = circuit.instructions.len();
    let dense =
        (n <= limits.statevector_qubits.value).then(|| statevector_work(instructions, n) as f64);
    let tableau = REGISTER_PASS_STATEVECTOR_AMPLITUDES * ((instructions + t * n) * n) as f64;
    if dense.is_some_and(|dense| n < MIN_AUTO_REGISTER_EXPECTATION_QUBITS || tableau >= dense) {
        return None;
    }
    let plan = stabilizer_rank::register_expectations(circuit, observables)?;
    match dense {
        Some(dense) if tableau + REGISTER_PASS_STATEVECTOR_AMPLITUDES * plan.work() >= dense => {
            None
        }
        _ => Some(plan),
    }
}

/// The register plan for the joint distribution over `qubits` of a unitary Clifford+T
/// circuit under `Auto`: `<Z_S>` for every nonempty subset `S`, `S` read as a bitmask over
/// `qubits` and counted from 1. `None` past [`MAX_REGISTER_SUBSET_QUBITS`] qubits or where
/// [`decide_register_expectations`] declines.
pub(crate) fn decide_register_subset(
    circuit: &Circuit,
    qubits: &[usize],
    limits: &ResolvedLimits,
) -> Option<RegisterExpectations> {
    if qubits.len() > MAX_REGISTER_SUBSET_QUBITS || has_nonunitary_or_classical_ops(circuit) {
        return None;
    }
    let observables: Vec<Vec<PauliTerm>> = (1..1usize << qubits.len())
        .map(|subset| {
            qubits
                .iter()
                .enumerate()
                .filter(|&(i, _)| (subset >> i) & 1 == 1)
                .map(|(_, &q)| PauliTerm::z(q))
                .collect()
        })
        .collect();
    decide_register_expectations(circuit, &observables, limits)
}

pub(in crate::sim) fn contract_tensor(
    planned: crate::backend::tensornetwork::BoundedExpectations,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    planned.contract(limits).map(|values| {
        analytic_expectations(values, RunMetadata::exact(ResolvedBackend::TensorNetwork))
    })
}

pub(in crate::sim) enum CommonObservableRoute {
    Stochastic(usize),
    Deterministic(SpdTruncation),
    Register(Box<RegisterExpectations>),
    TeleportedClifford(Box<Circuit>),
    TeleportedRegister(Box<RegisterExpectations>),
    HypergraphC3(Box<crate::engines::cubic_phase::HypergraphC3>),
    OrbitQuotient(Box<crate::engines::orbit::OrbitProbe>),
    Subspace(Box<crate::engines::subspace::SubspacePlan>),
    FermionicGaussian {
        max_rank: usize,
        rule: RouteRule,
    },
    SparseProbed(Box<crate::backend::sparse::SparseBackend>),
    Tensor(
        crate::backend::tensornetwork::BoundedExpectations,
        RouteRule,
    ),
    Native(BackendPlan),
}

pub(in crate::sim) struct TaperedExpectationRoute {
    pub(in crate::sim) tapered: crate::circuit::tapering::TaperedCircuit,
    pub(in crate::sim) inner: ExpectationRoute,
}

pub(in crate::sim) enum ExpectationRoute {
    Common(CommonObservableRoute),
    Statevector,
    Tapered(Box<TaperedExpectationRoute>),
}

pub(in crate::sim) fn decide_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Result<ExpectationRoute> {
    require_unitary_expectation_circuit(kind, circuit)?;
    validate_observables(observables, circuit.num_qubits)?;
    match kind {
        BackendKind::StochasticPauli { num_samples } => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Stochastic(*num_samples),
        )),
        BackendKind::DeterministicPauli { truncation } => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Deterministic(*truncation),
        )),
        BackendKind::FermionicGaussian { max_rank } => {
            validate_explicit_backend(kind, circuit, limits)?;
            Ok(ExpectationRoute::Common(
                CommonObservableRoute::FermionicGaussian {
                    max_rank: *max_rank,
                    rule: RouteRule::ExplicitBackend,
                },
            ))
        }
        _ if (kind.is_auto() || kind.is_stabilizer_family()) && circuit.is_clifford_only() => {
            Ok(ExpectationRoute::Common(
                CommonObservableRoute::Deterministic(SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0,
                }),
            ))
        }
        _ if kind.is_auto() => {
            if !circuit.has_entangling_gates() {
                return Ok(ExpectationRoute::Common(CommonObservableRoute::Native(
                    BackendPlan::ProductState,
                )));
            }
            let prefer_sparse = auto_sparse_beats_clifford_register(circuit, limits);
            if !prefer_sparse
                && let Some(plan) = decide_register_expectations(circuit, observables, limits)
            {
                return Ok(ExpectationRoute::Common(CommonObservableRoute::Register(
                    Box::new(plan),
                )));
            }
            if !prefer_sparse && let Some(rewritten) = specialized::try_auto_zx_teleport(circuit) {
                if rewritten.is_clifford_only() {
                    return Ok(ExpectationRoute::Common(
                        CommonObservableRoute::TeleportedClifford(Box::new(rewritten)),
                    ));
                }
                if let Some(plan) = decide_register_expectations(&rewritten, observables, limits) {
                    return Ok(ExpectationRoute::Common(
                        CommonObservableRoute::TeleportedRegister(Box::new(plan)),
                    ));
                }
            }
            if let Some(hg) =
                specialized::decide_hypergraph_expectations(circuit, observables.len(), limits)
            {
                return Ok(ExpectationRoute::Common(
                    CommonObservableRoute::HypergraphC3(Box::new(hg)),
                ));
            }
            if !observables.is_empty()
                && specialized::observables_are_orbit_supported(observables)
                && let Some(probe) = specialized::probe_auto_orbit(circuit, limits)
            {
                return Ok(ExpectationRoute::Common(
                    CommonObservableRoute::OrbitQuotient(Box::new(probe)),
                ));
            }
            if let Some(plan) = specialized::probe_auto_subspace(circuit, limits) {
                return Ok(ExpectationRoute::Common(CommonObservableRoute::Subspace(
                    Box::new(plan),
                )));
            }
            let base_route =
                decide_auto_waterfall_expectations(kind, circuit, observables, limits)?;
            let wants_taper = matches!(
                base_route,
                ExpectationRoute::Statevector
                    | ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::RealStatevector { .. }
                    ))
            ) || (circuit.num_qubits > limits.statevector_qubits.value
                && matches!(
                    base_route,
                    ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::Mps { .. }
                    ))
                ));
            if wants_taper
                && let Some((tapered, _)) = crate::circuit::tapering::taper_circuit(
                    circuit,
                    None,
                    None,
                    crate::circuit::tapering::TaperOptions::for_statevector(
                        limits.statevector_qubits.value,
                    ),
                )
                && tapered.circuit.num_qubits <= limits.statevector_qubits.value
            {
                let inner = match &base_route {
                    ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::RealStatevector { .. },
                    )) => {
                        if let Some(gpu_real) =
                            dispatch::try_auto_gpu_real_plan(kind, &tapered.circuit, false, limits)
                        {
                            ExpectationRoute::Common(CommonObservableRoute::Native(gpu_real))
                        } else if specialized::auto_below_cap_cpu_real_eligible(&tapered.circuit) {
                            ExpectationRoute::Common(CommonObservableRoute::Native(
                                BackendPlan::RealStatevector {
                                    accel: dispatch::Accel::Cpu,
                                },
                            ))
                        } else {
                            ExpectationRoute::Statevector
                        }
                    }
                    _ => ExpectationRoute::Statevector,
                };
                return Ok(ExpectationRoute::Tapered(Box::new(
                    TaperedExpectationRoute { tapered, inner },
                )));
            }
            Ok(base_route)
        }
        BackendKind::Statevector => Ok(ExpectationRoute::Statevector),
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => Ok(ExpectationRoute::Statevector),
        BackendKind::DensityMatrix => {
            if let Some((tapered, _)) = crate::circuit::tapering::taper_circuit(
                circuit,
                None,
                None,
                crate::circuit::tapering::TaperOptions::for_density_matrix(
                    limits.density_matrix_qubits.value,
                ),
            ) && tapered.circuit.num_qubits <= limits.density_matrix_qubits.value
            {
                let inner = decide_native_expectations(kind, &tapered.circuit, limits)
                    .map(|plan| ExpectationRoute::Common(CommonObservableRoute::Native(plan)))?;
                return Ok(ExpectationRoute::Tapered(Box::new(
                    TaperedExpectationRoute { tapered, inner },
                )));
            }
            decide_native_expectations(kind, circuit, limits)
                .map(|plan| ExpectationRoute::Common(CommonObservableRoute::Native(plan)))
        }
        BackendKind::TensorNetwork => {
            validate_explicit_backend(kind, circuit, limits)?;
            Ok(ExpectationRoute::Common(CommonObservableRoute::Tensor(
                crate::backend::tensornetwork::plan_expectations(circuit, observables, limits)?,
                RouteRule::ExplicitBackend,
            )))
        }
        _ => decide_native_expectations(kind, circuit, limits)
            .map(|plan| ExpectationRoute::Common(CommonObservableRoute::Native(plan))),
    }
}

fn decide_auto_waterfall_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Result<ExpectationRoute> {
    let (decompose, partial) = analyze_independence(circuit);
    let has_partial_independence = partial || decompose.is_some();
    match select_auto_waterfall(
        kind,
        circuit,
        limits,
        AutoWaterfallOptions {
            has_partial_independence,
            decomposed: false,
            allow_below_cap_exact_mps: true,
            allow_fermionic: true,
            tensor_observables: Some(observables),
        },
    )? {
        AutoWaterfallOutcome::Tensor(planned, rule) => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Tensor(planned, rule),
        )),
        AutoWaterfallOutcome::FermionicGaussian { max_rank } => Ok(ExpectationRoute::Common(
            CommonObservableRoute::FermionicGaussian {
                max_rank,
                rule: RouteRule::FermionicGaussian,
            },
        )),
        AutoWaterfallOutcome::Plan(_, Some(sparse)) => Ok(ExpectationRoute::Common(
            CommonObservableRoute::SparseProbed(sparse),
        )),
        AutoWaterfallOutcome::Plan(BackendPlan::Statevector { .. }, None) => {
            Ok(ExpectationRoute::Statevector)
        }
        AutoWaterfallOutcome::Plan(plan, None) => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Native(plan),
        )),
        AutoWaterfallOutcome::DecomposedFallback => {
            unreachable!("decomposed is false")
        }
    }
}

pub(in crate::sim) fn decide_native_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    validate_explicit_backend(kind, circuit, limits)?;
    let (_, partial) = analyze_independence(circuit);
    let ExecutionPlan::Backend(plan) = resolve(kind, circuit, partial, limits) else {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "expectation values need a backend that holds a state; the stabilizer-rank route returns probabilities only".into(),
        });
    };
    Ok(plan)
}

pub(in crate::sim) fn expectation_rule(route: &ExpectationRoute, kind: &BackendKind) -> RouteRule {
    match route {
        ExpectationRoute::Common(common) => match common {
            CommonObservableRoute::Tensor(_, rule) => *rule,
            CommonObservableRoute::Register(_) => RouteRule::CliffordRegister,
            CommonObservableRoute::TeleportedClifford(_)
            | CommonObservableRoute::TeleportedRegister(_) => RouteRule::ZxPhaseTeleport,
            CommonObservableRoute::HypergraphC3(_) => RouteRule::CubicPhaseHypergraph,
            CommonObservableRoute::OrbitQuotient(_) => RouteRule::OrbitSymmetry,
            CommonObservableRoute::FermionicGaussian { rule, .. } => *rule,
            CommonObservableRoute::Native(BackendPlan::RealStatevector { .. })
                if kind.is_auto() =>
            {
                RouteRule::RealStatevector
            }
            CommonObservableRoute::Deterministic(truncation)
                if !truncation.can_discard() && kind.is_auto() =>
            {
                RouteRule::SpdExact
            }
            _ if !kind.is_auto() => RouteRule::ExplicitBackend,
            _ => RouteRule::Default,
        },
        ExpectationRoute::Statevector if !kind.is_auto() => RouteRule::ExplicitBackend,
        ExpectationRoute::Statevector => RouteRule::Default,
        ExpectationRoute::Tapered(tr) => expectation_rule(&tr.inner, kind),
    }
}

pub(in crate::sim) enum MarginalRoute {
    Common(CommonObservableRoute),
    Spd { budget: Option<usize> },
    Probabilities,
}

pub(in crate::sim) fn decide_marginals(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<MarginalRoute> {
    match kind {
        BackendKind::StochasticPauli { num_samples } => {
            validate_pauli_marginal_backend(kind, circuit)?;
            return Ok(MarginalRoute::Common(CommonObservableRoute::Stochastic(
                *num_samples,
            )));
        }
        BackendKind::DeterministicPauli { truncation } => {
            validate_pauli_marginal_backend(kind, circuit)?;
            return Ok(MarginalRoute::Common(CommonObservableRoute::Deterministic(
                *truncation,
            )));
        }
        BackendKind::FermionicGaussian { max_rank } => {
            validate_explicit_backend(kind, circuit, limits)?;
            return Ok(MarginalRoute::Common(
                CommonObservableRoute::FermionicGaussian {
                    max_rank: *max_rank,
                    rule: RouteRule::ExplicitBackend,
                },
            ));
        }
        _ => {}
    }
    let prefer_sparse = kind.is_auto() && auto_sparse_beats_clifford_register(circuit, limits);
    if !prefer_sparse
        && kind.is_auto()
        && supports_pauli_marginal_backend(circuit)
        && circuit.has_t_gates()
    {
        let observables: Vec<Vec<PauliTerm>> = (0..circuit.num_qubits)
            .map(|q| vec![PauliTerm::z(q)])
            .collect();
        if let Some(plan) = decide_register_expectations(circuit, &observables, limits) {
            return Ok(MarginalRoute::Common(CommonObservableRoute::Register(
                Box::new(plan),
            )));
        }
    }
    if !prefer_sparse
        && kind.is_auto()
        && !has_nonunitary_or_classical_ops(circuit)
        && let Some(rewritten) = specialized::try_auto_zx_teleport(circuit)
    {
        if rewritten.is_clifford_only() {
            return Ok(MarginalRoute::Common(
                CommonObservableRoute::TeleportedClifford(Box::new(rewritten)),
            ));
        }
        let observables: Vec<Vec<PauliTerm>> = (0..rewritten.num_qubits)
            .map(|q| vec![PauliTerm::z(q)])
            .collect();
        if let Some(plan) = decide_register_expectations(&rewritten, &observables, limits) {
            return Ok(MarginalRoute::Common(
                CommonObservableRoute::TeleportedRegister(Box::new(plan)),
            ));
        }
    }
    if kind.is_auto()
        && supports_pauli_marginal_backend(circuit)
        && circuit.has_t_gates()
        && circuit.num_qubits >= MIN_QUBITS_FOR_SPD_AUTO
    {
        return Ok(MarginalRoute::Spd {
            budget: (circuit.num_qubits <= limits.statevector_qubits.value)
                .then(|| auto_spd_work_budget(circuit)),
        });
    }
    decide_marginals_after_spd(kind, circuit, limits)
}

pub(in crate::sim) fn decide_marginals_after_spd(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<MarginalRoute> {
    #[cfg(feature = "distributed")]
    if kind.distributed_target().is_some() {
        return Ok(MarginalRoute::Common(CommonObservableRoute::Native(
            resolve_backend(kind, circuit, false, limits),
        )));
    }
    let unitary_circuit = !has_nonunitary_or_classical_ops(circuit);
    if kind.is_auto() && unitary_circuit {
        if let Some(hg) =
            specialized::decide_hypergraph_expectations(circuit, circuit.num_qubits, limits)
        {
            return Ok(MarginalRoute::Common(CommonObservableRoute::HypergraphC3(
                Box::new(hg),
            )));
        }
        if let Some(probe) = specialized::probe_auto_orbit(circuit, limits) {
            return Ok(MarginalRoute::Common(CommonObservableRoute::OrbitQuotient(
                Box::new(probe),
            )));
        }
        if let Some(plan) = specialized::probe_auto_subspace(circuit, limits) {
            return Ok(MarginalRoute::Common(CommonObservableRoute::Subspace(
                Box::new(plan),
            )));
        }
        let (decomposed, has_partial_independence) =
            match plan_probability_route(kind, circuit, limits) {
                ProbabilityRoute::Direct {
                    has_partial_independence,
                } => (false, has_partial_independence),
                ProbabilityRoute::Decomposed(_) => (true, false),
                ProbabilityRoute::FactoredStabilizer => {
                    return Ok(MarginalRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::FactoredStabilizer,
                    )));
                }
                ProbabilityRoute::TemporalClifford { .. } => {
                    return Ok(MarginalRoute::Probabilities);
                }
            };
        let observables = (0..circuit.num_qubits)
            .map(|q| vec![PauliTerm::z(q)])
            .collect::<Vec<_>>();
        return match select_auto_waterfall(
            kind,
            circuit,
            limits,
            AutoWaterfallOptions {
                has_partial_independence,
                decomposed,
                allow_below_cap_exact_mps: true,
                allow_fermionic: true,
                tensor_observables: Some(&observables),
            },
        )? {
            AutoWaterfallOutcome::Tensor(planned, rule) => Ok(MarginalRoute::Common(
                CommonObservableRoute::Tensor(planned, rule),
            )),
            AutoWaterfallOutcome::FermionicGaussian { max_rank } => Ok(MarginalRoute::Common(
                CommonObservableRoute::FermionicGaussian {
                    max_rank,
                    rule: RouteRule::FermionicGaussian,
                },
            )),
            AutoWaterfallOutcome::Plan(_, Some(sparse)) => Ok(MarginalRoute::Common(
                CommonObservableRoute::SparseProbed(sparse),
            )),
            AutoWaterfallOutcome::Plan(plan, None) => {
                Ok(MarginalRoute::Common(CommonObservableRoute::Native(plan)))
            }
            AutoWaterfallOutcome::DecomposedFallback => Ok(MarginalRoute::Probabilities),
        };
    }
    Ok(
        match decide_native_with_probe(kind, circuit, false, limits)? {
            (Some(_), Some(sparse)) if unitary_circuit => {
                MarginalRoute::Common(CommonObservableRoute::SparseProbed(Box::new(sparse)))
            }
            (Some(plan), _) => MarginalRoute::Common(CommonObservableRoute::Native(plan)),
            (None, _) => MarginalRoute::Probabilities,
        },
    )
}

pub(in crate::sim) fn decide_diagnostic(
    kind: &BackendKind,
    circuit: &Circuit,
    initial_state: Option<StartState<'_>>,
    diagnostic: Diagnostic,
    limits: &ResolvedLimits,
) -> Result<(BackendPlan, RouteRule)> {
    if let Some(state) = initial_state {
        check_initial_state_len(state, circuit.num_qubits)?;
        return Ok((
            initial_state_plan(kind, circuit.num_qubits, state, limits)?,
            RouteRule::StartState,
        ));
    }
    validate_explicit_backend(kind, circuit, limits)?;
    let (_, partial) = analyze_independence(circuit);
    let mut plan = match resolve_held(kind, circuit, partial, limits) {
        ExecutionPlan::Backend(plan) => plan,
        ExecutionPlan::StabilizerRank => {
            return Err(stateless_route(kind, diagnostic, "stabilizer-rank"));
        }
        ExecutionPlan::FermionicGaussian { .. } => {
            return Err(PrismError::BackendUnsupported {
                backend: "fermionic_gaussian".into(),
                operation: diagnostic.terminal().into(),
            });
        }
        ExecutionPlan::StochasticPauli { .. } => {
            return Err(stateless_route(kind, diagnostic, "stochastic Pauli"));
        }
        ExecutionPlan::DeterministicPauli { .. } => {
            return Err(stateless_route(kind, diagnostic, "deterministic Pauli"));
        }
        ExecutionPlan::PauliPath => return Err(stateless_route(kind, diagnostic, "Pauli path")),
    };
    let mut rule = backend_rule(kind, circuit, &plan);
    if kind.is_auto() && !plan_answers(&plan, diagnostic) {
        if circuit.num_qubits <= limits.statevector_qubits.value {
            plan = plan_for_family(kind, Family::Statevector, circuit.num_qubits, limits);
            rule = RouteRule::DiagnosticReroute;
        } else if matches!(plan, BackendPlan::RealStatevector { .. }) {
            plan = plan_for_family(kind, Family::Mps, circuit.num_qubits, limits);
            rule = RouteRule::DiagnosticReroute;
        }
    }
    Ok((plan, rule))
}
