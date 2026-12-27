//! Shared route decisions and prepared contraction plans.

mod observables;
mod shots;

pub(crate) use super::thresholds::MIN_AUTO_REGISTER_EXPECTATION_QUBITS;
pub(super) use super::thresholds::{
    MAX_REGISTER_SUBSET_QUBITS, REGISTER_PASS_STATEVECTOR_AMPLITUDES, TENSOR_DEEP_MPS_COST,
    TENSOR_ELEMENT_DEEP_MPS_COST, TENSOR_ELEMENT_MPS_COST, TENSOR_PLAN_MPS_COST_PER_OBSERVABLE,
    TENSOR_ROUTE_MIN_QUBITS, TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE,
    TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE, TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE,
};
use super::*;
use clifford_register::RegisterExpectations;

pub(crate) use observables::decide_register_subset;
pub(super) use observables::*;
pub(super) use shots::*;

pub(super) enum ProbabilityRoute {
    FactoredStabilizer,
    Decomposed(Vec<Vec<usize>>),
    /// The temporal-Clifford predicate holds; `run_route` builds the plan and
    /// falls back to direct resolution should the split come back empty.
    TemporalClifford {
        has_partial_independence: bool,
    },
    Direct {
        has_partial_independence: bool,
    },
}

pub(super) fn plan_probability_route(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> ProbabilityRoute {
    let (decompose, has_partial_independence) = analyze_independence(circuit);
    let direct = ProbabilityRoute::Direct {
        has_partial_independence,
    };
    if let Some((components, clifford_only)) = decompose {
        if circuit.save_points().next().is_some() {
            return direct;
        }
        let max_block = components.iter().map(|c| c.len()).max().unwrap_or(0);
        let auto_takes_it = kind.is_auto()
            && circuit.num_qubits >= MIN_FACTORED_STABILIZER_QUBITS
            && max_block >= MIN_BLOCK_FOR_FACTORED_STAB;
        if clifford_only && (auto_takes_it || matches!(kind, BackendKind::FactoredStabilizer)) {
            return ProbabilityRoute::FactoredStabilizer;
        }
        return ProbabilityRoute::Decomposed(components);
    }
    if has_temporal_clifford_opportunity(kind, circuit, limits)
        && circuit.save_points().next().is_none()
    {
        return ProbabilityRoute::TemporalClifford {
            has_partial_independence,
        };
    }
    direct
}

/// True when the auto probability route falls through to direct family
/// resolution and that resolver picks the CPU statevector.
pub(super) fn auto_terminal_statevector_candidate(
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> bool {
    if circuit.num_qubits > limits.statevector_qubits.value {
        return false;
    }
    match plan_probability_route(&BackendKind::Auto, circuit, limits) {
        ProbabilityRoute::Direct {
            has_partial_independence,
        } => auto_selects_cpu_statevector(circuit, has_partial_independence, limits),
        _ => false,
    }
}

pub(super) fn terminal_statevector_candidate(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> bool {
    if kind.is_auto() {
        return auto_terminal_statevector_candidate(circuit, limits);
    }
    match kind {
        BackendKind::Statevector => true,
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => true,
        _ => false,
    }
}

/// Options controlling terminal-specific hooks in the shared `Auto` / `AutoGpu`
/// selection waterfall.
pub(super) struct AutoWaterfallOptions<'a> {
    pub(super) has_partial_independence: bool,
    /// When true (decomposed marginal route), only `ProductState` or a tensor
    /// contraction overrides subsystem decomposition; any other native backend
    /// returns [`AutoWaterfallOutcome::DecomposedFallback`].
    pub(super) decomposed: bool,
    /// Permit exact low-bond 1D MPS promotion below the statevector cap (true
    /// for shots, expectations, and marginals; false for dense probability or
    /// statevector terminals).
    pub(super) allow_below_cap_exact_mps: bool,
    /// Permit [`AutoWaterfallOutcome::FermionicGaussian`]. False for a caller that needs
    /// a buildable [`BackendPlan`], such as a trajectory loop or a Schmidt readout.
    pub(super) allow_fermionic: bool,
    /// Observables offered to the bounded scalar tensor-network planner
    /// (`decide_tensor_expectations` below cap and
    /// `decide_tensor_over_mps_for_plan` above cap).
    pub(super) tensor_observables: Option<&'a [Vec<PauliTerm>]>,
}

pub(super) enum AutoWaterfallOutcome {
    Plan(
        BackendPlan,
        Option<Box<crate::backend::sparse::SparseBackend>>,
    ),
    FermionicGaussian {
        max_rank: usize,
    },
    Tensor(
        crate::backend::tensornetwork::BoundedExpectations,
        RouteRule,
    ),
    DecomposedFallback,
}

/// Shared `Auto` / `AutoGpu` selection waterfall used by direct dispatch,
/// terminal shot sampling, expectation values, and marginals.
pub(super) fn select_auto_waterfall(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
    opts: AutoWaterfallOptions<'_>,
) -> Result<AutoWaterfallOutcome> {
    if !circuit.has_entangling_gates() {
        return Ok(AutoWaterfallOutcome::Plan(BackendPlan::ProductState, None));
    }
    if circuit.is_clifford_only() {
        if opts.decomposed {
            return Ok(AutoWaterfallOutcome::DecomposedFallback);
        }
        return Ok(AutoWaterfallOutcome::Plan(
            dispatch::finalize_stabilizer_plan(kind, circuit, limits),
            None,
        ));
    }
    let n = circuit.num_qubits;
    if n > limits.statevector_qubits.value {
        let mps_plan = BackendPlan::Mps {
            max_bond_dim: limits.auto_mps_bond_dim.value,
            exact: false,
        };
        let mut try_scaled_sparse: Option<usize> = None;
        if circuit.is_sparse_friendly() {
            return Ok(if opts.decomposed {
                AutoWaterfallOutcome::DecomposedFallback
            } else {
                AutoWaterfallOutcome::Plan(BackendPlan::Sparse, None)
            });
        }
        let fp = fingerprint::CircuitFingerprint::analyze(circuit, 0);
        let sparse_cap = dispatch::auto_sparse_support_cap(circuit, limits);
        if fp.exact_support_within(sparse_cap) {
            return Ok(if opts.decomposed {
                AutoWaterfallOutcome::DecomposedFallback
            } else {
                AutoWaterfallOutcome::Plan(BackendPlan::Sparse, None)
            });
        }
        match fingerprint::probe_small_sparse(circuit, sparse_cap, limits) {
            fingerprint::SmallSparseProbe::Fits(probe) => {
                return Ok(if opts.decomposed {
                    AutoWaterfallOutcome::DecomposedFallback
                } else {
                    AutoWaterfallOutcome::Plan(BackendPlan::Sparse, Some(probe))
                });
            }
            fingerprint::SmallSparseProbe::Exceeded => {
                if sparse_cap > fingerprint::SMALL_SPARSE_SUPPORT_CAP {
                    try_scaled_sparse = Some(sparse_cap);
                }
            }
            fingerprint::SmallSparseProbe::Unsupported => {
                try_scaled_sparse = Some(sparse_cap);
            }
        }
        if !opts.decomposed
            && let Some(real_plan) = dispatch::try_auto_gpu_real_plan(kind, circuit, true, limits)
        {
            return Ok(AutoWaterfallOutcome::Plan(real_plan, None));
        }
        if !opts.decomposed
            && n == limits.statevector_qubits.value.saturating_add(1)
            && specialized::auto_real_statevector_eligible(circuit, limits)
        {
            return Ok(AutoWaterfallOutcome::Plan(
                BackendPlan::RealStatevector {
                    accel: dispatch::Accel::Cpu,
                },
                None,
            ));
        }
        if opts.allow_fermionic
            && !opts.decomposed
            && let Some(max_rank) = fermionic::auto_fermionic_rank(circuit)
        {
            // A chain proven to fit the bond cap loses nothing, where a compressed
            // superposition can lose nearly all of the state.
            let cap = limits.auto_mps_bond_dim.value;
            let compresses =
                fermionic::planned_exactness(circuit, max_rank) != PlannedExactness::Exact;
            if compresses
                && let Some(bound) =
                    fingerprint::CircuitFingerprint::analyze(circuit, cap).exact_1d_mps_bond
            {
                return Ok(AutoWaterfallOutcome::Plan(
                    BackendPlan::Mps {
                        max_bond_dim: bound,
                        exact: true,
                    },
                    None,
                ));
            }
            if !(compresses && fermionic::auto_prefers_mps(circuit, max_rank, cap)) {
                return Ok(AutoWaterfallOutcome::FermionicGaussian { max_rank });
            }
        }
        if let Some(observables) = opts.tensor_observables
            && let Some(planned) =
                decide_tensor_over_mps_for_plan(circuit, observables, &mps_plan, limits)
        {
            return Ok(AutoWaterfallOutcome::Tensor(
                planned?,
                RouteRule::TensorOverMps,
            ));
        }
        if opts.decomposed {
            return Ok(AutoWaterfallOutcome::DecomposedFallback);
        }
        if let Some(sparse_cap) = try_scaled_sparse
            && let Some(probe) = dispatch::sparse_support_probe(
                circuit,
                dispatch::sparse_cap_before_mps(circuit, fp.log2_support_bound, sparse_cap, limits),
                limits,
            )
        {
            return Ok(AutoWaterfallOutcome::Plan(
                BackendPlan::Sparse,
                Some(Box::new(probe)),
            ));
        }
        return Ok(AutoWaterfallOutcome::Plan(mps_plan, None));
    }

    let check_sparse = n >= fingerprint::MIN_BELOW_CAP_SPARSE_QUBITS
        && !opts.has_partial_independence
        && !opts.decomposed;
    let exact_mps_cap = if opts.allow_below_cap_exact_mps
        && !opts.has_partial_independence
        && !opts.decomposed
        && n >= fingerprint::MIN_BELOW_CAP_EXACT_MPS_QUBITS
    {
        fingerprint::AUTO_EXACT_MPS_MAX_BOND.min(limits.auto_mps_bond_dim.value)
    } else {
        0
    };
    let fp = (check_sparse || exact_mps_cap > 0)
        .then(|| fingerprint::CircuitFingerprint::analyze(circuit, exact_mps_cap));

    if check_sparse {
        if fp
            .expect("fingerprint analyzed")
            .exact_support_within(below_cap_sparse_cap(n))
        {
            return Ok(AutoWaterfallOutcome::Plan(BackendPlan::Sparse, None));
        }
        if let fingerprint::SmallSparseProbe::Fits(probe) =
            fingerprint::probe_small_sparse(circuit, fingerprint::SMALL_SPARSE_SUPPORT_CAP, limits)
        {
            return Ok(AutoWaterfallOutcome::Plan(BackendPlan::Sparse, Some(probe)));
        }
    }
    if let Some(observables) = opts.tensor_observables
        && let Some(planned) = decide_tensor_expectations(circuit, observables, limits)
    {
        return Ok(AutoWaterfallOutcome::Tensor(
            planned?,
            RouteRule::TensorExpectation,
        ));
    }
    if opts.decomposed {
        return Ok(AutoWaterfallOutcome::DecomposedFallback);
    }
    if opts.has_partial_independence {
        #[cfg(feature = "gpu")]
        let gpu_dominant = matches!(kind, BackendKind::AutoGpu { .. }) && {
            let subsystems = circuit.subsystems_and_clifford();
            let max_block = subsystems
                .interaction
                .iter()
                .map(|c| c.len())
                .max()
                .unwrap_or(0);
            !should_decompose(&subsystems.interaction, n)
                && max_block >= crate::gpu::min_qubits()
                && (dispatch::try_auto_gpu_real_plan(kind, circuit, false, limits).is_some()
                    || !matches!(
                        dispatch::accel_for(kind, Family::Statevector, n),
                        dispatch::Accel::Cpu
                    ))
        };
        #[cfg(not(feature = "gpu"))]
        let gpu_dominant = false;
        if !gpu_dominant {
            return Ok(AutoWaterfallOutcome::Plan(BackendPlan::Factored, None));
        }
    }
    if let Some(real_plan) = dispatch::try_auto_gpu_real_plan(kind, circuit, false, limits) {
        return Ok(AutoWaterfallOutcome::Plan(real_plan, None));
    }
    let sv_accel = dispatch::accel_for(kind, Family::Statevector, n);
    if !matches!(sv_accel, dispatch::Accel::Cpu) {
        return Ok(AutoWaterfallOutcome::Plan(
            BackendPlan::Statevector { accel: sv_accel },
            None,
        ));
    }
    if let Some(bound) = fp.and_then(|f| f.exact_1d_mps_bond) {
        return Ok(AutoWaterfallOutcome::Plan(
            BackendPlan::Mps {
                max_bond_dim: bound,
                exact: true,
            },
            None,
        ));
    }
    if specialized::auto_below_cap_cpu_real_eligible(circuit) {
        return Ok(AutoWaterfallOutcome::Plan(
            BackendPlan::RealStatevector {
                accel: dispatch::Accel::Cpu,
            },
            None,
        ));
    }
    Ok(AutoWaterfallOutcome::Plan(
        BackendPlan::Statevector {
            accel: dispatch::Accel::Cpu,
        },
        None,
    ))
}

/// The `Auto` choice among buildable backends, for callers that hold a backend's state
/// rather than hand the whole request to an engine.
pub(super) fn select_auto_backend_plan_with_probe(
    kind: &BackendKind,
    circuit: &Circuit,
    has_partial_independence: bool,
    allow_below_cap_exact_mps: bool,
    limits: &ResolvedLimits,
) -> (BackendPlan, Option<crate::backend::sparse::SparseBackend>) {
    match select_auto_waterfall(
        kind,
        circuit,
        limits,
        AutoWaterfallOptions {
            has_partial_independence,
            decomposed: false,
            allow_below_cap_exact_mps,
            allow_fermionic: false,
            tensor_observables: None,
        },
    )
    .expect("tensor_observables is None so waterfall is infallible")
    {
        AutoWaterfallOutcome::Plan(plan, probe) => (plan, probe.map(|p| *p)),
        AutoWaterfallOutcome::FermionicGaussian { .. }
        | AutoWaterfallOutcome::Tensor(_, _)
        | AutoWaterfallOutcome::DecomposedFallback => {
            unreachable!("disabled in options")
        }
    }
}

pub(super) fn backend_rule(kind: &BackendKind, circuit: &Circuit, plan: &BackendPlan) -> RouteRule {
    if !kind.is_auto() {
        return RouteRule::ExplicitBackend;
    }
    match plan {
        BackendPlan::ProductState => RouteRule::NoEntanglingGates,
        BackendPlan::Stabilizer { .. } => RouteRule::CliffordOnly,
        BackendPlan::FactoredStabilizer => RouteRule::LargeCliffordBlocks,
        BackendPlan::Sparse => RouteRule::OverStatevectorCapSparse,
        BackendPlan::Mps { .. } => RouteRule::OverStatevectorCapMps,
        BackendPlan::Factored if circuit.has_entangling_gates() => RouteRule::PartialIndependence,
        BackendPlan::RealStatevector { .. } => RouteRule::RealStatevector,
        _ => RouteRule::Default,
    }
}

#[cfg(test)]
mod tests;
