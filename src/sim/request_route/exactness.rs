//! Planned exactness and `require_exact` verification shared across route decisions.

use super::*;
use crate::sim::*;

pub(in crate::sim) fn approximation_name(kind: &BackendKind, backend: ResolvedBackend) -> String {
    if backend == ResolvedBackend::TensorNetwork {
        match kind {
            BackendKind::TensorNetworkBounded { .. } => return "TensorNetworkBounded".into(),
            BackendKind::TensorNetworkTci { .. } => return "TensorNetworkTci".into(),
            _ => {}
        }
    }
    format!("{backend:?}")
}

pub(in crate::sim) fn backend_planned_exactness(
    backend: &BackendPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> PlannedExactness {
    match backend {
        BackendPlan::Mps {
            max_bond_dim,
            exact,
        } if !exact && !circuit.is_sparse_friendly() => {
            let exact_auto = kind.is_auto()
                && circuit.num_qubits <= limits.statevector_qubits.value
                && dispatch::exact_mps_bond_bound(circuit, *max_bond_dim)
                    .is_some_and(|b| b <= *max_bond_dim);
            if exact_auto {
                PlannedExactness::Exact
            } else {
                PlannedExactness::Approximate {
                    bound_reported: true,
                }
            }
        }
        BackendPlan::Mpo { .. } if !circuit.is_sparse_friendly() => PlannedExactness::Approximate {
            bound_reported: false,
        },
        BackendPlan::Camps { .. }
            if !(circuit.is_clifford_only() || circuit.is_sparse_friendly()) =>
        {
            PlannedExactness::Approximate {
                bound_reported: true,
            }
        }
        BackendPlan::TensorNetwork {
            tolerance: Some(_), ..
        }
        | BackendPlan::TensorNetwork { tci: Some(_), .. } => PlannedExactness::Approximate {
            bound_reported: true,
        },
        BackendPlan::TensorNetworkBp { .. } if !circuit.is_sparse_friendly() => {
            PlannedExactness::Approximate {
                bound_reported: false,
            }
        }
        _ => PlannedExactness::Exact,
    }
}

pub(in crate::sim) fn spd_truncation_exactness(truncation: SpdTruncation) -> PlannedExactness {
    if truncation.can_discard() {
        PlannedExactness::Approximate {
            bound_reported: false,
        }
    } else {
        PlannedExactness::Exact
    }
}

pub(in crate::sim) fn mpo_planned_exactness(
    max_bond_dim: usize,
    req: RouteRequest<'_>,
) -> (ResolvedBackend, PlannedExactness) {
    (
        ResolvedBackend::Mpo,
        backend_planned_exactness(
            &BackendPlan::Mpo { max_bond_dim },
            req.kind,
            req.circuit,
            req.limits,
        ),
    )
}

pub(in crate::sim) fn tn_bp_planned_exactness(
    max_bond_dim: usize,
    req: RouteRequest<'_>,
) -> (ResolvedBackend, PlannedExactness) {
    (
        ResolvedBackend::TensorNetworkBp,
        backend_planned_exactness(
            &BackendPlan::TensorNetworkBp { max_bond_dim },
            req.kind,
            req.circuit,
            req.limits,
        ),
    )
}

pub(in crate::sim) fn stabilizer_rank_shot_exactness(
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    let exactness = if stabilizer_rank::validate_shots_circuit(circuit).is_ok()
        && stabilizer_rank::register_units_per_shot(circuit).is_none()
        && stabilizer_rank::would_use_fastnorm(circuit, limits)
    {
        PlannedExactness::Approximate {
            bound_reported: false,
        }
    } else {
        PlannedExactness::Exact
    };
    (ResolvedBackend::StabilizerRank, exactness)
}

pub(in crate::sim) fn execution_planned_exactness(
    route: &ExecutionPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        ExecutionPlan::Backend(backend) => (
            backend.resolved(),
            backend_planned_exactness(backend, kind, circuit, limits),
        ),
        ExecutionPlan::StabilizerRank => (ResolvedBackend::StabilizerRank, PlannedExactness::Exact),
        ExecutionPlan::FermionicGaussian { max_rank } => (
            ResolvedBackend::FermionicGaussian,
            fermionic::planned_exactness(circuit, *max_rank),
        ),
        ExecutionPlan::StochasticPauli { num_samples } => (
            ResolvedBackend::StochasticPauli,
            PlannedExactness::Estimated {
                samples: *num_samples,
            },
        ),
        ExecutionPlan::DeterministicPauli { truncation } => (
            ResolvedBackend::DeterministicPauli,
            spd_truncation_exactness(*truncation),
        ),
        ExecutionPlan::PauliPath => (ResolvedBackend::PauliPath, PlannedExactness::Exact),
    }
}

pub(in crate::sim) fn probability_route_exactness(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    #[cfg(feature = "distributed")]
    if kind.distributed_target().is_some() {
        return execution_planned_exactness(
            &resolve(kind, circuit, false, limits),
            kind,
            circuit,
            limits,
        );
    }
    match plan_probability_route(kind, circuit, limits) {
        ProbabilityRoute::FactoredStabilizer => {
            (ResolvedBackend::FactoredStabilizer, PlannedExactness::Exact)
        }
        ProbabilityRoute::Decomposed(components) => {
            let mut exactness = PlannedExactness::Exact;
            for (block, _, _) in circuit.partition_subcircuits(&components) {
                let (_, child) = probability_route_exactness(kind, &block, limits);
                if child != PlannedExactness::Exact {
                    exactness = child;
                }
            }
            (ResolvedBackend::Decomposed, exactness)
        }
        ProbabilityRoute::TemporalClifford {
            has_partial_independence,
        } => {
            if plan_temporal_clifford(kind, circuit, limits).is_some() {
                (ResolvedBackend::Statevector, PlannedExactness::Exact)
            } else {
                execution_planned_exactness(
                    &resolve(kind, circuit, has_partial_independence, limits),
                    kind,
                    circuit,
                    limits,
                )
            }
        }
        ProbabilityRoute::Direct {
            has_partial_independence,
        } => execution_planned_exactness(
            &resolve(kind, circuit, has_partial_independence, limits),
            kind,
            circuit,
            limits,
        ),
    }
}

pub(in crate::sim) fn reject_if_inexact(
    require_exact: bool,
    kind: &BackendKind,
    exactness: impl FnOnce() -> (ResolvedBackend, PlannedExactness),
) -> Result<()> {
    if !require_exact {
        return Ok(());
    }
    let (backend, exactness) = exactness();
    if exactness == PlannedExactness::Exact {
        return Ok(());
    }
    let name = approximation_name(kind, backend);
    reject_predicted_route(Some(name.as_str()))
}

pub(in crate::sim) fn require_exact_expectation(
    route: &ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    reject_if_inexact(true, kind, || {
        expectation_route_exactness(route, kind, circuit, limits)
    })
}

pub(in crate::sim) fn require_exact_marginal(
    route: &MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    reject_if_inexact(true, kind, || {
        marginal_route_exactness(route, kind, circuit, limits)
    })
}

pub(in crate::sim) fn common_observable_route_exactness(
    route: &CommonObservableRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        CommonObservableRoute::Stochastic(samples) => (
            ResolvedBackend::StochasticPauli,
            PlannedExactness::Estimated { samples: *samples },
        ),
        CommonObservableRoute::Deterministic(truncation) => (
            ResolvedBackend::DeterministicPauli,
            spd_truncation_exactness(*truncation),
        ),
        CommonObservableRoute::Register(_) | CommonObservableRoute::TeleportedRegister(_) => {
            (ResolvedBackend::StabilizerRank, PlannedExactness::Exact)
        }
        CommonObservableRoute::HypergraphC3(_) => {
            (ResolvedBackend::CubicPhase, PlannedExactness::Exact)
        }
        CommonObservableRoute::OrbitQuotient(_) => {
            (ResolvedBackend::OrbitQuotient, PlannedExactness::Exact)
        }
        CommonObservableRoute::Subspace(_) => {
            (ResolvedBackend::Statevector, PlannedExactness::Exact)
        }
        CommonObservableRoute::FermionicGaussian { max_rank, .. } => (
            ResolvedBackend::FermionicGaussian,
            fermionic::planned_exactness(circuit, *max_rank),
        ),
        CommonObservableRoute::SparseProbed(_) => {
            (ResolvedBackend::Sparse, PlannedExactness::Exact)
        }
        CommonObservableRoute::TeleportedClifford(_) => {
            (ResolvedBackend::DeterministicPauli, PlannedExactness::Exact)
        }
        CommonObservableRoute::Tensor(_, _) => {
            (ResolvedBackend::TensorNetwork, PlannedExactness::Exact)
        }
        CommonObservableRoute::Native(backend) => (
            backend.resolved(),
            backend_planned_exactness(backend, kind, circuit, limits),
        ),
    }
}

pub(in crate::sim) fn expectation_route_exactness(
    route: &ExpectationRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        ExpectationRoute::Common(common) => {
            common_observable_route_exactness(common, kind, circuit, limits)
        }
        ExpectationRoute::Statevector => (ResolvedBackend::Statevector, PlannedExactness::Exact),
        ExpectationRoute::Tapered(tr) => {
            expectation_route_exactness(&tr.inner, kind, &tr.tapered.circuit, limits)
        }
    }
}

pub(in crate::sim) fn marginal_route_exactness(
    route: &MarginalRoute,
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> (ResolvedBackend, PlannedExactness) {
    match route {
        MarginalRoute::Common(common) => {
            common_observable_route_exactness(common, kind, circuit, limits)
        }
        MarginalRoute::Spd { .. } => (ResolvedBackend::DeterministicPauli, PlannedExactness::Exact),
        MarginalRoute::Probabilities => probability_route_exactness(kind, circuit, limits),
    }
}
