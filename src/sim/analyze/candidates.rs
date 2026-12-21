//! Detailed comparison across explicit candidate backends using the authoritative planner.

use std::mem::discriminant;

use crate::limits::ResolvedLimits;
use crate::metadata::{Placement, ResolvedBackend};
use crate::sim::registry::{explicit_plan_alternatives, metadata_for};
use crate::sim::{BackendKind, Plan, PlannedExactness, Query, RejectReason, Simulate, Unseeded};

use super::resources::{BackendResourceEstimate, estimate_backend_resources};
use super::structure::{CircuitStructure, IndependentPartition};

/// Hardware tier required to execute a candidate backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HardwareRequirement {
    Cpu,
    CudaGpu,
    DistributedRanks,
}

impl HardwareRequirement {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::CudaGpu => "cuda_gpu",
            Self::DistributedRanks => "distributed_ranks",
        }
    }
}

/// Evaluation of one candidate backend against the current request and query.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BackendCandidate {
    pub backend: ResolvedBackend,
    pub eligible: bool,
    pub selected: bool,
    pub auto_eligible: bool,
    pub placement: Placement,
    pub exactness: PlannedExactness,
    pub resources: BackendResourceEstimate,
    pub hardware_requirement: HardwareRequirement,
    pub rejection_reason: Option<RejectReason>,
    pub configuration: Option<String>,
    pub uncertainty: Option<String>,
}

fn candidate_configuration(kind: &BackendKind) -> Option<String> {
    match kind {
        BackendKind::Mps { max_bond_dim }
        | BackendKind::Mpo { max_bond_dim }
        | BackendKind::Camps { max_bond_dim }
        | BackendKind::TensorNetworkBp { max_bond_dim } => {
            Some(format!("max_bond_dim={max_bond_dim}"))
        }
        BackendKind::TensorNetworkBounded { tolerance } => Some(format!("tolerance={tolerance}")),
        BackendKind::TensorNetworkTci {
            max_bond_dim,
            tolerance,
        } => Some(format!(
            "max_bond_dim={max_bond_dim}, tolerance={tolerance}"
        )),
        BackendKind::StochasticPauli { num_samples } => Some(format!("num_samples={num_samples}")),
        BackendKind::DeterministicPauli { truncation } => Some(format!("{truncation:?}")),
        BackendKind::PauliPath { epsilon, max_terms } => {
            Some(format!("epsilon={epsilon}, max_terms={max_terms}"))
        }
        BackendKind::FermionicGaussian { max_rank } => Some(format!("max_rank={max_rank}")),
        _ => None,
    }
}

fn candidate_uncertainty(
    backend: ResolvedBackend,
    resources: &BackendResourceEstimate,
) -> Option<String> {
    if !resources.runtime_dependent {
        return None;
    }
    Some(
        match backend {
            ResolvedBackend::Sparse => {
                "Actual nonzero amplitude support depends on runtime interference."
            }
            ResolvedBackend::Mps | ResolvedBackend::Mpo | ResolvedBackend::Camps => {
                "Actual bond dimensions, SVD workspace, and truncation loss depend on runtime entanglement."
            }
            ResolvedBackend::TensorNetwork => {
                "Contraction intermediate peak depends on contraction ordering and slicing."
            }
            ResolvedBackend::TensorNetworkBp => {
                "Belief-propagation accuracy depends on graph girth and loop structure."
            }
            ResolvedBackend::StabilizerRank => {
                "Branch cost depends on T-gate decomposition and stabilizer overlap."
            }
            ResolvedBackend::DeterministicPauli | ResolvedBackend::PauliPath => {
                "Pauli term count depends on rotation branching and channel damping."
            }
            ResolvedBackend::StochasticPauli => {
                "Statistical error scales with the sample count and path variance."
            }
            ResolvedBackend::FermionicGaussian => {
                "Superposition rank and compression fidelity depend on non-Gaussian quartic gate count."
            }
            _ => "Resource usage depends on runtime state evolution.",
        }
        .to_string(),
    )
}

fn hardware_for(backend: ResolvedBackend, placement: Placement) -> HardwareRequirement {
    if backend == ResolvedBackend::Distributed {
        HardwareRequirement::DistributedRanks
    } else if placement == Placement::Device {
        HardwareRequirement::CudaGpu
    } else {
        HardwareRequirement::Cpu
    }
}

fn clone_request_with_kind<'c, S>(
    request: &Simulate<'c, S>,
    kind: BackendKind,
) -> Simulate<'c, Unseeded> {
    let mut cloned = crate::sim::simulate(request.circuit).backend(kind);
    if request.require_exact {
        cloned = cloned.require_exact();
    }
    if let Some(limits) = request.limits {
        cloned = cloned.limits(limits);
    }
    if let Some(noise) = request.noise_model {
        cloned = cloned.noise(noise);
    }
    if let Some(shadow) = request.shadow_noise_builder {
        cloned = cloned.shadow_noise(shadow);
    }
    if let Some(start) = request.initial_state {
        cloned = match start {
            crate::sim::StartState::Amplitudes(amps) => cloned.initial_state(amps),
            crate::sim::StartState::DensityMatrix(rho) => cloned.initial_density_matrix(rho),
        };
    }
    cloned
}

pub(super) fn compare_candidates<S>(
    request: &Simulate<'_, S>,
    primary_plan: &Plan,
    structure: &CircuitStructure,
    partition: &IndependentPartition,
    query: Query<'_>,
    limits: &ResolvedLimits,
) -> Vec<BackendCandidate> {
    let mut candidates = Vec::new();
    let mut probed: Vec<(BackendKind, ResolvedBackend, bool)> = explicit_plan_alternatives(limits)
        .into_iter()
        .map(|(kind, backend)| (kind, backend, false))
        .collect();

    if !request.kind.is_auto() {
        let caller_disc = discriminant(&request.kind);
        if let Some(slot) = probed
            .iter_mut()
            .find(|(k, _, _)| discriminant(k) == caller_disc)
        {
            *slot = (request.kind.clone(), primary_plan.backend, true);
        } else {
            probed.push((request.kind.clone(), primary_plan.backend, true));
        }
    } else {
        #[cfg(feature = "gpu")]
        if primary_plan.placement == Placement::Device
            && let BackendKind::AutoGpu { context } = &request.kind
        {
            let gpu_kind = match primary_plan.backend {
                ResolvedBackend::Statevector | ResolvedBackend::RealStatevector => {
                    Some(BackendKind::StatevectorGpu {
                        context: std::sync::Arc::clone(context),
                    })
                }
                ResolvedBackend::DensityMatrix => Some(BackendKind::DensityMatrixGpu {
                    context: std::sync::Arc::clone(context),
                }),
                ResolvedBackend::Stabilizer => Some(BackendKind::StabilizerGpu {
                    context: std::sync::Arc::clone(context),
                }),
                _ => None,
            };
            if let Some(kind) = gpu_kind {
                probed.push((kind, primary_plan.backend, true));
            }
        }
    }

    for (kind, expected_backend, is_caller_primary) in probed {
        let (backend, placement, exactness, rejection_reason, alt_plan) =
            if is_caller_primary && !request.kind.is_auto() {
                let rej = primary_plan
                    .would_fail
                    .clone()
                    .map(|error| RejectReason { error });
                (
                    primary_plan.backend,
                    primary_plan.placement,
                    primary_plan.exactness,
                    rej,
                    primary_plan.clone(),
                )
            } else {
                let alt_req = clone_request_with_kind(request, kind.clone());
                match alt_req.plan_with_limits(query, limits) {
                    Ok(p) => {
                        let rej = p.would_fail.clone().map(|error| RejectReason { error });
                        let resolved = if is_caller_primary {
                            p.backend
                        } else {
                            expected_backend
                        };
                        (resolved, p.placement, p.exactness, rej, p)
                    }
                    Err(error) => {
                        let p = Plan::new(
                            expected_backend,
                            crate::metadata::RouteRule::ExplicitBackend,
                        );
                        (
                            expected_backend,
                            Placement::Host,
                            PlannedExactness::Exact,
                            Some(RejectReason { error }),
                            p,
                        )
                    }
                }
            };
        let mut resources = estimate_backend_resources(
            backend, placement, &kind, &alt_plan, structure, partition, query, limits,
        );
        let meta = metadata_for(backend);
        let auto_eligible = meta.is_some_and(|m| m.auto_eligible);
        if let Some(meta) = meta
            && !meta.auto_eligible
            && !meta.explicit_only_reason.is_empty()
        {
            resources.notes.push(format!(
                "Explicit backend policy: {}.",
                meta.explicit_only_reason
            ));
        }
        let eligible = rejection_reason.is_none();
        let selected = if !request.kind.is_auto() {
            is_caller_primary
        } else {
            backend == primary_plan.backend && placement == primary_plan.placement
        };
        let uncertainty = candidate_uncertainty(backend, &resources);
        candidates.push(BackendCandidate {
            backend,
            eligible,
            selected,
            auto_eligible,
            placement,
            exactness,
            resources,
            hardware_requirement: hardware_for(backend, placement),
            rejection_reason,
            configuration: candidate_configuration(&kind),
            uncertainty,
        });
    }

    candidates
}
