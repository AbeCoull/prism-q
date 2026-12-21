//! Structured feasibility classification independent of simulation exactness.

use std::fmt;

use crate::error::{PrismError, ResourceKind};
use crate::limits::LimitKnob;
#[cfg(feature = "gpu")]
use crate::metadata::Placement;
use crate::metadata::ResolvedBackend;
use crate::sim::{BackendKind, Plan, PlannedExactness};

use super::resources::ResourceReport;

/// Whether the planned route can execute under current configuration and limits.
///
/// Kept orthogonal to [`PlannedExactness`]: an approximate route may be `Feasible`,
/// an exact route may be `Infeasible`, and an `Unknown` memory estimate does not by
/// itself imply `Infeasible`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Feasibility {
    /// No predicted failure and no unresolved runtime resource hazard.
    Feasible,
    /// No static failure predicted, but success depends on runtime growth or fallbacks.
    ConditionallyFeasible,
    /// Planner or known hardware limits predict execution failure.
    Infeasible,
    /// Critical resource bounds or hardware availability cannot be verified statically.
    Unknown,
}

impl Feasibility {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Feasible => "feasible",
            Self::ConditionallyFeasible => "conditionally_feasible",
            Self::Infeasible => "infeasible",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for Feasibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Feasible => "Feasible",
            Self::ConditionallyFeasible => "Conditionally feasible",
            Self::Infeasible => "Infeasible",
            Self::Unknown => "Unknown",
        })
    }
}

/// Stable structured code explaining a [`Feasibility`] verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FeasibilityReasonCode {
    WithinConfiguredLimits,
    ResourceLimitExceeded,
    InsufficientDeviceMemory,
    OutputDimensionExceedsLimit,
    ExactnessConstraintViolated,
    IncompatibleBackend,
    UnsupportedOperation,
    RuntimeStateGrowth,
    ConditionalFallbackMayFail,
    RuntimeDeviceFallback,
    UndetectedMemoryBudget,
    DeviceMemoryUnavailable,
}

impl FeasibilityReasonCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WithinConfiguredLimits => "within_configured_limits",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
            Self::InsufficientDeviceMemory => "insufficient_device_memory",
            Self::OutputDimensionExceedsLimit => "output_dimension_exceeds_limit",
            Self::ExactnessConstraintViolated => "exactness_constraint_violated",
            Self::IncompatibleBackend => "incompatible_backend",
            Self::UnsupportedOperation => "unsupported_operation",
            Self::RuntimeStateGrowth => "runtime_state_growth",
            Self::ConditionalFallbackMayFail => "conditional_fallback_may_fail",
            Self::RuntimeDeviceFallback => "runtime_device_fallback",
            Self::UndetectedMemoryBudget => "undetected_memory_budget",
            Self::DeviceMemoryUnavailable => "device_memory_unavailable",
        }
    }
}

/// One structured explanation contributing to a [`FeasibilityAssessment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeasibilityReason {
    pub code: FeasibilityReasonCode,
    pub message: String,
}

/// Feasibility classification with structured reason codes.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FeasibilityAssessment {
    pub status: Feasibility,
    pub reasons: Vec<FeasibilityReason>,
    pub runtime_dependent: bool,
    pub exactness: PlannedExactness,
}

fn classify_failure(error: &PrismError) -> FeasibilityReason {
    match error {
        PrismError::ResourceLimit(limit) => {
            let code = if limit.resource == ResourceKind::DeviceBytes {
                FeasibilityReasonCode::InsufficientDeviceMemory
            } else if matches!(
                limit.knob,
                Some(LimitKnob::ProbabilityQubits | LimitKnob::ExportQubits)
            ) {
                FeasibilityReasonCode::OutputDimensionExceedsLimit
            } else {
                FeasibilityReasonCode::ResourceLimitExceeded
            };
            FeasibilityReason {
                code,
                message: error.to_string(),
            }
        }
        PrismError::IncompatibleBackend { reason, .. } => {
            let code = if reason.contains("require_exact") {
                FeasibilityReasonCode::ExactnessConstraintViolated
            } else {
                FeasibilityReasonCode::IncompatibleBackend
            };
            FeasibilityReason {
                code,
                message: error.to_string(),
            }
        }
        PrismError::BackendUnsupported { .. } => FeasibilityReason {
            code: FeasibilityReasonCode::UnsupportedOperation,
            message: error.to_string(),
        },
        _ => FeasibilityReason {
            code: FeasibilityReasonCode::IncompatibleBackend,
            message: error.to_string(),
        },
    }
}

#[cfg(feature = "gpu")]
fn explicit_gpu_vram_status(
    kind: &BackendKind,
    plan: &Plan,
    resources: &ResourceReport,
) -> Option<Result<(), FeasibilityReason>> {
    if plan.placement != Placement::Device {
        return None;
    }
    let ctx = match kind {
        BackendKind::StatevectorGpu { context }
        | BackendKind::DensityMatrixGpu { context }
        | BackendKind::StabilizerGpu { context } => context,
        #[cfg(feature = "distributed")]
        BackendKind::StatevectorDistributedGpu { gpu, .. } => gpu,
        _ => return None,
    };
    let required = resources.selected_route.device_memory.size;
    match ctx.vram_available() {
        Ok(free) => {
            if required.exceeds_bytes(free as u64) == Some(true) {
                Some(Err(FeasibilityReason {
                    code: FeasibilityReasonCode::InsufficientDeviceMemory,
                    message: format!(
                        "Device route requires {required}, exceeding free GPU VRAM ({}).",
                        super::resources::format_exact_bytes(free as u128)
                    ),
                }))
            } else {
                Some(Ok(()))
            }
        }
        Err(_) => Some(Err(FeasibilityReason {
            code: FeasibilityReasonCode::DeviceMemoryUnavailable,
            message: "Free GPU VRAM could not be queried from the attached CUDA context.".into(),
        })),
    }
}

#[cfg(not(feature = "gpu"))]
fn explicit_gpu_vram_status(
    _kind: &BackendKind,
    _plan: &Plan,
    _resources: &ResourceReport,
) -> Option<Result<(), FeasibilityReason>> {
    None
}

pub(super) fn assess_feasibility(
    kind: &BackendKind,
    plan: &Plan,
    resources: &ResourceReport,
) -> FeasibilityAssessment {
    let mut reasons = Vec::new();
    let runtime_dependent = resources.selected_route.runtime_dependent;

    if let Some(err) = &plan.would_fail {
        reasons.push(classify_failure(err));
        return FeasibilityAssessment {
            status: Feasibility::Infeasible,
            reasons,
            runtime_dependent,
            exactness: plan.exactness,
        };
    }

    if let Some(Err(gpu_reason)) = explicit_gpu_vram_status(kind, plan, resources) {
        let status = if gpu_reason.code == FeasibilityReasonCode::InsufficientDeviceMemory {
            Feasibility::Infeasible
        } else {
            Feasibility::Unknown
        };
        reasons.push(gpu_reason);
        return FeasibilityAssessment {
            status,
            reasons,
            runtime_dependent,
            exactness: plan.exactness,
        };
    }

    // Undetected memory budget with an exponential dense state leaves host capacity unverified.
    let relevant_cap = match plan.backend {
        ResolvedBackend::Statevector | ResolvedBackend::RealStatevector => {
            Some(resources.limits.statevector_qubits.value)
        }
        ResolvedBackend::DensityMatrix => Some(resources.limits.density_matrix_qubits.value),
        _ => None,
    };
    let undetected_dense =
        resources.limits.memory_budget_bytes.is_none() && relevant_cap == Some(usize::MAX);
    if undetected_dense {
        reasons.push(FeasibilityReason {
            code: FeasibilityReasonCode::UndetectedMemoryBudget,
            message: "System memory could not be detected and no explicit memory cap is set."
                .into(),
        });
        return FeasibilityAssessment {
            status: Feasibility::Unknown,
            reasons,
            runtime_dependent,
            exactness: plan.exactness,
        };
    }

    let mut conditional = false;
    for fallback in &plan.fallbacks {
        if let Some(err) = &fallback.would_fail {
            conditional = true;
            reasons.push(FeasibilityReason {
                code: FeasibilityReasonCode::ConditionalFallbackMayFail,
                message: format!(
                    "Fallback to {:?} ({:?}) would fail if triggered: {err}",
                    fallback.backend, fallback.rule
                ),
            });
        } else if fallback.placement != plan.placement {
            conditional = true;
            reasons.push(FeasibilityReason {
                code: FeasibilityReasonCode::RuntimeDeviceFallback,
                message: format!(
                    "Soft device route may fall back to {:?} ({:?}) if device allocation fails at runtime.",
                    fallback.backend, fallback.placement
                ),
            });
        }
    }

    let unbounded_growth_backend = matches!(
        plan.backend,
        ResolvedBackend::Sparse
            | ResolvedBackend::TensorNetwork
            | ResolvedBackend::TensorNetworkBp
            | ResolvedBackend::StabilizerRank
            | ResolvedBackend::StochasticPauli
            | ResolvedBackend::DeterministicPauli
            | ResolvedBackend::PauliPath
            | ResolvedBackend::CubicPhase
            | ResolvedBackend::OrbitQuotient
    ) && runtime_dependent;

    if unbounded_growth_backend {
        conditional = true;
        reasons.push(FeasibilityReason {
            code: FeasibilityReasonCode::RuntimeStateGrowth,
            message: format!(
                "{:?} resource usage depends on runtime state, contraction, or term growth.",
                plan.backend
            ),
        });
    }

    // Bounded tensor and Gaussian superposition states have a known storage upper bound,
    // so they are Feasible when their saturated storage fits within budget, unless a known
    // runtime budget exceedance is detected.
    if matches!(
        plan.backend,
        ResolvedBackend::Mps
            | ResolvedBackend::Mpo
            | ResolvedBackend::Camps
            | ResolvedBackend::FermionicGaussian
    ) && let Some(budget) = resources.limits.memory_budget_bytes
        && resources
            .selected_route
            .state_storage
            .size
            .exceeds_bytes(budget)
            == Some(true)
    {
        conditional = true;
        reasons.push(FeasibilityReason {
            code: FeasibilityReasonCode::RuntimeStateGrowth,
            message: format!(
                "Saturated {:?} tensor upper bound ({}) exceeds the memory budget ({}); execution succeeds only if actual bond dimensions stay lower.",
                plan.backend,
                resources.selected_route.state_storage.size,
                super::resources::format_exact_bytes(u128::from(budget))
            ),
        });
    }

    if conditional {
        FeasibilityAssessment {
            status: Feasibility::ConditionallyFeasible,
            reasons,
            runtime_dependent,
            exactness: plan.exactness,
        }
    } else {
        reasons.push(FeasibilityReason {
            code: FeasibilityReasonCode::WithinConfiguredLimits,
            message: format!(
                "{:?} route satisfies configured resource caps and capability checks.",
                plan.backend
            ),
        });
        FeasibilityAssessment {
            status: Feasibility::Feasible,
            reasons,
            runtime_dependent,
            exactness: plan.exactness,
        }
    }
}
