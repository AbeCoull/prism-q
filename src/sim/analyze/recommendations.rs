//! Deterministic recommendations derived from circuit structure and planner evidence.

use crate::error::PrismError;
use crate::limits::{LimitKnob, ResolvedLimits};
#[cfg(feature = "gpu")]
use crate::metadata::Placement;
use crate::metadata::ResolvedBackend;
use crate::sim::{BackendKind, Plan, Query};

use super::feasibility::{FeasibilityAssessment, FeasibilityReasonCode};
use super::resources::{ResourceReport, format_exact_bytes};
use super::structure::{CircuitStructure, IndependenceBlocker};

/// Stable identifier for a deterministic analyzer recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RecommendationCode {
    UseMarginalsInsteadOfFullProbabilities,
    UseExpectationDirectly,
    StabilizerExplainsCliffordEfficiency,
    UseAutoOrStabilizerForClifford,
    IndependentComponentsReduceMemory,
    ClassicalDependenciesLimitDecomposition,
    NonCliffordBlocksStabilizer,
    NonNearestNeighborAffectsMps,
    SparseSupportGrowthUncertain,
    DensityMatrixExceedsMemoryLimit,
    ConsiderNoisyTrajectories,
    IncreaseResourceLimit,
    GpuUnavailableOrUnsuitable,
    RelaxExactnessRequirement,
    ConsiderRealStatevector,
}

impl RecommendationCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UseMarginalsInsteadOfFullProbabilities => {
                "use_marginals_instead_of_full_probabilities"
            }
            Self::UseExpectationDirectly => "use_expectation_directly",
            Self::StabilizerExplainsCliffordEfficiency => "stabilizer_explains_clifford_efficiency",
            Self::UseAutoOrStabilizerForClifford => "use_auto_or_stabilizer_for_clifford",
            Self::IndependentComponentsReduceMemory => "independent_components_reduce_memory",
            Self::ClassicalDependenciesLimitDecomposition => {
                "classical_dependencies_limit_decomposition"
            }
            Self::NonCliffordBlocksStabilizer => "non_clifford_blocks_stabilizer",
            Self::NonNearestNeighborAffectsMps => "non_nearest_neighbor_affects_mps",
            Self::SparseSupportGrowthUncertain => "sparse_support_growth_uncertain",
            Self::DensityMatrixExceedsMemoryLimit => "density_matrix_exceeds_memory_limit",
            Self::ConsiderNoisyTrajectories => "consider_noisy_trajectories",
            Self::IncreaseResourceLimit => "increase_resource_limit",
            Self::GpuUnavailableOrUnsuitable => "gpu_unavailable_or_unsuitable",
            Self::RelaxExactnessRequirement => "relax_exactness_requirement",
            Self::ConsiderRealStatevector => "consider_real_statevector",
        }
    }
}

/// One deterministic recommendation with supporting evidence and explicit tradeoffs.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Recommendation {
    pub code: RecommendationCode,
    pub summary: String,
    pub evidence: String,
    pub action: String,
    pub tradeoff: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate_recommendations(
    kind: &BackendKind,
    query: Query<'_>,
    plan: &Plan,
    structure: &CircuitStructure,
    resources: &ResourceReport,
    feasibility: &FeasibilityAssessment,
    limits: &ResolvedLimits,
) -> Vec<Recommendation> {
    let mut recs = Vec::new();
    let n = structure.num_qubits;

    // 1. Oversized full probability / statevector output allocation.
    let output_cap_hit = matches!(
        &plan.would_fail,
        Some(PrismError::ResourceLimit(lim))
            if matches!(lim.knob, Some(LimitKnob::ProbabilityQubits | LimitKnob::ExportQubits))
    );
    let large_prob_request =
        matches!(query, Query::Run | Query::StateVector) && n > limits.probability_qubits.value;

    if output_cap_hit || large_prob_request {
        let prob_summary = if output_cap_hit {
            "Full 2^n output allocation exceeds the configured output width limit."
        } else {
            "Full 2^n probability output is omitted past max_probability_qubits."
        };
        recs.push(Recommendation {
            code: RecommendationCode::UseMarginalsInsteadOfFullProbabilities,
            summary: prob_summary.into(),
            evidence: format!(
                "Circuit has {n} qubits; full probabilities require {} while max_probability_qubits is {}.",
                resources.selected_route.output_allocation.size,
                limits.probability_qubits.value
            ),
            action: "Request per-qubit marginals (`marginals`) or sample shots (`shots` / `sample_counts`) instead of materializing all 2^n entries.".into(),
            tradeoff: Some(
                "Marginals return single-qubit (P(0), P(1)) values rather than joint basis probabilities; shot sampling introduces statistical variance from finite shots.".into(),
            ),
        });
        recs.push(Recommendation {
            code: RecommendationCode::UseExpectationDirectly,
            summary: "Direct observable evaluation avoids allocating a 2^n state or probability array.".into(),
            evidence: format!(
                "Dense statevector storage for {n} qubits is {}; Pauli expectation routes can use stabilizer, sparse, tensor-network, or Pauli engines directly.",
                resources.reference.complex_statevector.size
            ),
            action: "Use `expectation_values` or `observable_expectation` when only observable expectation values are needed.".into(),
            tradeoff: Some(
                "Returns expectation values for the supplied Pauli observables instead of the full output distribution or statevector.".into(),
            ),
        });
    }

    // 2. Clifford circuit efficiency or explicit override away from stabilizer.
    if structure.is_clifford_only && structure.has_entangling_gates && !structure.has_initial_state
    {
        if matches!(
            plan.backend,
            ResolvedBackend::Stabilizer
                | ResolvedBackend::FactoredStabilizer
                | ResolvedBackend::CompiledStabilizer
        ) {
            recs.push(Recommendation {
                code: RecommendationCode::StabilizerExplainsCliffordEfficiency,
                summary: "All operations preserve the stabilizer representation; dense statevector allocation is unnecessary.".into(),
                evidence: format!(
                    "{} Clifford gate(s) on {n} qubits fit in a {} tableau instead of a {} dense statevector.",
                    structure.clifford_gate_count,
                    resources.reference.stabilizer_tableau.size,
                    resources.reference.complex_statevector.size
                ),
                action: "Keep automatic routing or explicit Stabilizer execution for polynomial O(n^2) memory scaling.".into(),
                tradeoff: None,
            });
        } else if !kind.is_auto() && !structure.has_noise {
            recs.push(Recommendation {
                code: RecommendationCode::UseAutoOrStabilizerForClifford,
                summary: "This Clifford circuit can be simulated with a stabilizer tableau instead of a dense representation.".into(),
                evidence: format!(
                    "All {} gate(s) are Clifford; stabilizer storage is {} compared to {} for a dense statevector.",
                    structure.clifford_gate_count,
                    resources.reference.stabilizer_tableau.size,
                    resources.reference.complex_statevector.size
                ),
                action: "Select `BackendKind::Auto` or `BackendKind::Stabilizer`.".into(),
                tradeoff: Some(
                    "Stabilizer execution preserves exact measurement statistics and Pauli expectations, though wide registers omit dense 2^n probability arrays.".into(),
                ),
            });
        }
    }

    // 3. Non-Clifford gates preventing stabilizer execution.
    if !structure.is_clifford_only && n > limits.statevector_qubits.value.saturating_sub(4) {
        let t_note = match structure.lowered_t_count {
            Some(t) if t > 0 => format!(
                "{} non-Clifford gate(s) ({t} lowered T gate(s); circuit is Clifford+T).",
                structure.non_clifford_gate_count
            ),
            _ => format!(
                "{} non-Clifford gate(s) ({} T, {} Tdg) prevent stabilizer tableau execution.",
                structure.non_clifford_gate_count, structure.t_gate_count, structure.tdg_gate_count
            ),
        };
        let action = if structure.is_clifford_plus_t
            && structure.lowered_t_count.is_some_and(|t| t > 0 && t <= 40)
        {
            "For Clifford+T circuits with modest T count, consider `StabilizerRank`, `Camps`, or ZX phase teleportation (`Circuit::zx_phase_teleport`) before simulation.".into()
        } else {
            "Review non-Clifford gates if stabilizer simulation is intended, or use an approximate backend (MPS, CAMPS, or Pauli propagation) for wide circuits.".into()
        };
        recs.push(Recommendation {
            code: RecommendationCode::NonCliffordBlocksStabilizer,
            summary: "Non-Clifford operations prevent exact stabilizer tableau execution.".into(),
            evidence: t_note,
            action,
            tradeoff: Some(
                "Approximate tensor or Pauli routes trade exactness for polynomial memory; ZX phase teleportation preserves the unitary up to global phase.".into(),
            ),
        });
    }

    // 4. Independent component reduction vs classical coupling blockers.
    if structure.independent_component_count > 1 && structure.independent_largest_component < n {
        recs.push(Recommendation {
            code: RecommendationCode::IndependentComponentsReduceMemory,
            summary: "Independent qubit components reduce the largest required state dimension.".into(),
            evidence: format!(
                "{} independent component(s) with largest block {} qubits (total {} qubits); largest block statevector is {} vs {} jointly.",
                structure.independent_component_count,
                structure.independent_largest_component,
                n,
                super::resources::ByteSize::scaled_pow2(16, structure.independent_largest_component as u64),
                resources.reference.complex_statevector.size
            ),
            action: "Use `BackendKind::Auto` or `BackendKind::Factored` to keep disjoint blocks factored.".into(),
            tradeoff: None,
        });
    } else if structure.interaction_component_count > structure.independent_component_count
        && (structure
            .independence_blockers
            .contains(&IndependenceBlocker::ClassicalFeedbackCoupling)
            || structure
                .independence_blockers
                .contains(&IndependenceBlocker::SharedClassicalBitWriter))
    {
        recs.push(Recommendation {
            code: RecommendationCode::ClassicalDependenciesLimitDecomposition,
            summary: "Classical dependencies couple statically disconnected quantum components.".into(),
            evidence: format!(
                "Quantum gate graph has {} component(s) (largest {} qubits), but classical feedback or shared measurement bits merge them into {} independent component(s) (largest {} qubits).",
                structure.interaction_component_count,
                structure.interaction_largest_component,
                structure.independent_component_count,
                structure.independent_largest_component
            ),
            action: "Assign distinct classical bits to unrelated measurements when overwrite sharing is unintended; note that true classical feed-forward requires joint execution.".into(),
            tradeoff: Some(
                "Changing classical bit targets alters the output classical register layout and should only be done when classical bit reuse was incidental.".into(),
            ),
        });
    }

    // 5. Non-nearest-neighbor interactions affecting MPS suitability.
    if structure.max_interaction_distance > 1
        && (matches!(
            plan.backend,
            ResolvedBackend::Mps | ResolvedBackend::Mpo | ResolvedBackend::Camps
        ) || n > limits.statevector_qubits.value)
    {
        let reorder_note = if structure.is_1d_reorderable {
            "A 1D nearest-neighbor qubit permutation exists (`recover_1d_order` succeeded)."
        } else {
            "No 1D nearest-neighbor qubit ordering exists; long-range gates require SWAP routing and can grow intermediate bonds."
        };
        recs.push(Recommendation {
            code: RecommendationCode::NonNearestNeighborAffectsMps,
            summary: "Non-nearest-neighbor interactions increase MPS entanglement and SWAP routing cost.".into(),
            evidence: format!(
                "Maximum two- or multi-qubit interaction distance is {} (max gate width {}). {reorder_note}",
                structure.max_interaction_distance, structure.max_gate_width
            ),
            action: "Order interacting qubits adjacently when mapping to a 1D chain, or evaluate `TensorNetwork` / `TensorNetworkBp` for sparse non-1D graphs.".into(),
            tradeoff: Some(
                "Graph-native `TensorNetworkBp` is approximate on loopy graphs; reordering qubits changes qubit indices in outputs unless mapped back.".into(),
            ),
        });
    }

    // 6. Sparse support growth uncertainty.
    if plan.backend == ResolvedBackend::Sparse && resources.selected_route.runtime_dependent {
        let bound_text = match structure.log2_support_bound {
            Some(b) => format!(
                "Structural branching upper bound is 2^{b} basis states; sparse entry cap is 2^{} entries.",
                limits.sparse_qubits.value
            ),
            None => format!(
                "No |0...0> structural branching bound applies; sparse entry cap is 2^{} entries.",
                limits.sparse_qubits.value
            ),
        };
        recs.push(Recommendation {
            code: RecommendationCode::SparseSupportGrowthUncertain,
            summary: "Sparse memory usage depends on runtime interference and cannot be tightly bounded statically.".into(),
            evidence: bound_text,
            action: "Monitor support growth or raise `Limits::max_sparse_qubits` if active amplitudes exceed the configured cap.".into(),
            tradeoff: None,
        });
    }

    // 7. Density matrix exceeds limit & noisy trajectory alternative.
    let dm_limit_hit = matches!(
        &plan.would_fail,
        Some(PrismError::ResourceLimit(lim)) if lim.knob == Some(LimitKnob::DensityMatrixQubits)
    );
    let dm_too_wide = (kind.is_density_matrix() || plan.backend == ResolvedBackend::DensityMatrix)
        && n > limits.density_matrix_qubits.value;

    if dm_limit_hit || dm_too_wide {
        recs.push(Recommendation {
            code: RecommendationCode::DensityMatrixExceedsMemoryLimit,
            summary: "Density matrix storage exceeds the configured density-matrix qubit cap.".into(),
            evidence: format!(
                "A {n}-qubit density matrix requires {} (4^{n} complex entries), exceeding max_density_matrix_qubits = {}.",
                resources.reference.density_matrix.size,
                limits.density_matrix_qubits.value
            ),
            action: "Reduce circuit width, switch to noisy trajectory sampling (`shots` / `sample_counts` / `expectation_values_sampled`), or evaluate bounded `Mpo` / `PauliPath` for noisy observables.".into(),
            tradeoff: Some(
                "Trajectory sampling replaces exact density-matrix probabilities with Monte Carlo estimates whose error scales as O(1/sqrt(shots)); MPO and truncated PauliPath are approximate.".into(),
            ),
        });
    } else if structure.has_noise
        && matches!(
            query,
            Query::Run | Query::Marginals | Query::Expectation(_) | Query::Observable(_)
        )
        && matches!(
            &plan.would_fail,
            Some(PrismError::IncompatibleBackend { .. })
        )
    {
        recs.push(Recommendation {
            code: RecommendationCode::ConsiderNoisyTrajectories,
            summary: "Exact noisy evaluation requires a density-matrix or compatible mixed-state route.".into(),
            evidence: format!(
                "Attached noise model on {:?} cannot be evaluated through the exact pure-state route for this query.",
                plan.backend
            ),
            action: "Use `shots` / `sample_counts` or `expectation_values_sampled` for Monte Carlo trajectories, or select `BackendKind::DensityMatrix` (within max_density_matrix_qubits) or `BackendKind::Mpo`.".into(),
            tradeoff: Some(
                "Trajectory execution changes semantics from exact mixed-state expectation to statistical sampling over Kraus/Pauli branches.".into(),
            ),
        });
    }

    // 8. Resource limit knob advice.
    if let Some(PrismError::ResourceLimit(lim)) = &plan.would_fail
        && let Some(knob) = lim.knob
    {
        let fits_budget = resources.limits.memory_budget_bytes.is_some_and(|budget| {
            let needed = match knob {
                LimitKnob::StatevectorQubits => resources.reference.complex_statevector.size,
                LimitKnob::DensityMatrixQubits => resources.reference.density_matrix.size,
                LimitKnob::ProbabilityQubits => {
                    super::resources::ByteSize::scaled_pow2(8, n as u64)
                }
                LimitKnob::ExportQubits => resources.reference.complex_statevector.size,
                _ => super::resources::ByteSize::Unknown,
            };
            needed.exceeds_bytes(budget) == Some(false)
        });
        let budget_note = match resources.limits.memory_budget_bytes {
            Some(b) if fits_budget => format!(
                "The required allocation fits within the detected/configured budget ({}), so raising `Limits::{}` will resolve this cap.",
                format_exact_bytes(u128::from(b)),
                knob.name()
            ),
            Some(b) => format!(
                "Raising `Limits::{}` overrides the cap, but the required allocation may exceed the current memory budget ({}).",
                knob.name(),
                format_exact_bytes(u128::from(b))
            ),
            None => format!(
                "Raising `Limits::{}` overrides the cap; verify physical host memory can hold the allocation.",
                knob.name()
            ),
        };
        recs.push(Recommendation {
            code: RecommendationCode::IncreaseResourceLimit,
            summary: format!(
                "Request exceeds `Limits::{}` ({} required vs cap {}).",
                knob.name(),
                lim.required,
                lim.limit
            ),
            evidence: budget_note,
            action: format!(
                "Configure `Limits::new().{}({})` on `simulate(&circuit).limits(...)` if host memory permits, or choose a query or backend that uses less memory.",
                knob.name(),
                lim.required
            ),
            tradeoff: Some(
                "Raising a memory cap past physical RAM risks OS out-of-memory termination.".into(),
            ),
        });
    }

    // 9. Exactness constraint rejected an approximate route.
    if feasibility
        .reasons
        .iter()
        .any(|r| r.code == FeasibilityReasonCode::ExactnessConstraintViolated)
    {
        recs.push(Recommendation {
            code: RecommendationCode::RelaxExactnessRequirement,
            summary: "Exactness constraint rejected the selected approximate or sampled route.".into(),
            evidence: format!(
                "`require_exact()` declined {:?} because its planned exactness is {:?}.",
                plan.backend, plan.exactness
            ),
            action: "Remove `require_exact()` if bounded approximation is acceptable, or raise memory limits / select a distributed exact backend if exact simulation is mandatory.".into(),
            tradeoff: Some(
                "Removing `require_exact()` permits truncation or sampling approximation; check `RunMetadata::exactness` and `fidelity_lower_bound()` on the result.".into(),
            ),
        });
    }

    // 10. GPU availability / suitability.
    let gpu_reason = feasibility.reasons.iter().find(|r| {
        matches!(
            r.code,
            FeasibilityReasonCode::InsufficientDeviceMemory
                | FeasibilityReasonCode::DeviceMemoryUnavailable
                | FeasibilityReasonCode::RuntimeDeviceFallback
        )
    });
    if let Some(reason) = gpu_reason {
        recs.push(Recommendation {
            code: RecommendationCode::GpuUnavailableOrUnsuitable,
            summary: "GPU execution is unavailable, constrained by VRAM, or subject to host fallback.".into(),
            evidence: reason.message.clone(),
            action: "Use a CPU backend (`BackendKind::Auto`), reduce circuit width, or attach a CUDA device with sufficient free VRAM.".into(),
            tradeoff: None,
        });
    } else {
        #[cfg(feature = "gpu")]
        if matches!(
            kind,
            BackendKind::StatevectorGpu { .. }
                | BackendKind::StabilizerGpu { .. }
                | BackendKind::AutoGpu { .. }
        ) && plan.placement == Placement::Host
        {
            recs.push(Recommendation {
                code: RecommendationCode::GpuUnavailableOrUnsuitable,
                summary: "GPU backend was requested, but this circuit resolved to host CPU execution.".into(),
                evidence: format!(
                    "{:?} at {n} qubits did not clear the GPU qubit crossover or free VRAM gate.",
                    plan.backend
                ),
                action: "Keep host CPU execution for this circuit width, or inspect `PRISM_GPU_MIN_QUBITS` / available device VRAM.".into(),
                tradeoff: None,
            });
        }
    }

    // 11. Real statevector option when user forced complex Statevector on a real circuit near cap.
    if matches!(kind, BackendKind::Statevector)
        && structure.is_real_eligible
        && structure.has_entangling_gates
        && !structure.is_clifford_only
        && n >= limits.statevector_qubits.value.saturating_sub(1)
    {
        recs.push(Recommendation {
            code: RecommendationCode::ConsiderRealStatevector,
            summary: "All circuit operations are structurally real and can use half the statevector memory.".into(),
            evidence: format!(
                "Real f64 statevector requires {} versus {} for complex128.",
                resources.reference.real_statevector.size,
                resources.reference.complex_statevector.size
            ),
            action: "Use `BackendKind::Auto` so PRISM-Q can select `RealStatevector` when eligible.".into(),
            tradeoff: None,
        });
    }

    recs
}
