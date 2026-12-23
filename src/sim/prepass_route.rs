//! Routing integration for exact causal cone compaction, cone clustering,
//! and trailing Heisenberg peeling, shared by execution and [`Simulate::plan`].

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::circuit::prepass::cone::{
    ClusteredExpectationPlan, CompactedExpectation, CompactedRdm, compact_expectation_query,
    compact_rdm_query, marginal_z_observables, plan_clustered_expectations,
};
use crate::circuit::prepass::{
    MIN_NOISY_PREPASS_QUBITS, MIN_PREPASS_QUBITS, circuit_supports_compaction,
    noise_supports_compaction,
};
use crate::pauli::PauliTerm;

use super::*;

pub(super) enum PrepassExpectation {
    Single(CompactedExpectation),
    Clustered(ClusteredExpectationPlan),
}

fn kind_supports_single_compaction(kind: &BackendKind, has_noise: bool) -> bool {
    if has_noise {
        matches!(kind, BackendKind::DensityMatrix)
    } else {
        kind.is_auto() || matches!(kind, BackendKind::Statevector | BackendKind::DensityMatrix)
    }
}

fn kind_supports_clustering(kind: &BackendKind, has_noise: bool) -> bool {
    if has_noise {
        matches!(kind, BackendKind::DensityMatrix)
    } else {
        kind.is_auto()
    }
}

fn prepass_base_eligible(req: RouteRequest<'_>) -> bool {
    let has_noise = req.noise_model.is_some();
    if req.initial_state.is_some()
        || req.circuit.save_count() > 0
        || !circuit_supports_compaction(req.circuit)
        || req.noise_model.is_some_and(|nm| {
            nm.validate_for(req.circuit).is_err()
                || reject_readout_at(req.circuit, nm, "").is_err()
                || !noise_supports_compaction(nm)
        })
    {
        return false;
    }
    // Preserve exact Reset rejection on backends that do not evolve resets as channels.
    if req.circuit.has_resets() && !evolves_resets_as_channels(req.kind, req.circuit) {
        return false;
    }
    // Skip O(n) product states and O(n^2) Clifford circuits.
    if !has_noise && (!req.circuit.has_entangling_gates() || req.circuit.is_clifford_only()) {
        return false;
    }
    // Preserve Clifford+T register / SPD routes under Auto.
    if !has_noise && req.kind.is_auto() && auto_clifford_t_count(req.circuit).is_some() {
        return false;
    }
    // Enforce the width floor on circuits below the density matrix cap.
    let min_q = if has_noise || matches!(req.kind, BackendKind::DensityMatrix) {
        MIN_NOISY_PREPASS_QUBITS
    } else {
        MIN_PREPASS_QUBITS
    };
    let over_dm_cap = matches!(req.kind, BackendKind::DensityMatrix)
        && req.circuit.num_qubits > req.limits.density_matrix_qubits.value;
    req.circuit.num_qubits >= min_q || over_dm_cap
}

/// True when prepass compaction should run ahead of backend dispatch (noisy mixtures
/// and explicit dense backends). Under `Auto`, dispatch runs first so specialized exact
/// engines (`ProductState`, `Stabilizer`, `CliffordRegister`, `HypergraphC3`,
/// `OrbitQuotient`, `Subspace`, `Sparse`, `Factored`, `TensorNetwork`, and exact 1D MPS)
/// keep their native routes, and the prepass activates whenever dispatch lands on dense
/// `Statevector`/`RealStatevector` or approximate `Mps`.
pub(super) fn should_run_prepass_upfront(req: RouteRequest<'_>) -> bool {
    req.noise_model.is_some() || !req.kind.is_auto()
}

fn mps_is_provably_exact(req: RouteRequest<'_>) -> bool {
    let mps_cap = fingerprint::AUTO_EXACT_MPS_MAX_BOND.min(req.limits.auto_mps_bond_dim.value);
    fingerprint::CircuitFingerprint::analyze(req.circuit, mps_cap)
        .exact_1d_mps_bond
        .is_some()
}

pub(super) enum PrepassMode {
    Unrestricted,
    ExactMps { mps_cost: f64 },
}

pub(super) fn prepass_mode_for_expectation_decision(
    decision: &ExpectationDecision,
    req: RouteRequest<'_>,
) -> Option<PrepassMode> {
    match decision {
        ExpectationDecision::GroupedStatevector
        | ExpectationDecision::Standard(
            ExpectationRoute::Statevector
            | ExpectationRoute::Common(CommonObservableRoute::Native(
                BackendPlan::Statevector { .. } | BackendPlan::RealStatevector { .. },
            )),
        ) => Some(PrepassMode::Unrestricted),
        ExpectationDecision::Standard(ExpectationRoute::Common(CommonObservableRoute::Native(
            BackendPlan::Mps { max_bond_dim, .. },
        ))) => {
            if decision.exactness(req).1 != PlannedExactness::Exact && !mps_is_provably_exact(req) {
                Some(PrepassMode::Unrestricted)
            } else {
                let eff_bond = (*max_bond_dim).min(req.limits.auto_mps_bond_dim.value);
                let (mps_cost, _) = mps_apply_cost(req.circuit, eff_bond);
                Some(PrepassMode::ExactMps { mps_cost })
            }
        }
        _ => None,
    }
}

fn compacted_sv_mps_cost(comp: &CompactedExpectation) -> f64 {
    let Some((ref circuit, _)) = comp.subcircuit else {
        return 0.0;
    };
    if !circuit.has_entangling_gates() {
        return circuit.instructions.len() as f64;
    }
    thresholds::CAUSAL_CONE_CLUSTER_MPS_OVERHEAD
        + (dispatch::statevector_work(circuit.instructions.len(), circuit.num_qubits) as f64)
            / thresholds::CAUSAL_CONE_SV_AMPLITUDES_PER_MPS_UNIT
}

/// Density matrix entry updates of a compacted noisy cone, in units of the Pauli transfer
/// engine's entry update.
fn mixture_work(comp: &CompactedExpectation) -> usize {
    let Some((ref circuit, _)) = comp.subcircuit else {
        return 0;
    };
    let entry_cost = if comp.active_qubits < thresholds::MIN_PTM_CPU_QUBITS {
        thresholds::DENSE_MIXTURE_ENTRY_COST
    } else {
        1
    };
    dispatch::statevector_work(circuit.instructions.len(), 2 * comp.active_qubits)
        .saturating_mul(entry_cost)
}

/// Split a merged noisy cone into narrower clusters when their summed [`mixture_work`]
/// undercuts it. Planning reads the merged cone rather than the full circuit, so a request
/// that stays merged pays for one cone scan per observable at most.
fn split_mixture_cone(merged: &CompactedExpectation) -> Option<ClusteredExpectationPlan> {
    let (circuit, noise) = merged.subcircuit.as_ref()?;
    let merged_work = mixture_work(merged);
    let planning_work = thresholds::MIXTURE_SPLIT_PLANNING_ENTRIES
        .saturating_mul(circuit.instructions.len())
        .saturating_mul(merged.observables.len());
    if merged.observables.len() < 2 || merged_work < planning_work {
        return None;
    }
    let observables: Vec<Vec<PauliTerm>> = merged
        .observables
        .iter()
        .map(|(_, terms)| terms.clone())
        .collect();
    let mut split = plan_clustered_expectations(
        circuit,
        noise.as_ref(),
        &observables,
        merged.active_qubits - 1,
        0,
        true,
    )?;
    let split_work = split
        .clusters
        .iter()
        .map(|cluster| mixture_work(&cluster.compacted))
        .fold(0, usize::saturating_add);
    if split_work >= merged_work {
        return None;
    }
    for cluster in &mut split.clusters {
        for (&member, (scale, _)) in cluster
            .member_indices
            .iter()
            .zip(&mut cluster.compacted.observables)
        {
            *scale *= merged.observables[member].0;
        }
    }
    Some(split)
}

pub(super) fn is_prepass_target_marginal_decision(
    decision: &MarginalDecision,
    req: RouteRequest<'_>,
) -> bool {
    match decision {
        MarginalDecision::Standard(MarginalRoute::Common(CommonObservableRoute::Native(
            BackendPlan::Statevector { .. } | BackendPlan::RealStatevector { .. },
        ))) => true,
        MarginalDecision::Standard(MarginalRoute::Common(CommonObservableRoute::Native(
            BackendPlan::Mps { .. },
        ))) => decision.exactness(req).1 != PlannedExactness::Exact && !mps_is_provably_exact(req),
        MarginalDecision::Standard(MarginalRoute::Probabilities) => matches!(
            resolve(req.kind, req.circuit, false, req.limits),
            dispatch::ExecutionPlan::Backend(
                BackendPlan::Statevector { .. } | BackendPlan::RealStatevector { .. }
            )
        ),
        _ => false,
    }
}

pub(super) fn is_prepass_target_diagnostic_decision(
    decision: &DiagnosticDecision,
    req: RouteRequest<'_>,
) -> bool {
    match decision {
        DiagnosticDecision::Backend(
            BackendPlan::Statevector { .. } | BackendPlan::RealStatevector { .. },
            _,
        ) => true,
        DiagnosticDecision::Backend(BackendPlan::Mps { .. }, _) => {
            decision.exactness(req).1 != PlannedExactness::Exact && !mps_is_provably_exact(req)
        }
        _ => false,
    }
}

/// True when a noiseless single cone compacted circuit under `Auto` or `AutoGpu` sits
/// below both the CPU and GPU real crossovers and within the dense statevector cap.
pub(super) fn compacted_uses_direct_statevector(comp_req: RouteRequest<'_>) -> bool {
    let comp_qubits = comp_req.circuit.num_qubits;
    if comp_req.noise_model.is_some()
        || !comp_req.kind.is_auto()
        || comp_qubits > comp_req.limits.statevector_qubits.value
    {
        return false;
    }
    let real_floor = match comp_req.kind {
        #[cfg(feature = "gpu")]
        BackendKind::AutoGpu { .. } => {
            specialized::MIN_BELOW_CAP_CPU_REAL_QUBITS.min(crate::gpu::real_min_qubits())
        }
        _ => specialized::MIN_BELOW_CAP_CPU_REAL_QUBITS,
    };
    comp_qubits < real_floor
}

/// Attempt single cone compaction (`1B + 1A`) or cone clustering for an
/// expectation or weighted observable query.
pub(super) fn try_prepass_expectations(
    req: RouteRequest<'_>,
    observables: &[Vec<PauliTerm>],
    preserve_grouped_variance: bool,
) -> Option<PrepassExpectation> {
    try_prepass_expectations_for_mode(
        req,
        observables,
        preserve_grouped_variance,
        PrepassMode::Unrestricted,
    )
}

pub(super) fn try_prepass_expectations_for_mode(
    req: RouteRequest<'_>,
    observables: &[Vec<PauliTerm>],
    preserve_grouped_variance: bool,
    mode: PrepassMode,
) -> Option<PrepassExpectation> {
    let has_noise = req.noise_model.is_some();
    if !kind_supports_single_compaction(req.kind, has_noise) || !prepass_base_eligible(req) {
        return None;
    }
    let sv_cap = req.limits.statevector_qubits.value;
    let dm_cap = req.limits.density_matrix_qubits.value;
    let n = req.circuit.num_qubits;

    let exact_mps_cost = match mode {
        PrepassMode::Unrestricted => None,
        PrepassMode::ExactMps { mps_cost } => Some(mps_cost),
    };
    let preserve_grouped = preserve_grouped_variance && exact_mps_cost.is_none();

    // Preserving QWC grouped variance below the statevector cap forbids Clifford letter
    // rewrites on Hamiltonians with multiple terms, while qubit compaction preserves QWC.
    let allow_peel = !(preserve_grouped && !has_noise && n <= sv_cap && observables.len() > 1);

    let single = compact_expectation_query(req.circuit, req.noise_model, observables, allow_peel);
    if let Some(ref comp) = single {
        if let Some(mps_cost) = exact_mps_cost {
            let max_sv = thresholds::CAUSAL_CONE_MAX_SV_QUBITS.min(sv_cap);
            if comp.active_qubits < n
                && comp.active_qubits <= max_sv
                && compacted_sv_mps_cost(comp) < mps_cost
            {
                return single.map(PrepassExpectation::Single);
            }
        } else {
            let fits_exact = if has_noise {
                comp.active_qubits <= dm_cap
            } else {
                comp.active_qubits <= sv_cap
            };
            if comp.active_qubits < n && fits_exact {
                if has_noise && let Some(split) = split_mixture_cone(comp) {
                    return Some(PrepassExpectation::Clustered(split));
                }
                return single.map(PrepassExpectation::Single);
            }
        }
    }

    if kind_supports_clustering(req.kind, has_noise)
        && !(preserve_grouped && !has_noise && n <= sv_cap)
    {
        let (k_cluster_cap, full_exact_cap) = if has_noise {
            (dm_cap.min(10), dm_cap)
        } else if exact_mps_cost.is_some() {
            (thresholds::CAUSAL_CONE_MAX_SV_QUBITS.min(sv_cap), sv_cap)
        } else if n <= sv_cap {
            (16.min(sv_cap), sv_cap)
        } else {
            (20.min(sv_cap), sv_cap)
        };

        if let Some(clustered) = plan_clustered_expectations(
            req.circuit,
            req.noise_model,
            observables,
            k_cluster_cap,
            full_exact_cap,
            true,
        ) {
            if let Some(mps_cost) = exact_mps_cost {
                let max_cluster_qubits = clustered
                    .clusters
                    .iter()
                    .map(|cl| cl.compacted.active_qubits)
                    .max()
                    .unwrap_or(0);
                let clustered_cost: f64 = clustered
                    .clusters
                    .iter()
                    .map(|cl| compacted_sv_mps_cost(&cl.compacted))
                    .sum();
                if max_cluster_qubits <= thresholds::CAUSAL_CONE_MAX_SV_QUBITS
                    && clustered_cost < mps_cost
                {
                    return Some(PrepassExpectation::Clustered(clustered));
                }
            } else {
                return Some(PrepassExpectation::Clustered(clustered));
            }
        }
    }

    if let Some(mps_cost) = exact_mps_cost {
        let max_sv = thresholds::CAUSAL_CONE_MAX_SV_QUBITS.min(sv_cap);
        return single
            .filter(|comp| comp.active_qubits <= max_sv && compacted_sv_mps_cost(comp) < mps_cost)
            .map(PrepassExpectation::Single);
    }

    single.map(PrepassExpectation::Single)
}

/// Attempt cone clustering for `Simulate::marginals` (`Z_0 .. Z_{n-1}`).
pub(super) fn try_prepass_marginals(req: RouteRequest<'_>) -> Option<ClusteredExpectationPlan> {
    let has_noise = req.noise_model.is_some();
    if !kind_supports_clustering(req.kind, has_noise) || !prepass_base_eligible(req) {
        return None;
    }
    let n = req.circuit.num_qubits;
    let sv_cap = req.limits.statevector_qubits.value;
    let dm_cap = req.limits.density_matrix_qubits.value;
    let (k_cluster_cap, full_exact_cap) = if has_noise {
        (dm_cap.min(10), dm_cap)
    } else if n <= sv_cap {
        (16.min(sv_cap), sv_cap)
    } else {
        (20.min(sv_cap), sv_cap)
    };
    let z_obs = marginal_z_observables(n);
    plan_clustered_expectations(
        req.circuit,
        req.noise_model,
        &z_obs,
        k_cluster_cap,
        full_exact_cap,
        true,
    )
}

/// Attempt causal cone compaction (`1A`) for `Simulate::reduced_density_matrix`.
pub(super) fn try_prepass_rdm(req: RouteRequest<'_>, qubits: &[usize]) -> Option<CompactedRdm> {
    let has_noise = req.noise_model.is_some();
    if !kind_supports_single_compaction(req.kind, has_noise) || !prepass_base_eligible(req) {
        return None;
    }
    compact_rdm_query(req.circuit, req.noise_model, qubits)
}

/// Metadata and values when every observable collapsed to a constant identity term (`k == 0`).
pub(super) fn constant_expectation_result(
    kind: &BackendKind,
    is_noisy: bool,
    observables: &[(f64, Vec<PauliTerm>)],
) -> ExpectationResult {
    let values = observables
        .iter()
        .map(|(scale, terms)| if terms.is_empty() { *scale } else { 0.0 })
        .collect();
    let backend = constant_resolved_backend(kind, is_noisy);
    let rule = if kind.is_auto() {
        RouteRule::Default
    } else if is_noisy {
        RouteRule::ExactMixture
    } else {
        RouteRule::ExplicitBackend
    };
    analytic_expectations(values, RunMetadata::exact(backend).with_reason(rule))
}

pub(super) fn constant_expectation_plan(kind: &BackendKind, is_noisy: bool) -> Plan {
    let backend = constant_resolved_backend(kind, is_noisy);
    let rule = if kind.is_auto() {
        RouteRule::Default
    } else if is_noisy {
        RouteRule::ExactMixture
    } else {
        RouteRule::ExplicitBackend
    };
    Plan::new(backend, rule)
}

fn constant_resolved_backend(kind: &BackendKind, is_noisy: bool) -> ResolvedBackend {
    if is_noisy || matches!(kind, BackendKind::DensityMatrix) {
        ResolvedBackend::DensityMatrix
    } else {
        match kind {
            BackendKind::Statevector => ResolvedBackend::Statevector,
            BackendKind::Mps { .. } => ResolvedBackend::Mps,
            BackendKind::Mpo { .. } => ResolvedBackend::Mpo,
            _ => ResolvedBackend::ProductState,
        }
    }
}

pub(super) fn scale_expectation_values(
    result: &mut ExpectationResult,
    observables: &[(f64, Vec<PauliTerm>)],
) {
    for (val, (scale, _)) in result.values.iter_mut().zip(observables) {
        *val *= *scale;
    }
}

/// Build the [`Plan`] for a clustered exact expectation or marginal query.
pub(super) fn clustered_plan(
    kind: &BackendKind,
    _clustered: &ClusteredExpectationPlan,
    is_noisy: bool,
) -> Plan {
    let (backend, rule) = if is_noisy {
        (ResolvedBackend::DensityMatrix, RouteRule::ExactMixture)
    } else if kind.is_auto() {
        (ResolvedBackend::Statevector, RouteRule::Default)
    } else {
        (ResolvedBackend::Statevector, RouteRule::ExplicitBackend)
    };
    Plan::new(backend, rule)
}

/// Evaluate one compacted cluster directly on the exact dense engine (statevector or
/// density matrix) without reentering prepass dispatch.
fn eval_single_cluster(
    kind: &BackendKind,
    comp: &CompactedExpectation,
    is_noisy: bool,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Vec<f64>> {
    let Some((ref circuit, ref noise)) = comp.subcircuit else {
        return Ok(comp
            .observables
            .iter()
            .map(|(s, ts)| if ts.is_empty() { *s } else { 0.0 })
            .collect());
    };

    let raw_obs: Vec<Vec<PauliTerm>> = comp.observables.iter().map(|(_, ts)| ts.clone()).collect();
    let mut values = if is_noisy || circuit.has_resets() {
        noise::dm_expectation_values(kind, circuit, &raw_obs, noise.as_ref(), None, seed, limits)?
    } else if !circuit.has_entangling_gates() {
        let mut backend = crate::backend::product::ProductStateBackend::new(seed);
        execute(&mut backend, circuit, &SimOptions::classical_only())?;
        backend.pauli_expectations(&raw_obs)?
    } else {
        expectation_values_statevector(&BackendKind::Statevector, circuit, &raw_obs, seed, limits)?
            .values
    };

    for (v, (scale, _)) in values.iter_mut().zip(&comp.observables) {
        *v *= *scale;
    }
    Ok(values)
}

/// Evaluate all independent compacted clusters, using Rayon across clusters when individual
/// clusters stay below the inner statevector parallel threshold. Noisy clusters past
/// [`thresholds::MAX_PARALLEL_MIXTURE_CLUSTER_QUBITS`] run one at a time, which holds one
/// density matrix at once.
pub(super) fn execute_clustered_expectations(
    kind: &BackendKind,
    clustered: &ClusteredExpectationPlan,
    total_observables: usize,
    is_noisy: bool,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    let eval_one = |cluster: &crate::circuit::prepass::cone::ExpectationCluster| {
        let vals = eval_single_cluster(kind, &cluster.compacted, is_noisy, seed, limits)?;
        Ok::<Vec<(usize, f64)>, PrismError>(
            cluster.member_indices.iter().copied().zip(vals).collect(),
        )
    };

    #[cfg(feature = "parallel")]
    let max_parallel_width = if is_noisy {
        thresholds::MAX_PARALLEL_MIXTURE_CLUSTER_QUBITS
    } else {
        15
    };
    #[cfg(feature = "parallel")]
    let per_cluster: Vec<Vec<(usize, f64)>> =
        if clustered.clusters.len() >= 2 && clustered.max_cluster_width <= max_parallel_width {
            clustered
                .clusters
                .par_iter()
                .map(eval_one)
                .collect::<Result<Vec<_>>>()?
        } else {
            clustered
                .clusters
                .iter()
                .map(eval_one)
                .collect::<Result<Vec<_>>>()?
        };

    #[cfg(not(feature = "parallel"))]
    let per_cluster: Vec<Vec<(usize, f64)>> = clustered
        .clusters
        .iter()
        .map(eval_one)
        .collect::<Result<Vec<_>>>()?;

    let mut values = vec![0.0; total_observables];
    for pairs in per_cluster {
        for (idx, v) in pairs {
            values[idx] = v;
        }
    }

    let metadata = if is_noisy {
        exact_mixture_metadata(kind)
    } else {
        let rule = if kind.is_auto() {
            RouteRule::Default
        } else {
            RouteRule::ExplicitBackend
        };
        RunMetadata::exact(ResolvedBackend::Statevector).with_reason(rule)
    };
    Ok(analytic_expectations(values, metadata))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gates::Gate;

    fn dense_real_18q() -> Circuit {
        let n = 18;
        let mut c = Circuit::new(n, 0);
        for layer in 0..5 {
            for q in 0..n {
                c.add_gate(Gate::Ry(0.19 * (q + 1) as f64 + 0.27 * layer as f64), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
            for q in 0..n / 2 {
                c.add_gate(Gate::Cx, &[q, (q + 5 + layer) % n]);
            }
        }
        for q in 0..n {
            c.add_gate(Gate::Ry(0.11 * (q + 1) as f64), &[q]);
        }
        c
    }

    fn neighbouring_zz(first: usize, count: usize) -> Vec<Vec<PauliTerm>> {
        (first..first + count)
            .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .collect()
    }

    fn mixture_prepass(
        circuit: &Circuit,
        noise: &NoiseModel,
        observables: &[Vec<PauliTerm>],
    ) -> PrepassExpectation {
        let limits = ResolvedLimits::resolve(Some(&Limits::new().max_density_matrix_qubits(14)));
        let req = RouteRequest {
            circuit,
            kind: &BackendKind::DensityMatrix,
            noise_model: Some(noise),
            shadow_noise: None,
            initial_state: None,
            limits: &limits,
            raw_limits: None,
        };
        try_prepass_expectations(req, observables, false).expect("noisy cone must compact")
    }

    #[test]
    fn noisy_neighbouring_observables_split_only_when_cheaper() {
        let c = crate::circuits::brickwork_circuit(16, 4, 0xDEAD_BEEF);
        let noise = NoiseModel::uniform_depolarizing(&c, 0.001);

        let wide = neighbouring_zz(4, 8);
        let merged = compact_expectation_query(&c, Some(&noise), &wide, true).unwrap();
        assert_eq!(merged.active_qubits, 14);
        let PrepassExpectation::Clustered(split) = mixture_prepass(&c, &noise, &wide) else {
            panic!("a 14 qubit merged cone must split into 8 qubit cones");
        };
        assert!(
            split
                .clusters
                .iter()
                .all(|cluster| cluster.compacted.active_qubits <= 8)
        );
        let split_work: usize = split
            .clusters
            .iter()
            .map(|cluster| mixture_work(&cluster.compacted))
            .sum();
        assert!(split_work < mixture_work(&merged));

        // One observable already spans the merged cone.
        let shared = neighbouring_zz(6, 2);
        let PrepassExpectation::Single(kept) = mixture_prepass(&c, &noise, &shared) else {
            panic!("observables sharing one cone must stay merged");
        };
        assert_eq!(kept.active_qubits, 8);

        // Cones of 7 and 3 qubits hold a quarter of the merged 8 qubit cone's entries, but
        // run on the dense engine.
        let mut ladder = Circuit::new(10, 0);
        for q in 0..8 {
            ladder.add_gate(Gate::Ry(0.3 + 0.1 * q as f64), &[q]);
        }
        for q in 1..6 {
            ladder.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for q in [6, 7] {
            ladder.add_gate(Gate::Ry(0.4), &[q]);
        }
        ladder.add_gate(Gate::Cx, &[6, 7]);
        ladder.add_gate(Gate::Ry(0.2), &[6]);
        ladder.add_gate(Gate::Ry(0.2), &[7]);
        ladder.add_gate(Gate::Cx, &[0, 1]);
        ladder.add_gate(Gate::Ry(0.5), &[0]);
        ladder.add_gate(Gate::Ry(0.5), &[1]);
        let ladder_noise = NoiseModel::uniform_depolarizing(&ladder, 0.01);
        let ends = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(7)]];
        let single = compact_expectation_query(&ladder, Some(&ladder_noise), &ends, true).unwrap();
        assert_eq!(single.active_qubits, 8);
        let (sub, sub_noise) = single.subcircuit.as_ref().unwrap();
        let sub_obs: Vec<_> = single.observables.iter().map(|(_, t)| t.clone()).collect();
        let forced =
            plan_clustered_expectations(sub, sub_noise.as_ref(), &sub_obs, 7, 0, true).unwrap();
        let widths: Vec<usize> = forced
            .clusters
            .iter()
            .map(|cluster| cluster.compacted.active_qubits)
            .collect();
        assert_eq!(widths, [7, 3]);
        assert!(matches!(
            mixture_prepass(&ladder, &ladder_noise, &ends),
            PrepassExpectation::Single(_)
        ));
    }

    #[test]
    fn split_noisy_cones_match_full_density_matrix() {
        let n = 11;
        let c = crate::circuits::brickwork_circuit(n, 2, 0xDEAD_BEEF);
        let mut observables = neighbouring_zz(0, 8);
        observables.push(vec![PauliTerm::x(4)]);
        for noise in [
            NoiseModel::uniform_depolarizing(&c, 0.02),
            NoiseModel::with_amplitude_damping(&c, 0.03),
        ] {
            assert!(matches!(
                mixture_prepass(&c, &noise, &observables),
                PrepassExpectation::Clustered(_)
            ));
            let got = simulate(&c)
                .backend(BackendKind::DensityMatrix)
                .noise(&noise)
                .seed(42)
                .expectation_values(&observables)
                .unwrap();
            let want = noise::dm_expectation_values(
                &BackendKind::DensityMatrix,
                &c,
                &observables,
                Some(&noise),
                None,
                42,
                &ResolvedLimits::process_default(),
            )
            .unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-13, "{g} vs {w}");
            }
        }
    }

    #[test]
    fn compacted_direct_statevector_respects_cpu_and_gpu_real_floors() {
        let limits = ResolvedLimits::resolve(Some(&Limits::new().max_statevector_qubits(28)));
        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(0), PauliTerm::z(17)],
            vec![PauliTerm::x(2), PauliTerm::z(5)],
            vec![PauliTerm::y(1), PauliTerm::y(4)],
        ];

        // 1. Trailing Clifford peeling shape: k == 18 == n, dropped_gates >= 15%.
        let mut peeled = dense_real_18q();
        for layer in 0..5 {
            for q in (layer % 2..17).step_by(2) {
                peeled.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        for q in 0..18 {
            peeled.add_gate(Gate::H, &[q]);
        }
        let comp_peel = compact_expectation_query(&peeled, None, &obs, true)
            .expect("trailing Clifford peeling must trigger on 18q full cone circuit");
        assert_eq!(comp_peel.active_qubits, 18);

        // 2. Connected 19q -> 18q qubit compaction shape with allow_peel = false
        // (matching multi term Query::Observable below sv_cap).
        let mut comp19 = Circuit::new(19, 0);
        for inst in &dense_real_18q().instructions {
            comp19.instructions.push(inst.clone());
        }
        comp19.add_gate(Gate::Cx, &[0, 18]);
        comp19.add_gate(Gate::Ry(0.3), &[18]);
        let comp_q = compact_expectation_query(&comp19, None, &obs, false)
            .expect("19q -> 18q compaction must trigger without peeling");
        assert_eq!(comp_q.active_qubits, 18);

        // Auto uses the CPU real floor (MIN_BELOW_CAP_CPU_REAL_QUBITS).
        let cpu_floor = specialized::MIN_BELOW_CAP_CPU_REAL_QUBITS;
        let c_below_cpu = Circuit::new(cpu_floor - 1, 0);
        let c_at_cpu = Circuit::new(cpu_floor, 0);
        let req_auto_below = RouteRequest {
            circuit: &c_below_cpu,
            kind: &BackendKind::Auto,
            noise_model: None,
            shadow_noise: None,
            initial_state: None,
            limits: &limits,
            raw_limits: None,
        };
        let req_auto_at = RouteRequest {
            circuit: &c_at_cpu,
            ..req_auto_below
        };
        assert!(compacted_uses_direct_statevector(req_auto_below));
        assert!(!compacted_uses_direct_statevector(req_auto_at));

        // Explicit kinds and noisy circuits never take the Auto direct shortcut.
        let req_explicit = RouteRequest {
            kind: &BackendKind::Statevector,
            ..req_auto_below
        };
        assert!(!compacted_uses_direct_statevector(req_explicit));
        let noise = NoiseModel::noiseless_for(&c_below_cpu);
        let req_noisy = RouteRequest {
            noise_model: Some(&noise),
            ..req_auto_below
        };
        assert!(!compacted_uses_direct_statevector(req_noisy));

        #[cfg(feature = "gpu")]
        {
            let ctx = crate::gpu::GpuContext::stub_for_tests();
            let auto_gpu = BackendKind::AutoGpu { context: ctx };
            let gpu_floor =
                specialized::MIN_BELOW_CAP_CPU_REAL_QUBITS.min(crate::gpu::real_min_qubits());
            let c_at_gpu = Circuit::new(gpu_floor, 0);
            let req_gpu_at = RouteRequest {
                circuit: &c_at_gpu,
                kind: &auto_gpu,
                noise_model: None,
                shadow_noise: None,
                initial_state: None,
                limits: &limits,
                raw_limits: None,
            };
            assert!(!compacted_uses_direct_statevector(req_gpu_at));
            if gpu_floor > 1 {
                let c_below_gpu = Circuit::new(gpu_floor - 1, 0);
                let req_gpu_below = RouteRequest {
                    circuit: &c_below_gpu,
                    ..req_gpu_at
                };
                assert!(compacted_uses_direct_statevector(req_gpu_below));
            }
        }
    }
}
