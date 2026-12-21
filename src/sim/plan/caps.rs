//! Pre-execution width caps, save checks, and memory estimates for [`Plan`].

use super::*;
use crate::sim::*;

pub(in crate::sim) fn check_probability_width(
    plan: &Plan,
    n: usize,
    limits: &ResolvedLimits,
    saving: bool,
) -> Result<()> {
    use crate::backend::{
        dense_probability_len, statevector_probability_len, tensor_probability_len,
    };
    match plan.backend {
        ResolvedBackend::Statevector => statevector_probability_len("statevector", n, limits),
        ResolvedBackend::RealStatevector => {
            statevector_probability_len("real_statevector", n, limits)
        }
        ResolvedBackend::DensityMatrix => statevector_probability_len("density_matrix", n, limits),
        ResolvedBackend::StabilizerRank => {
            statevector_probability_len("stabilizer_rank", n, limits)
        }
        ResolvedBackend::TensorNetwork => {
            tensor_probability_len("tensor_network", n, limits)?;
            crate::backend::dense_statevector_len("tensor_network", "contraction", n, limits)
        }
        ResolvedBackend::Distributed => dense_probability_len("distributed_statevector", n, limits),
        _ if saving => dense_probability_len(&format!("{:?}", plan.backend), n, limits),
        _ => return Ok(()),
    }
    .map(drop)
}

pub(in crate::sim) fn check_marginal_probability_width(
    plan: &Plan,
    n: usize,
    limits: &ResolvedLimits,
) -> Result<()> {
    check_probability_width(plan, n, limits, false)?;
    if matches!(
        plan.backend,
        ResolvedBackend::Decomposed
            | ResolvedBackend::Factored
            | ResolvedBackend::FactoredStabilizer
    ) {
        return Ok(());
    }
    crate::backend::dense_probability_len(&format!("{:?}", plan.backend), n, limits).map(drop)
}

pub(in crate::sim) fn check_run_saves(
    circuit: &Circuit,
    plan: &Plan,
    noisy: bool,
    limits: &ResolvedLimits,
) -> Result<()> {
    use ResolvedBackend::*;
    if noisy
        || matches!(
            plan.backend,
            StabilizerRank | FermionicGaussian | StochasticPauli | DeterministicPauli | PauliPath
        )
    {
        let terminal = if noisy {
            "a noisy run"
        } else {
            "a probability-only run"
        };
        return decline_saves(circuit, format_args!("{:?}", plan.backend), terminal);
    }
    let n = circuit.num_qubits;
    for (spec, label) in circuit.save_points() {
        let backend = format!("{:?}", plan.backend);
        let result = match spec {
            SaveSpec::StateVector if matches!(plan.backend, DensityMatrix | Mpo) => {
                Err(PrismError::BackendUnsupported {
                    backend,
                    operation: "statevector export".into(),
                })
            }
            SaveSpec::StateVector => {
                check_diagnostic_width(&backend, Diagnostic::StateVector, n, limits)
            }
            SaveSpec::DensityMatrix if n == 0 => {
                crate::backend::schmidt::validate_qubit_set(&[], n)
            }
            SaveSpec::DensityMatrix if plan.backend == Mps => {
                // Static plans cannot bound runtime entanglement, so `chi = 1`
                // is the lower bound on the contraction workspace.
                check_diagnostic_width(&backend, Diagnostic::ReducedDensityMatrix, n, limits)
                    .and_then(|()| crate::backend::mps::check_density_workspace(n, 1, limits))
            }
            SaveSpec::DensityMatrix => {
                check_diagnostic_width(&backend, Diagnostic::ReducedDensityMatrix, n, limits)
            }
            SaveSpec::Probabilities => check_probability_width(plan, n, limits, true),
        };
        result.map_err(|err| name_save_error(err, label))?;
    }
    Ok(())
}

pub(in crate::sim) fn estimate_buffers(
    plan: &Plan,
    circuit: &Circuit,
    query: Query<'_>,
    noisy: bool,
) -> MemoryEstimate {
    let unknown = MemoryEstimate {
        bytes: None,
        kind: MemoryEstimateKind::Unknown,
    };
    if noisy
        || plan.placement != Placement::Host
        || circuit.save_count() != 0
        || !plan.fallbacks.is_empty()
    {
        return unknown;
    }
    if !matches!(query, Query::Run | Query::StateVector) {
        return unknown;
    }
    let simple = circuit
        .instructions
        .iter()
        .all(|instruction| match instruction {
            Instruction::Gate { gate, .. } => matches!(
                gate,
                crate::gates::Gate::H
                    | crate::gates::Gate::X
                    | crate::gates::Gate::Y
                    | crate::gates::Gate::Z
                    | crate::gates::Gate::S
                    | crate::gates::Gate::Sdg
                    | crate::gates::Gate::T
                    | crate::gates::Gate::Tdg
                    | crate::gates::Gate::Rx(_)
                    | crate::gates::Gate::Ry(_)
                    | crate::gates::Gate::Rz(_)
                    | crate::gates::Gate::P(_)
                    | crate::gates::Gate::Cx
                    | crate::gates::Gate::Cz
                    | crate::gates::Gate::Swap
            ),
            Instruction::Barrier { .. } => true,
            _ => false,
        });
    if !simple {
        return unknown;
    }
    let Some(dim) = u32::try_from(circuit.num_qubits)
        .ok()
        .and_then(|n| 1u128.checked_shl(n))
    else {
        return unknown;
    };
    let classical = 2 * circuit.num_classical_bits as u128;
    let bytes = match plan.backend {
        ResolvedBackend::ProductState if matches!(query, Query::Run) => dim
            .checked_mul(8)
            .and_then(|output| output.checked_add(64 * circuit.num_qubits as u128 + classical)),
        ResolvedBackend::Statevector
            if circuit.num_qubits < crate::circuit::fusion::MIN_QUBITS_FOR_FUSION =>
        {
            dim.checked_mul(32)
                .and_then(|state_and_output| state_and_output.checked_add(classical))
        }
        _ => None,
    };
    match bytes {
        Some(bytes) => MemoryEstimate {
            bytes: Some(bytes),
            kind: MemoryEstimateKind::UpperBound,
        },
        None => unknown,
    }
}

pub(in crate::sim) fn check_diagnostic_plan_caps(
    p: &mut Plan,
    backend: &BackendPlan,
    query: Query<'_>,
    n: usize,
    limits: &ResolvedLimits,
) {
    match query {
        Query::StateVector if n > limits.export_cap() => {
            p.would_fail = Some(crate::backend::schmidt::export_cap_exceeded(
                "plan",
                "a dense statevector".into(),
                n,
                limits,
            ));
        }
        Query::ReducedDensityMatrix(q) => {
            if let Err(error) =
                crate::backend::reduced_density::reduced_density_side("plan", q.len(), limits)
            {
                p.would_fail = Some(error);
            }
        }
        Query::Entropy(q) if p.would_fail.is_none() => {
            #[cfg(feature = "distributed")]
            let handled_distributed = if let BackendPlan::Distributed(target) = backend {
                let side = q.len().min(n.saturating_sub(q.len()));
                if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                    "distributed_statevector",
                    "Schmidt values",
                    side,
                    limits,
                ) {
                    p.would_fail = Some(error);
                } else {
                    let rank_bits = target.context.size().trailing_zeros() as usize;
                    let local_qubits = n.saturating_sub(rank_bits);
                    if side > local_qubits
                        && let Err(error) = crate::backend::dense_statevector_len(
                            "distributed_statevector",
                            "statevector export",
                            n,
                            limits,
                        )
                    {
                        p.would_fail = Some(error);
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "distributed"))]
            let handled_distributed = {
                let _ = backend;
                false
            };
            if !handled_distributed {
                if p.backend == ResolvedBackend::Statevector {
                    if p.placement == Placement::Device {
                        let side = q.len().min(n.saturating_sub(q.len()));
                        if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                            "statevector",
                            "Schmidt values across a cut",
                            side,
                            limits,
                        ) {
                            p.would_fail = Some(error);
                        }
                    } else if let Err(error) =
                        crate::backend::schmidt::check_dense_schmidt_width("statevector", n, limits)
                    {
                        p.would_fail = Some(error);
                    }
                } else if matches!(
                    p.backend,
                    ResolvedBackend::Sparse | ResolvedBackend::TensorNetwork
                ) {
                    let side = q.len().min(n.saturating_sub(q.len()));
                    if let Err(error) = crate::backend::schmidt::check_schmidt_side(
                        "plan",
                        "Schmidt values",
                        side,
                        limits,
                    ) {
                        p.would_fail = Some(error);
                    }
                }
            }
        }
        _ => {}
    }
}
