//! Family selection, execution plan resolution, and temporal-Clifford splitting.

pub(in crate::sim) use super::plan_build::*;
use super::*;
use crate::sim::*;

/// Simulator family, independent of how it was selected (auto routing or an
/// explicit kind) and of where it executes (host or device).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::sim) enum Family {
    ProductState,
    Stabilizer,
    Sparse,
    Mps,
    Factored,
    FactoredStabilizer,
    TensorNetwork,
    Statevector,
    #[cfg(any(feature = "gpu", test))]
    RealStatevector,
    DensityMatrix,
}

#[cfg(test)]
thread_local! {
    pub(in crate::sim) static SPARSE_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(in crate::sim) fn finalize_stabilizer_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> BackendPlan {
    let mut plan = plan_for_family(kind, Family::Stabilizer, circuit.num_qubits, limits);
    if let BackendPlan::Stabilizer { lazy, .. } = &mut plan {
        *lazy = stabilizer_can_run_lazy(circuit);
    }
    plan
}

#[cfg(test)]
pub(super) fn select_auto_backend_choice_with_probe(
    circuit: &Circuit,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
) -> (Family, Option<SparseBackend>) {
    let (plan, probe) = crate::sim::route::select_auto_backend_plan_with_probe(
        &BackendKind::Auto,
        circuit,
        has_partial_independence,
        false,
        limits,
    );
    (plan.family(), probe)
}

pub(in crate::sim) fn auto_selects_cpu_statevector(
    circuit: &Circuit,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
) -> bool {
    if circuit.num_qubits > limits.statevector_qubits.value {
        return false;
    }
    matches!(
        crate::sim::route::select_auto_backend_plan_with_probe(
            &BackendKind::Auto,
            circuit,
            has_partial_independence,
            false,
            limits,
        )
        .0,
        BackendPlan::Statevector { .. }
    )
}

/// Whole-call routing decision produced by [`resolve`]. Backend execution is
/// described by a buildable [`BackendPlan`]; the remaining variants are the
/// non-backend engines (stabilizer rank, Pauli propagation) that callers
/// handle outside the `Backend` world.
pub(in crate::sim) enum ExecutionPlan {
    Backend(BackendPlan),
    StabilizerRank,
    FermionicGaussian { max_rank: usize },
    StochasticPauli { num_samples: usize },
    DeterministicPauli { truncation: SpdTruncation },
    PauliPath,
}

pub(in crate::sim) fn plan_for_family(
    kind: &BackendKind,
    family: Family,
    num_qubits: usize,
    limits: &ResolvedLimits,
) -> BackendPlan {
    match family {
        Family::ProductState => BackendPlan::ProductState,
        Family::Sparse => BackendPlan::Sparse,
        Family::TensorNetwork => BackendPlan::TensorNetwork {
            tolerance: match kind {
                BackendKind::TensorNetworkBounded { tolerance } => Some(*tolerance),
                _ => None,
            },
            tci: match kind {
                BackendKind::TensorNetworkTci {
                    max_bond_dim,
                    tolerance,
                } => Some(crate::backend::tensornetwork::TciConfig {
                    max_bond_dim: *max_bond_dim,
                    tolerance: *tolerance,
                }),
                _ => None,
            },
        },
        Family::Factored => BackendPlan::Factored,
        Family::FactoredStabilizer => BackendPlan::FactoredStabilizer,
        Family::Mps => BackendPlan::Mps {
            max_bond_dim: limits.auto_mps_bond_dim.value,
            exact: false,
        },
        Family::Stabilizer => BackendPlan::Stabilizer {
            accel: accel_for(kind, Family::Stabilizer, num_qubits),
            lazy: false,
        },
        Family::Statevector => BackendPlan::Statevector {
            accel: accel_for(kind, Family::Statevector, num_qubits),
        },
        #[cfg(any(feature = "gpu", test))]
        Family::RealStatevector => BackendPlan::RealStatevector {
            accel: accel_for(kind, Family::RealStatevector, num_qubits),
        },
        Family::DensityMatrix => BackendPlan::DensityMatrix {
            accel: accel_for(kind, Family::DensityMatrix, num_qubits),
        },
    }
}

/// Resolve `kind` against `circuit` into an [`ExecutionPlan`]. Auto kinds run
/// the shape-based decision tree; explicit kinds map 1:1 onto their family. The
/// CPU-vs-GPU verdict, including the VRAM-fit query, is taken here through
/// [`accel_for`] and reused across shots; soft-mode init fallback covers VRAM
/// shrinking after resolution.
///
/// A shot loop resolves once and replays the plan; a decomposable circuit with a
/// temporal Clifford prefix plans each block once. Only the temporal-Clifford
/// fallback resolves per shot, for a save point inside the leading Clifford run,
/// and the public shot paths reject save points before reaching it.
pub(in crate::sim) fn resolve(
    kind: &BackendKind,
    circuit: &Circuit,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
) -> ExecutionPlan {
    resolve_with_probe(kind, circuit, has_partial_independence, limits).0
}

pub(in crate::sim) fn resolve_with_probe(
    kind: &BackendKind,
    circuit: &Circuit,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
) -> (ExecutionPlan, Option<SparseBackend>) {
    if kind.is_auto() {
        return match crate::sim::route::select_auto_waterfall(
            kind,
            circuit,
            limits,
            crate::sim::route::AutoWaterfallOptions {
                has_partial_independence,
                decomposed: false,
                allow_below_cap_exact_mps: false,
                allow_fermionic: true,
                tensor_observables: None,
            },
        )
        .expect("tensor_observables is None so waterfall is infallible")
        {
            crate::sim::route::AutoWaterfallOutcome::Plan(plan, sparse) => {
                (ExecutionPlan::Backend(plan), sparse.map(|s| *s))
            }
            crate::sim::route::AutoWaterfallOutcome::FermionicGaussian { max_rank } => {
                (ExecutionPlan::FermionicGaussian { max_rank }, None)
            }
            crate::sim::route::AutoWaterfallOutcome::Tensor(_, _)
            | crate::sim::route::AutoWaterfallOutcome::DecomposedFallback => {
                unreachable!("disabled in options")
            }
        };
    }
    let family = match kind {
        BackendKind::Auto => unreachable!("handled by is_auto"),
        #[cfg(feature = "gpu")]
        BackendKind::AutoGpu { .. } => unreachable!("handled by is_auto"),
        BackendKind::Statevector => Family::Statevector,
        BackendKind::Stabilizer => {
            return (
                ExecutionPlan::Backend(finalize_stabilizer_plan(kind, circuit, limits)),
                None,
            );
        }
        BackendKind::Sparse => Family::Sparse,
        BackendKind::Mps { max_bond_dim } => {
            return (
                ExecutionPlan::Backend(BackendPlan::Mps {
                    max_bond_dim: *max_bond_dim,
                    exact: false,
                }),
                None,
            );
        }
        BackendKind::Mpo { max_bond_dim } => {
            return (
                ExecutionPlan::Backend(BackendPlan::Mpo {
                    max_bond_dim: *max_bond_dim,
                }),
                None,
            );
        }
        BackendKind::Camps { max_bond_dim } => {
            return (
                ExecutionPlan::Backend(BackendPlan::Camps {
                    max_bond_dim: *max_bond_dim,
                }),
                None,
            );
        }
        BackendKind::ProductState => Family::ProductState,
        BackendKind::TensorNetwork
        | BackendKind::TensorNetworkBounded { .. }
        | BackendKind::TensorNetworkTci { .. } => Family::TensorNetwork,
        BackendKind::TensorNetworkBp { max_bond_dim } => {
            return (
                ExecutionPlan::Backend(BackendPlan::TensorNetworkBp {
                    max_bond_dim: *max_bond_dim,
                }),
                None,
            );
        }
        BackendKind::Factored => Family::Factored,
        BackendKind::FactoredStabilizer => Family::FactoredStabilizer,
        BackendKind::DensityMatrix => Family::DensityMatrix,
        BackendKind::StabilizerRank => return (ExecutionPlan::StabilizerRank, None),
        BackendKind::FermionicGaussian { max_rank } => {
            return (
                ExecutionPlan::FermionicGaussian {
                    max_rank: *max_rank,
                },
                None,
            );
        }
        BackendKind::StochasticPauli { num_samples } => {
            return (
                ExecutionPlan::StochasticPauli {
                    num_samples: *num_samples,
                },
                None,
            );
        }
        BackendKind::PauliPath { .. } => return (ExecutionPlan::PauliPath, None),
        BackendKind::DeterministicPauli { truncation } => {
            return (
                ExecutionPlan::DeterministicPauli {
                    truncation: *truncation,
                },
                None,
            );
        }
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => Family::Statevector,
        #[cfg(feature = "gpu")]
        BackendKind::StabilizerGpu { .. } => {
            return (
                ExecutionPlan::Backend(finalize_stabilizer_plan(kind, circuit, limits)),
                None,
            );
        }
        #[cfg(feature = "gpu")]
        BackendKind::DensityMatrixGpu { .. } => Family::DensityMatrix,
        #[cfg(feature = "distributed")]
        BackendKind::StatevectorDistributed { .. } => {
            return (
                ExecutionPlan::Backend(BackendPlan::Distributed(
                    kind.distributed_target().expect("distributed kind"),
                )),
                None,
            );
        }
        #[cfg(all(feature = "distributed", feature = "gpu"))]
        BackendKind::StatevectorDistributedGpu { .. } => {
            return (
                ExecutionPlan::Backend(BackendPlan::Distributed(
                    kind.distributed_target().expect("distributed gpu kind"),
                )),
                None,
            );
        }
    };
    let plan = plan_for_family(kind, family, circuit.num_qubits, limits);
    (ExecutionPlan::Backend(plan), None)
}

/// Backend plan for a run that starts from a caller-supplied state.
///
/// Routing is constrained here rather than consulted. Every shortcut the
/// shape-based tree can pick reads the circuit alone and is only valid from the
/// |0...0⟩ start: a Clifford circuit is a stabilizer state only when its input
/// is one, a product state and a subsystem split assume unentangled inputs, and
/// the Pauli engines propagate observables back to |0...0⟩. Selecting one of
/// them for an arbitrary start state is a wrong answer rather than an error, so
/// only the representations that can hold an arbitrary state are reachable: the
/// statevector, on the host, on a device, or sharded across ranks, and the
/// density matrix.
/// `Auto` lands on the statevector unconditionally: the caller already holds
/// `2^n` amplitudes, so the dense state is affordable by construction.
///
/// A start mixture narrows further, to the density matrix and its device
/// sibling: no other representation holds one, and `Auto` never selects the
/// density matrix, so it is declined by name like the rest.
#[cold]
pub(in crate::sim) fn incompatible_initial_state_error(
    kind: &BackendKind,
    reason: &'static str,
) -> PrismError {
    PrismError::IncompatibleBackend {
        backend: format!("{kind:?}"),
        reason: reason.into(),
    }
}

pub(in crate::sim) fn initial_state_plan(
    kind: &BackendKind,
    num_qubits: usize,
    start: StartState<'_>,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    if let StartState::DensityMatrix(_) = start {
        return match kind {
            BackendKind::DensityMatrix => Ok(plan_for_family(
                kind,
                Family::DensityMatrix,
                num_qubits,
                limits,
            )),
            #[cfg(feature = "gpu")]
            BackendKind::DensityMatrixGpu { .. } => Ok(plan_for_family(
                kind,
                Family::DensityMatrix,
                num_qubits,
                limits,
            )),
            other => Err(incompatible_initial_state_error(
                other,
                "a start density matrix runs on the density matrix, which holds a \
                 mixture; every other representation holds a pure state, so select \
                 `BackendKind::DensityMatrix` or its device sibling",
            )),
        };
    }
    match kind {
        BackendKind::Auto | BackendKind::Statevector => Ok(plan_for_family(
            kind,
            Family::Statevector,
            num_qubits,
            limits,
        )),
        #[cfg(feature = "gpu")]
        BackendKind::AutoGpu { .. } | BackendKind::StatevectorGpu { .. } => Ok(plan_for_family(
            kind,
            Family::Statevector,
            num_qubits,
            limits,
        )),
        BackendKind::DensityMatrix => Ok(plan_for_family(
            kind,
            Family::DensityMatrix,
            num_qubits,
            limits,
        )),
        #[cfg(feature = "gpu")]
        BackendKind::DensityMatrixGpu { .. } => Ok(plan_for_family(
            kind,
            Family::DensityMatrix,
            num_qubits,
            limits,
        )),
        #[cfg(feature = "distributed")]
        BackendKind::StatevectorDistributed { .. } => Ok(BackendPlan::Distributed(
            kind.distributed_target().expect("distributed kind"),
        )),
        #[cfg(all(feature = "distributed", feature = "gpu"))]
        BackendKind::StatevectorDistributedGpu { .. } => Ok(BackendPlan::Distributed(
            kind.distributed_target().expect("distributed gpu kind"),
        )),
        other => Err(incompatible_initial_state_error(
            other,
            "a start state other than |0...0> runs on the statevector or the density \
             matrix; every other representation is derived from that start",
        )),
    }
}

/// [`resolve`] for a caller that reads or steps a backend's state. `Auto` always answers
/// with [`ExecutionPlan::Backend`], passing over the engines [`resolve`] may name; an
/// explicit engine kind still resolves to its engine, for the caller to decline.
pub(in crate::sim) fn resolve_held(
    kind: &BackendKind,
    circuit: &Circuit,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
) -> ExecutionPlan {
    if !kind.is_auto() {
        return resolve(kind, circuit, has_partial_independence, limits);
    }
    let (plan, _) = crate::sim::route::select_auto_backend_plan_with_probe(
        kind,
        circuit,
        has_partial_independence,
        false,
        limits,
    );
    ExecutionPlan::Backend(plan)
}

/// The backend [`resolve_held`] picks, for a caller that has already handled every
/// explicit engine kind.
pub(in crate::sim) fn resolve_backend(
    kind: &BackendKind,
    circuit: &Circuit,
    has_partial_independence: bool,
    limits: &ResolvedLimits,
) -> BackendPlan {
    match resolve_held(kind, circuit, has_partial_independence, limits) {
        ExecutionPlan::Backend(plan) => plan,
        _ => unreachable!("non-backend dispatch should be handled by caller"),
    }
}

#[inline]
pub(in crate::sim) fn min_clifford_prefix_gates(num_qubits: usize) -> usize {
    (num_qubits * 2).max(16)
}

pub(in crate::sim) fn has_temporal_clifford_opportunity(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> bool {
    if !kind.is_auto() {
        return false;
    }
    if circuit.num_qubits > limits.statevector_qubits.value {
        return false;
    }
    // The split pays for itself only when the tail needs a dense state. A
    // Clifford-only circuit has no such tail, and exporting the tableau to run
    // measurements or a guarded region densely is strictly a loss.
    if circuit.is_clifford_only() {
        return false;
    }
    let min_gates = min_clifford_prefix_gates(circuit.num_qubits);
    let mut prefix_gates = 0;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, .. } => {
                if !gate.is_clifford() {
                    break;
                }
                prefix_gates += 1;
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => break,
            Instruction::Barrier { .. } | Instruction::Save { .. } => {}
        }
    }
    prefix_gates >= min_gates && prefix_gates < circuit.instructions.len()
}

/// Temporal-Clifford execution split into a seed-independent plan and a
/// per-seed run, so shot loops split and fuse the circuit once instead of
/// once per shot. The stabilizer prefix runs on the host tableau; the
/// crossover data in [`gpu_capability`] makes a device prefix unreachable
/// here (temporal-Clifford requires fitting the dense statevector, far below
/// the stabilizer crossover).
pub(in crate::sim) struct TemporalCliffordPlan {
    prefix: Circuit,
    pub(super) fused_tail: Circuit,
    tail_num_classical_bits: usize,
    pub(super) tail_accel: Accel,
    limits: ResolvedLimits,
}

pub(in crate::sim) fn plan_temporal_clifford(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Option<TemporalCliffordPlan> {
    if !kind.is_auto() {
        return None;
    }
    if circuit.num_qubits > limits.statevector_qubits.value {
        return None;
    }
    if circuit.is_clifford_only() {
        return None;
    }
    let (prefix, tail) = circuit.clifford_prefix_split()?;
    if prefix.gate_count() < min_clifford_prefix_gates(circuit.num_qubits) {
        return None;
    }
    let tail_accel = accel_for(kind, Family::Statevector, circuit.num_qubits);
    let tail_num_classical_bits = tail.num_classical_bits;
    let probe = build_statevector(&tail_accel, 0, limits);
    let expanded = crate::backend::expand_for_backend(&probe, &tail);
    let fused_tail = crate::backend::fuse_for_backend(&probe, &expanded).into_owned();
    Some(TemporalCliffordPlan {
        prefix,
        fused_tail,
        tail_num_classical_bits,
        tail_accel,
        limits: *limits,
    })
}

pub(in crate::sim) fn run_temporal_clifford(
    plan: &TemporalCliffordPlan,
    seed: u64,
    want_probabilities: bool,
) -> Result<RunOutcome> {
    let mut stab = StabilizerBackend::with_limits(seed, &plan.limits);
    stab.init(plan.prefix.num_qubits, plan.prefix.num_classical_bits)?;
    stab.enable_lazy_destab();
    stab.apply_instructions(&plan.prefix.instructions)?;

    let state = stab.export_statevector()?;

    let mut sv = build_statevector(&plan.tail_accel, seed, &plan.limits);
    sv.init_from_state(state, plan.tail_num_classical_bits)?;
    sv.apply_instructions(&plan.fused_tail.instructions)?;

    let probabilities = if want_probabilities {
        try_backend_probabilities(&sv)?
    } else {
        None
    };

    Ok(RunOutcome {
        classical_bits: sv.classical_results().to_vec(),
        probabilities,
        metadata: crate::sim::backend_metadata(&sv),
        saves: Vec::new(),
    })
}
