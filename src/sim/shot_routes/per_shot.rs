//! Per-shot, distributed, and noisy trajectory shot execution.

use super::*;
use crate::engines::compiled::DeferredCircuit;
use crate::sim::*;

/// Multi-shot execution for the distributed statevector backend.
///
/// Every rank runs this function in lockstep. Circuits with only terminal
/// measurements run once and sample basis indices without gathering the dense
/// state on any rank. Circuits with mid-circuit measurements run once per shot,
/// prefused, with per-shot seeds matching the generic slow path.
#[cfg(feature = "distributed")]
pub(in crate::sim) fn run_shots_distributed(
    target: super::dispatch::DistributedTarget,
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let meas_map = circuit.measurement_map();
    if meas_map.is_empty() {
        // No measurements means every shot is all false, but init must still
        // run so invalid rank counts and local qubit floor violations surface as
        // errors instead of fabricated output.
        let mut backend = target.build(seed, limits);
        backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
        return Ok(ShotsResult::from_shots(
            vec![vec![false; circuit.num_classical_bits]; num_shots],
            circuit.num_classical_bits,
        )
        .with_metadata(backend_metadata(&backend)));
    }

    if circuit.has_terminal_measurements_only() {
        let stripped = circuit.without_measurements();
        let mut backend = target.build(seed, limits);
        execute(&mut backend, &stripped, &SimOptions::classical_only())?;
        let samples = backend.sample_basis_states(num_shots, seed)?;
        return Ok(ShotsResult::from_shots(
            shots_from_basis_samples(&samples, &meas_map, circuit.num_classical_bits),
            circuit.num_classical_bits,
        )
        .with_metadata(backend_metadata(&backend)));
    }

    let mut backend = target.build(seed, limits);
    let expanded = expand_for_backend(&backend, circuit);
    let fused = fuse_for_backend(&backend, &expanded);
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    backend.check_stream_agreement(
        &circuit.instructions,
        &fused.instructions,
        circuit.num_qubits,
    )?;
    let mut shots = Vec::with_capacity(num_shots);
    let mut metadata = backend_metadata(&backend);
    for i in 0..num_shots {
        let shot_seed = mix_seed(seed, i);
        backend.set_seed(shot_seed);
        backend.reset_for_shot(circuit.num_qubits, circuit.num_classical_bits)?;
        let saves = apply_recording_saves(&mut backend, &fused.instructions)?;
        debug_assert!(saves.is_empty());
        metadata.weaken_with(&backend_metadata(&backend));
        shots.push(backend.classical_results().to_vec());
    }
    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits).with_metadata(metadata))
}

/// Noisy shots on the distributed statevector: trajectories run serially in shot
/// order on every rank, on one sharded backend that each shot re-initializes.
///
/// Shot `i` seeds its noise stream and the backend's measurement stream from the
/// run seed and `i`, as the host trajectory loop does, so every rank draws the same
/// branches without exchanging them. The weights a draw is compared against come
/// from reductions every rank receives whole, so every rank takes the same branch
/// and issues the same collectives. Validation and the first `init` read limits each
/// rank resolves for itself, so every rank agrees on their outcome before the first
/// shot. Past that point a shot's errors follow only from the shared inputs and the
/// replicated qubit map, so each one fires on every rank at the same instruction.
#[cfg(feature = "distributed")]
pub(in crate::sim) fn run_noisy_shots_distributed(
    kind: &BackendKind,
    target: super::dispatch::DistributedTarget,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    use crate::backend::distributed_statevector::DistributedStatevectorBackend;

    let mut backend = target.build(seed, limits);
    let fingerprint =
        DistributedStatevectorBackend::debug_fingerprint(&(circuit, noise_model, num_shots, seed));
    let validated = decide_noisy(kind, circuit, noise_model, limits).map(|_| ());
    backend.fail_together(fingerprint, validated)?;
    let ready = backend.init(circuit.num_qubits, circuit.num_classical_bits);
    backend.fail_together(fingerprint, ready)?;
    let placement = backend.placement();
    trajectory::run_trajectories_held(
        &mut backend,
        DistributedStatevectorBackend::set_seed,
        circuit,
        noise_model,
        num_shots,
        seed,
        ResolvedBackend::Distributed,
    )
    .map(|mut result| {
        result.metadata.reason = RouteRule::PerShot;
        result.metadata.placement = placement;
        result
    })
}

/// Whether a caller of [`run_shots_per_shot`] reads the rows themselves or only
/// counts them, which spares the shuffle that keeps branched rows exchangeable.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::sim) enum ShotRows {
    Exchangeable,
    CountedOnly,
}

/// Run `circuit` once per shot, which mid-circuit measurements force, or on
/// the host statevector once per outcome history
/// ([`branching::branch_shots`]).
pub(in crate::sim) fn run_shots_per_shot(
    kind: BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    rows: ShotRows,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    // Pre-compute seed-independent analysis to avoid redundant work.
    validate_explicit_backend(&kind, circuit, limits)?;

    let (decompose, has_partial_independence) = analyze_independence(circuit);

    if matches!(kind, BackendKind::StabilizerRank) {
        return stabilizer_rank::run_stabilizer_rank_shots_with_limits(
            circuit, num_shots, seed, limits,
        );
    }
    if matches!(
        kind,
        BackendKind::StochasticPauli { .. }
            | BackendKind::DeterministicPauli { .. }
            | BackendKind::PauliPath { .. }
    ) {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "Pauli propagation backends do not support mid-circuit measurements".into(),
        });
    }

    if has_temporal_clifford_opportunity(&kind, circuit, limits) {
        if decompose.is_none()
            && let Some(tc) = plan_temporal_clifford(&kind, circuit, limits)
        {
            let route = ResolvedBackend::Statevector;
            let states = [(route, circuit.num_qubits)];
            return collect_shots(
                circuit,
                num_shots,
                seed,
                route,
                &kind,
                &states,
                |shot_seed| {
                    let outcome = run_temporal_clifford(&tc, shot_seed, false)?;
                    Ok((outcome.classical_bits, outcome.metadata))
                },
            );
        }
        // Decomposable circuits with a temporal prefix keep the per-shot
        // full-pipeline route; the prefix spans blocks that decomposition
        // would otherwise split. Its blocks are partitioned and planned once.
        let opts = SimOptions::classical_only();
        let route = resolve_backend(&kind, circuit, has_partial_independence, limits).resolved();
        let plan = plan_probability_route(&kind, circuit, limits);
        let blocks = match &plan {
            ProbabilityRoute::Decomposed(components) => Some(PreparedBlocks::new(
                &kind,
                components.clone(),
                circuit,
                limits,
            )),
            _ => None,
        };
        let states = [(route, circuit.num_qubits)];
        return collect_shots(
            circuit,
            num_shots,
            seed,
            route,
            &kind,
            &states,
            |shot_seed| {
                let outcome = match &blocks {
                    Some(blocks) => blocks.run(&kind, circuit, shot_seed, &opts, limits)?,
                    None => run_route(&kind, circuit, shot_seed, opts, &plan, limits)?,
                };
                Ok((outcome.classical_bits, outcome.metadata))
            },
        );
    }

    let rewritten = parity_rewrite(&kind, circuit);
    let (circuit, decompose, has_partial_independence) = match &rewritten {
        Some(rewritten) => {
            let (decompose, partial) = analyze_independence(rewritten);
            (rewritten, decompose, partial)
        }
        None => (circuit, decompose, has_partial_independence),
    };
    let opts = SimOptions::classical_only();

    if let Some((ref comps, _)) = decompose {
        let partitions = circuit.partition_subcircuits(comps);
        let block_plans: Vec<BackendPlan> = partitions
            .iter()
            .map(|(sub, _, _)| {
                validate_explicit_backend(&kind, sub, limits)?;
                Ok(resolve_backend(&kind, sub, false, limits))
            })
            .collect::<Result<_>>()?;
        if num_shots > 1
            && circuit.num_qubits > 64
            && circuit.has_terminal_measurements_only()
            && !circuit.has_resets()
            && circuit.save_count() == 0
        {
            return decomposed::sample_terminal_blocks(
                &kind,
                &block_plans,
                comps,
                &partitions,
                circuit.num_classical_bits,
                num_shots,
                seed,
                limits,
            );
        }

        let fused_blocks: Vec<std::borrow::Cow<'_, Circuit>> = partitions
            .iter()
            .zip(&block_plans)
            .map(|((sub, _, _), plan)| {
                let probe = plan.build(seed, limits);
                let expanded = expand_for_backend(&*probe, sub);
                std::borrow::Cow::Owned(fuse_for_backend(&*probe, &expanded).into_owned())
            })
            .collect();

        let block_states: Vec<(ResolvedBackend, usize)> = block_plans
            .iter()
            .zip(comps)
            .map(|(plan, comp)| (plan.resolved(), comp.len()))
            .collect();
        collect_shots(
            circuit,
            num_shots,
            seed,
            ResolvedBackend::Decomposed,
            &kind,
            &block_states,
            |shot_seed| {
                let result = run_decomposed_prefused(
                    &block_plans,
                    comps,
                    &partitions,
                    &fused_blocks,
                    shot_seed,
                    &opts,
                    circuit,
                    limits,
                )?;
                Ok((result.classical_bits, result.metadata))
            },
        )
    } else {
        let plan = resolve_backend(&kind, circuit, has_partial_independence, limits);
        let probe = plan.build(seed, limits);
        let expanded = expand_for_backend(&*probe, circuit);
        let fused = fuse_for_backend(&*probe, &expanded);

        let route = plan.resolved();
        let states = [(route, circuit.num_qubits)];
        if plan.is_host_statevector() && circuit.num_qubits < limits.statevector_qubits.value {
            #[cfg(feature = "parallel")]
            let parallel = shots_split_across_workers(&kind, &states)
                && circuit.num_qubits >= branching::MIN_QUBITS_FOR_PARALLEL_SPLITS;
            #[cfg(not(feature = "parallel"))]
            let parallel = false;
            let branch_limits =
                branching::BranchLimits::for_width(circuit.num_qubits, parallel, limits);
            return branching::branch_shots(
                &fused,
                num_shots,
                seed,
                &branch_limits,
                rows == ShotRows::Exchangeable,
            );
        }
        if let Some(lazy) = plan.host_stabilizer_lazy() {
            if crate::engines::hyper_tableau::circuit_eligible(&fused, num_shots, limits) {
                return crate::engines::hyper_tableau::run_circuit_shots(
                    &fused, num_shots, seed, limits,
                );
            }
            use crate::backend::stabilizer::StabilizerBackend;
            let run_one = |backend: &mut Option<StabilizerBackend>, shot_seed: u64| {
                let backend = backend
                    .get_or_insert_with(|| StabilizerBackend::with_limits(shot_seed, limits));
                backend.prepare_for_shot(shot_seed, lazy);
                let outcome = execute_circuit(backend, &fused, &opts)?;
                Ok((outcome.classical_bits, outcome.metadata))
            };
            #[cfg(feature = "parallel")]
            if super::batch::stabilizer_shots_split_across_workers(
                circuit.num_qubits,
                num_shots,
                limits,
            ) {
                use rayon::prelude::*;
                let runs: Vec<Result<(Vec<bool>, RunMetadata)>> = (0..num_shots)
                    .into_par_iter()
                    .map_init(
                        || None,
                        |backend, i| {
                            crate::backend::with_serial_kernels(|| {
                                run_one(backend, mix_seed(seed, i))
                            })
                        },
                    )
                    .collect();
                return fold_shots(circuit, route, runs);
            }
            let mut backend = None;
            return fold_shots(
                circuit,
                route,
                (0..num_shots).map(|i| run_one(&mut backend, mix_seed(seed, i))),
            );
        }
        collect_shots(
            circuit,
            num_shots,
            seed,
            route,
            &kind,
            &states,
            |shot_seed| {
                let mut backend = plan.build(shot_seed, limits);
                let outcome = execute_circuit(&mut *backend, &fused, &opts)?;
                Ok((outcome.classical_bits, outcome.metadata))
            },
        )
    }
}

/// Each shot evolves its own state, so `shot` returns the provenance of its own
/// run and the ensemble keeps the weakest claim across them. `route` names the
/// engine for a zero-shot request, which runs nothing to read provenance off.
///
/// Under the `parallel` feature the shots split across Rayon workers when
/// [`shots_split_across_workers`] accepts `kind` for `states`, the family and width
/// of each state one shot holds. Shot `i` always runs on `mix_seed(seed, i)` and
/// the fold runs in shot order, so the result does not depend on the thread
/// count.
pub(in crate::sim) fn collect_shots(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    route: ResolvedBackend,
    kind: &BackendKind,
    states: &[(ResolvedBackend, usize)],
    shot: impl Fn(u64) -> Result<(Vec<bool>, RunMetadata)> + Sync,
) -> Result<ShotsResult> {
    #[cfg(feature = "parallel")]
    if num_shots > 1 && shots_split_across_workers(kind, states) {
        use rayon::prelude::*;
        #[cfg(test)]
        super::batch::WORKER_SPLITS.with(|c| c.set(c.get() + 1));
        let runs: Vec<Result<(Vec<bool>, RunMetadata)>> = (0..num_shots)
            .into_par_iter()
            .map(|i| crate::backend::with_serial_kernels(|| shot(mix_seed(seed, i))))
            .collect();
        return fold_shots(circuit, route, runs);
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (kind, states);
    fold_shots(
        circuit,
        route,
        (0..num_shots).map(|i| shot(mix_seed(seed, i))),
    )
}

/// Family choice for auto-routed non-Pauli noise trajectories. Restricted to
/// families whose trajectory operations (1q Kraus, qubit probability, reduced
/// density matrix, reset) are supported; the statevector leaf carries the
/// kind's acceleration unless the device backend cannot run a two-qubit Kraus
/// event the model holds. Such an event entangles its pair, so it keeps the
/// circuit off the product state as an entangling gate would.
pub(in crate::sim) fn general_noise_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    limits: &ResolvedLimits,
) -> BackendPlan {
    let family = if !circuit.has_entangling_gates() && !noise_model.has_two_qubit_kraus() {
        Family::ProductState
    } else if circuit.num_qubits > limits.statevector_qubits.value {
        if circuit.is_sparse_friendly() {
            Family::Sparse
        } else {
            Family::Mps
        }
    } else {
        Family::Statevector
    };
    let plan = plan_for_family(kind, family, circuit.num_qubits, limits);
    if plan.is_gpu() && noise_model.has_two_qubit_kraus() && !plan.supports_two_qubit_kraus(limits)
    {
        return plan_for_family(&BackendKind::Auto, family, circuit.num_qubits, limits);
    }
    plan
}

/// Execute a noisy circuit for multiple shots with explicit backend selection.
///
/// For Clifford circuits with Auto/Stabilizer/FactoredStabilizer backends,
/// uses the compiled noisy sampler (fast O(n²·m) compile + O(events·m/64) per shot).
/// For all other cases, falls back to per-shot simulation with noise injection.
/// A circuit with resets, mid-circuit measurements or guarded Pauli gates takes
/// the compiled path through its rewrite to terminal measurements, as
/// [`noise::run_shots_noisy`] describes. Pauli noise on the host statevector, or on a
/// tensor network whose probabilities fit the dense cap, under the same limits
/// draws every shot's errors first and simulates each distinct pattern once;
/// see [`trajectory::PauliGroups`]. On the host statevector, a circuit with a
/// mid-circuit measurement, reset or condition shares the gates before the first
/// of them the same way, and each shot finishes its own trajectory from there.
/// Damping on the host statevector walks the no-jump state its shots share once,
/// and each shot finishes its own trajectory from its first jump draw; see
/// [`trajectory::run_shared_prefix`].
pub(crate) fn run_shots_with_noise(
    kind: BackendKind,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    #[cfg(feature = "distributed")]
    if let Some(target) = kind.distributed_target() {
        return run_noisy_shots_distributed(
            &kind,
            target,
            circuit,
            noise_model,
            num_shots,
            seed,
            limits,
        );
    }
    if let BackendKind::Mpo { max_bond_dim } = kind {
        validate_kind_parameters(&kind)?;
        return mpo_shots_noisy(circuit, noise_model, max_bond_dim, num_shots, seed, limits);
    }
    let route = decide_noisy(&kind, circuit, noise_model, limits)?;
    execute_noisy_shots(kind, circuit, noise_model, route, num_shots, seed, limits)
}

/// Run a [`NoisyRoute::Compiled`] decision through `guarded` when the rewrite kept guarded
/// entries, else through `terminal` on the circuit and noise that sample.
fn on_compiled_route<R>(
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    deferred: Option<&DeferredCircuit>,
    guarded: impl FnOnce(&DeferredCircuit) -> R,
    terminal: impl FnOnce(&Circuit, &noise::NoiseModel) -> R,
) -> R {
    match deferred {
        Some(deferred) if !deferred.guarded.is_empty() => guarded(deferred),
        Some(deferred) => terminal(&deferred.circuit, &deferred.noise),
        None => terminal(circuit, noise_model),
    }
}

#[cfg(feature = "gpu")]
fn sampler_context(kind: &BackendKind) -> Option<std::sync::Arc<crate::gpu::GpuContext>> {
    match kind {
        BackendKind::StabilizerGpu { context } | BackendKind::AutoGpu { context } => {
            Some(context.clone())
        }
        _ => None,
    }
}

fn compiled_noisy_shots(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    deferred: Option<&DeferredCircuit>,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    #[cfg(not(feature = "gpu"))]
    let _ = kind;
    on_compiled_route(
        circuit,
        noise_model,
        deferred,
        |deferred| noise::run_shots_noisy_guarded(deferred, num_shots, seed),
        |circuit, noise_model| {
            #[cfg(feature = "gpu")]
            if let Some(context) = sampler_context(kind) {
                return noise::run_shots_noisy_with_gpu(
                    circuit,
                    noise_model,
                    num_shots,
                    seed,
                    context,
                );
            }
            noise::run_validated_shots_noisy(circuit, noise_model, num_shots, seed)
        },
    )
}

/// Histogram of the shots [`execute_noisy_shots`] draws on a [`NoisyRoute::Compiled`]
/// decision, counted from the packed records unless the frame sampler answers.
pub(in crate::sim) fn compiled_noisy_counts(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    deferred: Option<&DeferredCircuit>,
    num_shots: usize,
    seed: u64,
) -> Result<(HashMap<Vec<u64>, u64>, RunMetadata)> {
    let counts = on_compiled_route(
        circuit,
        noise_model,
        deferred,
        |deferred| noise::run_counts_noisy_guarded(deferred, num_shots, seed).map(Some),
        |circuit, noise_model| {
            if !noise::takes_compiled_sampler(circuit) {
                return Ok(None);
            }
            let place = |sampler: noise::NoisyCompiledSampler| {
                #[cfg(feature = "gpu")]
                if let Some(context) = sampler_context(kind) {
                    return sampler.with_gpu(context);
                }
                sampler
            };
            noise::run_counts_noisy_compiled(circuit, noise_model, num_shots, seed, place).map(Some)
        },
    )?;
    if let Some(counts) = counts {
        let metadata = noise::noisy_sampler_metadata().with_shots(num_shots);
        return Ok((counts, metadata));
    }
    let shots = compiled_noisy_shots(kind, circuit, noise_model, deferred, num_shots, seed)?;
    Ok((shots.counts(), shots.metadata))
}

pub(in crate::sim) fn execute_noisy_shots(
    kind: BackendKind,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    route: NoisyRoute,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let plan = match route {
        NoisyRoute::Mixture => {
            let probs = exact_noisy_probabilities(&kind, circuit, noise_model, None, seed, limits)?;
            return Ok(ShotsResult::from_shots(
                sample_exact_noisy_shots(&probs, circuit, noise_model, num_shots, seed),
                circuit.num_classical_bits,
            )
            .with_metadata(exact_mixture_metadata(&kind)));
        }
        NoisyRoute::Compiled(deferred) => {
            return compiled_noisy_shots(
                &kind,
                circuit,
                noise_model,
                deferred.as_deref(),
                num_shots,
                seed,
            );
        }
        NoisyRoute::Trajectory(plan) => plan,
    };
    let run = |plan: &BackendPlan, limits: &ResolvedLimits| {
        run_noisy_plan(plan, circuit, noise_model, num_shots, seed, limits)
    };
    dispatch::with_low_bond_fallback(&kind, &plan, circuit.num_qubits, limits, run)
}

fn run_noisy_plan(
    plan: &BackendPlan,
    circuit: &Circuit,
    noise_model: &noise::NoiseModel,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    #[cfg(feature = "gpu")]
    if let BackendPlan::Statevector {
        accel: dispatch::Accel::Gpu { context, soft },
    } = plan
        && let Some(groups) = trajectory::PauliGroups::sample(circuit, noise_model, num_shots, seed)
    {
        return trajectory::run_gpu_statevector_groups(trajectory::GpuGroupRun {
            groups: &groups,
            circuit,
            noise: noise_model,
            seed,
            context: context.clone(),
            soft: *soft,
            route: plan.resolved(),
            limits,
        })
        .map(|mut result| {
            result.metadata.reason = if result.metadata.placement == Placement::Host {
                RouteRule::DeviceInitializationFallback
            } else {
                RouteRule::PerShot
            };
            result
        });
    }
    let host_statevector = matches!(plan, BackendPlan::Statevector { .. }) && !plan.is_gpu();
    let dense_tensor_network = matches!(plan, BackendPlan::TensorNetwork { .. })
        && crate::backend::tensor_probability_len("tensor network", circuit.num_qubits, limits)
            .is_ok();
    let mps_pauli_groups = matches!(plan, BackendPlan::Mps { .. });
    let site_order = plan.trajectory_site_order(circuit);
    let build = |s| plan.build_in_order(s, limits, site_order.as_ref());
    if host_statevector
        && let Some(schedule) =
            trajectory::EarlySchedule::plan(circuit, noise_model, num_shots, limits)
    {
        return trajectory::run_early_shots(
            &schedule,
            circuit,
            noise_model,
            num_shots,
            seed,
            plan.resolved(),
            limits,
        )
        .map(|mut result| {
            result.metadata.reason = RouteRule::PerShot;
            result
        });
    }
    if (host_statevector || dense_tensor_network || mps_pauli_groups)
        && let Some(groups) = trajectory::PauliGroups::sample(circuit, noise_model, num_shots, seed)
    {
        return trajectory::run_pauli_groups(
            &groups,
            circuit,
            noise_model,
            seed,
            (!host_statevector).then_some(&build as trajectory::GroupBackendFactory<'_>),
            plan.resolved(),
            limits,
        )
        .map(|mut result| {
            result.metadata.reason = RouteRule::PerShot;
            result
        });
    }
    // A checkpoint, a group state and a shot state at once.
    if host_statevector
        && circuit.num_qubits + 1 < limits.statevector_qubits.value
        && let Some(groups) =
            trajectory::PauliGroups::sample_replayed(circuit, noise_model, num_shots, seed)
    {
        return trajectory::run_replayed_groups(
            &groups,
            circuit,
            noise_model,
            seed,
            plan.resolved(),
            limits,
        )
        .map(|mut result| {
            result.metadata.reason = RouteRule::PerShot;
            result
        });
    }
    // A walked state and a shot state at once.
    if host_statevector
        && circuit.num_qubits < limits.statevector_qubits.value
        && let Some(mut result) = trajectory::run_shared_prefix(
            circuit,
            noise_model,
            num_shots,
            seed,
            plan.resolved(),
            limits,
        )?
    {
        result.metadata.reason = RouteRule::PerShot;
        return Ok(result);
    }
    let route = plan.resolved();
    trajectory::run_trajectories(
        |s| build(s),
        circuit,
        noise_model,
        num_shots,
        seed,
        plan.is_gpu(),
        route,
    )
    .map(|mut result| {
        result.metadata.reason = if plan.is_gpu() && result.metadata.placement == Placement::Host {
            RouteRule::DeviceInitializationFallback
        } else {
            RouteRule::PerShot
        };
        result
    })
}
