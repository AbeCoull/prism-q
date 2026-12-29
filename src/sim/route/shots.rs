//! Shot, mid-circuit Clifford+T, and noisy trajectory route decisions.

use super::*;
use crate::sim::*;

/// How `Auto` samples a Clifford+T circuit with a mid-circuit measurement, a guard or a
/// reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::sim) enum MidCircuitRoute {
    /// The Clifford register on the circuit with its measurements moved to the end.
    Register,
    /// The stabilizer-rank branches, walked once per shot.
    Branches,
    /// The tree's per-shot route, the statevector walk under the cap.
    Decline,
}

fn split_events(instructions: &[Instruction]) -> usize {
    instructions
        .iter()
        .map(|inst| match inst {
            Instruction::Measure { .. } | Instruction::Reset { .. } => 1,
            Instruction::Region(region) => split_events(region.body()),
            _ => 0,
        })
        .sum()
}

/// Outcome histories the statevector walk can reach on `shots` shots: two per measurement
/// or reset ahead of the closing run of measurements, which it samples in one pass. An
/// upper bound, since a deterministic outcome does not split.
pub(super) fn walk_histories(circuit: &Circuit, shots: usize) -> usize {
    if circuit.has_terminal_measurements_only() {
        return 1;
    }
    let closing = circuit
        .instructions
        .iter()
        .rev()
        .take_while(|inst| {
            matches!(
                inst,
                Instruction::Measure { .. } | Instruction::Barrier { .. }
            )
        })
        .filter(|inst| matches!(inst, Instruction::Measure { .. }))
        .count();
    let splits = split_events(&circuit.instructions) - closing;
    let reachable = crate::limits::checked_pow2(splits).unwrap_or(usize::MAX);
    shots.max(1).min(reachable)
}

/// Route for the shots of `circuit` when it is Clifford+T with a T gate and holds a
/// mid-circuit measurement, a guard or a reset; [`MidCircuitRoute::Decline`] otherwise.
///
/// The register samples the circuit with its measurements deferred to the end. Past the
/// statevector cap it is taken whenever it fits; within the cap, from
/// [`MIN_AUTO_CLIFFORD_REGISTER_QUBITS`] qubits, when it costs less than one dense run per
/// outcome history the walk can reach. Past the cap a circuit the register does not take
/// goes to the branches up to [`MAX_AUTO_MID_CIRCUIT_BRANCH_T`] T gates, guarded ones
/// included. The shot count enters only under the cap, where every route is exact.
pub(in crate::sim) fn decide_mid_circuit_clifford_t(
    circuit: &Circuit,
    shots: usize,
    limits: &ResolvedLimits,
) -> MidCircuitRoute {
    if circuit.has_terminal_measurements_only() && !circuit.has_resets() {
        return MidCircuitRoute::Decline;
    }
    let Some(t) = auto_clifford_t_count(circuit) else {
        return MidCircuitRoute::Decline;
    };
    let n = circuit.num_qubits;
    let over_cap = n > limits.statevector_qubits.value;
    if (over_cap || n >= MIN_AUTO_CLIFFORD_REGISTER_QUBITS)
        && let Some(deferred) = stabilizer_rank::deferred_register_circuit(circuit)
    {
        let dense = (!over_cap).then(|| {
            statevector_work(circuit.instructions.len(), n) as f64
                * walk_histories(circuit, shots) as f64
        });
        if register_wins(
            t,
            deferred.num_qubits,
            measured_qubits(&deferred),
            dense,
            || stabilizer_rank::split_work(&deferred),
        ) {
            return MidCircuitRoute::Register;
        }
    }
    if over_cap && t <= MAX_AUTO_MID_CIRCUIT_BRANCH_T {
        MidCircuitRoute::Branches
    } else {
        MidCircuitRoute::Decline
    }
}

pub(in crate::sim) struct TerminalCircuit {
    pub(in crate::sim) circuit: Circuit,
    pub(in crate::sim) meas_map: Vec<(usize, usize)>,
}

pub(in crate::sim) enum ShotRoute {
    Compiled(Option<Circuit>),
    /// The rewrite to terminal measurements with guarded Paulis that land after sampling.
    Guarded(Box<compiled::DeferredCircuit>),
    TeleportedCompiled(Box<Circuit>),
    TeleportedRegister(Box<Circuit>),
    OrbitQuotient(TerminalCircuit, Box<crate::engines::orbit::OrbitProbe>),
    Subspace(TerminalCircuit, Box<crate::engines::subspace::SubspacePlan>),
    FermionicGaussian {
        max_rank: usize,
        terminal: TerminalCircuit,
        rule: RouteRule,
    },
    TerminalStatevector(TerminalCircuit),
    Native(BackendPlan, TerminalCircuit),
    TerminalProbabilities(TerminalCircuit),
    StabilizerRank,
    PerShot,
}

#[cfg(test)]
pub(in crate::sim) fn decide_native(
    kind: &BackendKind,
    circuit: &Circuit,
    sampling: bool,
    limits: &ResolvedLimits,
) -> Result<Option<BackendPlan>> {
    decide_native_with_probe(kind, circuit, sampling, limits).map(|(plan, _)| plan)
}

pub(in crate::sim) fn decide_native_with_probe(
    kind: &BackendKind,
    circuit: &Circuit,
    sampling: bool,
    limits: &ResolvedLimits,
) -> Result<(
    Option<BackendPlan>,
    Option<crate::backend::sparse::SparseBackend>,
)> {
    validate_explicit_backend(kind, circuit, limits)?;
    let (decomposed, partial) = match plan_probability_route(kind, circuit, limits) {
        ProbabilityRoute::Direct {
            has_partial_independence,
        } => (false, has_partial_independence),
        ProbabilityRoute::Decomposed(_) => (true, false),
        ProbabilityRoute::FactoredStabilizer if !sampling => {
            return Ok((Some(BackendPlan::FactoredStabilizer), None));
        }
        _ => return Ok((None, None)),
    };
    let (ExecutionPlan::Backend(plan), probe) =
        super::dispatch::resolve_with_probe(kind, circuit, partial, limits)
    else {
        return Ok((None, None));
    };
    if decomposed && !matches!(plan, BackendPlan::ProductState) {
        return Ok((None, None));
    }
    let capable = !sampling || plan.supports_native_sampling();
    if capable {
        Ok((Some(plan), probe))
    } else {
        Ok((None, None))
    }
}

pub(in crate::sim) fn decide_shots_with_probe(
    kind: &BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    limits: &ResolvedLimits,
) -> Result<(ShotRoute, Option<crate::backend::sparse::SparseBackend>)> {
    crate::sim::dispatch::validate_circuit_gates(circuit)?;
    if should_use_compiled_clifford_sampling(kind, circuit, num_shots) {
        return Ok((ShotRoute::Compiled(None), None));
    }
    if should_use_deferred_clifford_sampling(kind, circuit, num_shots)
        && let Ok(deferred) = compiled::defer_guarded_circuit(circuit)
    {
        return Ok((
            if deferred.guarded.is_empty() {
                ShotRoute::Compiled(Some(deferred.circuit))
            } else {
                ShotRoute::Guarded(Box::new(deferred))
            },
            None,
        ));
    }
    let prefer_sparse = kind.is_auto() && auto_sparse_beats_clifford_register(circuit, limits);
    if !prefer_sparse && kind.is_auto() && decide_clifford_register(circuit, limits) {
        return Ok((ShotRoute::StabilizerRank, None));
    }
    if !prefer_sparse
        && kind.is_auto()
        && decide_mid_circuit_clifford_t(circuit, num_shots, limits) != MidCircuitRoute::Decline
    {
        return Ok((ShotRoute::StabilizerRank, None));
    }
    if !prefer_sparse
        && kind.is_auto()
        && let Some(rewritten) = specialized::try_auto_zx_teleport(circuit)
    {
        if should_use_compiled_clifford_sampling(kind, &rewritten, num_shots) {
            return Ok((ShotRoute::TeleportedCompiled(Box::new(rewritten)), None));
        }
        if decide_clifford_register(&rewritten, limits) {
            return Ok((ShotRoute::TeleportedRegister(Box::new(rewritten)), None));
        }
    }
    let terminal_only = circuit.has_terminal_measurements_only();
    let terminal = if terminal_only {
        let meas_map = circuit.measurement_map();
        (!meas_map.is_empty()).then(|| TerminalCircuit {
            circuit: circuit.without_measurements(),
            meas_map,
        })
    } else {
        None
    };
    if kind.is_auto()
        && let Some(terminal) = terminal
    {
        if !terminal.circuit.has_entangling_gates()
            && terminal.circuit.save_points().next().is_none()
        {
            return Ok((ShotRoute::Native(BackendPlan::ProductState, terminal), None));
        }
        match plan_probability_route(kind, &terminal.circuit, limits) {
            ProbabilityRoute::Direct {
                has_partial_independence,
            } => {
                if terminal.circuit.save_points().next().is_none()
                    && let Some(probe) = specialized::probe_auto_orbit(&terminal.circuit, limits)
                {
                    return Ok((ShotRoute::OrbitQuotient(terminal, Box::new(probe)), None));
                }
                if terminal.circuit.save_points().next().is_none()
                    && let Some(plan) = specialized::probe_auto_subspace(&terminal.circuit, limits)
                {
                    return Ok((ShotRoute::Subspace(terminal, Box::new(plan)), None));
                }
                match select_auto_waterfall(
                    kind,
                    &terminal.circuit,
                    limits,
                    AutoWaterfallOptions {
                        has_partial_independence,
                        decomposed: false,
                        allow_below_cap_exact_mps: true,
                        allow_fermionic: true,
                        tensor_observables: None,
                    },
                )
                .expect("tensor_observables is None so waterfall is infallible")
                {
                    AutoWaterfallOutcome::FermionicGaussian { max_rank } => {
                        return Ok((
                            ShotRoute::FermionicGaussian {
                                max_rank,
                                terminal,
                                rule: RouteRule::FermionicGaussian,
                            },
                            None,
                        ));
                    }
                    AutoWaterfallOutcome::Plan(plan, probe) => {
                        if matches!(plan, BackendPlan::Statevector { .. }) {
                            return Ok((ShotRoute::TerminalStatevector(terminal), None));
                        }
                        if plan.supports_native_sampling() {
                            return Ok((ShotRoute::Native(plan, terminal), probe.map(|p| *p)));
                        }
                        return Ok((ShotRoute::TerminalProbabilities(terminal), None));
                    }
                    AutoWaterfallOutcome::Tensor(_, _)
                    | AutoWaterfallOutcome::DecomposedFallback => {
                        unreachable!("disabled in options")
                    }
                }
            }
            ProbabilityRoute::Decomposed(_) if terminal.circuit.num_qubits > 64 => {
                return Ok((ShotRoute::PerShot, None));
            }
            _ => return Ok((ShotRoute::TerminalProbabilities(terminal), None)),
        }
    }
    let terminal = match terminal {
        Some(terminal) if terminal_statevector_candidate(kind, &terminal.circuit, limits) => {
            return Ok((ShotRoute::TerminalStatevector(terminal), None));
        }
        terminal => terminal,
    };
    if matches!(kind, BackendKind::StabilizerRank) && circuit.has_t_gates() {
        return Ok((ShotRoute::StabilizerRank, None));
    }
    if let BackendKind::FermionicGaussian { max_rank } = *kind {
        validate_explicit_backend(kind, circuit, limits)?;
        let terminal = terminal.unwrap_or_else(|| TerminalCircuit {
            circuit: circuit.without_measurements(),
            meas_map: circuit.measurement_map(),
        });
        return Ok((
            ShotRoute::FermionicGaussian {
                max_rank,
                terminal,
                rule: RouteRule::ExplicitBackend,
            },
            None,
        ));
    }
    if terminal_only
        || kind.is_density_matrix() && circuit.has_terminal_measurements_under_reset_channel()
    {
        let terminal = terminal.unwrap_or_else(|| TerminalCircuit {
            circuit: circuit.without_measurements(),
            meas_map: circuit.measurement_map(),
        });
        return Ok(
            match decide_native_with_probe(kind, &terminal.circuit, true, limits)? {
                (Some(plan), probe) => (ShotRoute::Native(plan, terminal), probe),
                (None, _)
                    if terminal.circuit.num_qubits > 64
                        && matches!(
                            plan_probability_route(kind, &terminal.circuit, limits),
                            ProbabilityRoute::Decomposed(_)
                        ) =>
                {
                    (ShotRoute::PerShot, None)
                }
                (None, _) => (ShotRoute::TerminalProbabilities(terminal), None),
            },
        );
    }
    Ok((ShotRoute::PerShot, None))
}

pub(in crate::sim) enum NoisyRoute {
    Mixture,
    /// The circuit samples as it stands, or as the rewrite of a dynamic one to
    /// terminal measurements.
    Compiled(Option<Box<compiled::DeferredCircuit>>),
    Trajectory(BackendPlan),
}

pub(in crate::sim) fn decide_noisy(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<NoisyRoute> {
    noise_model.validate_for(circuit)?;

    if kind.is_density_matrix() {
        noise::validate_mixture_inputs(circuit, Some(noise_model), None)?;
        return Ok(NoisyRoute::Mixture);
    }

    check_noisy_per_shot(kind, circuit, noise_model, limits)?;

    if noise_model.has_only_pauli_channels() && is_clifford_sampler_kind(kind) {
        if supports_compiled_measurement_sampling(circuit) {
            return Ok(NoisyRoute::Compiled(None));
        }
        if let Ok(deferred) = compiled::defer_noisy_circuit(circuit, noise_model) {
            return Ok(NoisyRoute::Compiled(Some(Box::new(deferred))));
        }
    }

    trajectory_plan(kind, circuit, noise_model, limits).map(NoisyRoute::Trajectory)
}

/// The trajectory plan for a dynamic program under noise: `summary` is the
/// program's summary circuit and `channels` every event its blocks and runtime
/// rotations carry.
pub(in crate::sim) fn decide_noisy_program(
    kind: &BackendKind,
    summary: &Circuit,
    channels: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    check_noisy_per_shot(kind, summary, channels, limits)?;
    trajectory_plan(kind, summary, channels, limits)
}

pub(in crate::sim) fn decide_noisy_initial_state(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    start: StartState<'_>,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    check_noisy_per_shot(kind, circuit, noise_model, limits)?;
    let plan = initial_state_plan(kind, circuit.num_qubits, start, limits)?;
    validate_trajectory_plan(plan, kind, circuit, noise_model, limits)
}

/// Reject a kind that cannot run `noise_model`'s channels on `circuit` one pure
/// state per shot.
fn check_noisy_per_shot(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<()> {
    if !kind.supports_noisy_per_shot() {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "this backend holds no per-shot pure state to inject noise into; select \
                     DensityMatrix for the exact mixed state, or a backend that evolves one \
                     state per trajectory"
                .into(),
        });
    }

    let is_stabilizer_kind = kind.is_stabilizer_family();

    if is_stabilizer_kind && !noise_model.has_only_pauli_channels() {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: format!(
                "stabilizer backends only support Pauli/depolarizing noise; use {} for amplitude damping, phase damping, thermal relaxation, or custom Kraus",
                BackendKind::general_noise_backend_names()
            ),
        });
    }

    if !noise_model.has_only_pauli_channels() && !kind.supports_general_noise() {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: format!(
                "non-Pauli noise requires {}",
                BackendKind::general_noise_backend_names()
            ),
        });
    }

    if is_stabilizer_kind && !circuit.is_clifford_only() {
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "circuit contains non-Clifford gates".into(),
        });
    }

    validate_explicit_backend(kind, circuit, limits)?;
    Ok(())
}

/// Whether `width`-qubit trajectories under `noise` run faster on an exact MPS within
/// [`dispatch::AUTO_NOISY_EXACT_MPS_MAX_BOND`] than on the host statevector.
fn noise_favors_low_bond_mps(width: usize, noise: &NoiseModel) -> bool {
    if noise.has_only_pauli_channels() {
        return width >= dispatch::MIN_NOISY_EXACT_MPS_PAULI_QUBITS;
    }
    width >= dispatch::MIN_NOISY_EXACT_MPS_DAMPING_QUBITS
        && noise
            .damping_event_rate()
            .is_some_and(|rate| rate >= dispatch::MIN_NOISY_EXACT_MPS_JUMP_RATE)
}

fn trajectory_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    let mut plan = if kind.is_auto() && !noise_model.has_only_pauli_channels() {
        general_noise_plan(kind, circuit, noise_model, limits)
    } else {
        resolve_backend(kind, circuit, false, limits)
    };
    if kind.is_auto() {
        if matches!(plan, BackendPlan::RealStatevector { .. }) {
            let family = if circuit.num_qubits <= limits.statevector_qubits.value {
                Family::Statevector
            } else {
                Family::Mps
            };
            plan = plan_for_family(kind, family, circuit.num_qubits, limits);
        }
        if matches!(plan, BackendPlan::Statevector { .. })
            && !plan.is_gpu()
            && noise_favors_low_bond_mps(circuit.num_qubits, noise_model)
            && let Some(bound) = dispatch::exact_mps_bond_bound(
                circuit,
                dispatch::AUTO_NOISY_EXACT_MPS_MAX_BOND.min(limits.auto_mps_bond_dim.value),
            )
        {
            plan = BackendPlan::Mps {
                max_bond_dim: (bound * dispatch::AUTO_NOISY_MPS_CAP_HEADROOM)
                    .min(limits.auto_mps_bond_dim.value),
                exact: false,
            };
        }
    }
    validate_trajectory_plan(plan, kind, circuit, noise_model, limits)
}

fn validate_trajectory_plan(
    plan: BackendPlan,
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    #[cfg(not(feature = "distributed"))]
    let _ = kind;
    // Noise events are indexed per instruction, so trajectories apply the
    // stream raw and no lowering pass can run. The statevector applies a QFT
    // block and a Pauli rotation natively (its device path lowers the rotation
    // inline); any other backend is rejected before a shot starts.
    if !matches!(plan, BackendPlan::Statevector { .. }) {
        use crate::gates::Gate;
        let has = |wide: fn(&Gate) -> bool| {
            crate::circuit::any_gate(&circuit.instructions, &mut |gate| wide(gate))
        };
        let lowerings = [
            has(|gate| matches!(gate, Gate::QftBlock { .. }))
                .then_some("circuit::expand_qft_blocks"),
            has(|gate| matches!(gate, Gate::PauliRot(_)))
                .then_some("circuit::expand_pauli_rotations"),
        ];
        let lowerings: Vec<&str> = lowerings.into_iter().flatten().collect();
        if !lowerings.is_empty() {
            return Err(crate::error::PrismError::IncompatibleBackend {
                backend: format!("{:?}", plan.resolved()),
                reason: format!(
                    "noisy trajectories apply the instruction stream raw so noise events \
                     stay aligned to it, which leaves no room for the lowering this backend \
                     needs; run on the statevector, or expand the circuit with {} and attach \
                     the noise model to the expanded circuit",
                    lowerings.join(" and ")
                ),
            });
        }
    }
    // A correlated two-qubit Kraus branch reads a two-qubit reduced density
    // matrix. Without this the model clears every routing gate and fails part
    // way through the first shot, on a backend an Auto route may have picked
    // for the caller.
    if noise_model.has_two_qubit_kraus() && !plan.supports_two_qubit_kraus(limits) {
        #[cfg(feature = "distributed")]
        const PAIR_ROUTES: &str =
            "a statevector, sparse, factored, MPS, tensor network or distributed statevector";
        #[cfg(not(feature = "distributed"))]
        const PAIR_ROUTES: &str = "a statevector, sparse, factored, MPS or tensor network";
        return Err(crate::error::PrismError::IncompatibleBackend {
            backend: format!("{:?}", plan.resolved()),
            reason: format!(
                "a two-qubit Kraus channel needs the pair's reduced density matrix its \
                 branch probabilities are drawn from, and a kernel for the branch operator, \
                 which is not unitary. A tableau and a product state have no such kernel; \
                 run on {PAIR_ROUTES} route, or evaluate the channel exactly on \
                 BackendKind::DensityMatrix"
            ),
        });
    }
    // A two-qubit Kraus branch on the distributed statevector reads the pair's block
    // under the export cap, gathering the whole state when the pair cannot sit in the
    // local slice.
    #[cfg(feature = "distributed")]
    if let Some(target) = kind.distributed_target()
        && noise_model.has_two_qubit_kraus()
    {
        let name = crate::backend::distributed_statevector::BACKEND_NAME;
        crate::backend::reduced_density::reduced_density_side(name, 2, limits)?;
        let rank_bits = target.context.size().trailing_zeros() as usize;
        if circuit.num_qubits.saturating_sub(rank_bits) < 2 {
            crate::backend::dense_statevector_len(
                name,
                "statevector export",
                circuit.num_qubits,
                limits,
            )?;
        }
    }
    Ok(plan)
}
