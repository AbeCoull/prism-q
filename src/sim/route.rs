//! Shared route decisions and prepared contraction plans.

use super::*;
use clifford_register::RegisterExpectations;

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

/// Width from which an `Auto` expectation terminal tries the scalar tensor
/// path first. Below it the statevector run takes a few milliseconds and the
/// bounded dry run that decides the route would cost as much as the run.
/// Bracketed by `expectation/pauli_sum` (`16` against `18` and `20`).
#[cfg(not(prism_lowered_thresholds))]
pub(super) const TENSOR_ROUTE_MIN_QUBITS: usize = 18;
#[cfg(prism_lowered_thresholds)]
pub(super) const TENSOR_ROUTE_MIN_QUBITS: usize = 4;

/// The scalar tensor route for an `Auto` expectation terminal under the
/// statevector cap: `None` below [`TENSOR_ROUTE_MIN_QUBITS`], on a circuit the
/// scalar network cannot hold, or when any observable's bounded greedy plan
/// crosses the peak bound, so the caller takes its dense route. Observables
/// are validated first, so a bad one errors before any dry run.
pub(super) fn decide_tensor_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<Result<crate::backend::tensornetwork::BoundedExpectations>> {
    if circuit.num_qubits < TENSOR_ROUTE_MIN_QUBITS || observables.is_empty() {
        return None;
    }
    if let Err(e) = validate_observables(observables, circuit.num_qubits) {
        return Some(Err(e));
    }
    let planned = match crate::backend::tensornetwork::plan_bounded_expectations(
        circuit,
        observables,
        crate::backend::tensornetwork::AUTO_EXPECTATION_PEAK_BOUND,
        usize::MAX,
    )? {
        Ok(planned) => planned,
        Err(e) => return Some(Err(e)),
    };
    Some(Ok(planned.with_limits(limits)))
}

/// MPS work per observable, in [`mps_apply_cost`] units, from which an `Auto`
/// expectation above the statevector cap plans the scalar tensor route before
/// running MPS, about 5 ms of MPS time per observable on one thread. Eight local
/// observables on a four-layer brickwork stay under it at any width, and on an
/// eight-layer one up to 64 qubits.
/// Bracketed by `auto/expectation_above_cap` (`su4_brick_d4/64` and `brickwork_d8_local/64` against `brickwork_d8_local/128`).
const TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE: f64 = 18e3;

/// Block-start cuts per observable from which the same route also weighs circuits under
/// the estimate floor. At small bonds each block costs the MPS run about 12 us on
/// one thread, which the estimate's cube term does not see, while a shallow cone keeps
/// the contraction near 1.3 ms for eight observables at any width.
/// Bracketed by `auto/expectation_above_cap` (`rcs_d4/64` and `su4_brick_d4/64` at 15.75
/// against `rcs_d4/128` at 31.75).
const TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE: usize = 24;

/// Block-start cuts per entangling gate in the observables' light cones that a circuit
/// let through on [`TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE`] alone must reach before the
/// dry run. The MPS run pays for every block and the contraction for the cones, and on
/// four-layer brickworks the speedup tracks about 0.75 times this ratio; a ladder or a
/// deep brickwork, whose cones spread across the chain, would decline in the planner
/// after 1 to 4 ms of dry run.
/// Bracketed by `auto/expectation_above_cap` (`rcs_d4/128` against `brickwork_d8_local/64`).
const TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE: usize = 1;

/// Fixed [`mps_apply_cost`] units per observable for scalar tensor planning
/// (`plan_pairs`), subtracted from `mps_cost` before converting the remaining
/// MPS budget into planned element budget.
const TENSOR_PLAN_MPS_COST_PER_OBSERVABLE: f64 = 4_000.0;

/// [`mps_apply_cost`] units one planned tensor-network element costs: 60 to
/// 140 ns per element contracted against 50 to 70 ns per unit on brickwork
/// circuits, both on one thread.
/// Bracketed by `auto/expectation_above_cap` (`brickwork_d8_local/128` against `brickwork_d10_zz/48`).
const TENSOR_ELEMENT_MPS_COST: f64 = 0.5;

/// The scalar tensor route for an `Auto` expectation above the statevector cap,
/// where the alternative is the MPS `Auto` resolves to rather than a dense run.
/// `None` when `Auto` resolves to another backend, when the MPS estimate is
/// under [`TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE`] per observable and the block count
/// either under [`TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE`] per observable or under
/// [`TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE`] per cone gate, when planning overhead
/// exceeds the MPS estimate, or when the planned contraction would cost more than
/// the remaining MPS estimate or hold an intermediate over the tensor peak cap. The
/// dry run stops as soon as the planned elements overspend, so a declined plan costs
/// a fraction of the MPS run.
pub(super) fn decide_tensor_over_mps_for_plan(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    plan: &BackendPlan,
    limits: &ResolvedLimits,
) -> Option<Result<crate::backend::tensornetwork::BoundedExpectations>> {
    if observables.is_empty() || !matches!(plan, BackendPlan::Mps { .. }) {
        return None;
    }
    let (mps_cost, block_cuts) = mps_apply_cost(circuit, limits.auto_mps_bond_dim.value);
    let over_cost = mps_cost >= TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE * observables.len() as f64;
    if !over_cost && block_cuts < TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE * observables.len() {
        return None;
    }
    if let Err(e) = validate_observables(observables, circuit.num_qubits) {
        return Some(Err(e));
    }
    let remaining_mps_cost =
        mps_cost - TENSOR_PLAN_MPS_COST_PER_OBSERVABLE * observables.len() as f64;
    if remaining_mps_cost <= 0.0 {
        return None;
    }
    let cone_limit = block_cuts / TENSOR_ROUTE_MPS_BLOCKS_PER_CONE_GATE;
    if !over_cost
        && crate::backend::tensornetwork::cone_entangling_gates(circuit, observables, cone_limit)
            > cone_limit
    {
        return None;
    }
    let planned = match crate::backend::tensornetwork::plan_bounded_expectations(
        circuit,
        observables,
        limits.tn_peak_elements(),
        (remaining_mps_cost / TENSOR_ELEMENT_MPS_COST) as usize,
    )? {
        Ok(planned) => planned,
        Err(e) => return Some(Err(e)),
    };
    Some(Ok(planned.with_limits(limits)))
}

#[cfg(test)]
pub(super) fn decide_tensor_over_mps(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<Result<crate::backend::tensornetwork::BoundedExpectations>> {
    if observables.is_empty() {
        return None;
    }
    let (mps_cost, block_cuts) = mps_apply_cost(circuit, limits.auto_mps_bond_dim.value);
    let over_cost = mps_cost >= TENSOR_ROUTE_MPS_COST_PER_OBSERVABLE * observables.len() as f64;
    if !over_cost && block_cuts < TENSOR_ROUTE_MPS_BLOCKS_PER_OBSERVABLE * observables.len() {
        return None;
    }
    let (_, has_partial_independence) = analyze_independence(circuit);
    let ExecutionPlan::Backend(plan) = resolve(
        &BackendKind::Auto,
        circuit,
        has_partial_independence,
        limits,
    ) else {
        return None;
    };
    decide_tensor_over_mps_for_plan(circuit, observables, &plan, limits)
}

/// Statevector instruction-amplitudes that one register amplitude costs per pass over
/// the Clifford register. With AVX2/NEON and Rayon parallelism on the dense register
/// kernels, `stabilizer_rank/stab_rank_scrambled/24q_24t` runs at about 0.19 ns per
/// register amplitude pass against 0.025 ns per instruction-amplitude on
/// `stabilizer_rank/statevector_probs/24q_24t`, a ratio near 7.5 (down from 13 to 24
/// when the dense register ran serially).
/// Bracketed by `auto/clifford_t_price` (register side only).
#[cfg(not(prism_lowered_thresholds))]
pub(super) const REGISTER_PASS_STATEVECTOR_AMPLITUDES: f64 = 8.0;
#[cfg(prism_lowered_thresholds)]
pub(super) const REGISTER_PASS_STATEVECTOR_AMPLITUDES: f64 = 1.0;

#[cfg(test)]
thread_local! {
    pub(super) static REGISTER_DRY_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Register work in statevector instruction-amplitudes: `rotation_work` amplitudes swept
/// by the T rotations plus about `3 (min(width, measured) + 1)` passes over `2^width`
/// amplitudes to diagonalize the measured rows.
fn clifford_register_work(width: usize, rotation_work: f64, measured: usize) -> f64 {
    let passes = 3 * (width.min(measured) + 1);
    REGISTER_PASS_STATEVECTOR_AMPLITUDES * (rotation_work + (passes << width) as f64)
}

/// Whether `Auto` samples the terminal measurements of `circuit` from the Clifford
/// register: a unitary Clifford+T circuit from [`MIN_AUTO_CLIFFORD_REGISTER_QUBITS`]
/// qubits whose register splits into parts the sampler takes. Within the statevector cap
/// the register must also cost less than the dense run over each independent block. When
/// a block passes the cap no dense run is exact, so a register that splits is taken
/// whatever the cap.
fn below_cap_sparse_cap(n: usize) -> usize {
    (1usize << n.saturating_sub(10)).clamp(fingerprint::SMALL_SPARSE_SUPPORT_CAP, 4_096)
}

fn auto_sparse_beats_clifford_register(circuit: &Circuit, limits: &ResolvedLimits) -> bool {
    let n = circuit.num_qubits;
    if n < fingerprint::MIN_BELOW_CAP_SPARSE_QUBITS
        || !circuit.has_entangling_gates()
        || circuit.is_clifford_only()
        || !circuit.has_terminal_measurements_only()
        || circuit.save_points().next().is_some()
    {
        return false;
    }
    let fp = fingerprint::CircuitFingerprint::analyze(circuit, 0);
    fp.has_exact_small_support() && fp.log2_support_bound <= limits.sparse_qubits.value
}

/// True when the Clifford plus T register route should handle `circuit` under `Auto`.
///
/// A bound from the T count decides most circuits. The rest take a tableau dry run that
/// plans the split.
pub(super) fn decide_clifford_register(circuit: &Circuit, limits: &ResolvedLimits) -> bool {
    let n = circuit.num_qubits;
    if n < MIN_AUTO_CLIFFORD_REGISTER_QUBITS
        || !circuit.has_terminal_measurements_only()
        || circuit.has_resets()
    {
        return false;
    }
    let Some(t) = auto_clifford_t_count(circuit) else {
        return false;
    };
    let blocks = analyze_independence(circuit).0.map(|(blocks, _)| blocks);
    let widest_block = blocks.as_ref().map_or(n, |blocks| {
        blocks.iter().map(|block| block.len()).max().unwrap_or(0)
    });
    let instructions = circuit.instructions.len();
    let dense = (widest_block <= limits.statevector_qubits.value).then(|| {
        let work = match &blocks {
            Some(blocks) => blocks.iter().fold(0usize, |work, block| {
                work.saturating_add(statevector_work(instructions, block.len()))
            }),
            None => statevector_work(instructions, n),
        };
        work as f64
    });
    register_wins(t, n, measured_qubits(circuit), dense, || {
        stabilizer_rank::terminal_split_work(circuit)
    })
}

fn measured_qubits(circuit: &Circuit) -> usize {
    let mut is_measured = vec![false; circuit.num_qubits];
    for (q, _) in circuit.measurement_map() {
        is_measured[q] = true;
    }
    is_measured.iter().filter(|&&m| m).count()
}

/// Whether a register on `qubits` qubits under `t` T gates, `measured` of them read, costs
/// less than `dense` statevector work, or splits when `dense` is `None` because no dense
/// run is exact. Up to [`clifford_register::MAX_REGISTER_QUBITS`] register qubits every
/// part is held whole, so the bound `min(t, qubits)` prices the register unsplit. Past
/// it, `split` plans the split on the tableau and returns its work in register amplitude
/// updates, `None` when the split declines.
fn register_wins(
    t: usize,
    qubits: usize,
    measured: usize,
    dense: Option<f64>,
    split: impl FnOnce() -> Option<f64>,
) -> bool {
    let max_width = clifford_register::MAX_REGISTER_QUBITS;
    let bound = t.min(qubits);
    let Some(dense) = dense else {
        if bound <= max_width {
            return true;
        }
        #[cfg(test)]
        REGISTER_DRY_RUNS.with(|runs| runs.set(runs.get() + 1));
        return split().is_some();
    };
    if bound <= max_width
        && clifford_register_work(bound, ((t - bound + 2) << bound) as f64, measured) < dense
    {
        return true;
    }
    #[cfg(test)]
    REGISTER_DRY_RUNS.with(|runs| runs.set(runs.get() + 1));
    split().is_some_and(|work| REGISTER_PASS_STATEVECTOR_AMPLITUDES * work < dense)
}

/// Narrowest circuit whose `Auto` expectation values and marginals the product-gauge
/// register may take under the statevector cap; below it the dense run takes microseconds.
/// No bench row brackets this yet.
#[cfg(not(prism_lowered_thresholds))]
pub(crate) const MIN_AUTO_REGISTER_EXPECTATION_QUBITS: usize = 12;
#[cfg(prism_lowered_thresholds)]
pub(crate) const MIN_AUTO_REGISTER_EXPECTATION_QUBITS: usize = 4;

/// Most qubits whose joint distribution `Auto` reads off the product-gauge register, as
/// the Walsh transform of one expectation value per subset.
const MAX_REGISTER_SUBSET_QUBITS: usize = 10;

/// The product-gauge register plan for `Auto` expectation values of `observables` on a
/// unitary Clifford+T circuit holding a T gate. Above the statevector cap any exact plan is
/// taken. Under it the circuit must reach [`MIN_AUTO_REGISTER_EXPECTATION_QUBITS`] and the
/// tableau plus the parts must cost less than the dense run; the tableau is priced from
/// the circuit size before it is built, at about `(instructions + t n) n` letter updates.
pub(super) fn decide_register_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Option<RegisterExpectations> {
    let t = auto_clifford_t_count(circuit)?;
    let n = circuit.num_qubits;
    let instructions = circuit.instructions.len();
    let dense =
        (n <= limits.statevector_qubits.value).then(|| statevector_work(instructions, n) as f64);
    let tableau = REGISTER_PASS_STATEVECTOR_AMPLITUDES * ((instructions + t * n) * n) as f64;
    if dense.is_some_and(|dense| n < MIN_AUTO_REGISTER_EXPECTATION_QUBITS || tableau >= dense) {
        return None;
    }
    let plan = stabilizer_rank::register_expectations(circuit, observables)?;
    match dense {
        Some(dense) if tableau + REGISTER_PASS_STATEVECTOR_AMPLITUDES * plan.work() >= dense => {
            None
        }
        _ => Some(plan),
    }
}

/// The register plan for the joint distribution over `qubits` of a unitary Clifford+T
/// circuit under `Auto`: `<Z_S>` for every nonempty subset `S`, `S` read as a bitmask over
/// `qubits` and counted from 1. `None` past [`MAX_REGISTER_SUBSET_QUBITS`] qubits or where
/// [`decide_register_expectations`] declines.
pub(crate) fn decide_register_subset(
    circuit: &Circuit,
    qubits: &[usize],
    limits: &ResolvedLimits,
) -> Option<RegisterExpectations> {
    if qubits.len() > MAX_REGISTER_SUBSET_QUBITS || has_nonunitary_or_classical_ops(circuit) {
        return None;
    }
    let observables: Vec<Vec<PauliTerm>> = (1..1usize << qubits.len())
        .map(|subset| {
            qubits
                .iter()
                .enumerate()
                .filter(|&(i, _)| (subset >> i) & 1 == 1)
                .map(|(_, &q)| PauliTerm::z(q))
                .collect()
        })
        .collect();
    decide_register_expectations(circuit, &observables, limits)
}

/// How `Auto` samples a Clifford+T circuit with a mid-circuit measurement, a guard or a
/// reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MidCircuitRoute {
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
fn walk_histories(circuit: &Circuit, shots: usize) -> usize {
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
    let reachable = 1usize.checked_shl(splits as u32).unwrap_or(usize::MAX);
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
pub(super) fn decide_mid_circuit_clifford_t(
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

pub(super) fn contract_tensor(
    planned: crate::backend::tensornetwork::BoundedExpectations,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    planned.contract(limits).map(|values| {
        analytic_expectations(values, RunMetadata::exact(ResolvedBackend::TensorNetwork))
    })
}

pub(super) struct TerminalCircuit {
    pub(super) circuit: Circuit,
    pub(super) meas_map: Vec<(usize, usize)>,
}

pub(super) enum ShotRoute {
    Compiled(Option<Circuit>),
    /// The rewrite to terminal measurements with guarded Paulis that land after sampling.
    Guarded(Box<compiled::DeferredCircuit>),
    TeleportedCompiled(Box<Circuit>),
    TeleportedRegister(Box<Circuit>),
    OrbitQuotient(TerminalCircuit, Box<crate::engines::orbit::OrbitProbe>),
    Subspace(TerminalCircuit, Box<crate::engines::subspace::SubspacePlan>),
    TerminalStatevector(TerminalCircuit),
    Native(BackendPlan, TerminalCircuit),
    TerminalProbabilities(TerminalCircuit),
    StabilizerRank,
    PerShot,
}

#[cfg(test)]
pub(super) fn decide_native(
    kind: &BackendKind,
    circuit: &Circuit,
    sampling: bool,
    limits: &ResolvedLimits,
) -> Result<Option<BackendPlan>> {
    decide_native_with_probe(kind, circuit, sampling, limits).map(|(plan, _)| plan)
}

pub(super) fn decide_native_with_probe(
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
            && let Some(probe) = dispatch::sparse_support_probe(circuit, sparse_cap, limits)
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
            tensor_observables: None,
        },
    )
    .expect("tensor_observables is None so waterfall is infallible")
    {
        AutoWaterfallOutcome::Plan(plan, probe) => (plan, probe.map(|p| *p)),
        AutoWaterfallOutcome::Tensor(_, _) | AutoWaterfallOutcome::DecomposedFallback => {
            unreachable!("disabled in options")
        }
    }
}

pub(super) fn decide_shots_with_probe(
    kind: &BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    limits: &ResolvedLimits,
) -> Result<(ShotRoute, Option<crate::backend::sparse::SparseBackend>)> {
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
                let (plan, probe) = select_auto_backend_plan_with_probe(
                    kind,
                    &terminal.circuit,
                    has_partial_independence,
                    true,
                    limits,
                );
                if matches!(plan, BackendPlan::Statevector { .. }) {
                    return Ok((ShotRoute::TerminalStatevector(terminal), None));
                }
                if plan.supports_native_sampling() {
                    return Ok((ShotRoute::Native(plan, terminal), probe));
                }
                return Ok((ShotRoute::TerminalProbabilities(terminal), None));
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

pub(super) enum CommonObservableRoute {
    Stochastic(usize),
    Deterministic(SpdTruncation),
    Register(Box<RegisterExpectations>),
    TeleportedClifford(Box<Circuit>),
    TeleportedRegister(Box<RegisterExpectations>),
    HypergraphC3(Box<crate::engines::cubic_phase::HypergraphC3>),
    OrbitQuotient(Box<crate::engines::orbit::OrbitProbe>),
    Subspace(Box<crate::engines::subspace::SubspacePlan>),
    SparseProbed(Box<crate::backend::sparse::SparseBackend>),
    Tensor(
        crate::backend::tensornetwork::BoundedExpectations,
        RouteRule,
    ),
    Native(BackendPlan),
}

pub(super) struct TaperedExpectationRoute {
    pub(super) tapered: crate::circuit::tapering::TaperedCircuit,
    pub(super) inner: ExpectationRoute,
}

pub(super) enum ExpectationRoute {
    Common(CommonObservableRoute),
    Statevector,
    Tapered(Box<TaperedExpectationRoute>),
}

pub(super) fn decide_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Result<ExpectationRoute> {
    require_unitary_expectation_circuit(kind, circuit)?;
    validate_observables(observables, circuit.num_qubits)?;
    match kind {
        BackendKind::StochasticPauli { num_samples } => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Stochastic(*num_samples),
        )),
        BackendKind::DeterministicPauli { truncation } => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Deterministic(*truncation),
        )),
        _ if (kind.is_auto() || kind.is_stabilizer_family()) && circuit.is_clifford_only() => {
            Ok(ExpectationRoute::Common(
                CommonObservableRoute::Deterministic(SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0,
                }),
            ))
        }
        _ if kind.is_auto() => {
            if !circuit.has_entangling_gates() {
                return Ok(ExpectationRoute::Common(CommonObservableRoute::Native(
                    BackendPlan::ProductState,
                )));
            }
            let prefer_sparse = auto_sparse_beats_clifford_register(circuit, limits);
            if !prefer_sparse
                && let Some(plan) = decide_register_expectations(circuit, observables, limits)
            {
                return Ok(ExpectationRoute::Common(CommonObservableRoute::Register(
                    Box::new(plan),
                )));
            }
            if !prefer_sparse && let Some(rewritten) = specialized::try_auto_zx_teleport(circuit) {
                if rewritten.is_clifford_only() {
                    return Ok(ExpectationRoute::Common(
                        CommonObservableRoute::TeleportedClifford(Box::new(rewritten)),
                    ));
                }
                if let Some(plan) = decide_register_expectations(&rewritten, observables, limits) {
                    return Ok(ExpectationRoute::Common(
                        CommonObservableRoute::TeleportedRegister(Box::new(plan)),
                    ));
                }
            }
            if let Some(hg) =
                specialized::decide_hypergraph_expectations(circuit, observables.len(), limits)
            {
                return Ok(ExpectationRoute::Common(
                    CommonObservableRoute::HypergraphC3(Box::new(hg)),
                ));
            }
            if !observables.is_empty()
                && specialized::observables_are_orbit_supported(observables)
                && let Some(probe) = specialized::probe_auto_orbit(circuit, limits)
            {
                return Ok(ExpectationRoute::Common(
                    CommonObservableRoute::OrbitQuotient(Box::new(probe)),
                ));
            }
            if let Some(plan) = specialized::probe_auto_subspace(circuit, limits) {
                return Ok(ExpectationRoute::Common(CommonObservableRoute::Subspace(
                    Box::new(plan),
                )));
            }
            let base_route =
                decide_auto_waterfall_expectations(kind, circuit, observables, limits)?;
            let wants_taper = matches!(
                base_route,
                ExpectationRoute::Statevector
                    | ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::RealStatevector { .. }
                    ))
            ) || (circuit.num_qubits > limits.statevector_qubits.value
                && matches!(
                    base_route,
                    ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::Mps { .. }
                    ))
                ));
            if wants_taper
                && let Some((tapered, _)) = crate::circuit::tapering::taper_circuit(
                    circuit,
                    None,
                    None,
                    crate::circuit::tapering::TaperOptions::for_statevector(
                        limits.statevector_qubits.value,
                    ),
                )
                && tapered.circuit.num_qubits <= limits.statevector_qubits.value
            {
                let inner = match &base_route {
                    ExpectationRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::RealStatevector { .. },
                    )) => {
                        if let Some(gpu_real) =
                            dispatch::try_auto_gpu_real_plan(kind, &tapered.circuit, false, limits)
                        {
                            ExpectationRoute::Common(CommonObservableRoute::Native(gpu_real))
                        } else if specialized::auto_below_cap_cpu_real_eligible(&tapered.circuit) {
                            ExpectationRoute::Common(CommonObservableRoute::Native(
                                BackendPlan::RealStatevector {
                                    accel: dispatch::Accel::Cpu,
                                },
                            ))
                        } else {
                            ExpectationRoute::Statevector
                        }
                    }
                    _ => ExpectationRoute::Statevector,
                };
                return Ok(ExpectationRoute::Tapered(Box::new(
                    TaperedExpectationRoute { tapered, inner },
                )));
            }
            Ok(base_route)
        }
        BackendKind::Statevector => Ok(ExpectationRoute::Statevector),
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => Ok(ExpectationRoute::Statevector),
        BackendKind::DensityMatrix => {
            if let Some((tapered, _)) = crate::circuit::tapering::taper_circuit(
                circuit,
                None,
                None,
                crate::circuit::tapering::TaperOptions::for_density_matrix(
                    limits.density_matrix_qubits.value,
                ),
            ) && tapered.circuit.num_qubits <= limits.density_matrix_qubits.value
            {
                let inner = decide_native_expectations(kind, &tapered.circuit, limits)
                    .map(|plan| ExpectationRoute::Common(CommonObservableRoute::Native(plan)))?;
                return Ok(ExpectationRoute::Tapered(Box::new(
                    TaperedExpectationRoute { tapered, inner },
                )));
            }
            decide_native_expectations(kind, circuit, limits)
                .map(|plan| ExpectationRoute::Common(CommonObservableRoute::Native(plan)))
        }
        BackendKind::TensorNetwork => {
            validate_explicit_backend(kind, circuit, limits)?;
            Ok(ExpectationRoute::Common(CommonObservableRoute::Tensor(
                crate::backend::tensornetwork::plan_expectations(circuit, observables, limits)?,
                RouteRule::ExplicitBackend,
            )))
        }
        _ => decide_native_expectations(kind, circuit, limits)
            .map(|plan| ExpectationRoute::Common(CommonObservableRoute::Native(plan))),
    }
}

fn decide_auto_waterfall_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Result<ExpectationRoute> {
    let (decompose, partial) = analyze_independence(circuit);
    let has_partial_independence = partial || decompose.is_some();
    match select_auto_waterfall(
        kind,
        circuit,
        limits,
        AutoWaterfallOptions {
            has_partial_independence,
            decomposed: false,
            allow_below_cap_exact_mps: true,
            tensor_observables: Some(observables),
        },
    )? {
        AutoWaterfallOutcome::Tensor(planned, rule) => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Tensor(planned, rule),
        )),
        AutoWaterfallOutcome::Plan(_, Some(sparse)) => Ok(ExpectationRoute::Common(
            CommonObservableRoute::SparseProbed(sparse),
        )),
        AutoWaterfallOutcome::Plan(BackendPlan::Statevector { .. }, None) => {
            Ok(ExpectationRoute::Statevector)
        }
        AutoWaterfallOutcome::Plan(plan, None) => Ok(ExpectationRoute::Common(
            CommonObservableRoute::Native(plan),
        )),
        AutoWaterfallOutcome::DecomposedFallback => {
            unreachable!("decomposed is false")
        }
    }
}

pub(super) fn decide_native_expectations(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    validate_explicit_backend(kind, circuit, limits)?;
    let (_, partial) = analyze_independence(circuit);
    let ExecutionPlan::Backend(plan) = resolve(kind, circuit, partial, limits) else {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "expectation values need a backend that holds a state; the stabilizer-rank route returns probabilities only".into(),
        });
    };
    Ok(plan)
}

pub(super) fn expectation_rule(route: &ExpectationRoute, kind: &BackendKind) -> RouteRule {
    match route {
        ExpectationRoute::Common(common) => match common {
            CommonObservableRoute::Tensor(_, rule) => *rule,
            CommonObservableRoute::Register(_) => RouteRule::CliffordRegister,
            CommonObservableRoute::TeleportedClifford(_)
            | CommonObservableRoute::TeleportedRegister(_) => RouteRule::ZxPhaseTeleport,
            CommonObservableRoute::HypergraphC3(_) => RouteRule::CubicPhaseHypergraph,
            CommonObservableRoute::OrbitQuotient(_) => RouteRule::OrbitSymmetry,
            CommonObservableRoute::Native(BackendPlan::RealStatevector { .. })
                if kind.is_auto() =>
            {
                RouteRule::RealStatevector
            }
            CommonObservableRoute::Deterministic(truncation)
                if !truncation.can_discard() && kind.is_auto() =>
            {
                RouteRule::SpdExact
            }
            _ if !kind.is_auto() => RouteRule::ExplicitBackend,
            _ => RouteRule::Default,
        },
        ExpectationRoute::Statevector if !kind.is_auto() => RouteRule::ExplicitBackend,
        ExpectationRoute::Statevector => RouteRule::Default,
        ExpectationRoute::Tapered(tr) => expectation_rule(&tr.inner, kind),
    }
}

pub(super) enum MarginalRoute {
    Common(CommonObservableRoute),
    Spd { budget: Option<usize> },
    Probabilities,
}

pub(super) fn decide_marginals(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<MarginalRoute> {
    match kind {
        BackendKind::StochasticPauli { num_samples } => {
            validate_pauli_marginal_backend(kind, circuit)?;
            return Ok(MarginalRoute::Common(CommonObservableRoute::Stochastic(
                *num_samples,
            )));
        }
        BackendKind::DeterministicPauli { truncation } => {
            validate_pauli_marginal_backend(kind, circuit)?;
            return Ok(MarginalRoute::Common(CommonObservableRoute::Deterministic(
                *truncation,
            )));
        }
        _ => {}
    }
    let prefer_sparse = kind.is_auto() && auto_sparse_beats_clifford_register(circuit, limits);
    if !prefer_sparse
        && kind.is_auto()
        && supports_pauli_marginal_backend(circuit)
        && circuit.has_t_gates()
    {
        let observables: Vec<Vec<PauliTerm>> = (0..circuit.num_qubits)
            .map(|q| vec![PauliTerm::z(q)])
            .collect();
        if let Some(plan) = decide_register_expectations(circuit, &observables, limits) {
            return Ok(MarginalRoute::Common(CommonObservableRoute::Register(
                Box::new(plan),
            )));
        }
    }
    if !prefer_sparse
        && kind.is_auto()
        && !has_nonunitary_or_classical_ops(circuit)
        && let Some(rewritten) = specialized::try_auto_zx_teleport(circuit)
    {
        if rewritten.is_clifford_only() {
            return Ok(MarginalRoute::Common(
                CommonObservableRoute::TeleportedClifford(Box::new(rewritten)),
            ));
        }
        let observables: Vec<Vec<PauliTerm>> = (0..rewritten.num_qubits)
            .map(|q| vec![PauliTerm::z(q)])
            .collect();
        if let Some(plan) = decide_register_expectations(&rewritten, &observables, limits) {
            return Ok(MarginalRoute::Common(
                CommonObservableRoute::TeleportedRegister(Box::new(plan)),
            ));
        }
    }
    if kind.is_auto()
        && supports_pauli_marginal_backend(circuit)
        && circuit.has_t_gates()
        && circuit.num_qubits >= MIN_QUBITS_FOR_SPD_AUTO
    {
        return Ok(MarginalRoute::Spd {
            budget: (circuit.num_qubits <= limits.statevector_qubits.value)
                .then(|| auto_spd_work_budget(circuit)),
        });
    }
    decide_marginals_after_spd(kind, circuit, limits)
}

pub(super) fn decide_marginals_after_spd(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<MarginalRoute> {
    #[cfg(feature = "distributed")]
    if kind.distributed_target().is_some() {
        return Ok(MarginalRoute::Common(CommonObservableRoute::Native(
            resolve_backend(kind, circuit, false, limits),
        )));
    }
    let unitary_circuit = !has_nonunitary_or_classical_ops(circuit);
    if kind.is_auto() && unitary_circuit {
        if let Some(hg) =
            specialized::decide_hypergraph_expectations(circuit, circuit.num_qubits, limits)
        {
            return Ok(MarginalRoute::Common(CommonObservableRoute::HypergraphC3(
                Box::new(hg),
            )));
        }
        if let Some(probe) = specialized::probe_auto_orbit(circuit, limits) {
            return Ok(MarginalRoute::Common(CommonObservableRoute::OrbitQuotient(
                Box::new(probe),
            )));
        }
        if let Some(plan) = specialized::probe_auto_subspace(circuit, limits) {
            return Ok(MarginalRoute::Common(CommonObservableRoute::Subspace(
                Box::new(plan),
            )));
        }
        let (decomposed, has_partial_independence) =
            match plan_probability_route(kind, circuit, limits) {
                ProbabilityRoute::Direct {
                    has_partial_independence,
                } => (false, has_partial_independence),
                ProbabilityRoute::Decomposed(_) => (true, false),
                ProbabilityRoute::FactoredStabilizer => {
                    return Ok(MarginalRoute::Common(CommonObservableRoute::Native(
                        BackendPlan::FactoredStabilizer,
                    )));
                }
                ProbabilityRoute::TemporalClifford { .. } => {
                    return Ok(MarginalRoute::Probabilities);
                }
            };
        let observables = (0..circuit.num_qubits)
            .map(|q| vec![PauliTerm::z(q)])
            .collect::<Vec<_>>();
        return match select_auto_waterfall(
            kind,
            circuit,
            limits,
            AutoWaterfallOptions {
                has_partial_independence,
                decomposed,
                allow_below_cap_exact_mps: true,
                tensor_observables: Some(&observables),
            },
        )? {
            AutoWaterfallOutcome::Tensor(planned, rule) => Ok(MarginalRoute::Common(
                CommonObservableRoute::Tensor(planned, rule),
            )),
            AutoWaterfallOutcome::Plan(_, Some(sparse)) => Ok(MarginalRoute::Common(
                CommonObservableRoute::SparseProbed(sparse),
            )),
            AutoWaterfallOutcome::Plan(plan, None) => {
                Ok(MarginalRoute::Common(CommonObservableRoute::Native(plan)))
            }
            AutoWaterfallOutcome::DecomposedFallback => Ok(MarginalRoute::Probabilities),
        };
    }
    Ok(
        match decide_native_with_probe(kind, circuit, false, limits)? {
            (Some(_), Some(sparse)) if unitary_circuit => {
                MarginalRoute::Common(CommonObservableRoute::SparseProbed(Box::new(sparse)))
            }
            (Some(plan), _) => MarginalRoute::Common(CommonObservableRoute::Native(plan)),
            (None, _) => MarginalRoute::Probabilities,
        },
    )
}

pub(super) fn decide_diagnostic(
    kind: &BackendKind,
    circuit: &Circuit,
    initial_state: Option<StartState<'_>>,
    diagnostic: Diagnostic,
    limits: &ResolvedLimits,
) -> Result<(BackendPlan, RouteRule)> {
    if let Some(state) = initial_state {
        check_initial_state_len(state, circuit.num_qubits)?;
        return Ok((
            initial_state_plan(kind, circuit.num_qubits, state, limits)?,
            RouteRule::StartState,
        ));
    }
    validate_explicit_backend(kind, circuit, limits)?;
    let (_, partial) = analyze_independence(circuit);
    let mut plan = match resolve(kind, circuit, partial, limits) {
        ExecutionPlan::Backend(plan) => plan,
        ExecutionPlan::StabilizerRank => {
            return Err(stateless_route(kind, diagnostic, "stabilizer-rank"));
        }
        ExecutionPlan::StochasticPauli { .. } => {
            return Err(stateless_route(kind, diagnostic, "stochastic Pauli"));
        }
        ExecutionPlan::DeterministicPauli { .. } => {
            return Err(stateless_route(kind, diagnostic, "deterministic Pauli"));
        }
        ExecutionPlan::PauliPath => return Err(stateless_route(kind, diagnostic, "Pauli path")),
    };
    let mut rule = backend_rule(kind, circuit, &plan);
    if kind.is_auto() && !plan_answers(&plan, diagnostic) {
        if circuit.num_qubits <= limits.statevector_qubits.value {
            plan = plan_for_family(kind, Family::Statevector, circuit.num_qubits, limits);
            rule = RouteRule::DiagnosticReroute;
        } else if matches!(plan, BackendPlan::RealStatevector { .. }) {
            plan = plan_for_family(kind, Family::Mps, circuit.num_qubits, limits);
            rule = RouteRule::DiagnosticReroute;
        }
    }
    Ok((plan, rule))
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

pub(super) enum NoisyRoute {
    Mixture,
    /// The circuit samples as it stands, or as the rewrite of a dynamic one to
    /// terminal measurements.
    Compiled(Option<Box<compiled::DeferredCircuit>>),
    Trajectory(BackendPlan),
}

pub(super) fn decide_noisy(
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
pub(super) fn decide_noisy_program(
    kind: &BackendKind,
    summary: &Circuit,
    channels: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    check_noisy_per_shot(kind, summary, channels, limits)?;
    trajectory_plan(kind, summary, channels, limits)
}

pub(super) fn decide_noisy_initial_state(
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

fn trajectory_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: &NoiseModel,
    limits: &ResolvedLimits,
) -> Result<BackendPlan> {
    let plan = if kind.is_auto() && !noise_model.has_only_pauli_channels() {
        general_noise_plan(kind, circuit, noise_model, limits)
    } else {
        let mut plan = resolve_backend(kind, circuit, false, limits);
        if kind.is_auto() && matches!(plan, BackendPlan::RealStatevector { .. }) {
            plan = if circuit.num_qubits <= limits.statevector_qubits.value {
                plan_for_family(kind, Family::Statevector, circuit.num_qubits, limits)
            } else {
                plan_for_family(kind, Family::Mps, circuit.num_qubits, limits)
            };
        }
        if kind.is_auto()
            && noise_model.has_only_pauli_channels()
            && matches!(plan, BackendPlan::Statevector { .. })
            && !plan.is_gpu()
            && circuit.num_qubits >= super::trajectory::SPLIT_STATEVECTOR_QUBITS
            && let Some(max_bond_dim) = dispatch::exact_mps_bond_bound(
                circuit,
                dispatch::AUTO_NOISY_EXACT_MPS_MAX_BOND.min(limits.auto_mps_bond_dim.value),
            )
        {
            plan = BackendPlan::Mps {
                max_bond_dim,
                exact: false,
            };
        }
        plan
    };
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

#[cfg(test)]
#[path = "route_tests.rs"]
mod tests;
