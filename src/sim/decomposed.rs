//! Independent-subsystem decomposition.
//!
//! Runs each independent block on its own backend, then merges classical bits
//! and factored probabilities into one outcome.

use std::collections::HashSet;

use crate::circuit::{Circuit, Instruction};
use crate::engines::compiled::{BTS_BATCH_SHOTS, compile_measurements};
use crate::error::Result;
use crate::limits::ResolvedLimits;

use super::{
    BackendKind, ExecutionPlan, FactoredBlock, Probabilities, ProbabilityRoute, RunMetadata,
    RunOutcome, ShotRoute, ShotsResult, SimOptions, TerminalCircuit, compiled_metadata,
    dispatch::{BackendPlan, TemporalCliffordPlan},
    execute, execute_circuit, expand_for_backend, fuse_for_backend, packed_shots_to_classical_bits,
    plan_probability_route, plan_temporal_clifford, resolve, run_route, run_shots_for_route,
    run_temporal_clifford, should_use_compiled_clifford_sampling,
};

#[cfg(test)]
thread_local! {
    /// Blocks this thread evolved for a shot request.
    pub(super) static BLOCK_EXECUTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn should_decompose(components: &[Vec<usize>], total_qubits: usize) -> bool {
    let max_block = components.iter().map(|c| c.len()).max().unwrap_or(0);
    max_block + 3 <= total_qubits
}

#[cfg(feature = "parallel")]
const MAX_BLOCK_QUBITS_FOR_PAR: usize = crate::backend::PARALLEL_THRESHOLD_QUBITS;

/// Run block `i` of `k` on `run(i, mix_seed(seed, i))`, across Rayon workers
/// when every block sits below the parallel floor.
fn run_blocks_maybe_par<T: Send>(
    _kind: &BackendKind,
    _components: &[Vec<usize>],
    seed: u64,
    k: usize,
    run: impl Fn(usize, u64) -> Result<T> + Sync,
) -> Vec<Result<T>> {
    #[cfg(feature = "parallel")]
    {
        let all_small = _components
            .iter()
            .all(|c| c.len() < MAX_BLOCK_QUBITS_FOR_PAR);
        #[cfg(feature = "gpu")]
        let all_small = all_small
            && _components
                .iter()
                .all(|c| !super::dispatch::may_resolve_to_gpu(_kind, c.len()));
        if all_small && k >= 2 {
            use rayon::prelude::*;
            crate::backend::init_thread_pool();
            #[cfg(test)]
            super::batch::WORKER_SPLITS.with(|c| c.set(c.get() + 1));
            return (0..k)
                .into_par_iter()
                .map(|i| run(i, super::mix_seed(seed, i)))
                .collect();
        }
    }
    (0..k).map(|i| run(i, super::mix_seed(seed, i))).collect()
}

fn run_subcircuit(
    kind: &BackendKind,
    sub_circuit: &Circuit,
    block_seed: u64,
    opts: &SimOptions,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    let block_kind = if matches!(kind, BackendKind::Auto) {
        BackendKind::Auto
    } else {
        kind.clone()
    };
    super::run_with_internal(block_kind, sub_circuit, block_seed, *opts, limits)
}

pub(super) fn run_decomposed(
    kind: &BackendKind,
    components: &[Vec<usize>],
    circuit: &Circuit,
    seed: u64,
    opts: &SimOptions,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    let partitions = circuit.partition_subcircuits(components);
    let k = partitions.len();

    let block_opts = if circuit.num_qubits >= usize::BITS as usize {
        SimOptions::classical_only()
    } else {
        *opts
    };
    let results: Vec<Result<RunOutcome>> =
        run_blocks_maybe_par(kind, components, seed, k, |i, block_seed| {
            run_subcircuit(kind, &partitions[i].0, block_seed, &block_opts, limits)
        });

    merge_decomposed_results(
        results,
        components,
        &partitions,
        circuit.num_classical_bits,
        circuit.num_qubits,
        opts,
        limits,
    )
}

/// One block's route, settled once for a loop that runs the block per seed.
enum BlockRoute {
    TemporalClifford(Box<TemporalCliffordPlan>),
    Backend { plan: BackendPlan, fused: Circuit },
    Route(ProbabilityRoute),
}

impl BlockRoute {
    fn prepare(kind: &BackendKind, block: &Circuit, limits: &ResolvedLimits) -> Self {
        let has_partial_independence = match plan_probability_route(kind, block, limits) {
            ProbabilityRoute::TemporalClifford {
                has_partial_independence,
            } => match plan_temporal_clifford(kind, block, limits) {
                Some(plan) => return BlockRoute::TemporalClifford(Box::new(plan)),
                None => has_partial_independence,
            },
            ProbabilityRoute::Direct {
                has_partial_independence,
            } => has_partial_independence,
            route => return BlockRoute::Route(route),
        };
        match resolve(kind, block, has_partial_independence, limits) {
            ExecutionPlan::Backend(plan) => {
                let probe = plan.build(0, limits);
                let expanded = expand_for_backend(&*probe, block);
                let fused = fuse_for_backend(&*probe, &expanded).into_owned();
                BlockRoute::Backend { plan, fused }
            }
            _ => BlockRoute::Route(ProbabilityRoute::Direct {
                has_partial_independence,
            }),
        }
    }

    /// What `run_with_internal` returns for `block` on an auto `kind`.
    fn run(
        &self,
        kind: &BackendKind,
        block: &Circuit,
        seed: u64,
        opts: &SimOptions,
        limits: &ResolvedLimits,
    ) -> Result<RunOutcome> {
        match self {
            BlockRoute::TemporalClifford(plan) => {
                run_temporal_clifford(plan, seed, opts.probabilities)
            }
            BlockRoute::Backend { plan, fused } => {
                let mut backend = plan.build(seed, limits);
                execute_circuit(&mut *backend, fused, opts)
            }
            BlockRoute::Route(route) => run_route(kind, block, seed, *opts, route, limits),
        }
    }
}

/// The blocks of a decomposed circuit with each block's route settled once, so
/// a shot loop on an auto kind runs [`run_decomposed`]'s blocks per seed without
/// partitioning and planning them per shot.
pub(super) struct PreparedBlocks {
    components: Vec<Vec<usize>>,
    partitions: Vec<(Circuit, Vec<usize>, Vec<usize>)>,
    routes: Vec<BlockRoute>,
}

impl PreparedBlocks {
    pub(super) fn new(
        kind: &BackendKind,
        components: Vec<Vec<usize>>,
        circuit: &Circuit,
        limits: &ResolvedLimits,
    ) -> Self {
        let partitions = circuit.partition_subcircuits(&components);
        let routes = partitions
            .iter()
            .map(|(block, _, _)| BlockRoute::prepare(kind, block, limits))
            .collect();
        Self {
            components,
            partitions,
            routes,
        }
    }

    /// [`run_decomposed`] of `circuit` on `seed`, for the `kind` and circuit the
    /// blocks were prepared from.
    pub(super) fn run(
        &self,
        kind: &BackendKind,
        circuit: &Circuit,
        seed: u64,
        opts: &SimOptions,
        limits: &ResolvedLimits,
    ) -> Result<RunOutcome> {
        let block_opts = if circuit.num_qubits >= usize::BITS as usize {
            SimOptions::classical_only()
        } else {
            *opts
        };
        let results = run_blocks_maybe_par(
            kind,
            &self.components,
            seed,
            self.partitions.len(),
            |i, block_seed| {
                self.routes[i].run(kind, &self.partitions[i].0, block_seed, &block_opts, limits)
            },
        );
        merge_decomposed_results(
            results,
            &self.components,
            &self.partitions,
            circuit.num_classical_bits,
            circuit.num_qubits,
            opts,
            limits,
        )
    }
}

fn check_decomposed_min_fidelity(metadata: &RunMetadata, limits: &ResolvedLimits) -> Result<()> {
    let Some(floor) = limits.min_fidelity_estimate else {
        return Ok(());
    };
    if let Some(bound) = metadata.fidelity_lower_bound()
        && (bound < floor || (floor == 1.0 && !metadata.is_exact()))
    {
        return Err(decomposed_min_fidelity_error(bound, floor));
    }
    Ok(())
}

#[cold]
fn decomposed_min_fidelity_error(bound: f64, floor: f64) -> crate::error::PrismError {
    let reason = if bound >= floor {
        "decomposed MPS run left an approximate state below min_fidelity_estimate floor 1; \
         raise max_bond_dim or lower the floor"
            .to_string()
    } else if bound >= 0.999_999_5 {
        format!(
            "decomposed MPS truncation fidelity estimate {bound:.12} fell below \
             min_fidelity_estimate floor {floor}; raise max_bond_dim or lower the floor"
        )
    } else {
        format!(
            "decomposed MPS truncation fidelity estimate {bound:.6} fell below \
             min_fidelity_estimate floor {floor}; raise max_bond_dim or lower the floor"
        )
    };
    crate::error::PrismError::IncompatibleBackend {
        backend: "Mps".to_string(),
        reason,
    }
}

fn merge_decomposed_results(
    results: Vec<Result<RunOutcome>>,
    components: &[Vec<usize>],
    partitions: &[(Circuit, Vec<usize>, Vec<usize>)],
    num_classical_bits: usize,
    num_qubits: usize,
    opts: &SimOptions,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    let mut factored_blocks: Vec<FactoredBlock> = Vec::new();
    let mut merged_classical = vec![false; num_classical_bits];
    let mut block_metadata: Vec<RunMetadata> = Vec::with_capacity(partitions.len());

    for (i, result) in results.into_iter().enumerate() {
        let result = result?;
        block_metadata.push(result.metadata);
        let (_, ref qubit_map, ref classical_map) = partitions[i];

        for (local_idx, &global_idx) in classical_map.iter().enumerate() {
            merged_classical[global_idx] = result.classical_bits[local_idx];
        }

        if opts.probabilities
            && num_qubits < usize::BITS as usize
            && let Some(probs) = result.probabilities
        {
            let dense = probs.to_vec();
            let mut mask = 0u64;
            for &global_qubit in qubit_map {
                mask |= 1u64 << global_qubit;
            }
            factored_blocks.push(FactoredBlock { probs: dense, mask });
        }
    }

    let probabilities = if opts.probabilities && factored_blocks.len() == components.len() {
        Some(Probabilities::Factored {
            blocks: factored_blocks,
            total_qubits: num_qubits,
        })
    } else {
        None
    };

    let metadata = RunMetadata::decomposed(block_metadata);
    check_decomposed_min_fidelity(&metadata, limits)?;

    Ok(RunOutcome {
        classical_bits: merged_classical,
        probabilities,
        metadata,
        saves: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_decomposed_prefused(
    block_plans: &[BackendPlan],
    components: &[Vec<usize>],
    partitions: &[(Circuit, Vec<usize>, Vec<usize>)],
    fused_blocks: &[std::borrow::Cow<'_, Circuit>],
    seed: u64,
    opts: &SimOptions,
    original_circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    let k = partitions.len();
    let block_opts = if original_circuit.num_qubits >= usize::BITS as usize {
        SimOptions::classical_only()
    } else {
        *opts
    };
    let results: Vec<Result<RunOutcome>> = (0..k)
        .map(|i| {
            #[cfg(test)]
            BLOCK_EXECUTIONS.with(|c| c.set(c.get() + 1));
            let block_seed = super::mix_seed(seed, i);
            let mut backend = block_plans[i].build(block_seed, limits);
            execute_circuit(&mut *backend, &fused_blocks[i], &block_opts)
        })
        .collect();
    merge_decomposed_results(
        results,
        components,
        partitions,
        original_circuit.num_classical_bits,
        original_circuit.num_qubits,
        opts,
        limits,
    )
}

/// Amplitudes the tensor network's dense readout writes in the time a replayed shot
/// takes to measure one qubit, with the shots split across workers.
///
/// Held below the 115 to 291 measured on 14 to 26 qubit chains, the cheapest shape to
/// replay, on 24 threads. A block switches to the dense readout only once it is faster.
const DENSE_AMPS_PER_REPLAYED_MEASURE: u128 = 64;

/// Whether a terminal block replays each shot instead of sampling one preparation of
/// `plan`.
///
/// A device state can read the dense vector to sample, which replay never does, so past
/// the probability cap it replays. A tensor network samples only from its dense readout,
/// once the measurements repay contracting all `2^n` amplitudes. For a block wider than the
/// limits on that readout, its sampler can run the shots on one worker or fit a surrogate
/// that rejects the state, while replayed shots split across workers. Belief propagation on a
/// graph with a cycle reruns message passing after every measured qubit either way: 1000
/// sampled shots of a 36 qubit grid took 141% to 157% of the replayed time.
pub(super) fn replays_block(
    plan: &BackendPlan,
    block: &Circuit,
    num_shots: usize,
    limits: &ResolvedLimits,
) -> bool {
    let width = block.num_qubits;
    match plan {
        BackendPlan::Statevector { .. } | BackendPlan::RealStatevector { .. } => {
            plan.is_gpu() && width > limits.probability_qubits.value
        }
        BackendPlan::TensorNetwork { .. } => {
            let cap = limits
                .export_cap()
                .min(limits.tensor_probability_qubits.value)
                .min(limits.tn_peak_qubits.value);
            let measures = num_shots as u128 * block.measurement_map().len() as u128;
            width > cap || 1u128 << width > measures * DENSE_AMPS_PER_REPLAYED_MEASURE
        }
        BackendPlan::TensorNetworkBp { .. } => has_cycle(block),
        _ => false,
    }
}

/// Whether the qubit pairs the gates of `block` act on form a cycle.
fn has_cycle(block: &Circuit) -> bool {
    let mut pairs = HashSet::new();
    for inst in &block.instructions {
        if let Instruction::Gate { targets, .. } = inst {
            for (i, &a) in targets.iter().enumerate() {
                pairs.extend(targets[i + 1..].iter().map(|&b| (a.min(b), a.max(b))));
            }
        }
    }
    pairs.len() + block.independent_subsystems().len() > block.num_qubits
}

/// Draw every shot of one terminal block from a single preparation of `plan`, as rows
/// of its classical bits laid end to end, or none for a block whose bits all read zero.
fn sample_block(
    kind: &BackendKind,
    block: &Circuit,
    plan: &BackendPlan,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<(Vec<bool>, RunMetadata)> {
    #[cfg(test)]
    BLOCK_EXECUTIONS.with(|c| c.set(c.get() + 1));
    if block.num_classical_bits == 0 || block.gate_count() == 0 {
        let outcome = execute(
            &mut *plan.build(seed, limits),
            &block.without_measurements(),
            &SimOptions::classical_only(),
        )?;
        return Ok((Vec::new(), outcome.metadata));
    }
    if should_use_compiled_clifford_sampling(kind, block, num_shots) {
        return sample_clifford_block(block, num_shots, seed);
    }
    let terminal = TerminalCircuit {
        circuit: block.without_measurements(),
        meas_map: block.measurement_map(),
    };
    let route = if replays_block(plan, block, num_shots, limits) {
        ShotRoute::PerShot
    } else if matches!(plan, BackendPlan::Statevector { .. }) {
        ShotRoute::TerminalStatevector(terminal)
    } else if plan.supports_native_sampling() {
        ShotRoute::Native(plan.clone(), terminal)
    } else {
        ShotRoute::PerShot
    };
    let result = run_shots_for_route(kind.clone(), block, route, None, num_shots, seed, limits)?;
    Ok((result.shots.concat(), result.metadata))
}

/// Shots of a Clifford block from the compiled sampler, without the device context of an
/// accelerated kind: blocks run on Rayon workers and one context serves one thread at a
/// time.
///
/// Past [`BTS_BATCH_SHOTS`] that sampler splits its stream by worker count, so the shots
/// are drawn in batches of that size to keep one record at any pool width.
fn sample_clifford_block(
    block: &Circuit,
    num_shots: usize,
    seed: u64,
) -> Result<(Vec<bool>, RunMetadata)> {
    let bits = block.num_classical_bits;
    let meas_map = block.measurement_map();
    let mut sampler = compile_measurements(block, seed)?;
    let mut rows = Vec::with_capacity(num_shots * bits);
    for start in (0..num_shots).step_by(BTS_BATCH_SHOTS) {
        let packed = sampler.try_sample_bulk_packed(BTS_BATCH_SHOTS.min(num_shots - start))?;
        for row in packed_shots_to_classical_bits(&packed, &meas_map, bits) {
            rows.extend_from_slice(&row);
        }
    }
    Ok((rows, compiled_metadata()))
}

/// Shots of a decomposed circuit whose measurements are all terminal: each block is
/// prepared once and sampled for every shot, on its own seed.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_terminal_blocks(
    kind: &BackendKind,
    block_plans: &[BackendPlan],
    components: &[Vec<usize>],
    partitions: &[(Circuit, Vec<usize>, Vec<usize>)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let results = run_blocks_maybe_par(kind, components, seed, partitions.len(), |i, seed| {
        sample_block(
            kind,
            &partitions[i].0,
            &block_plans[i],
            num_shots,
            seed,
            limits,
        )
    });
    let (rows, metadata): (Vec<_>, Vec<_>) = results
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let metadata = RunMetadata::decomposed(metadata);
    check_decomposed_min_fidelity(&metadata, limits)?;

    let mut shots = vec![vec![false; num_classical_bits]; num_shots];
    for (index, shot) in shots.iter_mut().enumerate() {
        for (block_rows, (_, _, classical_map)) in rows.iter().zip(partitions) {
            if block_rows.is_empty() {
                continue;
            }
            let bits = classical_map.len();
            let row = &block_rows[index * bits..][..bits];
            for (&bit, &global) in row.iter().zip(classical_map) {
                shot[global] = bit;
            }
        }
    }
    Ok(ShotsResult::from_shots(shots, num_classical_bits).with_metadata(metadata))
}
