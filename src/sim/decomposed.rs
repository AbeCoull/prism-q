//! Independent-subsystem decomposition.
//!
//! Runs each independent block on its own backend, then merges classical bits
//! and factored probabilities into one outcome.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Instruction};
use crate::error::Result;
use crate::limits::ResolvedLimits;

use super::{
    BackendKind, ExecutionPlan, FactoredBlock, Probabilities, ProbabilityRoute, RunMetadata,
    RunOutcome, ShotsResult, SimOptions,
    dispatch::{BackendPlan, TemporalCliffordPlan},
    execute_circuit, expand_for_backend, fuse_for_backend, plan_probability_route,
    plan_temporal_clifford, resolve, run_route, run_temporal_clifford,
};

pub(super) const MIN_DECOMPOSITION_QUBITS: usize = 8;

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

pub(super) fn sample_terminal_blocks(
    components: &[Vec<usize>],
    partitions: &[(Circuit, Vec<usize>, Vec<usize>)],
    fused_blocks: &[std::borrow::Cow<'_, Circuit>],
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let results = run_blocks_maybe_par(
        &BackendKind::Statevector,
        components,
        seed,
        partitions.len(),
        |block, block_seed| {
            let fused = &fused_blocks[block];
            let split = fused
                .instructions
                .iter()
                .position(|inst| matches!(inst, Instruction::Measure { .. }))
                .unwrap_or(fused.instructions.len());
            let mut state = StatevectorBackend::with_limits(block_seed, limits);
            state.init(fused.num_qubits, fused.num_classical_bits)?;
            state.apply_instructions(&fused.instructions[..split])?;
            let metadata = super::backend_metadata(&state);
            let mut scratch = StatevectorBackend::with_limits(block_seed, limits);
            let bits = fused.num_classical_bits;
            let mut shots = vec![false; num_shots * bits];
            for shot in 0..num_shots {
                scratch.copy_state_from(&state);
                scratch.rng =
                    ChaCha8Rng::seed_from_u64(super::mix_seed(super::mix_seed(seed, shot), block));
                scratch.apply_instructions(&fused.instructions[split..])?;
                shots[shot * bits..][..bits].copy_from_slice(&scratch.classical_bits);
            }
            Ok((shots, metadata))
        },
    );
    let mut shots = vec![vec![false; circuit.num_classical_bits]; num_shots];
    let mut metadata = Vec::with_capacity(partitions.len());
    for (result, (_, _, classical_map)) in results.into_iter().zip(partitions) {
        let (block_shots, block_metadata) = result?;
        metadata.push(block_metadata);
        let bits = classical_map.len();
        for (index, shot) in shots.iter_mut().enumerate() {
            let block_shot = &block_shots[index * bits..][..bits];
            for (local, &global) in classical_map.iter().enumerate() {
                shot[global] = block_shot[local];
            }
        }
    }
    let metadata = RunMetadata::decomposed(metadata);
    check_decomposed_min_fidelity(&metadata, limits)?;
    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits).with_metadata(metadata))
}

/// Combine per-block probability vectors via Kronecker product.
///
/// Two-pass O(2^N) algorithm:
/// 1. In-place Kronecker product: single allocation, reverse-iteration expansion
/// 2. Bit permutation to map natural (block-sequential) bit positions
///    to global qubit positions (parallelized at ≥2^14 states)
pub(crate) fn merge_probabilities(
    blocks: &[(Vec<f64>, Vec<usize>)],
    total_qubits: usize,
) -> Vec<f64> {
    let n_states = 1usize << total_qubits;

    let mut result = vec![0.0f64; n_states];
    result[0] = 1.0;
    let mut cur_len = 1usize;

    for (probs, _) in blocks {
        let block_len = probs.len();
        let new_len = cur_len * block_len;
        for i in (0..cur_len).rev() {
            let r = result[i];
            for j in 0..block_len {
                result[i * block_len + j] = r * probs[j];
            }
        }
        cur_len = new_len;
    }
    debug_assert_eq!(cur_len, n_states);

    let mut natural_to_global = Vec::with_capacity(total_qubits);
    for (_probs, qubits) in blocks.iter().rev() {
        natural_to_global.extend_from_slice(qubits);
    }

    if natural_to_global.iter().enumerate().all(|(i, &g)| i == g) {
        return result;
    }

    let mut perm = vec![0usize; n_states];
    for (nat_bit, &global_bit) in natural_to_global.iter().enumerate() {
        let half = 1usize << nat_bit;
        for i in 0..half {
            perm[i | half] = perm[i] | (1 << global_bit);
        }
    }

    let mut permuted = vec![0.0f64; n_states];

    #[cfg(feature = "parallel")]
    {
        #[cfg(not(miri))]
        const MIN_PAR_PERM: usize = 1 << 14;
        #[cfg(miri)]
        const MIN_PAR_PERM: usize = 1 << 6;
        if n_states >= MIN_PAR_PERM {
            use rayon::prelude::*;
            let ptr = crate::backend::SendMutPtr(permuted.as_mut_ptr());
            result
                .par_iter()
                .zip(perm.par_iter())
                .for_each(|(&prob, &global_idx)| {
                    // SAFETY: perm is a bijection so each global_idx is in bounds and
                    // written once; no two Rayon tasks touch the same index.
                    unsafe {
                        ptr.store(global_idx, prob);
                    }
                });
            return permuted;
        }
    }

    for (nat_idx, &prob) in result.iter().enumerate() {
        permuted[perm[nat_idx]] = prob;
    }
    permuted
}
