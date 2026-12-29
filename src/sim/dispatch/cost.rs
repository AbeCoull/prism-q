//! Cost estimators and sparse support probes for automatic dispatch.

use super::*;
use crate::backend::mps::grow_bond_bounds;

///
/// Each gate on two or more qubits multiplies the bond at every cut it spans by
/// its operator Schmidt rank (2 for controlled and `Rzz` gates, 4 otherwise),
/// capped at `min(2^min(left, right), max_bond)`, and costs the cube of each
/// resulting bond, the SVD it triggers there, plus [`MPS_GATE_CUT_OVERHEAD`].
/// Gates on one pair with nothing between them on either qubit or any spanned
/// cut form one block, whose rank stays at most 4, as fusion delivers them
/// merged. On one thread an MPS run costs 50 to 70 ns per unit on CX and CZ
/// brickworks at 32 to 256 qubits and 20 to 45 ns on hardware-efficient ladders;
/// the bond is an upper bound, and on SU(4) brickworks, whose blocks reach it
/// late, the estimate runs 2 to 40 times high. Also returns the cuts at which a
/// block starts, each one SVD a merged run pays at whatever bond it reaches.
pub(in crate::sim) fn mps_apply_cost(circuit: &Circuit, max_bond: usize) -> (f64, usize) {
    let n = circuit.num_qubits;
    if n < 2 {
        return (0.0, 0);
    }
    let limit: Vec<f64> = (0..n - 1)
        .map(|cut| {
            2f64.powi((cut + 1).min(n - cut - 1) as i32)
                .min(max_bond as f64)
        })
        .collect();
    let mut bond = vec![1.0f64; n - 1];
    let mut base = vec![1.0f64; n - 1];
    let mut block_rank = vec![1.0f64; n - 1];
    let mut qubit_block = vec![0usize; n];
    let mut cut_block = vec![0usize; n - 1];
    let mut next_block = 1usize;
    let order = crate::circuit::reorder::recover_1d_order(n, &circuit.instructions, None);
    let map_q = |q: usize| order.as_ref().map_or(q, |o| o.old_to_new[q]);
    let mut cost = 0.0;
    let mut block_cuts = 0;
    for instruction in &circuit.instructions {
        let Instruction::Gate { gate, targets } = instruction else {
            continue;
        };
        if targets.len() < 2 {
            continue;
        }
        let lo = targets
            .iter()
            .map(|&q| map_q(q))
            .min()
            .expect("two or more targets");
        let hi = targets
            .iter()
            .map(|&q| map_q(q))
            .max()
            .expect("two or more targets");
        let rank = match gate {
            Gate::Cx | Gate::Cz | Gate::Cu(_) | Gate::Mcu(_) => 2.0,
            Gate::Rzz(theta) => {
                if (0.5 * theta).sin().abs() > 1e-4 {
                    2.0
                } else {
                    1.0
                }
            }
            _ => 4.0,
        };
        let block = qubit_block[lo];
        let continues = targets.len() == 2
            && block != 0
            && qubit_block[hi] == block
            && cut_block[lo..hi].iter().all(|&b| b == block);
        let block = if continues {
            block
        } else {
            block_cuts += hi - lo;
            next_block += 1;
            next_block - 1
        };
        for cut in lo..hi {
            if continues {
                block_rank[cut] = (block_rank[cut] * rank).min(4.0);
            } else {
                base[cut] = bond[cut];
                block_rank[cut] = rank;
            }
            bond[cut] = (base[cut] * block_rank[cut]).min(limit[cut]);
            cut_block[cut] = block;
            cost += MPS_GATE_CUT_OVERHEAD + bond[cut].powi(3);
        }
        for &q in targets.iter() {
            qubit_block[map_q(q)] = if targets.len() == 2 { block } else { 0 };
        }
    }
    (cost, block_cuts)
}

/// Exact upper bound on the MPS bond dimension reached by `circuit` (and by any trajectory
/// of it under single-qubit channels or Pauli pairs, whose operators are products and
/// never increase Schmidt rank), returning
/// `None` if any gate is unsupported by raw MPS trajectories or any cut's bound exceeds
/// `max_bond`. Holds on the chain order [`BackendPlan::trajectory_site_order`] recovers
/// while every gate is adjacent on it. Swap routing reorders the sites, so a circuit with
/// other gates needs [`with_low_bond_fallback`] around its run.
pub(in crate::sim) fn exact_mps_bond_bound(circuit: &Circuit, max_bond: usize) -> Option<usize> {
    let n = circuit.num_qubits;
    if n < 2 || max_bond == 0 {
        return None;
    }
    let order = crate::circuit::reorder::recover_1d_order(n, &circuit.instructions, None);
    let map_q = |q: usize| order.as_ref().map_or(q, |o| o.old_to_new[q]);
    let mut bond = vec![1usize; n - 1];
    let mut max_seen = 1usize;
    for instruction in &circuit.instructions {
        match instruction {
            Instruction::Gate { gate, targets } => {
                let rank = (targets.len() <= 2)
                    .then(|| gate.exact_mps_gate_rank())
                    .flatten()?;
                if targets.len() == 2 {
                    let s0 = map_q(targets[0]);
                    let s1 = map_q(targets[1]);
                    let lo = s0.min(s1);
                    let hi = s0.max(s1);
                    max_seen = max_seen.max(grow_bond_bounds(&mut bond, lo..hi, rank, max_bond)?);
                }
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. } => {}
            Instruction::Conditional { .. } | Instruction::Save { .. } | Instruction::Region(_) => {
                return None;
            }
        }
    }
    Some(max_seen)
}

/// Whether `Auto` put noisy trajectories on an MPS that the statevector could hold.
pub(in crate::sim) fn is_low_bond_trial(
    kind: &BackendKind,
    plan: &BackendPlan,
    num_qubits: usize,
    limits: &ResolvedLimits,
) -> bool {
    kind.is_auto()
        && matches!(plan, BackendPlan::Mps { .. })
        && num_qubits <= limits.statevector_qubits.value
}

/// Call `run` with `plan`. When [`is_low_bond_trial`] holds, that run fails at its first
/// truncation and `run` is called again on the CPU statevector.
pub(in crate::sim) fn with_low_bond_fallback<T>(
    kind: &BackendKind,
    plan: &BackendPlan,
    num_qubits: usize,
    limits: &ResolvedLimits,
    mut run: impl FnMut(&BackendPlan, &ResolvedLimits) -> Result<T>,
) -> Result<T> {
    if !is_low_bond_trial(kind, plan, num_qubits, limits) {
        return run(plan, limits);
    }
    let floor = limits.min_fidelity_estimate.unwrap_or(0.0);
    let mut strict = *limits;
    strict.min_fidelity_estimate = Some(floor.max(AUTO_NOISY_MPS_FIDELITY_FLOOR));
    let dense = BackendPlan::Statevector { accel: Accel::Cpu };
    run(plan, &strict).or_else(|_| run(&dense, limits))
}

pub(in crate::sim) fn auto_sparse_support_cap(circuit: &Circuit, limits: &ResolvedLimits) -> usize {
    let (mps_cost, _) = mps_apply_cost(circuit, limits.auto_mps_bond_dim.value);
    if mps_cost < AUTO_SPARSE_HIGH_MPS_COST {
        return AUTO_SPARSE_MAX_SUPPORT;
    }
    let gates = circuit.instructions.len().max(1) as f64;
    let scaled = ((mps_cost / gates) * 6.0) as usize;
    let sparse_cap = crate::limits::checked_pow2(limits.sparse_qubits.value).unwrap_or(usize::MAX);
    scaled
        .clamp(AUTO_SPARSE_MAX_SUPPORT, AUTO_SPARSE_MAX_SCALED_SUPPORT)
        .min(sparse_cap)
}

/// Amplitude updates of `instructions` gates applied to a dense `width`-qubit state,
/// saturating at `usize::MAX`.
#[inline]
pub(in crate::sim) fn statevector_work(instructions: usize, width: usize) -> usize {
    instructions.saturating_mul(crate::limits::checked_pow2(width).unwrap_or(usize::MAX))
}

/// SPD term steps `Auto` spends on a marginals query before handing it to the
/// statevector: the dense run's [`statevector_work`], priced at
/// [`AUTO_SPD_AMPLITUDES_PER_TERM`] each.
#[inline]
pub(crate) fn auto_spd_work_budget(circuit: &Circuit) -> usize {
    statevector_work(circuit.instructions.len(), circuit.num_qubits) / AUTO_SPD_AMPLITUDES_PER_TERM
}

/// Support cap of the last sparse probe before a truncating MPS run. `cap` stands unless
/// `log2_bound`, the structural bound on the circuit's support, promises at most
/// [`AUTO_SPARSE_MAX_PROBED_SUPPORT`] entries and updating that many at every gate is a
/// small share of the estimated MPS work. A circuit that could spread further keeps
/// `cap`, so its probe gives up as early as before.
pub(in crate::sim) fn sparse_cap_before_mps(
    circuit: &Circuit,
    log2_bound: usize,
    cap: usize,
    limits: &ResolvedLimits,
) -> usize {
    let bound = match crate::limits::checked_pow2(log2_bound) {
        Some(bound) if bound > cap && bound <= AUTO_SPARSE_MAX_PROBED_SUPPORT => bound,
        _ => return cap,
    };
    let (mps_cost, _) = mps_apply_cost(circuit, limits.auto_mps_bond_dim.value);
    let updates = statevector_work(circuit.instructions.len(), log2_bound) as f64;
    if log2_bound <= limits.sparse_qubits.value && updates <= AUTO_SPARSE_PROBE_MPS_SHARE * mps_cost
    {
        bound
    } else {
        cap
    }
}

/// Run the circuit's gates on a sparse map and return the evolved backend when
/// every step stays within `cap` entries. Declines resets, saves, and anything
/// after a measurement, whose branch could reach a different support.
pub(in crate::sim) fn sparse_support_probe(
    circuit: &Circuit,
    cap: usize,
    limits: &ResolvedLimits,
) -> Option<SparseBackend> {
    if !circuit.has_terminal_measurements_only() {
        return None;
    }
    #[cfg(test)]
    SPARSE_PROBES.with(|c| c.set(c.get() + 1));
    let mut probe = SparseBackend::with_limits(0, limits);
    if probe.init(circuit.num_qubits, 0).is_err() {
        return None;
    }
    let lowered = crate::backend::expand_for_backend(&probe, circuit);
    let ok = lowered.instructions.iter().all(|inst| match inst {
        Instruction::Gate { .. } => probe.apply(inst).is_ok() && probe.entry_count() <= cap,
        Instruction::Measure { .. } | Instruction::Barrier { .. } => true,
        _ => false,
    });
    ok.then_some(probe)
}

#[cfg(test)]
pub(in crate::sim) fn sparse_support_fits(
    circuit: &Circuit,
    cap: usize,
    limits: &ResolvedLimits,
) -> bool {
    sparse_support_probe(circuit, cap, limits).is_some()
}
