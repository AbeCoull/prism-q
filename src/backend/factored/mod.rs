//! Factored statevector backend.
//!
//! Maintains separate sub-state vectors per entangled qubit group. When a
//! multi-qubit gate bridges two groups, they merge via tensor product. A
//! measurement or reset leaves its qubit product with the rest of the group, so
//! it splits back out into a group of its own once the group is wide enough to
//! pay for the split. For sparse-entanglement circuits this is exponentially
//! cheaper than a monolithic 2^n statevector.
//!
//! # Memory layout
//!
//! - One dense `Vec<Complex64>` per group, length 2^k for k group qubits;
//!   total cost is the sum over groups, dominated by the largest.
//! - Each group lists its global qubits sorted ascending; position = local
//!   qubit index. A global map resolves qubit to group.
//! - A split compacts its group in place and keeps the allocation, so a split
//!   qubit merging back in grows the group without allocating.
//!
//! # Gate support
//!
//! The full gate set, applied with the statevector kernels inside each group.
//! Rayon and SIMD paths engage per group at `PARALLEL_THRESHOLD_QUBITS`.
//! Shot sampling and Pauli expectations run natively per group, so both work
//! past 64 qubits.
//!
//! # When to prefer this backend
//!
//! - Entanglement confined to small qubit groups (parallel subcircuits,
//!   ancilla blocks, sparse couplings). Auto dispatch selects it on partial
//!   independence.
//!
//! # When NOT to use this backend
//!
//! - Circuits that entangle most qubits into one group; the largest group
//!   degenerates to a full statevector plus merge cost.

mod kernels;
#[cfg(test)]
mod tests;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::{SmallVec, smallvec};

use crate::backend::memory::{dense_probability_len, dense_statevector_len};
use crate::backend::{Backend, BasisSamples, measurement_inv_norm, overlap};
use crate::backend::{reduced_density, schmidt, simd};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::{DiagEntry, Gate, is_diagonal_2x2};
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};

#[cfg(feature = "parallel")]
use crate::backend::statevector::kernels::apply_fused_2q;
use crate::backend::statevector::kernels::{
    BatchTableScratch, apply_batch_phase_slice, apply_batch_rzz_slice, apply_cu, apply_cu_phase,
    apply_cx, apply_cz, apply_diagonal, apply_diagonal_batch_slice, apply_mcu, apply_mcu_phase,
    apply_multi_2q_slice, apply_parity2q, apply_swap, apply_unitary_seq, rzz_phases,
};
#[cfg(feature = "parallel")]
use crate::backend::statevector::kernels::{
    apply_multi_1q_par, apply_single_gate_par, par_apply_unitary,
};
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ELEMS, PARALLEL_THRESHOLD_QUBITS};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use kernels::*;

type GateList = SmallVec<[(usize, [[Complex64; 2]; 2]); 4]>;

/// Narrowest sub-state a measurement or reset splits. Below it, the split and
/// the merge that usually follows cost more than the halved sweeps return.
const MIN_SPLIT_QUBITS: usize = 7;

/// Narrowest sub-state that amortizes building a 256-entry phase lookup table
/// over direct per-entry sweeps.
const MIN_LUT_QUBITS: usize = 9;

macro_rules! seq_or_par {
    ($cond:expr, $seq:expr, $par:expr) => {{
        #[cfg(feature = "parallel")]
        if $cond {
            $par
        } else {
            $seq
        }
        #[cfg(not(feature = "parallel"))]
        $seq
    }};
}

struct SubState {
    state: Vec<Complex64>,
    /// Global qubit indices, sorted ascending. Position = local qubit index.
    qubits: SmallVec<[usize; 8]>,
    /// Set when a narrow block collapsed or took a rank-1 jump in place so a
    /// later merge crossing `MIN_SPLIT_QUBITS` disconnects product pieces first.
    maybe_separable: bool,
}

/// Dynamic split-state backend that merges sub-states on demand.
pub struct FactoredBackend {
    num_qubits: usize,
    /// Maps global qubit index -> sub-state index in `substates`.
    qubit_to_substate: Vec<usize>,
    /// Active sub-states. Slots become `None` after merge (consumed into another).
    substates: Vec<Option<SubState>>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    limits: ResolvedLimits,
    batch_tables: BatchTableScratch,
}

/// Apply a fused 2q gate to one sub-state, keeping the general `PreparedGate2q` sweep below
/// the parallel threshold: the statevector kernel's adjacent pair path costs more per call
/// on the small sub-states a factored run grows through.
#[inline(always)]
fn apply_fused_2q_substate(
    state: &mut [Complex64],
    num_qubits: usize,
    q0: usize,
    q1: usize,
    mat: &[[Complex64; 4]; 4],
) {
    #[cfg(feature = "parallel")]
    if num_qubits >= PARALLEL_THRESHOLD_QUBITS {
        apply_fused_2q(state, num_qubits, q0, q1, mat);
        return;
    }
    simd::PreparedGate2q::new(mat).apply_full(state, num_qubits, q0, q1);
}

impl FactoredBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            qubit_to_substate: Vec::new(),
            substates: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            limits: *limits,
            batch_tables: BatchTableScratch::default(),
        }
    }

    #[inline(always)]
    fn local_qubit(sub: &SubState, global: usize) -> usize {
        sub.qubits.iter().position(|&q| q == global).unwrap()
    }

    /// Ensure all target qubits reside in the same sub-state, merging as needed.
    /// Returns the sub-state index containing all targets, or the memory-budget
    /// error when a merge would need a dense block over the statevector cap.
    fn ensure_same_substate(&mut self, targets: &[usize]) -> Result<usize> {
        let first_ss = self.qubit_to_substate[targets[0]];
        let mut need_merge: SmallVec<[usize; 4]> = SmallVec::new();

        for &q in &targets[1..] {
            let ss = self.qubit_to_substate[q];
            if ss != first_ss && !need_merge.contains(&ss) {
                need_merge.push(ss);
            }
        }

        if need_merge.is_empty() {
            return Ok(first_ss);
        }

        let total_width: usize = self.substates[first_ss].as_ref().unwrap().qubits.len()
            + need_merge
                .iter()
                .map(|&ss| self.substates[ss].as_ref().unwrap().qubits.len())
                .sum::<usize>();

        if total_width >= MIN_SPLIT_QUBITS {
            let mut disconnected_any = false;
            if self.substates[first_ss].as_ref().unwrap().maybe_separable {
                self.disconnect_substate(first_ss);
                disconnected_any = true;
            }
            for &ss in &need_merge {
                if self.substates[ss].as_ref().unwrap().maybe_separable {
                    self.disconnect_substate(ss);
                    disconnected_any = true;
                }
            }
            if disconnected_any {
                let first_ss = self.qubit_to_substate[targets[0]];
                let mut refined: SmallVec<[usize; 4]> = SmallVec::new();
                for &q in &targets[1..] {
                    let ss = self.qubit_to_substate[q];
                    if ss != first_ss && !refined.contains(&ss) {
                        refined.push(ss);
                    }
                }
                for other_ss in refined {
                    self.merge_substates(first_ss, other_ss)?;
                }
                return Ok(first_ss);
            }
        }

        for other_ss in need_merge {
            self.merge_substates(first_ss, other_ss)?;
        }

        Ok(first_ss)
    }

    /// Reject a merge whose dense block would exceed the statevector budget.
    /// The transient peak also holds both source blocks, but they are bounded
    /// by prior merges through this same gate, so the merged width carries the
    /// contract.
    fn check_merge_allocation(&self, total_n: usize) -> Result<()> {
        if total_n >= usize::BITS as usize {
            return Err(crate::error::PrismError::ResourceLimit(Box::new(
                crate::error::ResourceLimit {
                    backend: "factored".to_string(),
                    operation: "the dense block of merged sub-states".to_string(),
                    resource: crate::error::ResourceKind::Qubits,
                    required: total_n as u128,
                    limit: usize::BITS as u128 - 1,
                    env_var: None,
                    knob: None,
                    limit_source: crate::limits::LimitSource::Detected,
                },
            )));
        }
        let cap = self.limits.factored_merge_qubits;
        if total_n > cap.value {
            return Err(crate::limits::resource_limit_error(
                "factored",
                "the dense block of merged sub-states",
                crate::error::ResourceKind::Qubits,
                total_n as u128,
                cap.value as u128,
                crate::limits::LimitKnob::FactoredMergeQubits,
                cap.source,
            ));
        }
        Ok(())
    }

    /// Merge sub-state `src_idx` into `dst_idx` via tensor product.
    ///
    /// Both sub-states maintain `qubits` sorted ascending. The merged sub-state
    /// also has sorted qubits. When one set of qubits is wholly less than the
    /// other, the kernel reduces to a SIMD-friendly Kronecker product with a
    /// contiguous inner loop. The interleaved case falls back to scalar scatter.
    fn merge_substates(&mut self, dst_idx: usize, src_idx: usize) -> Result<()> {
        let dst_n = self.substates[dst_idx].as_ref().unwrap().qubits.len();
        let src_n = self.substates[src_idx].as_ref().unwrap().qubits.len();
        let total_n = dst_n + src_n;
        self.check_merge_allocation(total_n)?;

        // A sub-state a split shrank keeps its capacity, so a qubit merging
        // back in grows it in place instead of allocating the product.
        let wide_idx = if src_n > dst_n { src_idx } else { dst_idx };
        let wide = &self.substates[wide_idx].as_ref().unwrap().state;
        if dst_n.min(src_n) == 1 && wide.capacity() >= wide.len() << 1 {
            let mut src = self.substates[src_idx].take().unwrap();
            let dst = self.substates[dst_idx].as_mut().unwrap();
            if src_n > dst_n {
                std::mem::swap(dst, &mut src);
            }
            let q = src.qubits[0];
            let pos = dst.qubits.partition_point(|&g| g < q);
            insert_qubit(&mut dst.state, pos, [src.state[0], src.state[1]]);
            dst.qubits.insert(pos, q);
            dst.maybe_separable |= src.maybe_separable;
            for &g in &dst.qubits {
                self.qubit_to_substate[g] = dst_idx;
            }
            return Ok(());
        }

        let src = self.substates[src_idx].take().unwrap();
        let dst = self.substates[dst_idx].as_ref().unwrap();
        let total_dim = 1usize << total_n;

        let mut merged_qubits: SmallVec<[usize; 8]> = SmallVec::with_capacity(total_n);
        let mut dst_bit_positions: SmallVec<[usize; 8]> = SmallVec::new();
        let mut src_bit_positions: SmallVec<[usize; 8]> = SmallVec::new();

        let (mut di, mut si) = (0, 0);
        while di < dst_n || si < src_n {
            if di < dst_n && (si >= src_n || dst.qubits[di] < src.qubits[si]) {
                dst_bit_positions.push(merged_qubits.len());
                merged_qubits.push(dst.qubits[di]);
                di += 1;
            } else {
                src_bit_positions.push(merged_qubits.len());
                merged_qubits.push(src.qubits[si]);
                si += 1;
            }
        }

        let dst_low = dst_n > 0 && (src_n == 0 || dst.qubits[dst_n - 1] < src.qubits[0]);
        let src_low = src_n > 0 && (dst_n == 0 || src.qubits[src_n - 1] < dst.qubits[0]);

        let merged_state = if dst_low {
            kron_low_high(&dst.state, &src.state, dst_n, src_n)
        } else if src_low {
            kron_low_high(&src.state, &dst.state, src_n, dst_n)
        } else {
            kron_scatter(
                &dst.state,
                &src.state,
                &dst_bit_positions,
                &src_bit_positions,
                total_dim,
            )
        };

        let dst = self.substates[dst_idx].as_mut().unwrap();
        dst.state = merged_state;
        dst.qubits = merged_qubits;
        dst.maybe_separable |= src.maybe_separable;

        for &q in &src.qubits {
            self.qubit_to_substate[q] = dst_idx;
        }
        Ok(())
    }

    /// Exchange two qubits across different sub-states without merging them,
    /// keeping each sub-state's qubit list sorted ascending. Same-block swaps
    /// run the statevector swap kernel in place.
    fn apply_swap_gate(&mut self, q0: usize, q1: usize) {
        if q0 == q1 {
            return;
        }
        let ss0 = self.qubit_to_substate[q0];
        let ss1 = self.qubit_to_substate[q1];
        if ss0 == ss1 {
            let sub = self.substates[ss0].as_mut().unwrap();
            let lq0 = Self::local_qubit(sub, q0);
            let lq1 = Self::local_qubit(sub, q1);
            apply_swap(&mut sub.state, sub.qubits.len(), lq0, lq1);
            return;
        }

        fn replace_and_sort_qubit(sub: &mut SubState, old_q: usize, new_q: usize) {
            let old_pos = FactoredBackend::local_qubit(sub, old_q);
            sub.qubits.remove(old_pos);
            let new_pos = sub.qubits.partition_point(|&g| g < new_q);
            sub.qubits.insert(new_pos, new_q);
            let n = sub.qubits.len();
            move_local_qubit(&mut sub.state, n, old_pos, new_pos);
        }

        replace_and_sort_qubit(self.substates[ss0].as_mut().unwrap(), q0, q1);
        replace_and_sort_qubit(self.substates[ss1].as_mut().unwrap(), q1, q0);
        self.qubit_to_substate[q0] = ss1;
        self.qubit_to_substate[q1] = ss0;
    }

    /// Central gate dispatch: translates global qubit indices to local and
    /// applies the sequential or Rayon kernel on the sub-state slice; the
    /// parallel path engages at `PARALLEL_THRESHOLD_QUBITS`.
    #[inline(always)]
    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        if matches!(gate, Gate::Swap) {
            self.apply_swap_gate(targets[0], targets[1]);
            return Ok(());
        }
        if let Gate::MultiFused(data) = gate {
            self.apply_multi_fused(&data.gates);
            return Ok(());
        }
        if let Gate::Multi2q(data) = gate {
            return self.apply_multi_2q(&data.gates);
        }
        if let Gate::BatchRzz(data) = gate {
            return self.apply_batch_rzz(&data.edges);
        }
        if let Gate::DiagonalBatch(data) = gate {
            return self.apply_diagonal_batch(&data.entries);
        }
        if let Gate::BatchPhase(data) = gate {
            if data.phases.is_empty() {
                return Ok(());
            }
            let mut all_qubits: SmallVec<[usize; 16]> = SmallVec::new();
            all_qubits.extend_from_slice(targets);
            for &(q, _) in &data.phases {
                if !all_qubits.contains(&q) {
                    all_qubits.push(q);
                }
            }
            let ss_idx = self.ensure_same_substate(&all_qubits)?;
            let sub = self.substates[ss_idx].as_mut().unwrap();
            let n = sub.qubits.len();
            let local_ctrl = Self::local_qubit(sub, targets[0]);
            if n < MIN_LUT_QUBITS {
                for &(gq, ph) in &data.phases {
                    let lq = Self::local_qubit(sub, gq);
                    apply_cu_phase(&mut sub.state, n, local_ctrl, lq, ph);
                }
            } else {
                let local_phases: SmallVec<[(usize, Complex64); 8]> = data
                    .phases
                    .iter()
                    .map(|&(gq, ph)| (Self::local_qubit(sub, gq), ph))
                    .collect();
                apply_batch_phase_slice(
                    &mut sub.state,
                    n,
                    &mut self.batch_tables,
                    local_ctrl,
                    &local_phases,
                );
            }
            return Ok(());
        }
        if matches!(
            gate,
            Gate::QftBlock { .. } | Gate::PauliRot(_) | Gate::MultiPauliRot(_)
        ) {
            return Err(crate::error::PrismError::BackendUnsupported {
                backend: "factored".to_string(),
                operation: format!("unexpanded `{}` gate", gate.name()),
            });
        }

        // All remaining gates require targets in the same sub-state.
        let ss_idx = self.ensure_same_substate(targets)?;

        #[cfg(feature = "parallel")]
        let par = {
            let sub = self.substates[ss_idx].as_ref().unwrap();
            sub.qubits.len() >= PARALLEL_THRESHOLD_QUBITS
        };

        match gate {
            Gate::Rzz(theta) => {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let q0 = Self::local_qubit(sub, targets[0]);
                let q1 = Self::local_qubit(sub, targets[1]);
                let (same, diff) = rzz_phases(*theta);
                apply_parity2q(&mut sub.state, sub.qubits.len(), q0, q1, same, diff);
            }
            Gate::Cx => {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let ctrl = Self::local_qubit(sub, targets[0]);
                let tgt = Self::local_qubit(sub, targets[1]);
                apply_cx(&mut sub.state, sub.qubits.len(), ctrl, tgt);
            }
            Gate::Cz => {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let q0 = Self::local_qubit(sub, targets[0]);
                let q1 = Self::local_qubit(sub, targets[1]);
                apply_cz(&mut sub.state, sub.qubits.len(), q0, q1);
            }
            Gate::Cu(mat) => {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let ctrl = Self::local_qubit(sub, targets[0]);
                let tgt = Self::local_qubit(sub, targets[1]);
                if let Some(phase) = gate.controlled_phase() {
                    apply_cu_phase(&mut sub.state, sub.qubits.len(), ctrl, tgt, phase);
                } else {
                    apply_cu(&mut sub.state, sub.qubits.len(), ctrl, tgt, **mat);
                }
            }
            Gate::Mcu(data) => {
                let nc = data.num_controls as usize;
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let local_ctrls: SmallVec<[usize; 4]> = targets[..nc]
                    .iter()
                    .map(|&q| Self::local_qubit(sub, q))
                    .collect();
                let local_tgt = Self::local_qubit(sub, targets[nc]);
                if let Some(phase) = gate.controlled_phase() {
                    apply_mcu_phase(
                        &mut sub.state,
                        sub.qubits.len(),
                        &local_ctrls,
                        local_tgt,
                        phase,
                    );
                } else {
                    apply_mcu(
                        &mut sub.state,
                        sub.qubits.len(),
                        &local_ctrls,
                        local_tgt,
                        data.mat,
                    );
                }
            }
            Gate::Unitary(data) => {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let local: SmallVec<[usize; 4]> =
                    targets.iter().map(|&q| Self::local_qubit(sub, q)).collect();
                seq_or_par!(
                    par,
                    apply_unitary_seq(&mut sub.state, &local, data.matrix()),
                    par_apply_unitary(&mut sub.state, &local, data.matrix())
                );
            }
            Gate::Fused2q(mat) => {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let q0 = Self::local_qubit(sub, targets[0]);
                let q1 = Self::local_qubit(sub, targets[1]);
                apply_fused_2q_substate(&mut sub.state, sub.qubits.len(), q0, q1, mat);
            }
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Fused(_) => {
                let mat = gate.matrix_2x2();
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let local = Self::local_qubit(sub, targets[0]);
                if gate.is_diagonal_1q() {
                    apply_diagonal(
                        &mut sub.state,
                        sub.qubits.len(),
                        local,
                        mat[0][0],
                        mat[1][1],
                    );
                } else {
                    seq_or_par!(
                        par,
                        simd::PreparedGate1q::new(&mat)
                            .apply_full_sequential(&mut sub.state, local),
                        apply_single_gate_par(&mut sub.state, local, &mat)
                    );
                }
            }
            Gate::Swap
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::BatchPhase(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_) => unreachable!(),
        }
        Ok(())
    }

    /// Partition `Multi2q` gates by sub-state in circuit order, merging only when
    /// a gate bridges two sub-states and flushing pending gates on each sub-state
    /// through `apply_multi_2q_slice`.
    fn apply_multi_2q(&mut self, gates: &[(usize, usize, [[Complex64; 4]; 4])]) -> Result<()> {
        type Local2qList = SmallVec<[(usize, usize, [[Complex64; 4]; 4]); 8]>;
        let mut pending: SmallVec<[(usize, Local2qList); 8]> = SmallVec::new();

        let flush_one = |substates: &mut [Option<SubState>],
                         pending: &mut SmallVec<[(usize, Local2qList); 8]>,
                         ss_idx: usize| {
            if let Some(pos) = pending.iter().position(|(idx, _)| *idx == ss_idx) {
                let (_, local_gates) = pending.swap_remove(pos);
                if !local_gates.is_empty() {
                    let sub = substates[ss_idx].as_mut().unwrap();
                    let n = sub.qubits.len();
                    if local_gates.len() == 1 {
                        let (lq0, lq1, ref mat) = local_gates[0];
                        apply_fused_2q_substate(&mut sub.state, n, lq0, lq1, mat);
                    } else {
                        apply_multi_2q_slice(&mut sub.state, n, &local_gates);
                    }
                }
            }
        };

        for &(q0, q1, mat) in gates {
            let ss0 = self.qubit_to_substate[q0];
            let ss1 = self.qubit_to_substate[q1];
            let ss_idx = if ss0 == ss1 {
                ss0
            } else {
                flush_one(&mut self.substates, &mut pending, ss0);
                flush_one(&mut self.substates, &mut pending, ss1);
                self.ensure_same_substate(&[q0, q1])?
            };
            let sub = self.substates[ss_idx].as_ref().unwrap();
            let lq0 = Self::local_qubit(sub, q0);
            let lq1 = Self::local_qubit(sub, q1);
            if let Some(entry) = pending.iter_mut().find(|(idx, _)| *idx == ss_idx) {
                entry.1.push((lq0, lq1, mat));
            } else {
                pending.push((ss_idx, smallvec![(lq0, lq1, mat)]));
            }
        }

        for (ss_idx, local_gates) in pending {
            if local_gates.is_empty() {
                continue;
            }
            let sub = self.substates[ss_idx].as_mut().unwrap();
            let n = sub.qubits.len();
            if local_gates.len() == 1 {
                let (lq0, lq1, ref mat) = local_gates[0];
                apply_fused_2q_substate(&mut sub.state, n, lq0, lq1, mat);
            } else {
                apply_multi_2q_slice(&mut sub.state, n, &local_gates);
            }
        }
        Ok(())
    }

    /// Apply batched `Rzz` edges, merging only pairs connected by an edge and
    /// routing each component's subset through `apply_batch_rzz_slice`.
    fn apply_batch_rzz(&mut self, edges: &[(usize, usize, f64)]) -> Result<()> {
        for &(q0, q1, _) in edges {
            self.ensure_same_substate(&[q0, q1])?;
        }
        type LocalRzzList = SmallVec<[(usize, usize, f64); 8]>;
        let mut groups: SmallVec<[(usize, LocalRzzList); 8]> = SmallVec::new();
        for &(q0, q1, theta) in edges {
            let ss_idx = self.qubit_to_substate[q0];
            let sub = self.substates[ss_idx].as_ref().unwrap();
            let lq0 = Self::local_qubit(sub, q0);
            let lq1 = Self::local_qubit(sub, q1);
            if let Some(entry) = groups.iter_mut().find(|(idx, _)| *idx == ss_idx) {
                entry.1.push((lq0, lq1, theta));
            } else {
                groups.push((ss_idx, smallvec![(lq0, lq1, theta)]));
            }
        }
        for (ss_idx, local_edges) in groups {
            let sub = self.substates[ss_idx].as_mut().unwrap();
            let n = sub.qubits.len();
            if local_edges.len() == 1 || n < MIN_LUT_QUBITS {
                for &(lq0, lq1, theta) in &local_edges {
                    let (same, diff) = rzz_phases(theta);
                    apply_parity2q(&mut sub.state, n, lq0, lq1, same, diff);
                }
            } else {
                apply_batch_rzz_slice(&mut sub.state, n, &mut self.batch_tables, &local_edges);
            }
        }
        Ok(())
    }

    /// Apply batched diagonal entries, merging only pairs coupled by two-qubit
    /// entries and routing each component's subset through
    /// `apply_diagonal_batch_slice`.
    fn apply_diagonal_batch(&mut self, entries: &[DiagEntry]) -> Result<()> {
        for entry in entries {
            match entry {
                DiagEntry::Phase1q { .. } => {}
                DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                    self.ensure_same_substate(&[*q0, *q1])?;
                }
            }
        }
        type LocalDiagList = SmallVec<[DiagEntry; 8]>;
        let mut groups: SmallVec<[(usize, LocalDiagList); 8]> = SmallVec::new();
        for entry in entries {
            let (ss_idx, local_entry) = match *entry {
                DiagEntry::Phase1q { qubit, d0, d1 } => {
                    let ss_idx = self.qubit_to_substate[qubit];
                    let sub = self.substates[ss_idx].as_ref().unwrap();
                    let lq = Self::local_qubit(sub, qubit);
                    (ss_idx, DiagEntry::Phase1q { qubit: lq, d0, d1 })
                }
                DiagEntry::Phase2q { q0, q1, phase } => {
                    let ss_idx = self.qubit_to_substate[q0];
                    let sub = self.substates[ss_idx].as_ref().unwrap();
                    let lq0 = Self::local_qubit(sub, q0);
                    let lq1 = Self::local_qubit(sub, q1);
                    (
                        ss_idx,
                        DiagEntry::Phase2q {
                            q0: lq0,
                            q1: lq1,
                            phase,
                        },
                    )
                }
                DiagEntry::Parity2q { q0, q1, same, diff } => {
                    let ss_idx = self.qubit_to_substate[q0];
                    let sub = self.substates[ss_idx].as_ref().unwrap();
                    let lq0 = Self::local_qubit(sub, q0);
                    let lq1 = Self::local_qubit(sub, q1);
                    (
                        ss_idx,
                        DiagEntry::Parity2q {
                            q0: lq0,
                            q1: lq1,
                            same,
                            diff,
                        },
                    )
                }
            };
            if let Some(group) = groups.iter_mut().find(|(idx, _)| *idx == ss_idx) {
                group.1.push(local_entry);
            } else {
                groups.push((ss_idx, smallvec![local_entry]));
            }
        }
        for (ss_idx, local_entries) in groups {
            let sub = self.substates[ss_idx].as_mut().unwrap();
            let n = sub.qubits.len();
            if local_entries.len() == 1 || n < MIN_LUT_QUBITS {
                for entry in local_entries {
                    match entry {
                        DiagEntry::Phase1q { qubit, d0, d1 } => {
                            apply_diagonal(&mut sub.state, n, qubit, d0, d1);
                        }
                        DiagEntry::Phase2q { q0, q1, phase } => {
                            apply_cu_phase(&mut sub.state, n, q0, q1, phase);
                        }
                        DiagEntry::Parity2q { q0, q1, same, diff } => {
                            apply_parity2q(&mut sub.state, n, q0, q1, same, diff);
                        }
                    }
                }
            } else {
                apply_diagonal_batch_slice(
                    &mut sub.state,
                    n,
                    &mut self.batch_tables,
                    &local_entries,
                );
            }
        }
        Ok(())
    }

    /// Apply MultiFused gates grouped by sub-state, no merging needed.
    fn apply_multi_fused(&mut self, gates: &[(usize, [[Complex64; 2]; 2])]) {
        let mut groups: SmallVec<[(usize, GateList); 8]> = SmallVec::new();

        for &(global_q, mat) in gates {
            let ss_idx = self.qubit_to_substate[global_q];
            let sub = self.substates[ss_idx].as_ref().unwrap();
            let local = Self::local_qubit(sub, global_q);

            if let Some(entry) = groups.iter_mut().find(|(idx, _)| *idx == ss_idx) {
                entry.1.push((local, mat));
            } else {
                groups.push((ss_idx, smallvec![(local, mat)]));
            }
        }

        for (ss_idx, gate_list) in groups {
            let sub = self.substates[ss_idx].as_mut().unwrap();

            #[cfg(feature = "parallel")]
            if sub.qubits.len() >= PARALLEL_THRESHOLD_QUBITS {
                apply_multi_1q_par(&mut sub.state, &gate_list);
                continue;
            }

            for &(local_tgt, mat) in &gate_list {
                let prepared = simd::PreparedGate1q::new(&mat);
                prepared.apply_full_sequential(&mut sub.state, local_tgt);
            }
        }
    }

    fn apply_reset(&mut self, qubit: usize) {
        self.collapse(qubit, true);
    }

    fn apply_measure(&mut self, qubit: usize, classical_bit: usize) {
        self.classical_bits[classical_bit] = self.collapse(qubit, false);
    }

    /// Project `qubit` onto a sampled outcome and return it. A reset then
    /// rotates the qubit to `|0>`.
    ///
    /// The collapsed qubit is exactly product with the rest of its sub-state.
    /// From [`MIN_SPLIT_QUBITS`] up, the outcome branch becomes the shrunken
    /// sub-state and the qubit takes a free slot as a basis state; below it
    /// the sub-state collapses in place, which costs less than the split and
    /// the merge that usually follows.
    fn collapse(&mut self, qubit: usize, reset: bool) -> bool {
        let (outcome, _) = self.collapse_inner(qubit, reset, true);
        outcome
    }

    fn collapse_inner(
        &mut self,
        qubit: usize,
        reset: bool,
        disconnect_now: bool,
    ) -> (bool, Option<usize>) {
        let ss_idx = self.qubit_to_substate[qubit];
        let sub = self.substates[ss_idx].as_mut().unwrap();
        let local = Self::local_qubit(sub, qubit);

        let prob_one = branch_norm_sqr(&sub.state, local);
        let outcome = self.rng.random::<f64>() < prob_one;
        let inv_norm = measurement_inv_norm(outcome, prob_one);
        let lands_on_one = outcome && !reset;

        if sub.qubits.len() < MIN_SPLIT_QUBITS {
            collapse_in_place(&mut sub.state, local, outcome, lands_on_one, inv_norm);
            if sub.qubits.len() > 1 {
                sub.maybe_separable = true;
            }
            return (outcome, None);
        }

        extract_branch(&mut sub.state, local, outcome, inv_norm);
        sub.qubits.remove(local);

        let zero = Complex64::new(0.0, 0.0);
        let mut basis = vec![zero; 2];
        basis[lands_on_one as usize] = Complex64::new(1.0, 0.0);
        // `init` made one slot per qubit, and a sub-state of two or more qubits
        // leaves fewer live sub-states than that.
        let slot = self.substates.iter().position(Option::is_none).unwrap();
        self.substates[slot] = Some(SubState {
            state: basis,
            qubits: smallvec![qubit],
            maybe_separable: false,
        });
        self.qubit_to_substate[qubit] = slot;
        if disconnect_now {
            self.disconnect_substate(ss_idx);
            (outcome, None)
        } else {
            (outcome, Some(ss_idx))
        }
    }

    /// Factor `substates[ss_idx]` into its product-disconnected components when
    /// a collapse or rank-1 jump leaves multiple independent pieces behind.
    fn disconnect_substate(&mut self, ss_idx: usize) {
        let Some((pivot, components)) = ({
            let sub = self.substates[ss_idx].as_mut().unwrap();
            sub.maybe_separable = false;
            find_product_components(&sub.state, sub.qubits.len())
        }) else {
            return;
        };

        let sub = self.substates[ss_idx].take().unwrap();
        let states = extract_component_states(&sub.state, pivot, &components);

        for (comp_idx, (local_qs, comp_state)) in components.into_iter().zip(states).enumerate() {
            let global_qs: SmallVec<[usize; 8]> =
                local_qs.iter().map(|&lq| sub.qubits[lq]).collect();
            let slot = if comp_idx == 0 {
                ss_idx
            } else {
                self.substates.iter().position(Option::is_none).unwrap()
            };
            for &g in &global_qs {
                self.qubit_to_substate[g] = slot;
            }
            self.substates[slot] = Some(SubState {
                state: comp_state,
                qubits: global_qs,
                maybe_separable: false,
            });
        }
    }

    /// Append observable `index`'s masks, in local qubit coordinates, to the
    /// groups of the sub-states it touches, one entry per sub-state. Rejects
    /// out-of-range qubits and duplicate factors; `seen` comes back cleared.
    fn push_substate_pauli_masks(
        &self,
        index: usize,
        observable: &[PauliTerm],
        seen: &mut [bool],
        groups: &mut [MaskGroup],
    ) -> Result<()> {
        for term in observable {
            if term.qubit >= self.num_qubits {
                return Err(crate::error::PrismError::InvalidQubit {
                    index: term.qubit,
                    register_size: self.num_qubits,
                });
            }
            if seen[term.qubit] {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!(
                        "joint Pauli observable has duplicate factor on qubit {}",
                        term.qubit
                    ),
                });
            }
            seen[term.qubit] = true;

            let ss = self.qubit_to_substate[term.qubit];
            let sub = self.substates[ss].as_ref().unwrap();
            let bit = 1usize << Self::local_qubit(sub, term.qubit);
            let group = &mut groups[ss];
            if group.last().is_none_or(|&(owner, _)| owner != index) {
                group.push((index, (0, 0, 0)));
            }
            let entry = &mut group.last_mut().unwrap().1;
            match term.axis {
                PauliAxis::X => entry.0 |= bit,
                PauliAxis::Z => entry.1 |= bit,
                PauliAxis::Y => {
                    entry.0 |= bit;
                    entry.1 |= bit;
                    entry.2 += 1;
                }
            }
        }
        for term in observable {
            seen[term.qubit] = false;
        }
        Ok(())
    }

    /// Schmidt spectrum of each sub-state the cut at `subsystem` splits, one
    /// thin SVD over that block's own amplitudes. A block wholly on one side
    /// is a product factor across the cut and contributes no spectrum.
    fn straddling_spectra(&self, subsystem: &[usize]) -> Result<Vec<Vec<f64>>> {
        let mut inside = vec![false; self.num_qubits];
        for &q in subsystem {
            inside[q] = true;
        }
        let mut spectra = Vec::new();
        for sub in self.substates.iter().flatten() {
            let local: SmallVec<[usize; 8]> = (0..sub.qubits.len())
                .filter(|&i| inside[sub.qubits[i]])
                .collect();
            if local.is_empty() || local.len() == sub.qubits.len() {
                continue;
            }
            spectra.push(schmidt::dense_schmidt_values(
                self.name(),
                &sub.state,
                sub.qubits.len(),
                &local,
                &self.limits,
            )?);
        }
        Ok(spectra)
    }
}

impl crate::backend::sealed::Sealed for FactoredBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::Factored(self)
    }
}

impl Backend for FactoredBackend {
    fn name(&self) -> &'static str {
        "factored"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Factored
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        self.num_qubits = num_qubits;
        self.qubit_to_substate.clear();
        self.substates.clear();

        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);

        for q in 0..num_qubits {
            self.qubit_to_substate.push(q);
            self.substates.push(Some(SubState {
                state: vec![one, zero],
                qubits: smallvec![q],
                maybe_separable: false,
            }));
        }

        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        let mut pending_disconnects: SmallVec<[usize; 8]> = SmallVec::new();
        for inst in instructions {
            match inst {
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => {
                    let (outcome, pending) = self.collapse_inner(*qubit, false, false);
                    self.classical_bits[*classical_bit] = outcome;
                    if let Some(ss) = pending
                        && !pending_disconnects.contains(&ss)
                    {
                        pending_disconnects.push(ss);
                    }
                }
                Instruction::Reset { qubit } => {
                    let (_, pending) = self.collapse_inner(*qubit, true, false);
                    if let Some(ss) = pending
                        && !pending_disconnects.contains(&ss)
                    {
                        pending_disconnects.push(ss);
                    }
                }
                _ => {
                    for ss in pending_disconnects.drain(..) {
                        if self.substates[ss].is_some() {
                            self.disconnect_substate(ss);
                        }
                    }
                    self.apply(inst)?;
                }
            }
        }
        for ss in pending_disconnects.drain(..) {
            if self.substates[ss].is_some() {
                self.disconnect_substate(ss);
            }
        }
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.apply_measure(*qubit, *classical_bit);
                Ok(())
            }
            Instruction::Reset { qubit } => {
                self.apply_reset(*qubit);
                Ok(())
            }
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => {
                Err(crate::backend::save_not_applied("Factored", label))
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
                Ok(())
            }
            Instruction::Region(region) => self.apply_region(region),
        }
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.apply_reset(qubit);
        Ok(())
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let ss_idx = self.qubit_to_substate[qubit];
        let sub = self.substates[ss_idx].as_ref().unwrap();
        let local = Self::local_qubit(sub, qubit);
        let mask = 1usize << local;

        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        let mut r = Complex64::new(0.0, 0.0);
        for idx in 0..sub.state.len() {
            let amp = sub.state[idx];
            if idx & mask == 0 {
                p0 += amp.norm_sqr();
                r += sub.state[idx | mask] * amp.conj();
            } else {
                p1 += amp.norm_sqr();
            }
        }

        Ok([
            [Complex64::new(p0, 0.0), r.conj()],
            [r, Complex64::new(p1, 0.0)],
        ])
    }

    /// Blocks are exactly unentangled, so the answer is the product of one
    /// partial trace per block that meets `subsystem`, each over
    /// `2^(n_b + k_b)` amplitudes, multiplied in through the bits of the row
    /// and column index that block's qubits occupy, then scaled to trace one.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        let mut rho = vec![Complex64::new(1.0, 0.0); dim * dim];
        for (ss_idx, sub) in self.substates.iter().enumerate() {
            let Some(sub) = sub else { continue };
            let positions: Vec<usize> = (0..subsystem.len())
                .filter(|&i| self.qubit_to_substate[subsystem[i]] == ss_idx)
                .collect();
            if positions.is_empty() {
                continue;
            }
            let local: Vec<usize> = positions
                .iter()
                .map(|&i| Self::local_qubit(sub, subsystem[i]))
                .collect();
            let factor =
                reduced_density::dense_reduced_density(&sub.state, sub.qubits.len(), &local);
            let side = 1usize << local.len();
            reduced_density::multiply_block_factor(&mut rho, dim, &positions, &factor, side);
        }
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    /// Sorted Kronecker product of the spectra of the blocks the cut splits,
    /// a single `1` when it splits none. The product is priced against the
    /// dense export cap, past which only [`Backend::entanglement_entropy`]
    /// answers.
    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let spectra = self.straddling_spectra(subsystem)?;
        let width = spectra
            .iter()
            .map(|s| s.len().next_power_of_two().trailing_zeros() as usize)
            .sum();
        dense_statevector_len(self.name(), "Schmidt values", width, &self.limits)?;
        let mut values = vec![1.0];
        for spectrum in &spectra {
            values = values
                .iter()
                .flat_map(|&a| spectrum.iter().map(move |&b| a * b))
                .collect();
        }
        Ok(schmidt::finish_schmidt_values(values))
    }

    /// Sum of the split blocks' entropies, so the product spectrum is never
    /// built and the export cap bounds only each block's own SVD.
    fn entanglement_entropy(&mut self, subsystem: &[usize]) -> Result<f64> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        Ok(self
            .straddling_spectra(subsystem)?
            .iter()
            .map(|s| schmidt::entropy_of_schmidt_values(s))
            .sum())
    }

    /// Apply a Kraus branch to one qubit without boxing a `Gate::Fused`.
    ///
    /// The default routes through `apply`, which allocates per call, and a
    /// non-Pauli channel on a factored run reaches here once per damping event.
    /// A rank-1 branch (`M = |u><v|`) on a wide sub-state projects `qubit` out
    /// into its own sub-state and disconnects any product components left in the
    /// remainder, matching `collapse`.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        let ss_idx = self.qubit_to_substate[qubit];
        let sub_width = self.substates[ss_idx].as_ref().unwrap().qubits.len();

        if let Some((u, [v0, v1])) = factor_rank1_2x2(matrix)
            && sub_width > 1
        {
            if sub_width >= MIN_SPLIT_QUBITS {
                let sub = self.substates[ss_idx].as_mut().unwrap();
                let local = Self::local_qubit(sub, qubit);
                extract_rank1_branch(&mut sub.state, local, v0, v1);
                sub.qubits.remove(local);

                let slot = self.substates.iter().position(Option::is_none).unwrap();
                self.substates[slot] = Some(SubState {
                    state: vec![u[0], u[1]],
                    qubits: smallvec![qubit],
                    maybe_separable: false,
                });
                self.qubit_to_substate[qubit] = slot;
                self.disconnect_substate(ss_idx);
                return Ok(());
            }
            self.substates[ss_idx].as_mut().unwrap().maybe_separable = true;
        }

        let sub = self.substates[ss_idx].as_mut().unwrap();
        let local = Self::local_qubit(sub, qubit);

        if is_diagonal_2x2(matrix) {
            let n = sub.qubits.len();
            apply_diagonal(&mut sub.state, n, local, matrix[0][0], matrix[1][1]);
        } else {
            #[cfg(feature = "parallel")]
            if sub.qubits.len() >= PARALLEL_THRESHOLD_QUBITS {
                apply_single_gate_par(&mut sub.state, local, matrix);
                return Ok(());
            }
            simd::PreparedGate1q::new(matrix).apply_full_sequential(&mut sub.state, local);
        }
        Ok(())
    }

    /// Tensor the live sub-states back into a joint amplitude vector.
    ///
    /// The state is a product over blocks, so the joint amplitude at a global
    /// index is the product of each block's amplitude at the index restricted to
    /// that block's qubits. Sub-states stay normalized through measurement, so no
    /// pending norm is carried.
    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;

        let active: SmallVec<[&SubState; 16]> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .collect();

        if active.len() == 1 && active[0].qubits.len() == self.num_qubits {
            return Ok(active[0].state.clone());
        }

        let mut joint = vec![Complex64::new(0.0, 0.0); dim];
        for (index, amp) in joint.iter_mut().enumerate() {
            let mut product = Complex64::new(1.0, 0.0);
            for sub in &active {
                let mut local = 0usize;
                for (bit, &q) in sub.qubits.iter().enumerate() {
                    local |= ((index >> q) & 1) << bit;
                }
                product *= sub.state[local];
            }
            *amp = product;
        }
        Ok(joint)
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let active: SmallVec<[&SubState; 16]> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .collect();

        if active.len() == 1 && active[0].qubits.len() == self.num_qubits {
            let st = &active[0].state;
            let mut probs = vec![0.0_f64; st.len()];
            #[cfg(feature = "parallel")]
            if active[0].qubits.len() >= PARALLEL_THRESHOLD_QUBITS {
                let src_chunks = st.par_chunks(MIN_PAR_ELEMS);
                let dst_chunks = probs.par_chunks_mut(MIN_PAR_ELEMS);
                src_chunks.zip(dst_chunks).for_each(|(s, d)| {
                    simd::norm_sqr_to_slice(s, d);
                });
                return Ok(probs);
            }
            simd::norm_sqr_to_slice(st, &mut probs);
            return Ok(probs);
        }

        let blocks: Vec<(Vec<f64>, Vec<usize>)> = active
            .iter()
            .map(|sub| {
                let mut probs = vec![0.0_f64; sub.state.len()];
                simd::norm_sqr_to_slice(&sub.state, &mut probs);
                let qubits: Vec<usize> = sub.qubits.to_vec();
                (probs, qubits)
            })
            .collect();

        Ok(crate::backend::probability::merge_probabilities(
            &blocks,
            self.num_qubits,
        ))
    }

    fn block_probabilities(&self) -> Option<crate::backend::probability::Probabilities> {
        // `FactoredBlock::mask` is a u64 and `Probabilities::len` is
        // `1 << total_qubits`, so a wider register has no representable lazy
        // form either; the dense terminal declines it.
        if self.num_qubits >= usize::BITS as usize {
            return None;
        }

        let active: SmallVec<[&SubState; 16]> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .collect();

        if active.len() < 2 {
            return None;
        }

        let blocks = active
            .iter()
            .map(|sub| {
                let mut probs = vec![0.0_f64; sub.state.len()];
                simd::norm_sqr_to_slice(&sub.state, &mut probs);
                let mask = sub.qubits.iter().fold(0u64, |m, &q| m | 1 << q);
                crate::backend::probability::FactoredBlock { probs, mask }
            })
            .collect();

        Some(crate::backend::probability::Probabilities::Factored {
            blocks,
            total_qubits: self.num_qubits,
        })
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Union connected components of the two sub-state partitions, dotted one
    /// component at a time so independent blocks never pay for a `2^n` export.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::Factored(rhs) = other.backend_ref()
            && rhs.num_qubits == self.num_qubits
        {
            return self.overlap_sq_factored(rhs);
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    /// Draws one local index per sub-state and concatenates them, so the cost
    /// is the sum of the block dimensions rather than their product.
    ///
    /// Shots draw in blocks of 256, one ChaCha8 stream per block, and within a
    /// shot the sub-states are visited in slot order with one draw each: the
    /// streams, order and count the dense factored sampler uses, so the two
    /// agree shot for shot at any thread count.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let blocks: Vec<(Vec<f64>, &[usize])> = self
            .substates
            .iter()
            .filter_map(|opt| opt.as_ref())
            .map(|sub| {
                let mut probs = vec![0.0_f64; sub.state.len()];
                simd::norm_sqr_to_slice(&sub.state, &mut probs);
                (
                    crate::backend::sampling::build_cdf(&probs),
                    sub.qubits.as_slice(),
                )
            })
            .collect();

        use crate::backend::sampling::{
            draws_split_across_workers, sample_from_cdf, sample_in_shot_blocks,
        };

        let mut samples = BasisSamples::new(num_shots, self.num_qubits);
        let words_per_shot = samples.words_per_shot();
        let parallel = draws_split_across_workers(num_shots, blocks.len());
        sample_in_shot_blocks(
            samples.words_mut(),
            words_per_shot,
            seed,
            parallel,
            |rng, block_words| {
                for shot_words in block_words.chunks_mut(words_per_shot) {
                    for (cdf, qubits) in &blocks {
                        let r: f64 = rng.random();
                        let local = sample_from_cdf(cdf, r);
                        for (bit, &qubit) in qubits.iter().enumerate() {
                            if (local >> bit) & 1 == 1 {
                                shot_words[qubit / 64] |= 1u64 << (qubit % 64);
                            }
                        }
                    }
                }
            },
        );
        Ok(samples)
    }

    /// A joint Pauli factorizes across independent sub-states, so the value is
    /// the product of the per-block expectations. Blocks the observable does
    /// not touch contribute one and are skipped.
    ///
    /// Every observable that touches a given sub-state is evaluated in one
    /// traversal of it, so the block is read once rather than once per
    /// observable. The cross-block product stays per observable.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let mut groups: Vec<MaskGroup> = vec![Vec::new(); self.substates.len()];
        let mut seen = vec![false; self.num_qubits];
        for (index, observable) in observables.iter().enumerate() {
            self.push_substate_pauli_masks(index, observable, &mut seen, &mut groups)?;
        }

        let mut products = vec![1.0f64; observables.len()];
        let mut masks: Vec<(usize, usize, u32)> = Vec::new();
        for (ss, group) in groups.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let sub = self.substates[ss].as_ref().unwrap();
            masks.clear();
            masks.extend(group.iter().map(|&(_, entry)| entry));
            let (values, _) =
                crate::backend::pauli_eval::pauli_expectations_from_masks(&sub.state, &masks);
            for (&(index, _), value) in group.iter().zip(values) {
                products[index] *= value;
            }
        }
        Ok(products)
    }
}

/// The strings reaching one sub-state, as `(string index, (x mask, z mask, Y
/// count))` in string order.
type MaskGroup = Vec<(usize, (usize, usize, u32))>;

impl FactoredBackend {
    fn overlap_sq_factored(&self, rhs: &FactoredBackend) -> Result<f64> {
        let n = self.num_qubits;
        if n == 0 {
            return Ok(1.0);
        }
        let mut seen_q = vec![false; n];
        let mut seen_a = vec![false; self.substates.len()];
        let mut seen_b = vec![false; rhs.substates.len()];
        let mut queue = Vec::new();
        let mut global_to_comp = vec![0usize; n];
        let mut product = 1.0f64;

        for start in 0..n {
            if seen_q[start] {
                continue;
            }
            seen_q[start] = true;
            queue.clear();
            queue.push(start);
            let mut comp: Vec<usize> = Vec::new();
            let mut a_ids: SmallVec<[usize; 8]> = SmallVec::new();
            let mut b_ids: SmallVec<[usize; 8]> = SmallVec::new();

            while let Some(q) = queue.pop() {
                comp.push(q);
                let sa = self.qubit_to_substate[q];
                if !seen_a[sa] {
                    seen_a[sa] = true;
                    a_ids.push(sa);
                    for &nq in &self.substates[sa].as_ref().unwrap().qubits {
                        if !seen_q[nq] {
                            seen_q[nq] = true;
                            queue.push(nq);
                        }
                    }
                }
                let sb = rhs.qubit_to_substate[q];
                if !seen_b[sb] {
                    seen_b[sb] = true;
                    b_ids.push(sb);
                    for &nq in &rhs.substates[sb].as_ref().unwrap().qubits {
                        if !seen_q[nq] {
                            seen_q[nq] = true;
                            queue.push(nq);
                        }
                    }
                }
            }

            let factor = if a_ids.len() == 1
                && b_ids.len() == 1
                && self.substates[a_ids[0]].as_ref().unwrap().qubits
                    == rhs.substates[b_ids[0]].as_ref().unwrap().qubits
            {
                let sa = self.substates[a_ids[0]].as_ref().unwrap();
                let sb = rhs.substates[b_ids[0]].as_ref().unwrap();
                overlap::dense_overlap_sq(&sa.state, &sb.state)
            } else {
                comp.sort_unstable();
                let m = comp.len();
                let dim =
                    dense_statevector_len(self.name(), "state overlap component", m, &self.limits)?;
                for (pos, &q) in comp.iter().enumerate() {
                    global_to_comp[q] = pos;
                }
                let a_blocks: Vec<(&[Complex64], SmallVec<[usize; 8]>)> = a_ids
                    .iter()
                    .map(|&id| {
                        let sub = self.substates[id].as_ref().unwrap();
                        let pos = sub.qubits.iter().map(|&q| global_to_comp[q]).collect();
                        (sub.state.as_slice(), pos)
                    })
                    .collect();
                let b_blocks: Vec<(&[Complex64], SmallVec<[usize; 8]>)> = b_ids
                    .iter()
                    .map(|&id| {
                        let sub = rhs.substates[id].as_ref().unwrap();
                        let pos = sub.qubits.iter().map(|&q| global_to_comp[q]).collect();
                        (sub.state.as_slice(), pos)
                    })
                    .collect();

                let mut inner = Complex64::new(0.0, 0.0);
                let mut left_norm = 0.0;
                let mut right_norm = 0.0;
                for idx in 0..dim {
                    let mut amp_a = Complex64::new(1.0, 0.0);
                    for (state, pos) in &a_blocks {
                        let mut local = 0usize;
                        for (bit, &p) in pos.iter().enumerate() {
                            local |= ((idx >> p) & 1) << bit;
                        }
                        amp_a *= state[local];
                    }
                    let mut amp_b = Complex64::new(1.0, 0.0);
                    for (state, pos) in &b_blocks {
                        let mut local = 0usize;
                        for (bit, &p) in pos.iter().enumerate() {
                            local |= ((idx >> p) & 1) << bit;
                        }
                        amp_b *= state[local];
                    }
                    inner += amp_a.conj() * amp_b;
                    left_norm += amp_a.norm_sqr();
                    right_norm += amp_b.norm_sqr();
                }
                overlap::normalized(inner.norm_sqr(), left_norm, right_norm)
            };

            if factor == 0.0 {
                return Ok(0.0);
            }
            product *= factor;
        }
        Ok(product)
    }
}
