//! Tensor construction, light-cone queries, sampling, and contractions for [`TensorNetworkBackend`].

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::backend::{
    Backend, BasisSamples, NORM_CLAMP_MIN, dense_statevector_len, reserve_dense_output,
    tensor_probability_len,
};
use crate::error::Result;
use crate::gates::{DiagEntry, Gate};
use crate::pauli::PauliAxis;

use super::expectation::{GateTensorOp, append_gate_tensor, for_each_gate_tensor, pauli_tensor};
use super::frontier::{
    contract_cached_with_frontier, replay_verified_frontier, try_contract_frontier,
};
use super::fuse::{
    STAGE_B_UNREFINED_MIN_TOTAL, compact_tensors, double_ket_owned, plan_compacted_doubled,
    plan_compacted_statevector,
};
use super::plan::{
    greedy_contract, has_branching_2q_topology, plan_network, plan_network_with_mode,
};
use super::slice::{
    CachedPlan, CachedSlices, ContractionLimits, contract_cached, contract_reusing,
    contract_within, doubled_metadata_fingerprint, last_discarded, preflight_peak,
    replay_plan_with_pool, reset_last_contraction_stats,
};
use super::tensor::{BufferPool, Tensor, transpose};

use super::*;

pub(super) fn is_unitary_phase(phase: Complex64) -> bool {
    phase.is_finite() && (phase.norm_sqr() - 1.0).abs() <= UNITARY_EPS
}

fn extract_1q_marginal(rho: &Tensor, ket_leg: LegId, bra_leg: LegId) -> [[Complex64; 2]; 2] {
    let axis = |leg: LegId| {
        rho.legs
            .iter()
            .position(|&l| l == leg)
            .expect("partial trace leaves both open legs on the result")
    };
    let ket_stride = if axis(ket_leg) == 0 { 2 } else { 1 };
    let bra_stride = if axis(bra_leg) == 0 { 2 } else { 1 };
    [
        [rho.data[0], rho.data[bra_stride]],
        [rho.data[ket_stride], rho.data[ket_stride + bra_stride]],
    ]
}

fn apply_collapse_in_place(
    tensor: &mut Tensor,
    axis: usize,
    out_leg: LegId,
    outcome: bool,
    reset: bool,
    inv_norm: f64,
) {
    debug_assert_eq!(tensor.shape[axis], 2);
    let inner: usize = tensor.shape[axis + 1..].iter().product();
    let zero = Complex64::new(0.0, 0.0);
    let scale = Complex64::new(inv_norm, 0.0);
    let in_idx = usize::from(outcome);
    let out_idx = if reset { 0 } else { in_idx };
    for chunk in tensor.data.chunks_exact_mut(2 * inner) {
        let (s0, s1) = chunk.split_at_mut(inner);
        match (in_idx, out_idx) {
            (0, 0) => {
                for x in s0 {
                    *x *= scale;
                }
                s1.fill(zero);
            }
            (1, 1) => {
                s0.fill(zero);
                for x in s1 {
                    *x *= scale;
                }
            }
            (1, 0) => {
                for (d, &s) in s0.iter_mut().zip(s1.iter()) {
                    *d = s * scale;
                }
                s1.fill(zero);
            }
            _ => unreachable!("reset targets |0> and non-reset preserves outcome"),
        }
    }
    tensor.legs[axis] = out_leg;
}

pub(super) fn is_unitary_dense(mat: &[Complex64], dim: usize) -> bool {
    if mat.iter().any(|entry| !entry.is_finite()) {
        return false;
    }
    for i in 0..dim {
        for j in i..dim {
            let mut dot = Complex64::new(0.0, 0.0);
            for row in 0..dim {
                dot += mat[row * dim + i].conj() * mat[row * dim + j];
            }
            if i == j {
                dot -= Complex64::new(1.0, 0.0);
            }
            let norm = dot.norm();
            if !norm.is_finite() || norm > UNITARY_EPS {
                return false;
            }
        }
    }
    true
}

impl TensorNetworkBackend {
    /// Limits every terminal of this backend contracts under.
    pub(super) fn contraction_limits(&self) -> ContractionLimits {
        ContractionLimits::new(&self.limits, self.tolerance)
    }

    /// Add what the contraction just finished discarded to the open query.
    pub(super) fn book_truncation(&self) {
        self.query_discarded
            .set(self.query_discarded.get() + last_discarded());
    }

    /// Close the open query, keeping its discard when it is the worst so far.
    pub(super) fn close_query(&self) {
        let discarded = self.query_discarded.replace(0.0);
        if discarded > self.worst_query_discarded.get() {
            self.worst_query_discarded.set(discarded);
        }
    }

    pub(super) fn fresh_leg(&mut self) -> LegId {
        let id = self.next_leg;
        self.next_leg += 1;
        id
    }

    /// Draw the outcome for `qubit` from its reduced density matrix and append
    /// the renormalizing projector, keeping the network in deferred form.
    ///
    /// The marginal contracts the doubled network, so no `2^n` vector is built
    /// and measurement carries no dense width ceiling. One rng draw per call,
    /// in program order, matching every other backend's outcome stream.
    pub(super) fn collapse_qubit(&mut self, qubit: usize, reset: bool) -> Result<bool> {
        use rand::RngExt;

        let uniform = self.rng.random::<f64>();
        let outcome = (|| -> Result<bool> {
            let rho = self.marginal_1q_compacted(qubit)?;
            let trace = (rho[0][0].re + rho[1][1].re).max(NORM_CLAMP_MIN);
            let prob_one = (rho[1][1].re / trace).clamp(0.0, 1.0);
            let outcome = uniform < prob_one;
            let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);
            self.append_collapse(qubit, outcome, reset, inv_norm);
            Ok(outcome)
        })();
        self.run_discarded += self.query_discarded.replace(0.0);
        outcome
    }

    /// Collapse `qubit` with a caller-supplied uniform draw, so the native
    /// sampler can drive collapses from its own seeded stream without
    /// touching the run rng. `plan` is the sampler's cache slot for this
    /// position; `None` plans the marginal afresh.
    pub(super) fn collapse_qubit_with(
        &mut self,
        qubit: usize,
        reset: bool,
        uniform: f64,
        plan: Option<&mut Option<CachedPlan>>,
        dirty: Option<&mut [bool]>,
    ) -> Result<bool> {
        let rho = self.marginal_1q_with_dirty(qubit, plan, dirty.as_deref())?;
        let trace = (rho[0][0].re + rho[1][1].re).max(NORM_CLAMP_MIN);
        let prob_one = (rho[1][1].re / trace).clamp(0.0, 1.0);
        let outcome = uniform < prob_one;
        let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);
        let owner = self.append_collapse(qubit, outcome, reset, inv_norm);
        if let Some(dirty) = dirty {
            dirty[owner] = true;
        }
        Ok(outcome)
    }

    /// Draw one shot into `samples` by fixing qubits in index order, each bit
    /// from its conditioned marginal with the outcome projector absorbed.
    pub(super) fn sample_one_shot(
        &mut self,
        rng: &mut ChaCha8Rng,
        shot: usize,
        samples: &mut BasisSamples,
        mut plans: Option<&mut [Option<CachedPlan>]>,
    ) -> Result<()> {
        use rand::RngExt;

        let mut dirty = plans.as_ref().map(|_| vec![false; self.tensors.len()]);
        for qubit in 0..self.num_qubits {
            let uniform = rng.random::<f64>();
            let plan = plans.as_deref_mut().map(|plans| &mut plans[qubit]);
            if self.collapse_qubit_with(qubit, false, uniform, plan, dirty.as_deref_mut())? {
                samples.set(shot, qubit);
            }
        }
        Ok(())
    }

    /// Qubit-by-qubit conditional sampling, one doubled-network contraction
    /// per qubit per shot; the module docstring carries the cost trade.
    ///
    /// Each position's contraction is planned, and past the cap sliced, on the
    /// first shot and replayed on the rest: the projector is absorbed into its
    /// owner and leg ids restart with the state, so the doubled network at a
    /// position carries the same metadata in every shot. The cache lives for
    /// this call only, and a fingerprint of that metadata guards every replay.
    pub(super) fn sample_native(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let mut plans: Vec<Option<CachedPlan>> = std::iter::repeat_with(|| None)
            .take(self.num_qubits)
            .collect();
        self.sample_sweep(num_shots, seed, Some(&mut plans))
    }

    /// The sweep behind [`Self::sample_native`], with the plan cache as a
    /// parameter so a reference run can go without one.
    ///
    /// A pre-flight plans the first marginal and reserves its peak
    /// intermediate as a feasibility proxy: later marginals open a different
    /// qubit and can plan a different tree, so the gate is heuristic, not a
    /// guarantee. The state is restored after every shot, errors included.
    pub(super) fn sample_sweep(
        &mut self,
        num_shots: usize,
        seed: u64,
        mut plans: Option<&mut [Option<CachedPlan>]>,
    ) -> Result<BasisSamples> {
        use rand::RngExt;

        let n = self.num_qubits;
        let mut samples = BasisSamples::new(num_shots, n);
        if n == 0 || num_shots == 0 {
            return Ok(samples);
        }

        let network = self.double_for_partial_trace(&[0]);
        let probe_len = preflight_peak(
            &network,
            plans.as_deref_mut().map(|slots| &mut slots[0]),
            self.contraction_limits(),
            self.name(),
            "native sampling",
        )?;
        let mut probe: Vec<Complex64> = Vec::new();
        reserve_dense_output(&mut probe, probe_len, self.name(), "native sampling")?;
        drop(probe);

        let base_tensors = self.tensors.clone();
        let base_output_legs = self.output_legs.clone();
        let base_next_leg = self.next_leg;
        let base_is_unitary = self.is_unitary.clone();

        let owner_axes: Vec<(usize, usize)> = base_output_legs
            .iter()
            .map(|&leg| {
                let owner = base_tensors
                    .iter()
                    .position(|t| t.legs.contains(&leg))
                    .expect("every output leg has an owner");
                let axis = base_tensors[owner]
                    .legs
                    .iter()
                    .position(|&l| l == leg)
                    .expect("owner holds output leg");
                (owner, axis)
            })
            .collect();
        let mut unique_owners: Vec<usize> = owner_axes.iter().map(|&(owner, _)| owner).collect();
        unique_owners.sort_unstable();
        unique_owners.dedup();

        let restore_touched = |backend: &mut Self| {
            for &owner in &unique_owners {
                backend.tensors[owner]
                    .data
                    .copy_from_slice(&base_tensors[owner].data);
                backend.tensors[owner].legs = base_tensors[owner].legs.clone();
            }
            backend.output_legs.copy_from_slice(&base_output_legs);
            backend.next_leg = base_next_leg;
            backend.is_unitary.copy_from_slice(&base_is_unitary);
        };

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let first = self.sample_one_shot(&mut rng, 0, &mut samples, plans.as_deref_mut());
        self.close_query();
        restore_touched(self);
        first?;

        if num_shots == 1 {
            return Ok(samples);
        }

        let all_frontiers = self.tolerance.is_none()
            && plans.as_deref().is_some_and(|slots| {
                slots
                    .iter()
                    .all(|slot| slot.as_ref().is_some_and(CachedPlan::has_frontier))
            });

        if all_frontiers {
            let cached_plans = plans.as_deref().expect("checked is_some");
            let remaining = num_shots - 1;
            let uniforms: Vec<f64> = (0..remaining * n).map(|_| rng.random::<f64>()).collect();
            let words_per_shot = samples.words_per_shot();
            let tail_words = &mut samples.words_mut()[words_per_shot..];

            let run_shot = |work: &mut Vec<Tensor>,
                            slots: &mut Vec<Option<Tensor>>,
                            pool: &mut BufferPool,
                            shot_uniforms: &[f64],
                            shot_words: &mut [u64]| {
                for (q, &uniform) in shot_uniforms.iter().enumerate() {
                    let cached = cached_plans[q].as_ref().expect("frontier verified");
                    let rho = replay_verified_frontier(work, cached, slots, pool);
                    let ket_leg = base_output_legs[q];
                    let bra_leg = ket_leg + base_next_leg + q;
                    let rho_2x2 = extract_1q_marginal(&rho, ket_leg, bra_leg);
                    let trace = (rho_2x2[0][0].re + rho_2x2[1][1].re).max(NORM_CLAMP_MIN);
                    let prob_one = (rho_2x2[1][1].re / trace).clamp(0.0, 1.0);
                    let outcome = uniform < prob_one;
                    if outcome {
                        shot_words[q / 64] |= 1u64 << (q % 64);
                    }
                    let inv_norm = crate::backend::measurement_inv_norm(outcome, prob_one);
                    let (owner, axis) = owner_axes[q];
                    apply_collapse_in_place(
                        &mut work[owner],
                        axis,
                        base_next_leg + q,
                        outcome,
                        false,
                        inv_norm,
                    );
                }
                for &owner in &unique_owners {
                    work[owner].data.copy_from_slice(&base_tensors[owner].data);
                    work[owner].legs = base_tensors[owner].legs.clone();
                }
            };

            #[cfg(feature = "parallel")]
            let ran_parallel = {
                let max_peak = cached_plans
                    .iter()
                    .filter_map(|slot| slot.as_ref().map(CachedPlan::peak))
                    .max()
                    .unwrap_or(0);
                let workers = rayon::current_num_threads().min(remaining);
                let fits_cap = max_peak.saturating_mul(workers) <= self.limits.tn_peak_elements();
                if remaining >= 2 && !crate::backend::serial_kernels() && fits_cap {
                    tail_words
                        .par_chunks_mut(words_per_shot)
                        .zip(uniforms.par_chunks_exact(n))
                        .for_each_init(
                            || (base_tensors.clone(), Vec::new(), BufferPool::default()),
                            |(work, slots, pool), (shot_words, shot_uniforms)| {
                                crate::backend::with_serial_kernels(|| {
                                    run_shot(work, slots, pool, shot_uniforms, shot_words);
                                });
                            },
                        );
                    true
                } else {
                    false
                }
            };
            #[cfg(not(feature = "parallel"))]
            let ran_parallel = false;

            if !ran_parallel {
                let mut work = base_tensors.clone();
                let mut slots = Vec::new();
                let mut pool = BufferPool::default();
                for (shot_words, shot_uniforms) in tail_words
                    .chunks_exact_mut(words_per_shot)
                    .zip(uniforms.chunks_exact(n))
                {
                    run_shot(&mut work, &mut slots, &mut pool, shot_uniforms, shot_words);
                }
            }
            return Ok(samples);
        }

        for shot in 1..num_shots {
            let drawn = self.sample_one_shot(&mut rng, shot, &mut samples, plans.as_deref_mut());
            self.close_query();
            restore_touched(self);
            drawn?;
        }
        Ok(samples)
    }

    /// Absorb the rank-2 tensor that keeps only `outcome` on `qubit`, scaled by
    /// `inv_norm`, into the tensor holding the qubit's output leg, mapping the
    /// kept branch to `|0>` when `reset` is set.
    ///
    /// Contracting into the owner instead of appending keeps the tensor count
    /// constant across measurements, so a measure or reset loop costs one
    /// doubled contraction per event rather than growing the network it
    /// contracts.
    pub(super) fn append_collapse(
        &mut self,
        qubit: usize,
        outcome: bool,
        reset: bool,
        inv_norm: f64,
    ) -> usize {
        let in_leg = self.output_legs[qubit];
        let out_leg = self.fresh_leg();
        let owner = self
            .tensors
            .iter()
            .position(|t| t.legs.contains(&in_leg))
            .expect("every output leg has an owner");
        let axis = self.tensors[owner]
            .legs
            .iter()
            .position(|&l| l == in_leg)
            .expect("owner holds output leg");
        apply_collapse_in_place(
            &mut self.tensors[owner],
            axis,
            out_leg,
            outcome,
            reset,
            inv_norm,
        );
        self.output_legs[qubit] = out_leg;
        self.is_unitary[qubit] = false;
        owner
    }

    pub(super) fn append_matrix(&mut self, qubits: &[usize], data: Vec<Complex64>) {
        append_gate_tensor(
            &mut self.tensors,
            &mut self.output_legs,
            &mut self.next_leg,
            qubits,
            data,
            false,
        );
    }

    pub(super) fn apply_reset(&mut self, qubit: usize) -> Result<()> {
        self.collapse_qubit(qubit, true)?;
        Ok(())
    }

    /// Leg ids the bra copy uses, one entry per live ket leg.
    ///
    /// Every leg is shifted clear of the ket id space by [`Self::next_leg`], so a
    /// bra tensor contracts only against other bra tensors. Callers then map back
    /// to the ket id the legs they want summed over: an output leg mapped to
    /// itself closes that qubit against its twin, which is a trace with identity.
    pub(super) fn bra_leg_map(&self) -> Vec<LegId> {
        (0..self.next_leg).map(|leg| leg + self.next_leg).collect()
    }

    fn double_cone_topology_inner(
        &self,
        is_open: impl Fn(usize) -> bool,
        only_open_components: bool,
    ) -> (Vec<bool>, usize, Vec<LegId>) {
        let mut needed = vec![false; self.next_leg];
        let mut open_legs = vec![false; self.next_leg];
        let mut has_non_unitary = false;
        for (q, &leg) in self.output_legs.iter().enumerate() {
            if is_open(q) {
                open_legs[leg] = true;
                needed[leg] = true;
            } else if !self.is_unitary[q] {
                has_non_unitary = true;
                needed[leg] = true;
            }
        }

        let mut keep = vec![false; self.tensors.len()];
        let mut kept_count = 0usize;
        for (slot, tensor) in keep.iter_mut().zip(&self.tensors).rev() {
            if tensor.legs.iter().any(|&leg| needed[leg]) {
                *slot = true;
                kept_count += 1;
                for &leg in &tensor.legs {
                    needed[leg] = true;
                }
            }
        }
        if kept_count == 0 {
            return (keep, 0, Vec::new());
        }

        if only_open_components && has_non_unitary {
            let mut leg_holders = vec![[usize::MAX; 2]; self.next_leg];
            let mut reachable = vec![false; self.tensors.len()];
            let mut stack = Vec::new();
            for (idx, (tensor, &kept)) in self.tensors.iter().zip(&keep).enumerate() {
                if !kept {
                    continue;
                }
                let mut touches_open = false;
                for &leg in &tensor.legs {
                    if open_legs[leg] {
                        touches_open = true;
                    }
                    let slot = &mut leg_holders[leg];
                    if slot[0] == usize::MAX {
                        slot[0] = idx;
                    } else {
                        slot[1] = idx;
                    }
                }
                if touches_open {
                    reachable[idx] = true;
                    stack.push(idx);
                }
            }
            while let Some(u) = stack.pop() {
                for &leg in &self.tensors[u].legs {
                    let [h0, h1] = leg_holders[leg];
                    let other = if h0 == u { h1 } else { h0 };
                    if other != usize::MAX && !reachable[other] {
                        reachable[other] = true;
                        stack.push(other);
                    }
                }
            }
            kept_count = reachable.iter().filter(|&&r| r).count();
            keep = reachable;
            if kept_count == 0 {
                return (keep, 0, Vec::new());
            }
        }

        let mut holders = vec![0u8; self.next_leg];
        for (tensor, &kept) in self.tensors.iter().zip(&keep) {
            if kept {
                for &leg in &tensor.legs {
                    holders[leg] += 1;
                }
            }
        }

        let mut bra_legs = self.bra_leg_map();
        for leg in 0..self.next_leg {
            if holders[leg] == 1 && !open_legs[leg] {
                bra_legs[leg] = leg;
            }
        }
        (keep, kept_count, bra_legs)
    }

    /// Double the backward light cone of open and non-unitary qubits against
    /// its conjugate.
    ///
    /// Unitary components with closed output legs cancel to identity and are
    /// skipped before doubling. Any closed leg held by a single kept tensor
    /// (either a non-unitary output leg or an internal leg whose downstream
    /// unitary gate was pruned) is closed directly against its bra twin.
    #[cfg(test)]
    pub(super) fn double_cone(&self, is_open: impl Fn(usize) -> bool) -> Vec<Tensor> {
        self.double_cone_inner(is_open, false)
    }

    fn double_cone_inner(
        &self,
        is_open: impl Fn(usize) -> bool,
        only_open_components: bool,
    ) -> Vec<Tensor> {
        let (keep, kept_count, bra_legs) =
            self.double_cone_topology_inner(is_open, only_open_components);
        if kept_count == 0 {
            return Vec::new();
        }
        let mut network = Vec::with_capacity(kept_count * 2);
        for (tensor, &kept) in self.tensors.iter().zip(&keep) {
            if kept {
                network.push(tensor.clone());
                network.push(Tensor {
                    data: tensor.data.iter().map(Complex64::conj).collect(),
                    shape: tensor.shape.clone(),
                    legs: tensor.legs.iter().map(|&leg| bra_legs[leg]).collect(),
                });
            }
        }
        network
    }

    pub(super) fn extract_ket_cone(
        &self,
        is_open: impl Fn(usize) -> bool,
        only_open_components: bool,
    ) -> (Vec<Tensor>, Vec<LegId>) {
        let (keep, kept_count, bra_legs) =
            self.double_cone_topology_inner(is_open, only_open_components);
        if kept_count == 0 {
            return (Vec::new(), bra_legs);
        }
        let mut ket = Vec::with_capacity(kept_count);
        for (tensor, &kept) in self.tensors.iter().zip(&keep) {
            if kept {
                ket.push(tensor.clone());
            }
        }
        (ket, bra_legs)
    }

    pub(super) fn contract_compacted_partial_trace(
        &self,
        kept: &[usize],
        operation: &str,
    ) -> Result<Tensor> {
        let mut open = vec![false; self.num_qubits];
        for &q in kept {
            open[q] = true;
        }
        let (ket, bra_legs) = self.extract_ket_cone(|q| open[q], true);
        let (mut network, _, plan) =
            plan_compacted_doubled(ket, &bra_legs, |_| {}, Some(STAGE_B_UNREFINED_MIN_TOTAL));
        contract_within(
            &mut network,
            &plan,
            self.contraction_limits(),
            self.name(),
            operation,
        )
    }

    /// Build the network for the partial trace of `|psi><psi|` over every qubit
    /// outside `kept`, leaving each kept qubit's ket and bra indices open.
    ///
    /// A kept qubit's ket leg is its output leg and its bra leg is that id plus
    /// [`Self::next_leg`]. Disconnected non-unitary components contribute only a
    /// positive scalar factor that trace normalization cancels, so they are omitted.
    pub(super) fn double_for_partial_trace(&self, kept: &[usize]) -> Vec<Tensor> {
        let mut open = vec![false; self.num_qubits];
        for &q in kept {
            open[q] = true;
        }
        self.double_cone_inner(|q| open[q], true)
    }

    /// Contract `tr_{q != qubit} |psi><psi|` after compacting its ket cone.
    pub(super) fn marginal_1q_compacted(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let ket_leg = self.output_legs[qubit];
        let bra_leg = ket_leg + self.next_leg;
        let rho = self.contract_compacted_partial_trace(&[qubit], "reduced density matrix")?;
        self.book_truncation();
        Ok(extract_1q_marginal(&rho, ket_leg, bra_leg))
    }

    pub(super) fn marginal_1q_with_dirty(
        &self,
        qubit: usize,
        plan: Option<&mut Option<CachedPlan>>,
        dirty_mask: Option<&[bool]>,
    ) -> Result<[[Complex64; 2]; 2]> {
        let ket_leg = self.output_legs[qubit];
        let bra_leg = ket_leg + self.next_leg;
        let operation = "reduced density matrix";
        let rho = match (plan, dirty_mask) {
            (Some(slot), Some(dirty_mask)) => {
                let (keep, kept_count, bra_legs) =
                    self.double_cone_topology_inner(|q| q == qubit, true);
                let fingerprint =
                    doubled_metadata_fingerprint(&self.tensors, &keep, kept_count, &bra_legs);
                if let Some(hit) =
                    try_contract_frontier(&self.tensors, fingerprint, dirty_mask, slot)
                {
                    hit
                } else {
                    let mut network = Vec::with_capacity(kept_count * 2);
                    let mut leaf_dirty = Vec::with_capacity(kept_count * 2);
                    let mut dirty_leaves = Vec::new();
                    for (src_idx, (tensor, &kept)) in self.tensors.iter().zip(&keep).enumerate() {
                        if !kept {
                            continue;
                        }
                        let is_dirty = dirty_mask[src_idx];
                        let ket_slot = network.len();
                        let b_legs: SmallVec<[LegId; 6]> =
                            tensor.legs.iter().map(|&leg| bra_legs[leg]).collect();
                        if is_dirty {
                            dirty_leaves.push((src_idx, ket_slot, b_legs.clone()));
                        }
                        network.push(tensor.clone());
                        network.push(Tensor {
                            data: tensor.data.iter().map(Complex64::conj).collect(),
                            shape: tensor.shape.clone(),
                            legs: b_legs,
                        });
                        leaf_dirty.push(is_dirty);
                        leaf_dirty.push(is_dirty);
                    }
                    contract_cached_with_frontier(
                        &mut network,
                        &leaf_dirty,
                        dirty_leaves,
                        dirty_mask,
                        slot,
                        self.contraction_limits(),
                        self.name(),
                        operation,
                    )?
                }
            }
            (Some(slot), None) => {
                let mut network = self.double_for_partial_trace(&[qubit]);
                contract_cached(
                    &mut network,
                    slot,
                    self.contraction_limits(),
                    self.name(),
                    operation,
                )?
            }
            (None, _) => {
                let (ket, bra_legs) = self.extract_ket_cone(|q| q == qubit, true);
                let allow_non_diag_rank2 = has_branching_2q_topology(&ket);
                let mut network = double_ket_owned(ket, &bra_legs);
                let plan = plan_network_with_mode(&mut network, allow_non_diag_rank2);
                contract_within(
                    &mut network,
                    &plan,
                    self.contraction_limits(),
                    self.name(),
                    operation,
                )?
            }
        };
        self.book_truncation();

        Ok(extract_1q_marginal(&rho, ket_leg, bra_leg))
    }

    /// Contract `<psi|P|psi>` for one joint Pauli observable, unnormalized.
    ///
    /// Qubits the observable omits carry identity, and an identity factor is a
    /// leg closed directly against its twin rather than a tensor appended, which
    /// keeps `n - k` tensors out of the network for a weight-`k` observable.
    pub(super) fn contract_pauli_sandwich(&self, axes: &[Option<PauliAxis>]) -> Result<f64> {
        let (ket, bra_legs) = self.extract_ket_cone(|q| axes[q].is_some(), false);
        if ket.is_empty() {
            return Ok(1.0);
        }
        let (mut network, _, plan) = plan_compacted_doubled(
            ket,
            &bra_legs,
            |net| {
                for (q, &axis) in axes.iter().enumerate() {
                    if let Some(axis) = axis {
                        let ket_leg = self.output_legs[q];
                        net.push(pauli_tensor(Some(axis), ket_leg + self.next_leg, ket_leg));
                    }
                }
            },
            Some(STAGE_B_UNREFINED_MIN_TOTAL),
        );

        let result = contract_within(
            &mut network,
            &plan,
            self.contraction_limits(),
            self.name(),
            "pauli expectation",
        )?;
        self.book_truncation();
        debug_assert!(result.legs.is_empty(), "sandwich leaves every leg paired");
        Ok(result.data[0].re)
    }

    /// Contract the full network and return the amplitude vector in
    /// computational basis order.
    pub(super) fn contract_to_statevector(&self) -> Result<Vec<Complex64>> {
        dense_statevector_len(self.name(), "contraction", self.num_qubits, &self.limits)?;
        if self.num_qubits == 0 {
            return Ok(vec![Complex64::new(1.0, 0.0)]);
        }

        let (mut tensors, plan) = plan_compacted_statevector(self.tensors.clone());
        let result = contract_within(
            &mut tensors,
            &plan,
            self.contraction_limits(),
            self.name(),
            "contraction",
        )?;
        self.book_truncation();
        self.close_query();

        // The result tensor's legs should be exactly the output_legs.
        // PRISM-Q convention: q[0] = LSB of state index. In row-major
        // tensor layout, the last axis is LSB. Use leg order
        // [q_{n-1}, q_{n-2}, ..., q_0], reversed.
        let target_order: Vec<LegId> = self.output_legs.iter().rev().copied().collect();
        let perm: SmallVec<[usize; 6]> = target_order
            .iter()
            .map(|target_leg| {
                result
                    .legs
                    .iter()
                    .position(|l| l == target_leg)
                    .expect("greedy_contract consumes every tensor, so output legs survive")
            })
            .collect();

        let needs_perm = perm.iter().enumerate().any(|(i, &p)| i != p);
        let ordered = if needs_perm {
            transpose(&result, &perm)
        } else {
            result
        };

        Ok(ordered.data)
    }

    pub(super) fn contract_norm_sq(&self, operation: &str) -> Result<f64> {
        if self.is_unitary.iter().all(|&u| u) {
            return Ok(1.0);
        }
        let (ket, bra_legs) = self.extract_ket_cone(|_| false, false);
        if ket.is_empty() {
            return Ok(1.0);
        }
        let (mut network, _, plan) =
            plan_compacted_doubled(ket, &bra_legs, |_| {}, Some(STAGE_B_UNREFINED_MIN_TOTAL));
        let result = contract_within(
            &mut network,
            &plan,
            self.contraction_limits(),
            self.name(),
            operation,
        )?;
        self.book_truncation();
        debug_assert!(result.legs.is_empty(), "norm closes every leg");
        Ok(result.data[0].re)
    }

    pub(super) fn overlap_sq_native(&self, rhs: &Self) -> Result<f64> {
        crate::backend::overlap::require_equal_width(self.num_qubits, rhs.num_qubits)?;
        if self.num_qubits == 0 {
            return Ok(1.0);
        }

        let shift = rhs.next_leg;
        let mut bra_legs: Vec<LegId> = (0..self.next_leg).map(|leg| leg + shift).collect();
        for q in 0..self.num_qubits {
            bra_legs[self.output_legs[q]] = rhs.output_legs[q];
        }

        let mut network = Vec::with_capacity(self.tensors.len() + rhs.tensors.len());
        network.extend(rhs.tensors.iter().cloned());
        for tensor in &self.tensors {
            network.push(Tensor {
                data: tensor.data.iter().map(Complex64::conj).collect(),
                shape: tensor.shape.clone(),
                legs: tensor.legs.iter().map(|&leg| bra_legs[leg]).collect(),
            });
        }

        let self_cap = self.limits.tn_peak_elements();
        let rhs_cap = rhs.limits.tn_peak_elements();
        let (peak_cap, peak_source) = if self_cap <= rhs_cap {
            (self_cap, self.limits.tn_peak_qubits.source)
        } else {
            (rhs_cap, rhs.limits.tn_peak_qubits.source)
        };
        let tolerance = match (self.tolerance, rhs.tolerance) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(t), None) | (None, Some(t)) => Some(t),
            (None, None) => None,
        };
        let limits = ContractionLimits {
            peak_cap,
            peak_source,
            slice_budget: self.limits.tn_slices.value.min(rhs.limits.tn_slices.value),
            tolerance,
        };

        let inner = greedy_contract(&mut network, limits, self.name(), "state overlap")?;
        debug_assert!(inner.legs.is_empty(), "overlap pairs every output leg");
        if self.tolerance.is_some() {
            self.book_truncation();
        }
        if rhs.tolerance.is_some() {
            rhs.book_truncation();
        }

        let left_norm_sq = self.contract_norm_sq("state overlap")?;
        let right_norm_sq = rhs.contract_norm_sq("state overlap")?;
        self.close_query();
        rhs.close_query();

        Ok(crate::backend::overlap::normalized(
            inner.data[0].norm_sqr(),
            left_norm_sq,
            right_norm_sq,
        ))
    }

    /// Joint computational-basis distribution over `qubits`, `2^k` entries with
    /// `qubits[0]` as the lowest bit, contracted without expanding `2^n`.
    pub(crate) fn subset_probabilities(&self, qubits: &[usize]) -> Result<Vec<f64>> {
        crate::backend::schmidt::validate_qubit_set(qubits, self.num_qubits)?;
        tensor_probability_len(self.name(), qubits.len(), &self.limits)?;

        if qubits.len() == self.num_qubits
            && dense_statevector_len(self.name(), "contraction", self.num_qubits, &self.limits)
                .is_ok()
        {
            let full = self.probabilities()?;
            return Ok(
                crate::backend::probability::Probabilities::Dense(full).subset_marginal(qubits)
            );
        }

        let mut open = vec![false; self.num_qubits];
        for &q in qubits {
            open[q] = true;
        }
        let (ket, bra_legs) = self.extract_ket_cone(|q| open[q], true);
        let base_out = self.next_leg * 2;
        let out_legs: Vec<LegId> = (0..qubits.len()).map(|i| base_out + i).collect();
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        let (mut network, _, plan) = plan_compacted_doubled(
            ket,
            &bra_legs,
            |net| {
                for (i, &q) in qubits.iter().enumerate() {
                    let ket_leg = self.output_legs[q];
                    let bra_leg = ket_leg + self.next_leg;
                    let mut data = vec![zero; 8];
                    data[0] = one;
                    data[7] = one;
                    net.push(Tensor {
                        data,
                        shape: smallvec::smallvec![2, 2, 2],
                        legs: smallvec::smallvec![out_legs[i], ket_leg, bra_leg],
                    });
                }
            },
            Some(STAGE_B_UNREFINED_MIN_TOTAL),
        );

        let result = contract_within(
            &mut network,
            &plan,
            self.contraction_limits(),
            self.name(),
            "subset probabilities",
        )?;
        self.book_truncation();
        self.close_query();
        debug_assert_eq!(result.rank(), qubits.len());

        // Row-major layout puts the last axis as LSB, so reverse `out_legs` to
        // place `qubits[0]` in bit 0.
        let perm: SmallVec<[usize; 6]> = out_legs
            .iter()
            .rev()
            .map(|target| {
                result
                    .legs
                    .iter()
                    .position(|leg| leg == target)
                    .expect("subset contraction preserves every output leg")
            })
            .collect();
        let ordered = if perm.iter().enumerate().any(|(i, &p)| i != p) {
            transpose(&result, &perm)
        } else {
            result
        };

        let mut probs: Vec<f64> = ordered.data.iter().map(|z| z.re.max(0.0)).collect();
        let sum: f64 = probs.iter().sum();
        if sum > NORM_CLAMP_MIN && sum.is_finite() {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p *= inv;
            }
        }
        Ok(probs)
    }

    /// Contract `<b|psi>` for each requested computational-basis bitstring
    /// (`bits[q]` is the bit for qubit `q`), sharing one cached plan and buffer
    /// pool across all entries without expanding `2^n`.
    pub(crate) fn amplitudes_of(&self, basis_states: &[Vec<bool>]) -> Result<Vec<Complex64>> {
        if basis_states.is_empty() {
            return Ok(Vec::new());
        }
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        if self.num_qubits == 0 {
            return Ok(vec![one; basis_states.len()]);
        }

        let mut template = self.tensors.clone();
        compact_tensors(&mut template, true);
        let base = template.len();
        template.reserve(self.num_qubits);
        for &leg in &self.output_legs {
            template.push(Tensor {
                data: vec![one, zero],
                shape: smallvec::smallvec![2],
                legs: smallvec::smallvec![leg],
            });
        }
        let plan = plan_network(&mut template);

        let limits = self.contraction_limits();
        let mut slice_cache: Option<CachedSlices> = None;
        let mut pool = BufferPool::default();
        let mut out = Vec::with_capacity(basis_states.len());
        for bits in basis_states {
            debug_assert_eq!(bits.len(), self.num_qubits);
            let mut network = template.clone();
            for (q, &bit) in bits.iter().enumerate() {
                if bit {
                    network[base + q].data[0] = zero;
                    network[base + q].data[1] = one;
                }
            }
            let result = if plan.peak <= limits.peak_cap {
                reset_last_contraction_stats();
                replay_plan_with_pool(&mut network, &plan, &mut pool)
            } else {
                contract_reusing(
                    &mut network,
                    &plan,
                    Some(&mut slice_cache),
                    limits,
                    self.name(),
                    "amplitude",
                )?
            };
            self.book_truncation();
            self.close_query();
            debug_assert!(result.legs.is_empty(), "amplitude closes every output leg");
            out.push(result.data[0]);
        }
        Ok(out)
    }

    pub(super) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let num_qubits = self.num_qubits;
        for_each_gate_tensor(gate, targets, num_qubits, |op| {
            match op {
                GateTensorOp::OneQ(q, mat) => self.append_matrix(&[q], mat.as_flattened().to_vec()),
                GateTensorOp::TwoQ(q0, q1, mat) => {
                    self.append_matrix(&[q0, q1], mat.as_flattened().to_vec())
                }
                GateTensorOp::NQ(qubits, matrix) => self.append_matrix(qubits, matrix),
            }
            Ok(())
        })?;
        self.record_gate_unitarity(gate, targets);
        Ok(())
    }

    pub(super) fn record_gate_unitarity(&mut self, gate: &Gate, targets: &[usize]) {
        match gate {
            Gate::Fused(mat) => {
                if !is_unitary_dense(mat.as_flattened(), 2) {
                    self.is_unitary[targets[0]] = false;
                }
            }
            Gate::Fused2q(mat) => {
                if !is_unitary_dense(mat.as_flattened(), 4) {
                    self.is_unitary[targets[0]] = false;
                    self.is_unitary[targets[1]] = false;
                }
            }
            Gate::Cu(mat) => {
                if !is_unitary_dense(mat.as_flattened(), 2) {
                    self.is_unitary[targets[0]] = false;
                    self.is_unitary[targets[1]] = false;
                }
            }
            Gate::Mcu(data) => {
                if !is_unitary_dense(data.mat().as_flattened(), 2) {
                    for &q in targets {
                        self.is_unitary[q] = false;
                    }
                }
            }
            Gate::MultiFused(data) => {
                for &(q, ref mat) in data.gates() {
                    if !is_unitary_dense(mat.as_flattened(), 2) {
                        self.is_unitary[q] = false;
                    }
                }
            }
            Gate::Multi2q(data) => {
                for &(q0, q1, ref mat) in data.gates() {
                    if !is_unitary_dense(mat.as_flattened(), 4) {
                        self.is_unitary[q0] = false;
                        self.is_unitary[q1] = false;
                    }
                }
            }
            Gate::BatchPhase(data) => {
                for &(q1, phase) in data.phases() {
                    if !is_unitary_phase(phase) {
                        self.is_unitary[targets[0]] = false;
                        self.is_unitary[q1] = false;
                    }
                }
            }
            Gate::DiagonalBatch(data) => {
                for entry in data.entries() {
                    match *entry {
                        DiagEntry::Phase1q { qubit, d0, d1 } => {
                            if !(is_unitary_phase(d0) && is_unitary_phase(d1)) {
                                self.is_unitary[qubit] = false;
                            }
                        }
                        DiagEntry::Phase2q { q0, q1, phase } => {
                            if !is_unitary_phase(phase) {
                                self.is_unitary[q0] = false;
                                self.is_unitary[q1] = false;
                            }
                        }
                        DiagEntry::Parity2q {
                            q0, q1, same, diff, ..
                        } => {
                            if !(is_unitary_phase(same) && is_unitary_phase(diff)) {
                                self.is_unitary[q0] = false;
                                self.is_unitary[q1] = false;
                            }
                        }
                    }
                }
            }
            Gate::Unitary(data) => {
                let dim = 1usize << data.num_qubits();
                if !is_unitary_dense(data.matrix(), dim) {
                    for &q in targets {
                        self.is_unitary[q] = false;
                    }
                }
            }
            _ => {}
        }
    }
}
