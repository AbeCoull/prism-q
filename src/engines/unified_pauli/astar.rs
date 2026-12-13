//! Exact reachability and remaining flip budget pruning for SPD and PauliPath.
//!
//! Tracks Pauli letters reachable from `|0^n>` and an upper bound on how many letters outside
//! the initial stabilizer basis the remaining prefix can clear, pruning branches whose
//! terminal expectation on `|0^n>` is provably zero.

use super::pauli_path::{ChannelAction, PathOp};
use super::spd::SpdKey;
use super::{PauliAxis, PauliInitialState, snapped_sin_cos, z_rotation_angle, zz_rotation_angle};
use crate::circuit::{Circuit, Instruction, SmallVec, smallvec};
use crate::gates::Gate;

/// Minimum weighted sum size before building a pruning plan lazily.
pub(super) const ASTAR_TRIGGER_TERMS: usize = 128;

const ALLOW_I: u8 = 1 << 0;
const ALLOW_Z: u8 = 1 << 1;
const ALLOW_X: u8 = 1 << 2;
const ALLOW_Y: u8 = 1 << 3;
const ALLOW_IZ: u8 = ALLOW_I | ALLOW_Z;
const ALLOW_IX: u8 = ALLOW_I | ALLOW_X;
const ALLOW_IY: u8 = ALLOW_I | ALLOW_Y;
const ALLOW_ALL: u8 = 0b1111;
const PTM_IDENTITY_EPS_SQ: f64 = 1e-30;

/// Product stabilizer basis on each qubit at the end of the initial single qubit Clifford and
/// Swap prefix.
pub(super) struct BasisMasks {
    z_basis: SmallVec<[u64; 2]>,
    x_basis: SmallVec<[u64; 2]>,
    y_basis: SmallVec<[u64; 2]>,
    /// Basis tag per qubit: 0 = Z (`{I, Z}`), 1 = X (`{I, X}`), 2 = Y (`{I, Y}`).
    tags: Vec<u8>,
}

impl BasisMasks {
    fn from_allowed(allowed: &[u8], num_words: usize) -> Self {
        let mut z_basis: SmallVec<[u64; 2]> = smallvec![0; num_words];
        let mut x_basis: SmallVec<[u64; 2]> = smallvec![0; num_words];
        let mut y_basis: SmallVec<[u64; 2]> = smallvec![0; num_words];
        let mut tags = Vec::with_capacity(allowed.len());
        for (q, &m) in allowed.iter().enumerate() {
            let w = q / 64;
            let bit = 1u64 << (q % 64);
            match m {
                ALLOW_IX => {
                    x_basis[w] |= bit;
                    tags.push(1);
                }
                ALLOW_IY => {
                    y_basis[w] |= bit;
                    tags.push(2);
                }
                _ => {
                    z_basis[w] |= bit;
                    tags.push(0);
                }
            }
        }
        Self {
            z_basis,
            x_basis,
            y_basis,
            tags,
        }
    }

    #[inline(always)]
    fn is_bad_letter(&self, q: usize, code: u8) -> bool {
        match self.tags[q] {
            0 => (code & 2) != 0,
            1 => (code & 1) != 0,
            _ => ((code >> 1) ^ (code & 1)) != 0,
        }
    }

    #[inline(always)]
    fn bad_count(&self, x: &[u64], z: &[u64]) -> u32 {
        let bz = self.z_basis.as_slice();
        let bx = self.x_basis.as_slice();
        let by = self.y_basis.as_slice();
        let mut count = 0u32;
        for w in 0..bz.len() {
            let xw = x[w];
            let zw = z[w];
            let bad = (xw & bz[w]) | (zw & bx[w]) | ((xw ^ zw) & by[w]);
            count += bad.count_ones();
        }
        count
    }
}

/// Compact handle into [`AstarPlan::forbid_words`] for step `t`.
#[derive(Clone, Copy)]
struct StepFilterMeta {
    /// Start index in `AstarPlan::forbid_words` (`3 * num_words` entries), or `usize::MAX`.
    forbid_offset: usize,
    bad_budget: u32,
    check_budget: bool,
}

impl StepFilterMeta {
    const INACTIVE: Self = Self {
        forbid_offset: usize::MAX,
        bad_budget: u32::MAX,
        check_budget: false,
    };

    #[inline(always)]
    fn is_active(self) -> bool {
        self.forbid_offset != usize::MAX || self.check_budget
    }
}

/// Exact admissibility filter view for one backward step, borrowing the plan's flat word slab.
#[derive(Clone, Copy)]
pub(super) struct StepFilter<'a> {
    forbid_z: &'a [u64],
    forbid_x: &'a [u64],
    forbid_y: &'a [u64],
    bad_budget: u32,
    check_budget: bool,
}

impl StepFilter<'_> {
    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        !self.forbid_z.is_empty() || self.check_budget
    }

    #[inline(always)]
    pub(super) fn is_alive<K: SpdKey>(&self, pauli: &K, basis: &BasisMasks) -> bool {
        let x = pauli.x();
        let z = pauli.z();
        if !self.forbid_z.is_empty() {
            for w in 0..self.forbid_z.len() {
                let xw = x[w];
                let zw = z[w];
                let hit = ((!xw & zw) & self.forbid_z[w])
                    | ((xw & !zw) & self.forbid_x[w])
                    | ((xw & zw) & self.forbid_y[w]);
                if hit != 0 {
                    return false;
                }
            }
        }
        !(self.check_budget && basis.bad_count(x, z) > self.bad_budget)
    }

    #[cfg(feature = "gpu")]
    pub(super) fn to_gpu_params(
        self,
        basis: &BasisMasks,
    ) -> Option<crate::gpu::kernels::pauli_path::PpAstarParams> {
        let mut flags = 0u32;
        if !self.forbid_z.is_empty() {
            flags |= 1;
        }
        if self.check_budget {
            flags |= 2;
        }
        if flags == 0 {
            return None;
        }
        let get = |slice: &[u64], idx: usize| slice.get(idx).copied().unwrap_or(0);
        Some(crate::gpu::kernels::pauli_path::PpAstarParams {
            fz0: get(self.forbid_z, 0),
            fz1: get(self.forbid_z, 1),
            fx0: get(self.forbid_x, 0),
            fx1: get(self.forbid_x, 1),
            fy0: get(self.forbid_y, 0),
            fy1: get(self.forbid_y, 1),
            bz0: get(basis.z_basis.as_slice(), 0),
            bz1: get(basis.z_basis.as_slice(), 1),
            bx0: get(basis.x_basis.as_slice(), 0),
            bx1: get(basis.x_basis.as_slice(), 1),
            by0: get(basis.y_basis.as_slice(), 0),
            by1: get(basis.y_basis.as_slice(), 1),
            bad_budget: self.bad_budget,
            flags,
        })
    }
}

/// Forward reachability table independent of the observable, reusable across queries on one
/// circuit.
pub(super) struct ForwardReachability {
    num_qubits: usize,
    num_words: usize,
    t_cliff: usize,
    /// Flat `(limit + 1) * num_qubits` table; row `t` holds allowed letters before op `t`.
    fwd_states: Vec<u8>,
    /// Earliest step `t` at which every qubit allows all four Pauli letters.
    saturated_from: usize,
    pub(super) basis: BasisMasks,
}

fn initial_allowed_for_state(num_qubits: usize, state: &PauliInitialState) -> (Vec<u8>, bool) {
    match state {
        PauliInitialState::Zero | PauliInitialState::ComputationalBasis(_) => {
            (vec![ALLOW_IZ; num_qubits], true)
        }
        PauliInitialState::ProductBloch(bloch) => {
            let mut allowed = Vec::with_capacity(num_qubits);
            let mut stabilizer_product = true;
            for &[bx, by, bz] in bloch {
                let mut m = ALLOW_I;
                if bx != 0.0 {
                    m |= ALLOW_X;
                }
                if by != 0.0 {
                    m |= ALLOW_Y;
                }
                if bz != 0.0 {
                    m |= ALLOW_Z;
                }
                if !matches!(m, ALLOW_IZ | ALLOW_IX | ALLOW_IY) {
                    stabilizer_product = false;
                }
                allowed.push(m);
            }
            (allowed, stabilizer_product)
        }
    }
}

impl ForwardReachability {
    pub(super) fn from_circuit(circuit: &Circuit, limit: usize) -> Self {
        Self::from_circuit_with_state(circuit, limit, &PauliInitialState::Zero)
    }

    pub(super) fn from_circuit_with_state(
        circuit: &Circuit,
        limit: usize,
        state: &PauliInitialState,
    ) -> Self {
        let n = circuit.num_qubits;
        let num_words = n.div_ceil(64).max(1);
        let mut fwd_states = vec![0u8; (limit + 1) * n];
        let (init_allowed, stabilizer_product) = initial_allowed_for_state(n, state);
        fwd_states[..n].copy_from_slice(&init_allowed);
        let mut t_cliff = if stabilizer_product { 0 } else { limit + 1 };
        let mut in_prefix = stabilizer_product;
        let mut saturated_from = limit + 1;

        for idx in 0..limit {
            let (prev_slice, rest) = fwd_states.split_at_mut((idx + 1) * n);
            let prev = &prev_slice[idx * n..];
            let next = &mut rest[..n];
            next.copy_from_slice(prev);
            if saturated_from <= idx {
                continue;
            }
            if let Instruction::Gate { gate, targets } = &circuit.instructions[idx] {
                if in_prefix && is_prefix_1q_clifford_or_swap(gate) {
                    t_cliff = idx + 1;
                } else {
                    in_prefix = false;
                }
                step_fwd_gate(next, gate, targets);
                if !in_prefix && next.iter().all(|&m| m == ALLOW_ALL) {
                    saturated_from = idx + 1;
                }
            } else if in_prefix {
                t_cliff = idx + 1;
            }
        }
        let basis_row = if t_cliff <= limit { t_cliff } else { 0 };
        let basis =
            BasisMasks::from_allowed(&fwd_states[basis_row * n..(basis_row + 1) * n], num_words);
        Self {
            num_qubits: n,
            num_words,
            t_cliff,
            fwd_states,
            saturated_from,
            basis,
        }
    }

    pub(super) fn from_path_ops(num_qubits: usize, ops: &[PathOp], limit: usize) -> Self {
        Self::from_path_ops_with_state(num_qubits, ops, limit, &PauliInitialState::Zero)
    }

    pub(super) fn from_path_ops_with_state(
        num_qubits: usize,
        ops: &[PathOp],
        limit: usize,
        state: &PauliInitialState,
    ) -> Self {
        let n = num_qubits;
        let num_words = n.div_ceil(64).max(1);
        let mut fwd_states = vec![0u8; (limit + 1) * n];
        let (init_allowed, stabilizer_product) = initial_allowed_for_state(n, state);
        fwd_states[..n].copy_from_slice(&init_allowed);
        let mut t_cliff = if stabilizer_product { 0 } else { limit + 1 };
        let mut in_prefix = stabilizer_product;
        // Channels with zero eigenvalues can shrink allowed letters, so do not skip updates.
        let mut saturated_from = limit + 1;

        for idx in 0..limit {
            let (prev_slice, rest) = fwd_states.split_at_mut((idx + 1) * n);
            let prev = &prev_slice[idx * n..];
            let next = &mut rest[..n];
            next.copy_from_slice(prev);
            match &ops[idx] {
                PathOp::Gate(gate, targets) => {
                    if in_prefix && is_prefix_1q_clifford_or_swap(gate) {
                        t_cliff = idx + 1;
                    } else {
                        in_prefix = false;
                    }
                    step_fwd_gate(next, gate, targets);
                }
                PathOp::Channel(action, qubits) => {
                    in_prefix = false;
                    step_fwd_channel(next, action, qubits);
                }
            }
            if !in_prefix && next.iter().all(|&m| m == ALLOW_ALL) {
                saturated_from = saturated_from.min(idx + 1);
            } else {
                saturated_from = limit + 1;
            }
        }
        let basis_row = if t_cliff <= limit { t_cliff } else { 0 };
        let basis =
            BasisMasks::from_allowed(&fwd_states[basis_row * n..(basis_row + 1) * n], num_words);
        Self {
            num_qubits: n,
            num_words,
            t_cliff,
            fwd_states,
            saturated_from,
            basis,
        }
    }

    /// Build pruning filters for one observable over circuit prefix `0..limit`.
    /// When `keep` is provided, operations with `!keep[t]` are skipped directly.
    pub(super) fn plan_for_circuit<K: SpdKey>(
        &self,
        circuit: &Circuit,
        limit: usize,
        keep: Option<&[bool]>,
        terms: &[(K, f64)],
    ) -> AstarPlan {
        let n = self.num_qubits;
        let mut bwd_states = vec![0u8; (limit + 1) * n];
        let init_bwd = initial_bwd_allowed(n, self.num_words, terms);
        bwd_states[limit * n..(limit + 1) * n].copy_from_slice(&init_bwd);
        let mut skip_op = vec![false; limit];
        for t in (0..limit).rev() {
            let (left, right) = bwd_states.split_at_mut((t + 1) * n);
            let cur = &mut left[t * n..];
            cur.copy_from_slice(&right[..n]);
            if keep.is_some_and(|k| !k[t]) {
                skip_op[t] = true;
                continue;
            }
            if let Instruction::Gate { gate, targets } = &circuit.instructions[t] {
                if targets.iter().all(|&q| cur[q] == ALLOW_I) {
                    skip_op[t] = true;
                } else {
                    step_bwd_gate(cur, gate, targets);
                }
            } else {
                skip_op[t] = true;
            }
        }

        let mut budgets = vec![u32::MAX; limit + 1];
        if self.t_cliff <= limit {
            budgets[self.t_cliff] = 0;
            for t in self.t_cliff..limit {
                let delta = if skip_op[t] {
                    0
                } else if let Instruction::Gate { gate, targets } = &circuit.instructions[t] {
                    delta_clear_gate(
                        gate,
                        targets,
                        &self.basis,
                        &self.fwd_states[t * n..(t + 1) * n],
                        &bwd_states[(t + 1) * n..(t + 2) * n],
                    )
                } else {
                    0
                };
                budgets[t + 1] = budgets[t].saturating_add(delta);
            }
        }

        self.assemble_plan(limit, &bwd_states, &budgets, skip_op)
    }

    /// Build pruning filters for one observable over noisy `ops[0..limit]`.
    pub(super) fn plan_for_path_ops<K: SpdKey>(
        &self,
        ops: &[PathOp],
        limit: usize,
        terms: &[(K, f64)],
    ) -> AstarPlan {
        let n = self.num_qubits;
        let mut bwd_states = vec![0u8; (limit + 1) * n];
        let init_bwd = initial_bwd_allowed(n, self.num_words, terms);
        bwd_states[limit * n..(limit + 1) * n].copy_from_slice(&init_bwd);
        let mut skip_op = vec![false; limit];
        for t in (0..limit).rev() {
            let (left, right) = bwd_states.split_at_mut((t + 1) * n);
            let cur = &mut left[t * n..];
            cur.copy_from_slice(&right[..n]);
            match &ops[t] {
                PathOp::Gate(gate, targets) => {
                    if targets.iter().all(|&q| cur[q] == ALLOW_I) {
                        skip_op[t] = true;
                    } else {
                        step_bwd_gate(cur, gate, targets);
                    }
                }
                PathOp::Channel(action, qubits) => {
                    let fixes_identity = match action {
                        ChannelAction::Local { .. } | ChannelAction::Depolarizing2q { .. } => true,
                        ChannelAction::Ptm1q { rows, .. } => {
                            rows[0].len() == 1
                                && rows[0][0].0 == 0
                                && (rows[0][0].1 - 1.0).powi(2) < PTM_IDENTITY_EPS_SQ
                        }
                        ChannelAction::Ptm2q { rows, .. } => {
                            rows[0].len() == 1
                                && rows[0][0].0 == 0
                                && (rows[0][0].1 - 1.0).powi(2) < PTM_IDENTITY_EPS_SQ
                        }
                    };
                    if fixes_identity && qubits.iter().all(|&q| cur[q] == ALLOW_I) {
                        skip_op[t] = true;
                    } else {
                        step_bwd_channel(cur, action, qubits);
                    }
                }
            }
        }

        let mut budgets = vec![u32::MAX; limit + 1];
        if self.t_cliff <= limit {
            budgets[self.t_cliff] = 0;
            for t in self.t_cliff..limit {
                let delta = if skip_op[t] {
                    0
                } else {
                    match &ops[t] {
                        PathOp::Gate(gate, targets) => delta_clear_gate(
                            gate,
                            targets,
                            &self.basis,
                            &self.fwd_states[t * n..(t + 1) * n],
                            &bwd_states[(t + 1) * n..(t + 2) * n],
                        ),
                        PathOp::Channel(action, qubits) => delta_clear_channel(
                            action,
                            qubits,
                            &self.basis,
                            &self.fwd_states[t * n..(t + 1) * n],
                            &bwd_states[(t + 1) * n..(t + 2) * n],
                        ),
                    }
                };
                budgets[t + 1] = budgets[t].saturating_add(delta);
            }
        }

        self.assemble_plan(limit, &bwd_states, &budgets, skip_op)
    }

    fn assemble_plan(
        &self,
        limit: usize,
        bwd_states: &[u8],
        budgets: &[u32],
        skip_op: Vec<bool>,
    ) -> AstarPlan {
        let n = self.num_qubits;
        let num_words = self.num_words;
        let mut filters = Vec::with_capacity(limit + 1);
        let mut forbid_words = Vec::new();
        let mut scratch_z: SmallVec<[u64; 2]> = smallvec![0; num_words];
        let mut scratch_x: SmallVec<[u64; 2]> = smallvec![0; num_words];
        let mut scratch_y: SmallVec<[u64; 2]> = smallvec![0; num_words];

        for t in 0..=limit {
            if t < limit && skip_op[t] {
                filters.push(StepFilterMeta::INACTIVE);
                continue;
            }
            // At t <= t_cliff, fwd_states[t] is already an exact product stabilizer basis,
            // so the forbid masks capture every disallowed letter without consulting basis.
            let budget = if t <= self.t_cliff {
                u32::MAX
            } else {
                budgets[t]
            };
            if t >= self.saturated_from && budget as usize >= n {
                filters.push(StepFilterMeta::INACTIVE);
                continue;
            }
            filters.push(build_step_filter(
                &self.fwd_states[t * n..(t + 1) * n],
                &bwd_states[t * n..(t + 1) * n],
                &self.basis,
                budget,
                &mut scratch_z,
                &mut scratch_x,
                &mut scratch_y,
                &mut forbid_words,
            ));
        }

        AstarPlan::from_parts(num_words, forbid_words, filters, skip_op)
    }
}

/// Pruning filters and skip flags for one observable backward walk.
pub(super) struct AstarPlan {
    num_words: usize,
    forbid_words: Vec<u64>,
    filters: Vec<StepFilterMeta>,
    pub(super) skip_op: Vec<bool>,
    /// Count of unskipped operations strictly below `t` before the highest active filter
    /// that can shrink the exact sum. Provides a strict lower bound on remaining work in
    /// `run_spd_exact_within`.
    guaranteed_non_shrinking_below: Vec<usize>,
}

impl AstarPlan {
    fn from_parts(
        num_words: usize,
        forbid_words: Vec<u64>,
        filters: Vec<StepFilterMeta>,
        skip_op: Vec<bool>,
    ) -> Self {
        let limit = skip_op.len();
        let mut highest_active = None;
        for (t, f) in filters.iter().enumerate().take(limit) {
            if f.is_active() {
                highest_active = Some(t);
            }
        }
        let mut guaranteed = vec![0usize; limit];
        let start = highest_active.map_or(0, |ha| ha + 1);
        let mut acc = 0usize;
        for t in start..limit {
            guaranteed[t] = acc;
            if !skip_op[t] {
                acc += 1;
            }
        }
        Self {
            num_words,
            forbid_words,
            filters,
            skip_op,
            guaranteed_non_shrinking_below: guaranteed,
        }
    }

    #[inline(always)]
    pub(super) fn filter(&self, idx: usize) -> StepFilter<'_> {
        let meta = self.filters[idx];
        if meta.forbid_offset == usize::MAX {
            StepFilter {
                forbid_z: &[],
                forbid_x: &[],
                forbid_y: &[],
                bad_budget: meta.bad_budget,
                check_budget: meta.check_budget,
            }
        } else {
            let off = meta.forbid_offset;
            let w = self.num_words;
            StepFilter {
                forbid_z: &self.forbid_words[off..off + w],
                forbid_x: &self.forbid_words[off + w..off + 2 * w],
                forbid_y: &self.forbid_words[off + 2 * w..off + 3 * w],
                bad_budget: meta.bad_budget,
                check_budget: meta.check_budget,
            }
        }
    }

    #[inline(always)]
    pub(super) fn guaranteed_ops_below(&self, idx: usize) -> usize {
        self.guaranteed_non_shrinking_below[idx]
    }
}

#[inline]
fn is_prefix_1q_clifford_or_swap(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Swap
    )
}

#[inline]
fn swap_bits(m: u8, bit_a: u8, bit_b: u8) -> u8 {
    let a = (m >> bit_a) & 1;
    let b = (m >> bit_b) & 1;
    if a != b {
        m ^ (1 << bit_a) ^ (1 << bit_b)
    } else {
        m
    }
}

#[inline]
fn axis_code(axis: PauliAxis) -> u8 {
    match axis {
        PauliAxis::Z => 1,
        PauliAxis::X => 2,
        PauliAxis::Y => 3,
    }
}

#[inline]
fn xor_close(m: u8, code: u8) -> u8 {
    let mut out = m;
    for c in 0..4u8 {
        if (m & (1 << c)) != 0 {
            out |= 1 << (c ^ code);
        }
    }
    out
}

fn step_fwd_gate(allowed: &mut [u8], gate: &Gate, targets: &[usize]) {
    if let Some(theta) = z_rotation_angle(gate) {
        let (sin, cos) = snapped_sin_cos(theta);
        let q = targets[0];
        if sin != 0.0 {
            if cos == 0.0 {
                allowed[q] = swap_bits(allowed[q], 2, 3);
            } else if (allowed[q] & (ALLOW_X | ALLOW_Y)) != 0 {
                allowed[q] |= ALLOW_X | ALLOW_Y;
            }
        }
        return;
    }
    if let Some(theta) = zz_rotation_angle(gate) {
        let (sin, cos) = snapped_sin_cos(theta);
        if sin != 0.0 {
            let (a, b) = (targets[0], targets[1]);
            let (ma, mb) = (allowed[a], allowed[b]);
            let (mut na, mut nb) = (0u8, 0u8);
            for ca in 0..4u8 {
                for cb in 0..4u8 {
                    let keep_ok = (cos != 0.0) && (((ma >> ca) & 1) != 0 && ((mb >> cb) & 1) != 0);
                    let anti = ((ca >> 1) ^ (cb >> 1)) != 0;
                    let flip_ok = if anti {
                        ((ma >> (ca ^ 1)) & 1) != 0 && ((mb >> (cb ^ 1)) & 1) != 0
                    } else {
                        ((ma >> ca) & 1) != 0 && ((mb >> cb) & 1) != 0
                    };
                    if keep_ok || flip_ok {
                        na |= 1 << ca;
                        nb |= 1 << cb;
                    }
                }
            }
            allowed[a] = na;
            allowed[b] = nb;
        }
        return;
    }
    match gate {
        Gate::Id | Gate::X | Gate::Y | Gate::Z => {}
        Gate::H => {
            let q = targets[0];
            allowed[q] = swap_bits(allowed[q], 1, 2);
        }
        Gate::S | Gate::Sdg => {
            let q = targets[0];
            allowed[q] = swap_bits(allowed[q], 2, 3);
        }
        Gate::SX | Gate::SXdg => {
            let q = targets[0];
            allowed[q] = swap_bits(allowed[q], 1, 3);
        }
        Gate::Swap => {
            allowed.swap(targets[0], targets[1]);
        }
        Gate::Cx => {
            let (c, t) = (targets[0], targets[1]);
            let (mc, mt) = (allowed[c], allowed[t]);
            let (mut nc, mut nt) = (0u8, 0u8);
            for ca in 0..4u8 {
                for cb in 0..4u8 {
                    let ba = ca ^ (cb & 1);
                    let bb = cb ^ (ca & 2);
                    if ((mc >> ba) & 1) != 0 && ((mt >> bb) & 1) != 0 {
                        nc |= 1 << ca;
                        nt |= 1 << cb;
                    }
                }
            }
            allowed[c] = nc;
            allowed[t] = nt;
        }
        Gate::Cz => {
            let (a, b) = (targets[0], targets[1]);
            let (ma, mb) = (allowed[a], allowed[b]);
            let (mut na, mut nb) = (0u8, 0u8);
            for ca in 0..4u8 {
                for cb in 0..4u8 {
                    let ba = ca ^ ((cb >> 1) & 1);
                    let bb = cb ^ ((ca >> 1) & 1);
                    if ((ma >> ba) & 1) != 0 && ((mb >> bb) & 1) != 0 {
                        na |= 1 << ca;
                        nb |= 1 << cb;
                    }
                }
            }
            allowed[a] = na;
            allowed[b] = nb;
        }
        Gate::Rx(theta) => {
            let (sin, cos) = snapped_sin_cos(*theta);
            let q = targets[0];
            if sin != 0.0 {
                if cos == 0.0 {
                    allowed[q] = swap_bits(allowed[q], 1, 3);
                } else if (allowed[q] & (ALLOW_Z | ALLOW_Y)) != 0 {
                    allowed[q] |= ALLOW_Z | ALLOW_Y;
                }
            }
        }
        Gate::Ry(theta) => {
            let (sin, cos) = snapped_sin_cos(*theta);
            let q = targets[0];
            if sin != 0.0 {
                if cos == 0.0 {
                    allowed[q] = swap_bits(allowed[q], 1, 2);
                } else if (allowed[q] & (ALLOW_Z | ALLOW_X)) != 0 {
                    allowed[q] |= ALLOW_Z | ALLOW_X;
                }
            }
        }
        Gate::PauliRot(data) => {
            let (sin, _) = snapped_sin_cos(data.theta());
            if sin != 0.0 {
                if targets.len() == 1 {
                    let q = targets[0];
                    match data.axes()[0] {
                        PauliAxis::Z => {
                            if (allowed[q] & (ALLOW_X | ALLOW_Y)) != 0 {
                                allowed[q] |= ALLOW_X | ALLOW_Y;
                            }
                        }
                        PauliAxis::X => {
                            if (allowed[q] & (ALLOW_Z | ALLOW_Y)) != 0 {
                                allowed[q] |= ALLOW_Z | ALLOW_Y;
                            }
                        }
                        PauliAxis::Y => {
                            if (allowed[q] & (ALLOW_Z | ALLOW_X)) != 0 {
                                allowed[q] |= ALLOW_Z | ALLOW_X;
                            }
                        }
                    }
                } else {
                    for (&q, &ax) in targets.iter().zip(data.axes()) {
                        allowed[q] = xor_close(allowed[q], axis_code(ax));
                    }
                }
            }
        }
        _ => {
            for &q in targets {
                allowed[q] = ALLOW_ALL;
            }
        }
    }
}

fn step_fwd_channel(allowed: &mut [u8], action: &ChannelAction, qubits: &[usize]) {
    match action {
        ChannelAction::Local {
            lambda,
            z_to_identity,
        } => {
            let q = qubits[0];
            let m = allowed[q];
            let mut next = 0u8;
            if (m & ALLOW_I) != 0 {
                next |= ALLOW_I;
            }
            if lambda[0] != 0.0 && (m & ALLOW_X) != 0 {
                next |= ALLOW_X;
            }
            if lambda[1] != 0.0 && (m & ALLOW_Y) != 0 {
                next |= ALLOW_Y;
            }
            if (lambda[2] != 0.0 && (m & ALLOW_Z) != 0)
                || (*z_to_identity != 0.0 && (m & ALLOW_I) != 0)
            {
                next |= ALLOW_Z;
            }
            allowed[q] = next;
        }
        ChannelAction::Depolarizing2q { lambda } => {
            if *lambda == 0.0 {
                allowed[qubits[0]] &= ALLOW_I;
                allowed[qubits[1]] &= ALLOW_I;
            }
        }
        ChannelAction::Ptm1q { rows, .. } => {
            let q = qubits[0];
            let m = allowed[q];
            let mut next = 0u8;
            for (a, row) in rows.iter().enumerate() {
                if row.iter().any(|&(b, _)| ((m >> b) & 1) != 0) {
                    next |= 1 << a;
                }
            }
            allowed[q] = next;
        }
        ChannelAction::Ptm2q { rows, .. } => {
            let (q0, q1) = (qubits[0], qubits[1]);
            let (m0, m1) = (allowed[q0], allowed[q1]);
            let (mut n0, mut n1) = (0u8, 0u8);
            for (a, row) in rows.iter().enumerate() {
                if row
                    .iter()
                    .any(|&(b, _)| ((m0 >> (b >> 2)) & 1) != 0 && ((m1 >> (b & 3)) & 1) != 0)
                {
                    n0 |= 1 << (a >> 2);
                    n1 |= 1 << (a & 3);
                }
            }
            allowed[q0] = n0;
            allowed[q1] = n1;
        }
    }
}

fn step_bwd_gate(bwd: &mut [u8], gate: &Gate, targets: &[usize]) {
    if let Some(theta) = z_rotation_angle(gate) {
        let (sin, cos) = snapped_sin_cos(theta);
        let q = targets[0];
        if sin != 0.0 {
            if cos == 0.0 {
                bwd[q] = swap_bits(bwd[q], 2, 3);
            } else if (bwd[q] & (ALLOW_X | ALLOW_Y)) != 0 {
                bwd[q] |= ALLOW_X | ALLOW_Y;
            }
        }
        return;
    }
    if let Some(theta) = zz_rotation_angle(gate) {
        let (sin, cos) = snapped_sin_cos(theta);
        if sin != 0.0 {
            let (a, b) = (targets[0], targets[1]);
            let (ma, mb) = (bwd[a], bwd[b]);
            let (mut na, mut nb) = (0u8, 0u8);
            for ca in 0..4u8 {
                if ((ma >> ca) & 1) == 0 {
                    continue;
                }
                for cb in 0..4u8 {
                    if ((mb >> cb) & 1) == 0 {
                        continue;
                    }
                    let anti = ((ca >> 1) ^ (cb >> 1)) != 0;
                    if !anti || cos != 0.0 {
                        na |= 1 << ca;
                        nb |= 1 << cb;
                    }
                    if anti {
                        na |= 1 << (ca ^ 1);
                        nb |= 1 << (cb ^ 1);
                    }
                }
            }
            bwd[a] = na;
            bwd[b] = nb;
        }
        return;
    }
    match gate {
        Gate::Id | Gate::X | Gate::Y | Gate::Z => {}
        Gate::H => {
            let q = targets[0];
            bwd[q] = swap_bits(bwd[q], 1, 2);
        }
        Gate::S | Gate::Sdg => {
            let q = targets[0];
            bwd[q] = swap_bits(bwd[q], 2, 3);
        }
        Gate::SX | Gate::SXdg => {
            let q = targets[0];
            bwd[q] = swap_bits(bwd[q], 1, 3);
        }
        Gate::Swap => {
            bwd.swap(targets[0], targets[1]);
        }
        Gate::Cx => {
            let (c, t) = (targets[0], targets[1]);
            let (mc, mt) = (bwd[c], bwd[t]);
            let (mut nc, mut nt) = (0u8, 0u8);
            for ca in 0..4u8 {
                if ((mc >> ca) & 1) == 0 {
                    continue;
                }
                for cb in 0..4u8 {
                    if ((mt >> cb) & 1) == 0 {
                        continue;
                    }
                    let ba = ca ^ (cb & 1);
                    let bb = cb ^ (ca & 2);
                    nc |= 1 << ba;
                    nt |= 1 << bb;
                }
            }
            bwd[c] = nc;
            bwd[t] = nt;
        }
        Gate::Cz => {
            let (a, b) = (targets[0], targets[1]);
            let (ma, mb) = (bwd[a], bwd[b]);
            let (mut na, mut nb) = (0u8, 0u8);
            for ca in 0..4u8 {
                if ((ma >> ca) & 1) == 0 {
                    continue;
                }
                for cb in 0..4u8 {
                    if ((mb >> cb) & 1) == 0 {
                        continue;
                    }
                    let ba = ca ^ ((cb >> 1) & 1);
                    let bb = cb ^ ((ca >> 1) & 1);
                    na |= 1 << ba;
                    nb |= 1 << bb;
                }
            }
            bwd[a] = na;
            bwd[b] = nb;
        }
        Gate::Rx(theta) => {
            let (sin, cos) = snapped_sin_cos(*theta);
            let q = targets[0];
            if sin != 0.0 {
                if cos == 0.0 {
                    bwd[q] = swap_bits(bwd[q], 1, 3);
                } else if (bwd[q] & (ALLOW_Z | ALLOW_Y)) != 0 {
                    bwd[q] |= ALLOW_Z | ALLOW_Y;
                }
            }
        }
        Gate::Ry(theta) => {
            let (sin, cos) = snapped_sin_cos(*theta);
            let q = targets[0];
            if sin != 0.0 {
                if cos == 0.0 {
                    bwd[q] = swap_bits(bwd[q], 1, 2);
                } else if (bwd[q] & (ALLOW_Z | ALLOW_X)) != 0 {
                    bwd[q] |= ALLOW_Z | ALLOW_X;
                }
            }
        }
        Gate::PauliRot(data) => {
            let (sin, _) = snapped_sin_cos(data.theta());
            if sin != 0.0 && targets.iter().any(|&q| (bwd[q] & !ALLOW_I) != 0) {
                for (&q, &ax) in targets.iter().zip(data.axes()) {
                    bwd[q] = xor_close(bwd[q], axis_code(ax));
                }
            }
        }
        _ => {
            for &q in targets {
                bwd[q] = ALLOW_ALL;
            }
        }
    }
}

fn step_bwd_channel(bwd: &mut [u8], action: &ChannelAction, qubits: &[usize]) {
    match action {
        ChannelAction::Local {
            lambda,
            z_to_identity,
        } => {
            let q = qubits[0];
            let m = bwd[q];
            let mut next = 0u8;
            if (m & ALLOW_I) != 0 {
                next |= ALLOW_I;
            }
            if (m & ALLOW_X) != 0 && lambda[0] != 0.0 {
                next |= ALLOW_X;
            }
            if (m & ALLOW_Y) != 0 && lambda[1] != 0.0 {
                next |= ALLOW_Y;
            }
            if (m & ALLOW_Z) != 0 {
                if lambda[2] != 0.0 {
                    next |= ALLOW_Z;
                }
                if *z_to_identity != 0.0 {
                    next |= ALLOW_I;
                }
            }
            bwd[q] = next;
        }
        ChannelAction::Depolarizing2q { lambda } => {
            if *lambda == 0.0 {
                bwd[qubits[0]] &= ALLOW_I;
                bwd[qubits[1]] &= ALLOW_I;
            }
        }
        ChannelAction::Ptm1q { rows, .. } => {
            let q = qubits[0];
            let m = bwd[q];
            let mut next = 0u8;
            for (a, row) in rows.iter().enumerate() {
                if ((m >> a) & 1) != 0 {
                    for &(b, _) in row {
                        next |= 1 << b;
                    }
                }
            }
            bwd[q] = next;
        }
        ChannelAction::Ptm2q { rows, .. } => {
            let (q0, q1) = (qubits[0], qubits[1]);
            let (m0, m1) = (bwd[q0], bwd[q1]);
            let (mut n0, mut n1) = (0u8, 0u8);
            for (a, row) in rows.iter().enumerate() {
                if ((m0 >> (a >> 2)) & 1) != 0 && ((m1 >> (a & 3)) & 1) != 0 {
                    for &(b, _) in row {
                        n0 |= 1 << (b >> 2);
                        n1 |= 1 << (b & 3);
                    }
                }
            }
            bwd[q0] = n0;
            bwd[q1] = n1;
        }
    }
}

fn delta_clear_gate(
    gate: &Gate,
    targets: &[usize],
    basis: &BasisMasks,
    fwd_before: &[u8],
    bwd_after: &[u8],
) -> u32 {
    if targets.iter().all(|&q| bwd_after[q] == ALLOW_I) {
        return 0;
    }
    if let Some(theta) = z_rotation_angle(gate) {
        let (sin, _) = snapped_sin_cos(theta);
        if sin == 0.0 {
            return 0;
        }
        let q = targets[0];
        for ca in [2u8, 3u8] {
            let ba = ca ^ 1;
            if ((bwd_after[q] >> ca) & 1) != 0
                && ((fwd_before[q] >> ba) & 1) != 0
                && basis.is_bad_letter(q, ca)
                && !basis.is_bad_letter(q, ba)
            {
                return 1;
            }
        }
        return 0;
    }
    if let Some(theta) = zz_rotation_angle(gate) {
        let (sin, _) = snapped_sin_cos(theta);
        if sin == 0.0 {
            return 0;
        }
        let (a, b) = (targets[0], targets[1]);
        let mut best = 0u32;
        for ca in 0..4u8 {
            if ((bwd_after[a] >> ca) & 1) == 0 {
                continue;
            }
            for cb in 0..4u8 {
                if ((bwd_after[b] >> cb) & 1) == 0 {
                    continue;
                }
                if ((ca >> 1) ^ (cb >> 1)) != 0 {
                    let (ba, bb) = (ca ^ 1, cb ^ 1);
                    if ((fwd_before[a] >> ba) & 1) != 0 && ((fwd_before[b] >> bb) & 1) != 0 {
                        let before_bad = u32::from(basis.is_bad_letter(a, ca))
                            + u32::from(basis.is_bad_letter(b, cb));
                        let after_bad = u32::from(basis.is_bad_letter(a, ba))
                            + u32::from(basis.is_bad_letter(b, bb));
                        best = best.max(before_bad.saturating_sub(after_bad));
                    }
                }
            }
        }
        return best;
    }
    match gate {
        Gate::Id | Gate::X | Gate::Y | Gate::Z => 0,
        Gate::H | Gate::S | Gate::Sdg | Gate::SX | Gate::SXdg => {
            let q = targets[0];
            for ca in 0..4u8 {
                if ((bwd_after[q] >> ca) & 1) == 0 || !basis.is_bad_letter(q, ca) {
                    continue;
                }
                let ba = match gate {
                    Gate::H => match ca {
                        1 => 2,
                        2 => 1,
                        _ => ca,
                    },
                    Gate::S | Gate::Sdg => {
                        if (ca & 2) != 0 {
                            ca ^ 1
                        } else {
                            ca
                        }
                    }
                    Gate::SX | Gate::SXdg => {
                        if (ca & 1) != 0 {
                            ca ^ 2
                        } else {
                            ca
                        }
                    }
                    _ => ca,
                };
                if ((fwd_before[q] >> ba) & 1) != 0 && !basis.is_bad_letter(q, ba) {
                    return 1;
                }
            }
            0
        }
        Gate::Swap => {
            let (a, b) = (targets[0], targets[1]);
            if basis.tags[a] == basis.tags[b] {
                return 0;
            }
            let mut best = 0u32;
            for ca in 0..4u8 {
                if ((bwd_after[a] >> ca) & 1) == 0 {
                    continue;
                }
                for cb in 0..4u8 {
                    if ((bwd_after[b] >> cb) & 1) == 0 {
                        continue;
                    }
                    if ((fwd_before[a] >> cb) & 1) != 0 && ((fwd_before[b] >> ca) & 1) != 0 {
                        let before_bad = u32::from(basis.is_bad_letter(a, ca))
                            + u32::from(basis.is_bad_letter(b, cb));
                        let after_bad = u32::from(basis.is_bad_letter(a, cb))
                            + u32::from(basis.is_bad_letter(b, ca));
                        best = best.max(before_bad.saturating_sub(after_bad));
                    }
                }
            }
            best
        }
        Gate::Cx | Gate::Cz => {
            let (a, b) = (targets[0], targets[1]);
            let mut best = 0u32;
            for ca in 0..4u8 {
                if ((bwd_after[a] >> ca) & 1) == 0 {
                    continue;
                }
                for cb in 0..4u8 {
                    if ((bwd_after[b] >> cb) & 1) == 0 {
                        continue;
                    }
                    let (ba, bb) = if matches!(gate, Gate::Cx) {
                        (ca ^ (cb & 1), cb ^ (ca & 2))
                    } else {
                        (ca ^ ((cb >> 1) & 1), cb ^ ((ca >> 1) & 1))
                    };
                    if ((fwd_before[a] >> ba) & 1) != 0 && ((fwd_before[b] >> bb) & 1) != 0 {
                        let before_bad = u32::from(basis.is_bad_letter(a, ca))
                            + u32::from(basis.is_bad_letter(b, cb));
                        let after_bad = u32::from(basis.is_bad_letter(a, ba))
                            + u32::from(basis.is_bad_letter(b, bb));
                        best = best.max(before_bad.saturating_sub(after_bad));
                    }
                }
            }
            best
        }
        Gate::Rx(theta) => {
            let (sin, _) = snapped_sin_cos(*theta);
            if sin == 0.0 {
                return 0;
            }
            let q = targets[0];
            for ca in [1u8, 3u8] {
                let ba = ca ^ 2;
                if ((bwd_after[q] >> ca) & 1) != 0
                    && ((fwd_before[q] >> ba) & 1) != 0
                    && basis.is_bad_letter(q, ca)
                    && !basis.is_bad_letter(q, ba)
                {
                    return 1;
                }
            }
            0
        }
        Gate::Ry(theta) => {
            let (sin, _) = snapped_sin_cos(*theta);
            if sin == 0.0 {
                return 0;
            }
            let q = targets[0];
            for ca in [1u8, 2u8] {
                let ba = ca ^ 3;
                if ((bwd_after[q] >> ca) & 1) != 0
                    && ((fwd_before[q] >> ba) & 1) != 0
                    && basis.is_bad_letter(q, ca)
                    && !basis.is_bad_letter(q, ba)
                {
                    return 1;
                }
            }
            0
        }
        Gate::PauliRot(data) => {
            let (sin, _) = snapped_sin_cos(data.theta());
            if sin == 0.0 {
                return 0;
            }
            let mut cleared = 0u32;
            for (&q, &ax) in targets.iter().zip(data.axes()) {
                let code = axis_code(ax);
                let can_clear = (0..4u8).any(|ca| {
                    let ba = ca ^ code;
                    ((bwd_after[q] >> ca) & 1) != 0
                        && ((fwd_before[q] >> ba) & 1) != 0
                        && basis.is_bad_letter(q, ca)
                        && !basis.is_bad_letter(q, ba)
                });
                if can_clear {
                    cleared += 1;
                }
            }
            cleared
        }
        _ => targets.len() as u32,
    }
}

fn delta_clear_channel(
    action: &ChannelAction,
    qubits: &[usize],
    basis: &BasisMasks,
    fwd_before: &[u8],
    bwd_after: &[u8],
) -> u32 {
    match action {
        ChannelAction::Local { z_to_identity, .. } => {
            if *z_to_identity == 0.0 {
                return 0;
            }
            let q = qubits[0];
            if (bwd_after[q] & ALLOW_Z) != 0
                && (fwd_before[q] & ALLOW_I) != 0
                && basis.is_bad_letter(q, 1)
            {
                1
            } else {
                0
            }
        }
        ChannelAction::Depolarizing2q { .. } => 0,
        ChannelAction::Ptm1q { rows, diagonal } => {
            if *diagonal {
                return 0;
            }
            let q = qubits[0];
            for (a, row) in rows.iter().enumerate() {
                if ((bwd_after[q] >> a) & 1) == 0 || !basis.is_bad_letter(q, a as u8) {
                    continue;
                }
                for &(b, _) in row {
                    if ((fwd_before[q] >> b) & 1) != 0 && !basis.is_bad_letter(q, b) {
                        return 1;
                    }
                }
            }
            0
        }
        ChannelAction::Ptm2q { rows, diagonal } => {
            if *diagonal {
                return 0;
            }
            let (q0, q1) = (qubits[0], qubits[1]);
            let mut best = 0u32;
            for (a, row) in rows.iter().enumerate() {
                let (ca, cb) = ((a >> 2) as u8, (a & 3) as u8);
                if ((bwd_after[q0] >> ca) & 1) == 0 || ((bwd_after[q1] >> cb) & 1) == 0 {
                    continue;
                }
                let before_bad =
                    u32::from(basis.is_bad_letter(q0, ca)) + u32::from(basis.is_bad_letter(q1, cb));
                if before_bad == 0 {
                    continue;
                }
                for &(b, _) in row {
                    let (ba, bb) = (b >> 2, b & 3);
                    if ((fwd_before[q0] >> ba) & 1) != 0 && ((fwd_before[q1] >> bb) & 1) != 0 {
                        let after_bad = u32::from(basis.is_bad_letter(q0, ba))
                            + u32::from(basis.is_bad_letter(q1, bb));
                        best = best.max(before_bad.saturating_sub(after_bad));
                    }
                }
            }
            best
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_step_filter(
    fwd: &[u8],
    bwd: &[u8],
    basis: &BasisMasks,
    bad_budget: u32,
    scratch_z: &mut [u64],
    scratch_x: &mut [u64],
    scratch_y: &mut [u64],
    forbid_words: &mut Vec<u64>,
) -> StepFilterMeta {
    scratch_z.fill(0);
    scratch_x.fill(0);
    scratch_y.fill(0);
    let mut has_forbid = false;
    let mut max_possible_bad = 0u32;

    for (q, (&fm, &bm)) in fwd.iter().zip(bwd.iter()).enumerate() {
        let w = q / 64;
        let bit = 1u64 << (q % 64);
        if (bm & ALLOW_Z) != 0 && (fm & ALLOW_Z) == 0 {
            scratch_z[w] |= bit;
            has_forbid = true;
        }
        if (bm & ALLOW_X) != 0 && (fm & ALLOW_X) == 0 {
            scratch_x[w] |= bit;
            has_forbid = true;
        }
        if (bm & ALLOW_Y) != 0 && (fm & ALLOW_Y) == 0 {
            scratch_y[w] |= bit;
            has_forbid = true;
        }
        let alive = bm & fm;
        if (0..4u8).any(|c| ((alive >> c) & 1) != 0 && basis.is_bad_letter(q, c)) {
            max_possible_bad += 1;
        }
    }

    let forbid_offset = if has_forbid {
        let off = forbid_words.len();
        forbid_words.extend_from_slice(scratch_z);
        forbid_words.extend_from_slice(scratch_x);
        forbid_words.extend_from_slice(scratch_y);
        off
    } else {
        usize::MAX
    };

    StepFilterMeta {
        forbid_offset,
        bad_budget,
        check_budget: bad_budget < max_possible_bad,
    }
}

fn initial_bwd_allowed<K: SpdKey>(
    num_qubits: usize,
    num_words: usize,
    terms: &[(K, f64)],
) -> Vec<u8> {
    let mut has_i: SmallVec<[u64; 2]> = smallvec![0; num_words];
    let mut has_z: SmallVec<[u64; 2]> = smallvec![0; num_words];
    let mut has_x: SmallVec<[u64; 2]> = smallvec![0; num_words];
    let mut has_y: SmallVec<[u64; 2]> = smallvec![0; num_words];
    for (p, _) in terms {
        let x = p.x();
        let z = p.z();
        for w in 0..num_words {
            let xw = x[w];
            let zw = z[w];
            has_i[w] |= !xw & !zw;
            has_z[w] |= !xw & zw;
            has_x[w] |= xw & !zw;
            has_y[w] |= xw & zw;
        }
    }
    let mut bwd = vec![0u8; num_qubits];
    for (q, slot) in bwd.iter_mut().enumerate() {
        let w = q / 64;
        let shift = q % 64;
        let mut m = 0u8;
        if ((has_i[w] >> shift) & 1) != 0 {
            m |= ALLOW_I;
        }
        if ((has_z[w] >> shift) & 1) != 0 {
            m |= ALLOW_Z;
        }
        if ((has_x[w] >> shift) & 1) != 0 {
            m |= ALLOW_X;
        }
        if ((has_y[w] >> shift) & 1) != 0 {
            m |= ALLOW_Y;
        }
        *slot = m;
    }
    bwd
}
