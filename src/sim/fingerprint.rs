//! Staged structural fingerprinting for automatic backend routing.

use num_complex::Complex64;

use crate::backend::sparse::SparseBackend;
use crate::circuit::{Circuit, Instruction};
use crate::gates::{DiagEntry, Gate, is_antidiagonal_2x2, is_diagonal_2x2};
use crate::limits::ResolvedLimits;
use crate::sim::noise::{AnalyticalPauliChannel, NoiseModel, analytical_pauli_channel};
use crate::sim::unified_pauli::{PauliAxis, validate_pauli_circuit};

/// Minimum qubit count for below-cap automatic routing to the sparse backend.
pub(super) const MIN_BELOW_CAP_SPARSE_QUBITS: usize = 16;

/// Active basis-state cap for the fixed-capacity dry-run sparse probe and exact
/// branching-gate sparse routing below the statevector cap.
pub(super) const SMALL_SPARSE_SUPPORT_CAP: usize = 256;

/// `log2(SMALL_SPARSE_SUPPORT_CAP)`: branching-gate count below which active support
/// cannot exceed [`SMALL_SPARSE_SUPPORT_CAP`] along any measurement branch.
pub(super) const SMALL_SPARSE_LOG2_BOUND: usize = 8;

/// Minimum qubit count for below-cap exact nearest-neighbor MPS routing.
pub(super) const MIN_BELOW_CAP_EXACT_MPS_QUBITS: usize = 20;

/// Maximum exact 1D MPS bond dimension routed below the statevector cap.
pub(super) const AUTO_EXACT_MPS_MAX_BOND: usize = 16;

/// Minimum qubit count for automatic noisy expectation routing to `PauliPath`.
pub(super) const MIN_AUTO_PAULI_PATH_QUBITS: usize = 10;

/// Maximum observable count per call routed automatically to `PauliPath`.
pub(super) const MAX_AUTO_PAULI_PATH_OBSERVABLES: usize = 64;

/// Minimum ratio of total channel damping to non-Clifford rotations for automatic
/// noisy `PauliPath` routing.
pub(super) const AUTO_PAULI_PATH_MIN_DAMPING_RATIO: f64 = 0.04;

/// Minimum average damping per qubit for automatic noisy `PauliPath` routing.
pub(super) const AUTO_PAULI_PATH_MIN_DAMPING_PER_QUBIT: f64 = 0.4;

/// Per-observable term budget for automatic budgeted `PauliPath` routing.
pub(super) const AUTO_PAULI_PATH_MAX_TERMS: usize = 4_096;

/// Target L1 truncation error bound for automatic analytic noisy `PauliPath`.
pub(super) const AUTO_PAULI_PATH_ANALYTIC_L1_TOL: f64 = 1e-3;

const TABLE_SLOTS: usize = 512;
const TABLE_MASK: usize = TABLE_SLOTS - 1;
const EMPTY_SLOT: u16 = u16::MAX;
const PRUNE_EPS_SQ: f64 = 1e-28;
/// Widest circuit handled by the fixed-capacity inline `u64`/`u128` probe table.
/// Wider circuits fall through to [`super::dispatch::sparse_support_probe`] on `SparseBackend`.
const MAX_SMALL_PROBE_QUBITS: usize = u128::BITS as usize;

/// Single-pass structural summary of a circuit, computed in O(|G|) with O(n) scratch.
#[derive(Debug, Clone, Copy)]
pub(super) struct CircuitFingerprint {
    /// Upper bound on `log2` of the active computational-basis support from `|0...0>`,
    /// holding across every measurement and conditional branch.
    pub(super) log2_support_bound: usize,
    /// Exact upper bound on the nearest-neighbor 1D MPS bond dimension when every
    /// two-qubit gate is adjacent and stays within the requested cap, else `None`.
    pub(super) exact_1d_mps_bond: Option<usize>,
}

impl CircuitFingerprint {
    /// Scan `circuit` once for its branching-support bound and exact 1D MPS bond bound.
    pub(super) fn analyze(circuit: &Circuit, max_exact_bond: usize) -> Self {
        let n = circuit.num_qubits;
        let mut log2_support_bound = 0usize;
        let mut exact_mps_ok = n >= 2 && max_exact_bond > 0;
        let mut non_adjacent_only = false;
        let mut max_bond_seen = 1usize;

        let mut stack_bonds = [1usize; 64];
        let mut heap_bonds: Vec<usize>;
        let bonds: &mut [usize] = if !exact_mps_ok {
            &mut []
        } else if n <= 65 {
            &mut stack_bonds[..n - 1]
        } else {
            heap_bonds = vec![1usize; n - 1];
            &mut heap_bonds[..]
        };

        for inst in &circuit.instructions {
            match inst {
                Instruction::Gate { gate, targets } => {
                    log2_support_bound =
                        log2_support_bound.saturating_add(gate_log2_branch_factor(gate, targets));
                    if exact_mps_ok {
                        if let Some(rank) = exact_1d_gate_rank(gate, targets) {
                            if targets.len() == 2 {
                                let lo = targets[0].min(targets[1]);
                                let hi = targets[0].max(targets[1]);
                                if hi != lo + 1 {
                                    exact_mps_ok = false;
                                    non_adjacent_only = true;
                                } else {
                                    let cut_cap = 1usize
                                        .checked_shl((lo + 1).min(n - lo - 1) as u32)
                                        .unwrap_or(usize::MAX);
                                    let next = bonds[lo].saturating_mul(rank).min(cut_cap);
                                    if next > max_exact_bond {
                                        exact_mps_ok = false;
                                    } else {
                                        bonds[lo] = next;
                                        max_bond_seen = max_bond_seen.max(next);
                                    }
                                }
                            }
                        } else {
                            exact_mps_ok = false;
                        }
                    }
                }
                Instruction::Measure { .. }
                | Instruction::Reset { .. }
                | Instruction::Barrier { .. } => {}
                Instruction::Conditional { gate, targets, .. } => {
                    log2_support_bound =
                        log2_support_bound.saturating_add(gate_log2_branch_factor(gate, targets));
                    exact_mps_ok = false;
                    non_adjacent_only = false;
                }
                Instruction::Region(region) => {
                    log2_support_bound =
                        log2_support_bound.saturating_add(region_log2_branch_factor(region.body()));
                    exact_mps_ok = false;
                    non_adjacent_only = false;
                }
                Instruction::Save { .. } => {
                    exact_mps_ok = false;
                    non_adjacent_only = false;
                }
            }
        }

        let exact_1d_mps_bond = if exact_mps_ok {
            Some(max_bond_seen)
        } else if non_adjacent_only
            && let Some(order) =
                crate::circuit::reorder::recover_1d_order(n, &circuit.instructions, None)
        {
            exact_1d_bond_under_map(circuit, &order.old_to_new, max_exact_bond)
        } else {
            None
        };

        Self {
            log2_support_bound,
            exact_1d_mps_bond,
        }
    }

    /// True when the structural `2^B` bound alone guarantees support at most
    /// [`SMALL_SPARSE_SUPPORT_CAP`] along every execution branch.
    #[inline]
    pub(super) fn has_exact_small_support(&self) -> bool {
        self.log2_support_bound <= SMALL_SPARSE_LOG2_BOUND
    }

    /// True when the structural `2^B` bound guarantees support at most `cap` along every
    /// execution branch.
    #[inline]
    pub(super) fn exact_support_within(&self, cap: usize) -> bool {
        self.log2_support_bound < usize::BITS as usize && (1usize << self.log2_support_bound) <= cap
    }
}

fn exact_1d_bond_under_map(
    circuit: &Circuit,
    old_to_new: &[usize],
    max_exact_bond: usize,
) -> Option<usize> {
    let n = circuit.num_qubits;
    if n < 2 || max_exact_bond == 0 {
        return None;
    }
    let mut bonds = vec![1usize; n - 1];
    let mut max_bond_seen = 1usize;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                let rank = exact_1d_gate_rank(gate, targets)?;
                if targets.len() == 2 {
                    let s0 = old_to_new[targets[0]];
                    let s1 = old_to_new[targets[1]];
                    let lo = s0.min(s1);
                    let hi = s0.max(s1);
                    if hi != lo + 1 {
                        return None;
                    }
                    let cut_cap = 1usize
                        .checked_shl((lo + 1).min(n - lo - 1) as u32)
                        .unwrap_or(usize::MAX);
                    let next = bonds[lo].saturating_mul(rank).min(cut_cap);
                    if next > max_exact_bond {
                        return None;
                    }
                    bonds[lo] = next;
                    max_bond_seen = max_bond_seen.max(next);
                }
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. } => {}
            Instruction::Conditional { .. } | Instruction::Region(_) | Instruction::Save { .. } => {
                return None;
            }
        }
    }
    Some(max_bond_seen)
}

fn region_log2_branch_factor(instructions: &[Instruction]) -> usize {
    let mut total = 0usize;
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets }
            | Instruction::Conditional { gate, targets, .. } => {
                total = total.saturating_add(gate_log2_branch_factor(gate, targets));
            }
            Instruction::Region(region) => {
                total = total.saturating_add(region_log2_branch_factor(region.body()));
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. }
            | Instruction::Save { .. } => {}
        }
    }
    total
}

/// Conservative upper bound on `log2` of the maximum column fan-out of `gate`.
fn gate_log2_branch_factor(gate: &Gate, targets: &[usize]) -> usize {
    match gate {
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_) => 0,
        Gate::H | Gate::SX | Gate::SXdg | Gate::Rx(_) | Gate::Ry(_) => 1,
        Gate::Fused(mat) | Gate::Cu(mat) => {
            usize::from(!(is_diagonal_2x2(mat) || is_antidiagonal_2x2(mat)))
        }
        Gate::Mcu(data) => {
            usize::from(!(is_diagonal_2x2(&data.mat) || is_antidiagonal_2x2(&data.mat)))
        }
        Gate::Fused2q(_) => 2,
        Gate::MultiFused(data) => {
            if data.all_diagonal {
                0
            } else {
                data.gates
                    .iter()
                    .filter(|(_, mat)| !(is_diagonal_2x2(mat) || is_antidiagonal_2x2(mat)))
                    .count()
            }
        }
        Gate::Multi2q(data) => data.gates.len().saturating_mul(2),
        Gate::QftBlock { .. } => targets.len(),
        Gate::PauliRot(data) => usize::from(data.axes.iter().any(|a| !matches!(a, PauliAxis::Z))),
        Gate::MultiPauliRot(data) => data.rotations.iter().filter(|&&(x, _, _)| x != 0).count(),
        Gate::Unitary(data) => data.num_qubits(),
    }
}

/// Exact operator Schmidt rank for gates supported by raw nearest-neighbor MPS without
/// lowering, or `None` if the gate is wider than 2 qubits or requires lowering.
fn exact_1d_gate_rank(gate: &Gate, targets: &[usize]) -> Option<usize> {
    (targets.len() <= 2)
        .then(|| gate.exact_mps_gate_rank())
        .flatten()
}

/// Outcome of the fixed-capacity small-support dry-run probe.
pub(super) enum SmallSparseProbe {
    /// Every gate stayed within the entry cap; carries the evolved sparse backend.
    Fits(Box<SparseBackend>),
    /// Active support exceeded the probe cap.
    Exceeded,
    /// Circuit contains a non-terminal instruction or gate outside the inline probe set.
    Unsupported,
}

trait ProbeKey: Copy + Eq {
    const ZERO: Self;
    fn bit(q: usize) -> Self;
    fn bit_at(self, q: usize) -> usize;
    fn bitand(self, rhs: Self) -> Self;
    fn bitor(self, rhs: Self) -> Self;
    fn bitxor(self, rhs: Self) -> Self;
    fn bitnot(self) -> Self;
    fn count_ones(self) -> u32;
    fn hash_slot(self) -> usize;
}

impl ProbeKey for u64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn bit(q: usize) -> Self {
        1u64 << q
    }

    #[inline(always)]
    fn bit_at(self, q: usize) -> usize {
        ((self >> q) & 1) as usize
    }

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        self & rhs
    }

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        self | rhs
    }

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        self ^ rhs
    }

    #[inline(always)]
    fn bitnot(self) -> Self {
        !self
    }

    #[inline(always)]
    fn count_ones(self) -> u32 {
        u64::count_ones(self)
    }

    #[inline(always)]
    fn hash_slot(self) -> usize {
        ((self.wrapping_mul(0x517c_c1b7_2722_0a95)) >> 55) as usize
    }
}

impl ProbeKey for u128 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn bit(q: usize) -> Self {
        1u128 << q
    }

    #[inline(always)]
    fn bit_at(self, q: usize) -> usize {
        ((self >> q) & 1) as usize
    }

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        self & rhs
    }

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        self | rhs
    }

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        self ^ rhs
    }

    #[inline(always)]
    fn bitnot(self) -> Self {
        !self
    }

    #[inline(always)]
    fn count_ones(self) -> u32 {
        u128::count_ones(self)
    }

    #[inline(always)]
    fn hash_slot(self) -> usize {
        let folded = (self as u64) ^ ((self >> 64) as u64);
        folded.hash_slot()
    }
}

struct SmallAmpTable<K: ProbeKey> {
    slots: [u16; TABLE_SLOTS],
    entries: [(K, Complex64); SMALL_SPARSE_SUPPORT_CAP],
    len: usize,
    cap: usize,
}

impl<K: ProbeKey> SmallAmpTable<K> {
    fn new(cap: usize) -> Self {
        debug_assert!(cap <= SMALL_SPARSE_SUPPORT_CAP);
        Self {
            slots: [EMPTY_SLOT; TABLE_SLOTS],
            entries: [(K::ZERO, Complex64::new(0.0, 0.0)); SMALL_SPARSE_SUPPORT_CAP],
            len: 0,
            cap,
        }
    }

    fn clear(&mut self) {
        self.slots.fill(EMPTY_SLOT);
        self.len = 0;
    }

    #[inline(always)]
    fn add_entry(&mut self, key: K, delta: Complex64) -> bool {
        let mut idx = key.hash_slot() & TABLE_MASK;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                if self.len >= self.cap {
                    return false;
                }
                let pos = self.len;
                self.entries[pos] = (key, delta);
                self.slots[idx] = pos as u16;
                self.len = pos + 1;
                return true;
            }
            let pos = slot as usize;
            if self.entries[pos].0 == key {
                self.entries[pos].1 += delta;
                return true;
            }
            idx = (idx + 1) & TABLE_MASK;
        }
    }

    fn prune_and_renormalize(&mut self) {
        let mut kept_weight = 0.0;
        let mut dropped = false;
        let mut write = 0usize;
        for read in 0..self.len {
            let entry = self.entries[read];
            let w = entry.1.norm_sqr();
            if w > PRUNE_EPS_SQ {
                kept_weight += w;
                self.entries[write] = entry;
                write += 1;
            } else {
                dropped = true;
            }
        }
        self.len = write;
        if dropped && kept_weight > 0.0 {
            let inv = 1.0 / kept_weight.sqrt();
            for entry in &mut self.entries[..self.len] {
                entry.1 *= inv;
            }
        }
    }

    fn apply_1q_matrix(&mut self, next: &mut Self, qubit: usize, mat: [[Complex64; 2]; 2]) -> bool {
        let zero = Complex64::new(0.0, 0.0);
        if is_diagonal_2x2(&mat) {
            let d0 = mat[0][0];
            let d1 = mat[1][1];
            for (k, amp) in &mut self.entries[..self.len] {
                *amp *= if k.bit_at(qubit) == 1 { d1 } else { d0 };
            }
            return true;
        }
        let bit = K::bit(qubit);
        if is_antidiagonal_2x2(&mat) {
            let a01 = mat[0][1];
            let a10 = mat[1][0];
            for (k, amp) in &mut self.entries[..self.len] {
                let was_one = k.bit_at(qubit) == 1;
                *k = k.bitxor(bit);
                *amp *= if was_one { a01 } else { a10 };
            }
            return true;
        }

        next.clear();
        for i in 0..self.len {
            let (k, amp) = self.entries[i];
            let was_one = k.bit_at(qubit) == 1;
            let k0 = k.bitand(bit.bitnot());
            let k1 = k.bitor(bit);
            let (c0, c1) = if was_one {
                (mat[0][1], mat[1][1])
            } else {
                (mat[0][0], mat[1][0])
            };
            if c0 != zero && !next.add_entry(k0, c0 * amp) {
                return false;
            }
            if c1 != zero && !next.add_entry(k1, c1 * amp) {
                return false;
            }
        }
        next.prune_and_renormalize();
        std::mem::swap(self, next);
        true
    }

    fn apply_cu(
        &mut self,
        next: &mut Self,
        ctrl: usize,
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) -> bool {
        let zero = Complex64::new(0.0, 0.0);
        if is_diagonal_2x2(&mat) {
            let d0 = mat[0][0];
            let d1 = mat[1][1];
            for (k, amp) in &mut self.entries[..self.len] {
                if k.bit_at(ctrl) == 1 {
                    *amp *= if k.bit_at(target) == 1 { d1 } else { d0 };
                }
            }
            return true;
        }
        let tbit = K::bit(target);
        next.clear();
        for i in 0..self.len {
            let (k, amp) = self.entries[i];
            if k.bit_at(ctrl) == 0 {
                if !next.add_entry(k, amp) {
                    return false;
                }
                continue;
            }
            let was_one = k.bit_at(target) == 1;
            let k0 = k.bitand(tbit.bitnot());
            let k1 = k.bitor(tbit);
            let (c0, c1) = if was_one {
                (mat[0][1], mat[1][1])
            } else {
                (mat[0][0], mat[1][0])
            };
            if c0 != zero && !next.add_entry(k0, c0 * amp) {
                return false;
            }
            if c1 != zero && !next.add_entry(k1, c1 * amp) {
                return false;
            }
        }
        next.prune_and_renormalize();
        std::mem::swap(self, next);
        true
    }

    fn apply_fused_2q(
        &mut self,
        next: &mut Self,
        q0: usize,
        q1: usize,
        mat: &[[Complex64; 4]; 4],
    ) -> bool {
        let zero = Complex64::new(0.0, 0.0);
        let clear = K::bit(q0).bitor(K::bit(q1)).bitnot();
        let scatter = [
            K::ZERO,
            K::bit(q1),
            K::bit(q0),
            K::bit(q0).bitor(K::bit(q1)),
        ];
        next.clear();
        for i in 0..self.len {
            let (k, amp) = self.entries[i];
            let row = k.bit_at(q0) * 2 + k.bit_at(q1);
            let base = k.bitand(clear);
            for (col, mat_row) in mat.iter().enumerate() {
                let coeff = mat_row[row];
                if coeff == zero {
                    continue;
                }
                if !next.add_entry(base.bitor(scatter[col]), coeff * amp) {
                    return false;
                }
            }
        }
        next.prune_and_renormalize();
        std::mem::swap(self, next);
        true
    }

    fn apply_pauli_rot(
        &mut self,
        next: &mut Self,
        targets: &[usize],
        axes: &[PauliAxis],
        theta: f64,
    ) -> bool {
        let mut xmask = K::ZERO;
        let mut zmask = K::ZERO;
        let mut num_y = 0u32;
        for (&q, &axis) in targets.iter().zip(axes) {
            let bit = K::bit(q);
            match axis {
                PauliAxis::X => xmask = xmask.bitor(bit),
                PauliAxis::Y => {
                    xmask = xmask.bitor(bit);
                    zmask = zmask.bitor(bit);
                    num_y += 1;
                }
                PauliAxis::Z => zmask = zmask.bitor(bit),
            }
        }
        let half = 0.5 * theta;
        let (sin_h, cos_h) = half.sin_cos();
        if xmask == K::ZERO {
            let p_even = Complex64::new(cos_h, -sin_h);
            let p_odd = Complex64::new(cos_h, sin_h);
            for (k, amp) in &mut self.entries[..self.len] {
                let parity = k.bitand(zmask).count_ones() & 1;
                *amp *= if parity == 0 { p_even } else { p_odd };
            }
            return true;
        }
        let c = Complex64::new(cos_h, 0.0);
        let neg_i_s = Complex64::new(0.0, -sin_h) * crate::sim::i_pow(num_y);
        next.clear();
        for i in 0..self.len {
            let (k, amp) = self.entries[i];
            if !next.add_entry(k, c * amp) {
                return false;
            }
            let parity = k.bitand(zmask).count_ones() & 1;
            let sign = if parity == 0 { 1.0 } else { -1.0 };
            if !next.add_entry(k.bitxor(xmask), neg_i_s * (sign * amp)) {
                return false;
            }
        }
        next.prune_and_renormalize();
        std::mem::swap(self, next);
        true
    }
}

enum StepStatus {
    Exceeded,
    Unsupported,
}

fn run_small_probe_typed<K: ProbeKey>(
    circuit: &Circuit,
    cap: usize,
) -> std::result::Result<SmallAmpTable<K>, StepStatus> {
    let mut cur = SmallAmpTable::<K>::new(cap);
    let mut next = SmallAmpTable::<K>::new(cap);
    cur.entries[0] = (K::ZERO, Complex64::new(1.0, 0.0));
    cur.len = 1;

    for inst in &circuit.instructions {
        match inst {
            Instruction::Measure { .. } | Instruction::Barrier { .. } => {}
            Instruction::Gate { gate, targets } => {
                let ok = match gate {
                    Gate::Id => true,
                    Gate::X => {
                        let bit = K::bit(targets[0]);
                        for (k, _) in &mut cur.entries[..cur.len] {
                            *k = k.bitxor(bit);
                        }
                        true
                    }
                    Gate::Y => {
                        let q = targets[0];
                        let bit = K::bit(q);
                        let pos_i = Complex64::new(0.0, 1.0);
                        let neg_i = Complex64::new(0.0, -1.0);
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            let was_one = k.bit_at(q) == 1;
                            *k = k.bitxor(bit);
                            *amp *= if was_one { neg_i } else { pos_i };
                        }
                        true
                    }
                    Gate::Z => {
                        let q = targets[0];
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            if k.bit_at(q) == 1 {
                                *amp = -*amp;
                            }
                        }
                        true
                    }
                    Gate::S => {
                        let q = targets[0];
                        let i = Complex64::new(0.0, 1.0);
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            if k.bit_at(q) == 1 {
                                *amp *= i;
                            }
                        }
                        true
                    }
                    Gate::Sdg => {
                        let q = targets[0];
                        let neg_i = Complex64::new(0.0, -1.0);
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            if k.bit_at(q) == 1 {
                                *amp *= neg_i;
                            }
                        }
                        true
                    }
                    Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => {
                        let mat = gate.matrix_2x2();
                        cur.apply_1q_matrix(&mut next, targets[0], mat)
                    }
                    Gate::H | Gate::SX | Gate::SXdg | Gate::Rx(_) | Gate::Ry(_) => {
                        let mat = gate.matrix_2x2();
                        cur.apply_1q_matrix(&mut next, targets[0], mat)
                    }
                    Gate::Fused(mat) => cur.apply_1q_matrix(&mut next, targets[0], **mat),
                    Gate::Cx => {
                        let ctrl = targets[0];
                        let tbit = K::bit(targets[1]);
                        for (k, _) in &mut cur.entries[..cur.len] {
                            if k.bit_at(ctrl) == 1 {
                                *k = k.bitxor(tbit);
                            }
                        }
                        true
                    }
                    Gate::Cz => {
                        let (q0, q1) = (targets[0], targets[1]);
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            if k.bit_at(q0) == 1 && k.bit_at(q1) == 1 {
                                *amp = -*amp;
                            }
                        }
                        true
                    }
                    Gate::Swap => {
                        let (q0, q1) = (targets[0], targets[1]);
                        let swap_mask = K::bit(q0).bitor(K::bit(q1));
                        for (k, _) in &mut cur.entries[..cur.len] {
                            if k.bit_at(q0) != k.bit_at(q1) {
                                *k = k.bitxor(swap_mask);
                            }
                        }
                        true
                    }
                    Gate::Rzz(theta) => {
                        let (q0, q1) = (targets[0], targets[1]);
                        let (s, c) = (0.5 * theta).sin_cos();
                        let same = Complex64::new(c, -s);
                        let diff = Complex64::new(c, s);
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            *amp *= if k.bit_at(q0) == k.bit_at(q1) {
                                same
                            } else {
                                diff
                            };
                        }
                        true
                    }
                    Gate::Cu(mat) => cur.apply_cu(&mut next, targets[0], targets[1], **mat),
                    Gate::Fused2q(mat) => {
                        cur.apply_fused_2q(&mut next, targets[0], targets[1], mat)
                    }
                    Gate::BatchPhase(data) => {
                        let ctrl = targets[0];
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            if k.bit_at(ctrl) == 1 {
                                for &(t, phase) in &data.phases {
                                    if k.bit_at(t) == 1 {
                                        *amp *= phase;
                                    }
                                }
                            }
                        }
                        true
                    }
                    Gate::BatchRzz(data) => {
                        for &(q0, q1, theta) in &data.edges {
                            let (s, c) = (0.5 * theta).sin_cos();
                            let same = Complex64::new(c, -s);
                            let diff = Complex64::new(c, s);
                            for (k, amp) in &mut cur.entries[..cur.len] {
                                *amp *= if k.bit_at(q0) == k.bit_at(q1) {
                                    same
                                } else {
                                    diff
                                };
                            }
                        }
                        true
                    }
                    Gate::DiagonalBatch(data) => {
                        for (k, amp) in &mut cur.entries[..cur.len] {
                            for entry in &data.entries {
                                match entry {
                                    DiagEntry::Phase1q { qubit, d0, d1 } => {
                                        *amp *= if k.bit_at(*qubit) == 1 { *d1 } else { *d0 };
                                    }
                                    DiagEntry::Phase2q { q0, q1, phase } => {
                                        if k.bit_at(*q0) == 1 && k.bit_at(*q1) == 1 {
                                            *amp *= phase;
                                        }
                                    }
                                    DiagEntry::Parity2q { q0, q1, same, diff } => {
                                        *amp *= if k.bit_at(*q0) == k.bit_at(*q1) {
                                            *same
                                        } else {
                                            *diff
                                        };
                                    }
                                }
                            }
                        }
                        true
                    }
                    Gate::PauliRot(data) => {
                        cur.apply_pauli_rot(&mut next, targets, &data.axes, data.theta)
                    }
                    Gate::MultiFused(data) => {
                        let mut all_ok = true;
                        for &(q, mat) in &data.gates {
                            if !cur.apply_1q_matrix(&mut next, q, mat) {
                                all_ok = false;
                                break;
                            }
                        }
                        all_ok
                    }
                    Gate::Multi2q(data) => {
                        let mut all_ok = true;
                        for &(q0, q1, ref mat) in &data.gates {
                            if !cur.apply_fused_2q(&mut next, q0, q1, mat) {
                                all_ok = false;
                                break;
                            }
                        }
                        all_ok
                    }
                    Gate::Mcu(_)
                    | Gate::QftBlock { .. }
                    | Gate::MultiPauliRot(_)
                    | Gate::Unitary(_) => return Err(StepStatus::Unsupported),
                };
                if !ok {
                    return Err(StepStatus::Exceeded);
                }
            }
            Instruction::Reset { .. }
            | Instruction::Save { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => return Err(StepStatus::Unsupported),
        }
    }

    Ok(cur)
}

/// Run the fixed-capacity stack-allocated sparse dry-run probe on a terminal-only circuit.
pub(super) fn probe_small_sparse(
    circuit: &Circuit,
    cap: usize,
    limits: &ResolvedLimits,
) -> SmallSparseProbe {
    let n = circuit.num_qubits;
    if n > MAX_SMALL_PROBE_QUBITS || !circuit.has_terminal_measurements_only() {
        return SmallSparseProbe::Unsupported;
    }
    let effective_cap = cap
        .min(SMALL_SPARSE_SUPPORT_CAP)
        .min(limits.sparse_entries());
    if effective_cap == 0 {
        return SmallSparseProbe::Exceeded;
    }

    #[cfg(test)]
    super::dispatch::SPARSE_PROBES.with(|c| c.set(c.get() + 1));

    if n <= 64 {
        match run_small_probe_typed::<u64>(circuit, effective_cap) {
            Ok(table) => match SparseBackend::from_u64_entries(
                n,
                circuit.num_classical_bits,
                0,
                limits,
                &table.entries[..table.len],
            ) {
                Ok(backend) => SmallSparseProbe::Fits(Box::new(backend)),
                Err(_) => SmallSparseProbe::Unsupported,
            },
            Err(StepStatus::Exceeded) => SmallSparseProbe::Exceeded,
            Err(StepStatus::Unsupported) => SmallSparseProbe::Unsupported,
        }
    } else {
        match run_small_probe_typed::<u128>(circuit, effective_cap) {
            Ok(table) => match SparseBackend::from_u128_entries(
                n,
                circuit.num_classical_bits,
                0,
                limits,
                &table.entries[..table.len],
            ) {
                Ok(backend) => SmallSparseProbe::Fits(Box::new(backend)),
                Err(_) => SmallSparseProbe::Unsupported,
            },
            Err(StepStatus::Exceeded) => SmallSparseProbe::Exceeded,
            Err(StepStatus::Unsupported) => SmallSparseProbe::Unsupported,
        }
    }
}

/// Whether `Auto` should evaluate noisy expectations on `PauliPath` rather than
/// trajectories, based on channel support and the ratio of channel damping to
/// non-Clifford branching rotations.
pub(super) fn should_auto_pauli_path(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_observables: usize,
) -> bool {
    let n = circuit.num_qubits;
    if n < MIN_AUTO_PAULI_PATH_QUBITS
        || num_observables == 0
        || num_observables > MAX_AUTO_PAULI_PATH_OBSERVABLES
    {
        return false;
    }
    if validate_pauli_circuit(circuit, "PauliPath", true).is_err() {
        return false;
    }

    let mut non_clifford_rotations = 0usize;
    for inst in &circuit.instructions {
        if let Instruction::Gate { gate, .. } = inst
            && !gate.is_clifford()
        {
            non_clifford_rotations += 1;
        }
    }
    if non_clifford_rotations == 0 {
        return false;
    }

    let mut total_damping = 0.0f64;
    for events in &noise.after_gate {
        for event in events {
            let Some(form) = analytical_pauli_channel(&event.channel) else {
                return false;
            };
            let damp = match form {
                AnalyticalPauliChannel::Local1q { lambda, .. } => {
                    let max_lam = lambda[0].abs().max(lambda[1].abs()).max(lambda[2].abs());
                    (1.0 - max_lam).max(0.0)
                }
                AnalyticalPauliChannel::Depolarizing2q { lambda } => {
                    2.0 * (1.0 - lambda.abs()).max(0.0)
                }
            };
            total_damping += damp;
        }
    }

    let damping_ratio = total_damping / non_clifford_rotations as f64;
    let damping_per_qubit = total_damping / n as f64;
    damping_ratio >= AUTO_PAULI_PATH_MIN_DAMPING_RATIO
        && damping_per_qubit >= AUTO_PAULI_PATH_MIN_DAMPING_PER_QUBIT
}

/// L1 truncation certificate tolerance matching `trajectories` Monte Carlo samples.
pub(super) fn auto_pauli_path_sampled_l1_tol(trajectories: usize) -> f64 {
    (0.25 / (trajectories.max(1) as f64).sqrt()).clamp(1e-4, 1e-2)
}
