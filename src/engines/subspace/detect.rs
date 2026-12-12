//! Linear-time multi-sector `U(1)` symmetry detector and subspace gate compiler.

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::circuit::{Circuit, Instruction};
use crate::gates::{
    DiagEntry, Gate, IDENTITY_EPS, adjoint_2x2, is_antidiagonal_2x2, is_diagonal_2x2,
    is_diagonal_4x4,
};
use crate::limits::ResolvedLimits;
use crate::pauli::PauliAxis;

use super::kernels::{MAX_SECTOR_QUBITS, binom_u128};

/// Minimum qubit width for automatic subspace routing below the dense statevector cap.
pub(crate) const MIN_SUBSPACE_QUBITS: usize = 16;

const MIN_MULTI_SECTOR_COMPRESSION: f64 = 8.0;
const MIN_SINGLE_SECTOR_COMPRESSION: f64 = 10.0;
const SINGLE_SECTOR_LARGE_N: usize = 24;
const MIN_SINGLE_SECTOR_LARGE_N_COMPRESSION: f64 = 5.0;
const PHASE_TOL: f64 = IDENTITY_EPS;

/// Factorized subspace topology selected for a `U(1)`-conserving circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubspaceKind {
    /// Two active conserved `U(1)` sectors `(N_up, N_dn)`.
    Bipartite2Sector,
    /// Three or more active conserved `U(1)` sectors (e.g. one-hot encodings).
    MultiSector,
    /// Single active conserved `U(1)` sector split into left/right halves `(k_L, k_R)`.
    SingleHalfSplit,
}

/// One active conserved `U(1)` sector with `dim = C(qubits.len(), k) >= 2`.
#[derive(Debug, Clone)]
pub(crate) struct SectorSpec {
    pub(crate) qubits: Vec<usize>,
    pub(crate) k: usize,
    pub(crate) dim: usize,
}

/// One diagonal gate inside a fused [`SubspaceOp::DiagLayer`].
#[derive(Debug, Clone)]
pub(crate) enum DiagOp {
    Phase1q {
        qubit: usize,
        d0: Complex64,
        d1: Complex64,
    },
    Phase2q {
        q0: usize,
        q1: usize,
        phase: Complex64,
    },
    Parity2q {
        q0: usize,
        q1: usize,
        same: Complex64,
        diff: Complex64,
    },
    Diag2q {
        q0: usize,
        q1: usize,
        phases: [Complex64; 4],
    },
    McuDiag {
        ctrl_mask: u64,
        target: usize,
        d0: Complex64,
        d1: Complex64,
    },
    PauliZ {
        zmask: u64,
        theta: f64,
    },
}

impl DiagOp {
    /// Evaluate this diagonal operation's phase on a single computational basis state `basis`.
    #[inline]
    pub(super) fn eval_on_basis(&self, basis: u64) -> Complex64 {
        match *self {
            Self::Phase1q { qubit, d0, d1 } => {
                if (basis >> qubit) & 1 == 1 {
                    d1
                } else {
                    d0
                }
            }
            Self::Phase2q { q0, q1, phase } => {
                if ((basis >> q0) & 1 == 1) && ((basis >> q1) & 1 == 1) {
                    phase
                } else {
                    Complex64::new(1.0, 0.0)
                }
            }
            Self::Parity2q { q0, q1, same, diff } => {
                if ((basis >> q0) & 1) == ((basis >> q1) & 1) {
                    same
                } else {
                    diff
                }
            }
            Self::Diag2q { q0, q1, phases } => {
                let idx = (((basis >> q0) & 1) << 1) | ((basis >> q1) & 1);
                phases[idx as usize]
            }
            Self::McuDiag {
                ctrl_mask,
                target,
                d0,
                d1,
            } => {
                if (basis & ctrl_mask) == ctrl_mask {
                    if (basis >> target) & 1 == 1 { d1 } else { d0 }
                } else {
                    Complex64::new(1.0, 0.0)
                }
            }
            Self::PauliZ { zmask, theta } => {
                let sign = if (basis & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                Complex64::from_polar(1.0, -0.5 * theta * sign)
            }
        }
    }

    pub(crate) fn adjoint(&self) -> Self {
        match *self {
            Self::Phase1q { qubit, d0, d1 } => Self::Phase1q {
                qubit,
                d0: d0.conj(),
                d1: d1.conj(),
            },
            Self::Phase2q { q0, q1, phase } => Self::Phase2q {
                q0,
                q1,
                phase: phase.conj(),
            },
            Self::Parity2q { q0, q1, same, diff } => Self::Parity2q {
                q0,
                q1,
                same: same.conj(),
                diff: diff.conj(),
            },
            Self::Diag2q { q0, q1, phases } => Self::Diag2q {
                q0,
                q1,
                phases: [
                    phases[0].conj(),
                    phases[1].conj(),
                    phases[2].conj(),
                    phases[3].conj(),
                ],
            },
            Self::McuDiag {
                ctrl_mask,
                target,
                d0,
                d1,
            } => Self::McuDiag {
                ctrl_mask,
                target,
                d0: d0.conj(),
                d1: d1.conj(),
            },
            Self::PauliZ { zmask, theta } => Self::PauliZ {
                zmask,
                theta: -theta,
            },
        }
    }
}

/// Particle-conserving two-qubit mixing gate on `(q0, q1)`.
///
/// `u` acts on `(|q0=0, q1=1>, |q0=1, q1=0>)`. When `z_mask` is non-zero, odd parity of
/// `basis & z_mask` negates the off-diagonals `u[0][1]` and `u[1][0]`.
#[derive(Debug, Clone)]
pub(crate) struct Mix2qOp {
    pub(crate) q0: usize,
    pub(crate) q1: usize,
    pub(crate) d00: Complex64,
    pub(crate) d11: Complex64,
    pub(crate) u: [[Complex64; 2]; 2],
    pub(crate) z_mask: u64,
}

impl Mix2qOp {
    pub(crate) fn adjoint(&self) -> Self {
        Self {
            q0: self.q0,
            q1: self.q1,
            d00: self.d00.conj(),
            d11: self.d11.conj(),
            u: adjoint_2x2(&self.u),
            z_mask: self.z_mask,
        }
    }
}

/// Particle-conserving four-qubit double excitation on `qubits` (ascending).
///
/// Bit `b` of `s0` corresponds to `qubits[b]`. Each entry `(s0, u)` mixes local states
/// `(|s0>, |s0 ^ 0b1111>)` via `u`, with off-diagonals negated when `basis & z_mask` has
/// odd parity.
#[derive(Debug, Clone)]
pub(crate) struct Mix4qOp {
    pub(crate) qubits: [usize; 4],
    pub(crate) z_mask: u64,
    pub(crate) couplings: SmallVec<[(u8, [[Complex64; 2]; 2]); 3]>,
}

impl Mix4qOp {
    pub(crate) fn adjoint(&self) -> Self {
        Self {
            qubits: self.qubits,
            z_mask: self.z_mask,
            couplings: self
                .couplings
                .iter()
                .map(|&(s0, u)| (s0, adjoint_2x2(&u)))
                .collect(),
        }
    }
}

/// Compiled subspace operation.
#[derive(Debug, Clone)]
pub(crate) enum SubspaceOp {
    DiagLayer(Vec<DiagOp>),
    Mix2q(Mix2qOp),
    Mix4q(Mix4qOp),
}

/// Compiled `U(1)` subspace execution plan.
#[derive(Debug, Clone)]
pub(crate) struct SubspacePlan {
    pub(crate) num_qubits: usize,
    pub(crate) kind: SubspaceKind,
    pub(crate) dim_sub: usize,
    #[cfg(test)]
    pub(crate) compression: f64,
    pub(crate) initial_mask: u64,
    pub(crate) initial_phase: Complex64,
    pub(crate) fixed_mask: u64,
    pub(crate) fixed_value: u64,
    pub(crate) sectors: Vec<SectorSpec>,
    pub(crate) ops: Vec<SubspaceOp>,
    /// Original instruction indices per `ops` entry when compiled for adjoint gradients.
    pub(crate) op_sources: Vec<SmallVec<[usize; 2]>>,
}

#[derive(Clone, Copy)]
struct PendingPauli {
    xmask: u64,
    zmask: u64,
    z_outer: u64,
    num_y: u32,
    theta: f64,
    inst_idx: usize,
}

#[derive(Clone, Copy)]
struct UnionFind64 {
    parent: [u8; 64],
}

impl UnionFind64 {
    fn new(n: usize) -> Self {
        let mut parent = [0u8; 64];
        for (i, slot) in parent.iter_mut().take(n).enumerate() {
            *slot = i as u8;
        }
        Self { parent }
    }

    #[inline(always)]
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] as usize != x {
            let p = self.parent[x] as usize;
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    #[inline(always)]
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra as u8;
            } else {
                self.parent[ra] = rb as u8;
            }
        }
    }
}

#[inline(always)]
fn i_pow_c64(k: u32) -> Complex64 {
    match k & 3 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, -1.0),
    }
}

#[inline(always)]
fn pauli_rot_masks_u64(targets: &[usize], axes: &[PauliAxis]) -> (u64, u64, u32) {
    let mut xmask = 0u64;
    let mut zmask = 0u64;
    let mut num_y = 0u32;
    for (&q, axis) in targets.iter().zip(axes) {
        let bit = 1u64 << q;
        match axis {
            PauliAxis::X => xmask |= bit,
            PauliAxis::Z => zmask |= bit,
            PauliAxis::Y => {
                xmask |= bit;
                zmask |= bit;
                num_y += 1;
            }
        }
    }
    (xmask, zmask, num_y)
}

#[inline(always)]
fn paulis_commute(x1: u64, z1: u64, x2: u64, z2: u64) -> bool {
    ((x1 & z2).count_ones() + (z1 & x2).count_ones()).is_multiple_of(2)
}

#[inline(always)]
fn c_finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

#[inline(always)]
fn norm_within_phase_tol(z: Complex64) -> bool {
    c_finite(z) && z.norm() <= PHASE_TOL
}

#[inline(always)]
fn mat2_finite(m: &[[Complex64; 2]; 2]) -> bool {
    c_finite(m[0][0]) && c_finite(m[0][1]) && c_finite(m[1][0]) && c_finite(m[1][1])
}

#[inline(always)]
fn mat4_finite(m: &[[Complex64; 4]; 4]) -> bool {
    m.iter().all(|row| row.iter().all(|&z| c_finite(z)))
}

/// True when a 4x4 matrix preserves Hamming weight `(00), ({01, 10}), (11)`.
#[inline]
fn is_u1_conserving_4x4(m: &[[Complex64; 4]; 4]) -> bool {
    const FORBIDDEN: [(usize, usize); 10] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
        (1, 3),
        (2, 0),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
    ];
    mat4_finite(m)
        && FORBIDDEN
            .iter()
            .all(|&(r, c)| m[r][c].norm_sqr() < PHASE_TOL * PHASE_TOL)
}

#[inline]
fn exp_minus_i_offdiag_2x2(h10: Complex64) -> [[Complex64; 2]; 2] {
    let r = h10.norm();
    if r <= 1e-15 {
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        return [[one, zero], [zero, one]];
    }
    let c = Complex64::new(r.cos(), 0.0);
    let neg_i_s = Complex64::new(0.0, -r.sin() / r);
    [[c, neg_i_s * h10.conj()], [neg_i_s * h10, c]]
}

/// Try combining two commuting weight-2 XY Pauli rotations with equal `(xmask, z_outer)`
/// into a `U(1)`-conserving [`Mix2qOp`].
fn try_pair_weight2(a: PendingPauli, b: PendingPauli) -> Option<Mix2qOp> {
    if !a.theta.is_finite() || !b.theta.is_finite() {
        return None;
    }
    if a.xmask != b.xmask || a.z_outer != b.z_outer {
        return None;
    }
    if !paulis_commute(a.xmask, a.zmask, b.xmask, b.zmask) {
        return None;
    }
    let q0 = a.xmask.trailing_zeros() as usize;
    let q1 = (a.xmask ^ (1u64 << q0)).trailing_zeros() as usize;
    let az0 = ((a.zmask >> q0) & 1) as u8;
    let az1 = ((a.zmask >> q1) & 1) as u8;
    let bz0 = ((b.zmask >> q0) & 1) as u8;
    let bz1 = ((b.zmask >> q1) & 1) as u8;
    let a_phase = i_pow_c64(a.num_y) * (a.theta * 0.5);
    let b_phase = i_pow_c64(b.num_y) * (b.theta * 0.5);

    let eval = |b0: u8, b1: u8| -> Complex64 {
        let sa = if ((az0 & b0) ^ (az1 & b1)) != 0 {
            -1.0
        } else {
            1.0
        };
        let sb = if ((bz0 & b0) ^ (bz1 & b1)) != 0 {
            -1.0
        } else {
            1.0
        };
        a_phase * sa + b_phase * sb
    };

    let c00 = eval(0, 0);
    let c11 = eval(1, 1);
    if !norm_within_phase_tol(c00) || !norm_within_phase_tol(c11) {
        return None;
    }
    let h10 = eval(0, 1);
    if !c_finite(h10) {
        return None;
    }
    let one = Complex64::new(1.0, 0.0);
    Some(Mix2qOp {
        q0,
        q1,
        d00: one,
        d11: one,
        u: exp_minus_i_offdiag_2x2(h10),
        z_mask: a.z_outer,
    })
}

/// Try combining a set of mutually commuting weight-4 XY Pauli rotations sharing
/// `(xmask, z_outer)` into a `U(1)`-conserving [`Mix4qOp`].
fn try_group_weight4(terms: &[PendingPauli]) -> Option<Mix4qOp> {
    if terms.len() < 2 {
        return None;
    }
    let xmask = terms[0].xmask;
    let z_outer = terms[0].z_outer;
    let mut qubits = [0usize; 4];
    let mut rest = xmask;
    for slot in &mut qubits {
        let q = rest.trailing_zeros() as usize;
        *slot = q;
        rest &= rest - 1;
    }

    let mut local_z = SmallVec::<[(u8, Complex64); 8]>::with_capacity(terms.len());
    for t in terms {
        if !t.theta.is_finite() {
            return None;
        }
        let mut lz = 0u8;
        for (bit, &q) in qubits.iter().enumerate() {
            if (t.zmask >> q) & 1 == 1 {
                lz |= 1u8 << bit;
            }
        }
        local_z.push((lz, i_pow_c64(t.num_y) * (t.theta * 0.5)));
    }

    let mut coeff = [Complex64::new(0.0, 0.0); 16];
    for (s, slot) in coeff.iter_mut().enumerate() {
        let mut acc = Complex64::new(0.0, 0.0);
        for &(lz, phase) in &local_z {
            let sign = if ((s as u8) & lz).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            acc += phase * sign;
        }
        *slot = acc;
    }

    for (s, &c) in coeff.iter().enumerate() {
        if !c_finite(c) || (s.count_ones() != 2 && !norm_within_phase_tol(c)) {
            return None;
        }
    }

    let mut couplings = SmallVec::new();
    for s0 in [0b0011u8, 0b0101u8, 0b0110u8] {
        let h10 = coeff[s0 as usize];
        if h10.norm() > PHASE_TOL {
            couplings.push((s0, exp_minus_i_offdiag_2x2(h10)));
        }
    }
    if couplings.is_empty() {
        // Zero-angle double excitation still preserves its structure for adjoint gradients.
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        couplings.push((0b0101u8, [[one, zero], [zero, one]]));
    }
    Some(Mix4qOp {
        qubits,
        z_mask: z_outer,
        couplings,
    })
}

/// Try recognizing a 4-qubit dense `Gate::Unitary` as a particle-conserving [`Mix4qOp`].
pub(super) fn try_unitary4_as_mix4q(targets: &[usize], mat: &[Complex64]) -> Option<Mix4qOp> {
    if targets.len() != 4 || mat.len() != 256 {
        return None;
    }
    // Map sorted ascending qubits to bit positions of UnitaryData (targets[0] is MSB).
    let mut order: [(usize, usize); 4] = [
        (targets[0], 3),
        (targets[1], 2),
        (targets[2], 1),
        (targets[3], 0),
    ];
    order.sort_unstable_by_key(|&(q, _)| q);
    let qubits = [order[0].0, order[1].0, order[2].0, order[3].0];
    let to_mat_idx = |s: u8| -> usize {
        let mut idx = 0usize;
        for (bit, &(_, mat_bit)) in order.iter().enumerate() {
            if (s >> bit) & 1 == 1 {
                idx |= 1usize << mat_bit;
            }
        }
        idx
    };

    let one = Complex64::new(1.0, 0.0);
    for r in 0u8..16 {
        let mr = to_mat_idx(r);
        let w = r.count_ones();
        for c in 0u8..16 {
            let mc = to_mat_idx(c);
            let entry = mat[mr * 16 + mc];
            if !c_finite(entry) {
                return None;
            }
            if r == c {
                if w != 2 && !norm_within_phase_tol(entry - one) {
                    return None;
                }
            } else if !(w == 2 && c == (r ^ 0b1111)) && !norm_within_phase_tol(entry) {
                return None;
            }
        }
    }

    let mut couplings = SmallVec::new();
    for s0 in [0b0011u8, 0b0101u8, 0b0110u8] {
        let s1 = s0 ^ 0b1111;
        let m0 = to_mat_idx(s0);
        let m1 = to_mat_idx(s1);
        let u = [
            [mat[m0 * 16 + m0], mat[m0 * 16 + m1]],
            [mat[m1 * 16 + m0], mat[m1 * 16 + m1]],
        ];
        if (u[0][0] - one).norm() > PHASE_TOL
            || u[0][1].norm() > PHASE_TOL
            || u[1][0].norm() > PHASE_TOL
            || (u[1][1] - one).norm() > PHASE_TOL
        {
            couplings.push((s0, u));
        }
    }
    Some(Mix4qOp {
        qubits,
        z_mask: 0,
        couplings,
    })
}

struct CompilerState {
    uf: UnionFind64,
    initial_mask: u64,
    initial_phase: Complex64,
    has_superposition: bool,
    touched: u64,
    pending: SmallVec<[PendingPauli; 8]>,
    pending_4q: SmallVec<[Mix4qOp; 4]>,
    ops: Vec<SubspaceOp>,
    op_sources: Vec<SmallVec<[usize; 2]>>,
    for_adjoint: bool,
    record_ops: bool,
}

impl CompilerState {
    fn new(num_qubits: usize, for_adjoint: bool, record_ops: bool) -> Self {
        Self {
            uf: UnionFind64::new(num_qubits),
            initial_mask: 0,
            initial_phase: Complex64::new(1.0, 0.0),
            has_superposition: false,
            touched: 0,
            pending: SmallVec::new(),
            pending_4q: SmallVec::new(),
            ops: Vec::new(),
            op_sources: Vec::new(),
            for_adjoint,
            record_ops,
        }
    }

    fn push_diag(&mut self, op: DiagOp, inst_idx: usize) {
        if !self.has_superposition {
            self.initial_phase *= op.eval_on_basis(self.initial_mask);
            return;
        }
        if !self.record_ops {
            return;
        }
        if let Some(SubspaceOp::DiagLayer(layer)) = self.ops.last_mut() {
            layer.push(op);
            if self.for_adjoint
                && let Some(src) = self.op_sources.last_mut()
                && !src.contains(&inst_idx)
            {
                src.push(inst_idx);
            }
        } else {
            self.ops.push(SubspaceOp::DiagLayer(vec![op]));
            if self.for_adjoint {
                let mut src = SmallVec::new();
                src.push(inst_idx);
                self.op_sources.push(src);
            }
        }
    }

    fn push_mix2q(&mut self, op: Mix2qOp, sources: SmallVec<[usize; 2]>) {
        self.has_superposition = true;
        self.uf.union(op.q0, op.q1);
        self.touched |= (1u64 << op.q0) | (1u64 << op.q1) | op.z_mask;
        if self.record_ops {
            self.ops.push(SubspaceOp::Mix2q(op));
            if self.for_adjoint {
                self.op_sources.push(sources);
            }
        }
    }

    fn push_mix4q(&mut self, op: Mix4qOp, sources: SmallVec<[usize; 2]>) {
        self.has_superposition = true;
        let qmask = (1u64 << op.qubits[0])
            | (1u64 << op.qubits[1])
            | (1u64 << op.qubits[2])
            | (1u64 << op.qubits[3]);
        self.touched |= qmask | op.z_mask;
        self.pending_4q.push(op.clone());
        if self.record_ops {
            self.ops.push(SubspaceOp::Mix4q(op));
            if self.for_adjoint {
                self.op_sources.push(sources);
            }
        }
    }

    /// Flush any complete weight-4 Pauli rotation groups in `self.pending`.
    fn try_flush_weight4(&mut self) -> bool {
        let mut i = 0usize;
        let mut flushed_any = false;
        while i < self.pending.len() {
            if self.pending[i].xmask.count_ones() != 4 {
                i += 1;
                continue;
            }
            let xm = self.pending[i].xmask;
            let zo = self.pending[i].z_outer;
            let mut indices = SmallVec::<[usize; 8]>::new();
            let mut terms = SmallVec::<[PendingPauli; 8]>::new();
            for (j, p) in self.pending.iter().enumerate() {
                if p.xmask == xm && p.z_outer == zo {
                    indices.push(j);
                    terms.push(*p);
                }
            }
            if terms.len() >= 4
                && let Some(op) = try_group_weight4(&terms)
            {
                let mut sources = SmallVec::new();
                for t in &terms {
                    sources.push(t.inst_idx);
                }
                for &idx in indices.iter().rev() {
                    self.pending.remove(idx);
                }
                self.push_mix4q(op, sources);
                flushed_any = true;
                continue;
            }
            i += 1;
        }
        flushed_any
    }

    /// Ensure every pending Pauli rotation commutes with `(gate_x, gate_z)` (or is disjoint
    /// from `touch_mask` when `general_non_pauli` is true).
    fn check_pending_commutes(&mut self, touch_mask: u64, diag_only: bool) -> bool {
        if self.pending.is_empty() {
            return true;
        }
        let conflicts = |pending: &[PendingPauli]| -> bool {
            pending.iter().any(|p| {
                if diag_only {
                    (p.xmask & touch_mask) != 0
                } else {
                    ((p.xmask | p.zmask) & touch_mask) != 0
                }
            })
        };
        if !conflicts(&self.pending) {
            return true;
        }
        self.try_flush_weight4();
        !conflicts(&self.pending)
    }

    fn process_pauli_rot(
        &mut self,
        xmask: u64,
        zmask: u64,
        num_y: u32,
        theta: f64,
        inst_idx: usize,
    ) -> bool {
        if !theta.is_finite() {
            return false;
        }
        if xmask == 0 {
            if !self.check_pending_commutes(zmask, true) {
                // Check exact Pauli commutation for Z-string vs pending XY rotations.
                let commutes_all = self
                    .pending
                    .iter()
                    .all(|p| paulis_commute(p.xmask, p.zmask, 0, zmask));
                if !commutes_all {
                    return false;
                }
            }
            self.touched |= zmask;
            self.push_diag(DiagOp::PauliZ { zmask, theta }, inst_idx);
            return true;
        }

        let weight = xmask.count_ones();
        if weight != 2 && weight != 4 {
            return false;
        }
        let z_outer = zmask & !xmask;
        let term = PendingPauli {
            xmask,
            zmask,
            z_outer,
            num_y,
            theta,
            inst_idx,
        };

        // Check commutation with existing pending terms.
        if self
            .pending
            .iter()
            .any(|p| !paulis_commute(p.xmask, p.zmask, xmask, zmask))
        {
            self.try_flush_weight4();
            if self
                .pending
                .iter()
                .any(|p| !paulis_commute(p.xmask, p.zmask, xmask, zmask))
            {
                return false;
            }
        }

        if weight == 2
            && let Some(pos) = self
                .pending
                .iter()
                .position(|p| p.xmask == xmask && p.z_outer == z_outer)
        {
            let partner = self.pending.remove(pos);
            let Some(op) = try_pair_weight2(partner, term) else {
                return false;
            };
            let mut sources = SmallVec::new();
            sources.push(partner.inst_idx);
            sources.push(term.inst_idx);
            self.push_mix2q(op, sources);
            return true;
        }

        self.pending.push(term);
        if weight == 4 {
            let count = self
                .pending
                .iter()
                .filter(|p| p.xmask == xmask && p.z_outer == z_outer)
                .count();
            if count == 8 {
                self.try_flush_weight4();
            }
        }
        true
    }

    fn process_2q_matrix(
        &mut self,
        q0: usize,
        q1: usize,
        mat: &[[Complex64; 4]; 4],
        inst_idx: usize,
    ) -> bool {
        if !mat4_finite(mat) {
            return false;
        }
        let mask = (1u64 << q0) | (1u64 << q1);
        if is_diagonal_4x4(mat) {
            if !self.check_pending_commutes(mask, true) {
                return false;
            }
            self.touched |= mask;
            self.push_diag(
                DiagOp::Diag2q {
                    q0,
                    q1,
                    phases: [mat[0][0], mat[1][1], mat[2][2], mat[3][3]],
                },
                inst_idx,
            );
            return true;
        }
        if !is_u1_conserving_4x4(mat) {
            return false;
        }
        if !self.check_pending_commutes(mask, false) {
            return false;
        }
        let op = Mix2qOp {
            q0,
            q1,
            d00: mat[0][0],
            d11: mat[3][3],
            u: [[mat[1][1], mat[1][2]], [mat[2][1], mat[2][2]]],
            z_mask: 0,
        };
        let mut sources = SmallVec::new();
        sources.push(inst_idx);
        self.push_mix2q(op, sources);
        true
    }

    fn process_instruction(&mut self, inst: &Instruction, inst_idx: usize) -> bool {
        match inst {
            Instruction::Barrier { .. } => true,
            Instruction::Gate { gate, targets } => self.process_gate(gate, targets, inst_idx),
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Save { .. }
            | Instruction::Region(_) => false,
        }
    }

    fn process_gate(&mut self, gate: &Gate, targets: &[usize], inst_idx: usize) -> bool {
        match gate {
            Gate::Id => true,
            Gate::X => {
                let q = targets[0];
                let bit = 1u64 << q;
                if self.has_superposition && (self.touched & bit) != 0 {
                    return false;
                }
                if !self.check_pending_commutes(bit, false) {
                    return false;
                }
                self.initial_mask ^= bit;
                true
            }
            Gate::Y => {
                let q = targets[0];
                let bit = 1u64 << q;
                if self.has_superposition && (self.touched & bit) != 0 {
                    return false;
                }
                if !self.check_pending_commutes(bit, false) {
                    return false;
                }
                let phase = if (self.initial_mask & bit) == 0 {
                    Complex64::new(0.0, 1.0)
                } else {
                    Complex64::new(0.0, -1.0)
                };
                self.initial_phase *= phase;
                self.initial_mask ^= bit;
                true
            }
            Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => {
                if let Gate::Rz(theta) | Gate::P(theta) = gate
                    && !theta.is_finite()
                {
                    return false;
                }
                let q = targets[0];
                let bit = 1u64 << q;
                if !self.check_pending_commutes(bit, true) {
                    return false;
                }
                let m = gate.matrix_2x2();
                self.touched |= bit;
                self.push_diag(
                    DiagOp::Phase1q {
                        qubit: q,
                        d0: m[0][0],
                        d1: m[1][1],
                    },
                    inst_idx,
                );
                true
            }
            Gate::Fused(mat) => {
                if !mat2_finite(mat) {
                    return false;
                }
                let q = targets[0];
                let bit = 1u64 << q;
                if is_diagonal_2x2(mat) {
                    if !self.check_pending_commutes(bit, true) {
                        return false;
                    }
                    self.touched |= bit;
                    self.push_diag(
                        DiagOp::Phase1q {
                            qubit: q,
                            d0: mat[0][0],
                            d1: mat[1][1],
                        },
                        inst_idx,
                    );
                    true
                } else if is_antidiagonal_2x2(mat) {
                    if self.has_superposition && (self.touched & bit) != 0 {
                        return false;
                    }
                    if !self.check_pending_commutes(bit, false) {
                        return false;
                    }
                    let phase = if (self.initial_mask & bit) == 0 {
                        mat[1][0]
                    } else {
                        mat[0][1]
                    };
                    self.initial_phase *= phase;
                    self.initial_mask ^= bit;
                    true
                } else {
                    false
                }
            }
            Gate::MultiFused(data) => {
                if !data.all_diagonal() {
                    return false;
                }
                for &(q, mat) in data.gates() {
                    if !mat2_finite(&mat) {
                        return false;
                    }
                    let bit = 1u64 << q;
                    if !self.check_pending_commutes(bit, true) {
                        return false;
                    }
                    self.touched |= bit;
                    self.push_diag(
                        DiagOp::Phase1q {
                            qubit: q,
                            d0: mat[0][0],
                            d1: mat[1][1],
                        },
                        inst_idx,
                    );
                }
                true
            }
            Gate::Cz => {
                let (q0, q1) = (targets[0], targets[1]);
                let mask = (1u64 << q0) | (1u64 << q1);
                if !self.check_pending_commutes(mask, true) {
                    return false;
                }
                self.touched |= mask;
                self.push_diag(
                    DiagOp::Phase2q {
                        q0,
                        q1,
                        phase: Complex64::new(-1.0, 0.0),
                    },
                    inst_idx,
                );
                true
            }
            Gate::Rzz(theta) => {
                if !theta.is_finite() {
                    return false;
                }
                let (q0, q1) = (targets[0], targets[1]);
                let mask = (1u64 << q0) | (1u64 << q1);
                if !self.pending.is_empty()
                    && self
                        .pending
                        .iter()
                        .any(|p| !paulis_commute(p.xmask, p.zmask, 0, mask))
                {
                    self.try_flush_weight4();
                    if self
                        .pending
                        .iter()
                        .any(|p| !paulis_commute(p.xmask, p.zmask, 0, mask))
                    {
                        return false;
                    }
                }
                self.touched |= mask;
                let same = Complex64::from_polar(1.0, -0.5 * theta);
                let diff = Complex64::from_polar(1.0, 0.5 * theta);
                self.push_diag(DiagOp::Parity2q { q0, q1, same, diff }, inst_idx);
                true
            }
            Gate::Swap => {
                let (q0, q1) = (targets[0], targets[1]);
                let mask = (1u64 << q0) | (1u64 << q1);
                if !self.check_pending_commutes(mask, false) {
                    return false;
                }
                let one = Complex64::new(1.0, 0.0);
                let zero = Complex64::new(0.0, 0.0);
                let op = Mix2qOp {
                    q0,
                    q1,
                    d00: one,
                    d11: one,
                    u: [[zero, one], [one, zero]],
                    z_mask: 0,
                };
                let mut sources = SmallVec::new();
                sources.push(inst_idx);
                self.push_mix2q(op, sources);
                true
            }
            Gate::Cu(mat) => {
                if !mat2_finite(mat) || !is_diagonal_2x2(mat) {
                    return false;
                }
                let (ctrl, tgt) = (targets[0], targets[1]);
                let mask = (1u64 << ctrl) | (1u64 << tgt);
                if !self.check_pending_commutes(mask, true) {
                    return false;
                }
                self.touched |= mask;
                let one = Complex64::new(1.0, 0.0);
                self.push_diag(
                    DiagOp::Diag2q {
                        q0: ctrl,
                        q1: tgt,
                        phases: [one, one, mat[0][0], mat[1][1]],
                    },
                    inst_idx,
                );
                true
            }
            Gate::Mcu(data) => {
                if !mat2_finite(data.mat()) || !is_diagonal_2x2(data.mat()) {
                    return false;
                }
                let (&target, controls) = targets.split_last().expect("Mcu has a target");
                let mut ctrl_mask = 0u64;
                for &c in controls {
                    ctrl_mask |= 1u64 << c;
                }
                let mask = ctrl_mask | (1u64 << target);
                if !self.check_pending_commutes(mask, true) {
                    return false;
                }
                self.touched |= mask;
                let m = data.mat();
                self.push_diag(
                    DiagOp::McuDiag {
                        ctrl_mask,
                        target,
                        d0: m[0][0],
                        d1: m[1][1],
                    },
                    inst_idx,
                );
                true
            }
            Gate::Fused2q(mat) => self.process_2q_matrix(targets[0], targets[1], mat, inst_idx),
            Gate::Multi2q(data) => {
                for &(q0, q1, ref mat) in data.gates() {
                    if !self.process_2q_matrix(q0, q1, mat, inst_idx) {
                        return false;
                    }
                }
                true
            }
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                for &(tgt, phase) in data.phases() {
                    if !c_finite(phase) {
                        return false;
                    }
                    let mask = (1u64 << ctrl) | (1u64 << tgt);
                    if !self.check_pending_commutes(mask, true) {
                        return false;
                    }
                    self.touched |= mask;
                    self.push_diag(
                        DiagOp::Phase2q {
                            q0: ctrl,
                            q1: tgt,
                            phase,
                        },
                        inst_idx,
                    );
                }
                true
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in data.edges() {
                    if !theta.is_finite() {
                        return false;
                    }
                    let mask = (1u64 << q0) | (1u64 << q1);
                    if !self.check_pending_commutes(mask, true) {
                        return false;
                    }
                    self.touched |= mask;
                    let same = Complex64::from_polar(1.0, -0.5 * theta);
                    let diff = Complex64::from_polar(1.0, 0.5 * theta);
                    self.push_diag(DiagOp::Parity2q { q0, q1, same, diff }, inst_idx);
                }
                true
            }
            Gate::DiagonalBatch(data) => {
                for entry in data.entries() {
                    match *entry {
                        DiagEntry::Phase1q { qubit, d0, d1 } => {
                            if !c_finite(d0) || !c_finite(d1) {
                                return false;
                            }
                            let bit = 1u64 << qubit;
                            if !self.check_pending_commutes(bit, true) {
                                return false;
                            }
                            self.touched |= bit;
                            self.push_diag(DiagOp::Phase1q { qubit, d0, d1 }, inst_idx);
                        }
                        DiagEntry::Phase2q { q0, q1, phase } => {
                            if !c_finite(phase) {
                                return false;
                            }
                            let mask = (1u64 << q0) | (1u64 << q1);
                            if !self.check_pending_commutes(mask, true) {
                                return false;
                            }
                            self.touched |= mask;
                            self.push_diag(DiagOp::Phase2q { q0, q1, phase }, inst_idx);
                        }
                        DiagEntry::Parity2q { q0, q1, same, diff } => {
                            if !c_finite(same) || !c_finite(diff) {
                                return false;
                            }
                            let mask = (1u64 << q0) | (1u64 << q1);
                            if !self.check_pending_commutes(mask, true) {
                                return false;
                            }
                            self.touched |= mask;
                            self.push_diag(DiagOp::Parity2q { q0, q1, same, diff }, inst_idx);
                        }
                    }
                }
                true
            }
            Gate::PauliRot(data) => {
                let (xmask, zmask, num_y) = pauli_rot_masks_u64(targets, data.axes());
                self.process_pauli_rot(xmask, zmask, num_y, data.theta(), inst_idx)
            }
            Gate::MultiPauliRot(data) => {
                for &(xm, zm, theta) in data.rotations() {
                    let xmask = xm as u64;
                    let zmask = zm as u64;
                    let num_y = (xmask & zmask).count_ones();
                    if !self.process_pauli_rot(xmask, zmask, num_y, theta, inst_idx) {
                        return false;
                    }
                }
                true
            }
            Gate::Unitary(data) => {
                if data.num_qubits() != 4 {
                    return false;
                }
                let Some(op) = try_unitary4_as_mix4q(targets, data.matrix()) else {
                    return false;
                };
                let mask = (1u64 << op.qubits[0])
                    | (1u64 << op.qubits[1])
                    | (1u64 << op.qubits[2])
                    | (1u64 << op.qubits[3]);
                if !self.check_pending_commutes(mask, false) {
                    return false;
                }
                let mut sources = SmallVec::new();
                sources.push(inst_idx);
                self.push_mix4q(op, sources);
                true
            }
            Gate::H
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Cx
            | Gate::QftBlock { .. } => false,
        }
    }

    fn finalize_sectors(&mut self, num_qubits: usize) -> bool {
        if !self.pending.is_empty() {
            self.try_flush_weight4();
            if !self.pending.is_empty() {
                return false;
            }
        }
        // Check each 4-qubit double excitation against the 2q sector partition: merge only
        // sectors where an active coupling does not preserve particle number independently.
        let ops_4q: SmallVec<[Mix4qOp; 4]> = self.pending_4q.clone();
        for op in &ops_4q {
            for &(s0, _) in &op.couplings {
                let mut roots = [0usize; 4];
                for (b, &q) in op.qubits.iter().enumerate() {
                    roots[b] = self.uf.find(q);
                }
                let mut bad_root = None;
                for i in 0..4 {
                    let r = roots[i];
                    let mut total_in_r = 0u32;
                    let mut ones_in_r = 0u32;
                    for (b, &rb) in roots.iter().enumerate() {
                        if rb == r {
                            total_in_r += 1;
                            if (s0 >> b) & 1 == 1 {
                                ones_in_r += 1;
                            }
                        }
                    }
                    if !total_in_r.is_multiple_of(2) || ones_in_r * 2 != total_in_r {
                        bad_root = Some(r);
                        break;
                    }
                }
                if bad_root.is_some() {
                    // Merge into one conserved sector (preserving total weight 2).
                    self.uf.union(op.qubits[0], op.qubits[1]);
                    self.uf.union(op.qubits[0], op.qubits[2]);
                    self.uf.union(op.qubits[0], op.qubits[3]);
                }
            }
        }
        let _ = num_qubits;
        true
    }
}

struct AnalyzedSectors {
    kind: SubspaceKind,
    dim_sub: usize,
    #[cfg(test)]
    compression: f64,
    fixed_mask: u64,
    fixed_value: u64,
    sectors: Vec<SectorSpec>,
}

fn analyze_and_gate(
    num_qubits: usize,
    uf: &mut UnionFind64,
    initial_mask: u64,
    limits: Option<&ResolvedLimits>,
    for_adjoint: bool,
) -> Option<AnalyzedSectors> {
    let mut comp_masks = [0u64; 64];
    for q in 0..num_qubits {
        let r = uf.find(q);
        comp_masks[r] |= 1u64 << q;
    }

    let mut fixed_mask = 0u64;
    let mut fixed_value = 0u64;
    let mut active_masks: SmallVec<[u64; 8]> = SmallVec::new();
    for &cm in comp_masks.iter().take(num_qubits) {
        if cm == 0 {
            continue;
        }
        let m = cm.count_ones() as usize;
        let k = (initial_mask & cm).count_ones() as usize;
        if k == 0 || k == m {
            fixed_mask |= cm;
            fixed_value |= initial_mask & cm;
        } else {
            active_masks.push(cm);
        }
    }

    if active_masks.is_empty() {
        return None;
    }

    let kind = match active_masks.len() {
        1 => SubspaceKind::SingleHalfSplit,
        2 => SubspaceKind::Bipartite2Sector,
        _ => SubspaceKind::MultiSector,
    };

    let mut dim_sub_u128: u128 = 1;
    let mut sectors = Vec::with_capacity(active_masks.len());
    for &cm in &active_masks {
        let m = cm.count_ones() as usize;
        if kind != SubspaceKind::SingleHalfSplit && m > MAX_SECTOR_QUBITS {
            return None;
        }
        let k = (initial_mask & cm).count_ones() as usize;
        let d = binom_u128(m, k)?;
        dim_sub_u128 = dim_sub_u128.checked_mul(d)?;
        let d_usize = usize::try_from(d).ok()?;
        let mut qubits = Vec::with_capacity(m);
        let mut rest = cm;
        while rest != 0 {
            let q = rest.trailing_zeros() as usize;
            qubits.push(q);
            rest &= rest - 1;
        }
        sectors.push(SectorSpec {
            qubits,
            k,
            dim: d_usize,
        });
    }

    let dim_sub = usize::try_from(dim_sub_u128).ok()?;
    if dim_sub <= 1 {
        return None;
    }
    let bytes_per_elem: usize = if for_adjoint { 32 } else { 16 };
    dim_sub.checked_mul(bytes_per_elem)?;

    let full_dim = (1u128 << num_qubits) as f64;
    let compression = full_dim / (dim_sub as f64);

    if let Some(limits) = limits {
        let cap = limits.statevector_qubits.value;
        let max_elems: u128 = if cap >= 63 { u128::MAX } else { 1u128 << cap };
        if dim_sub_u128 > max_elems {
            return None;
        }
        // Verify sector basis/transition table footprint stays within the element cap.
        match kind {
            SubspaceKind::SingleHalfSplit => {
                let m = sectors[0].qubits.len();
                let k = sectors[0].k;
                let n_l = m / 2;
                let n_r = m - n_l;
                if n_l > MAX_SECTOR_QUBITS || n_r > MAX_SECTOR_QUBITS {
                    return None;
                }
                let k_l_min = k.saturating_sub(n_r);
                let k_l_max = k.min(n_l);
                let mut table_elems: u128 = 0;
                for k_l in k_l_min..=k_l_max {
                    table_elems = table_elems
                        .checked_add(binom_u128(n_l, k_l)?)?
                        .checked_add(binom_u128(n_r, k - k_l)?)?;
                }
                if table_elems > max_elems {
                    return None;
                }
            }
            SubspaceKind::Bipartite2Sector | SubspaceKind::MultiSector => {
                let mut table_elems: u128 = 0;
                for s in &sectors {
                    table_elems = table_elems.checked_add(s.dim as u128)?;
                }
                if table_elems > max_elems {
                    return None;
                }
            }
        }

        let above_cap = num_qubits > cap;
        if !above_cap {
            if num_qubits < MIN_SUBSPACE_QUBITS {
                return None;
            }
            match kind {
                SubspaceKind::Bipartite2Sector | SubspaceKind::MultiSector => {
                    if compression < MIN_MULTI_SECTOR_COMPRESSION {
                        return None;
                    }
                }
                SubspaceKind::SingleHalfSplit => {
                    let allowed = compression >= MIN_SINGLE_SECTOR_COMPRESSION
                        || (num_qubits >= SINGLE_SECTOR_LARGE_N
                            && compression >= MIN_SINGLE_SECTOR_LARGE_N_COMPRESSION);
                    if !allowed {
                        return None;
                    }
                }
            }
        }
    }

    Some(AnalyzedSectors {
        kind,
        dim_sub,
        #[cfg(test)]
        compression,
        fixed_mask,
        fixed_value,
        sectors,
    })
}

/// Detect whether `circuit` preserves one or more `U(1)` sectors and passes the
/// compression and memory routing gates under `limits`.
///
/// Non-`U(1)` circuits abort on the first incompatible gate with zero heap allocation.
pub(crate) fn detect_subspace_plan(
    circuit: &Circuit,
    limits: &ResolvedLimits,
    for_adjoint: bool,
) -> Option<SubspacePlan> {
    detect_impl(circuit, Some(limits), for_adjoint)
}

#[cfg(test)]
pub(crate) fn detect_subspace_plan_unconstrained(
    circuit: &Circuit,
    for_adjoint: bool,
) -> Option<SubspacePlan> {
    detect_impl(circuit, None, for_adjoint)
}

fn detect_impl(
    circuit: &Circuit,
    limits: Option<&ResolvedLimits>,
    for_adjoint: bool,
) -> Option<SubspacePlan> {
    let n = circuit.num_qubits;
    let max_n = (usize::BITS as usize - 1).min(63);
    if n < 2 || n > max_n || circuit.instructions.is_empty() {
        return None;
    }

    // Pass 1: zero-allocation validation, union-find sector discovery, and routing gate.
    let mut probe = CompilerState::new(n, false, false);
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if !probe.process_instruction(inst, idx) {
            return None;
        }
    }
    if !probe.finalize_sectors(n) {
        return None;
    }

    let analyzed = analyze_and_gate(n, &mut probe.uf, probe.initial_mask, limits, for_adjoint)?;

    // Pass 2: compile subspace ops only for circuits that pass every routing gate.
    let mut compiler = CompilerState::new(n, for_adjoint, true);
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let _ok = compiler.process_instruction(inst, idx);
        debug_assert!(_ok);
    }
    let _ok = compiler.finalize_sectors(n);
    debug_assert!(_ok);

    Some(SubspacePlan {
        num_qubits: n,
        kind: analyzed.kind,
        dim_sub: analyzed.dim_sub,
        #[cfg(test)]
        compression: analyzed.compression,
        initial_mask: compiler.initial_mask,
        initial_phase: compiler.initial_phase,
        fixed_mask: analyzed.fixed_mask,
        fixed_value: analyzed.fixed_value,
        sectors: analyzed.sectors,
        ops: compiler.ops,
        op_sources: compiler.op_sources,
    })
}
