//! Automatic GF(2) symplectic Z_2 Pauli-symmetry qubit tapering pre-pass.
//!
//! Discovers commuting Z_2 Pauli symmetries of a unitary circuit, conjugates by a
//! minimal native-basis Clifford, projects tapered qubits onto their initial-state
//! eigenvalues, and emits an equivalent circuit, observable, and parameter mapping on
//! fewer qubits when a sweep-based fill-in guard confirms a net reduction.

use crate::circuit::{Circuit, Instruction, Parameters};
use crate::gates::Gate;
use crate::observable::PauliObservable;
use crate::pauli::{PauliAxis, PauliTerm};

/// Minimum qubit width for automatic statevector tapering.
#[cfg(not(prism_lowered_thresholds))]
pub(crate) const MIN_TAPER_SV_QUBITS: usize = 12;
/// Lowered width threshold for coverage runs.
#[cfg(prism_lowered_thresholds)]
pub(crate) const MIN_TAPER_SV_QUBITS: usize = 4;

/// Minimum qubit width for automatic noiseless density-matrix tapering.
#[cfg(not(prism_lowered_thresholds))]
pub(crate) const MIN_TAPER_DM_QUBITS: usize = 10;
/// Lowered density-matrix width threshold for coverage runs.
#[cfg(prism_lowered_thresholds)]
pub(crate) const MIN_TAPER_DM_QUBITS: usize = 4;

const MAX_TAPER_QUBITS: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Bits128([u64; 2]);

impl Bits128 {
    const ZERO: Self = Self([0, 0]);

    #[inline]
    fn bit(q: usize) -> Self {
        let mut a = [0u64; 2];
        a[q >> 6] = 1u64 << (q & 63);
        Self(a)
    }

    #[inline]
    fn get(self, q: usize) -> bool {
        ((self.0[q >> 6] >> (q & 63)) & 1) != 0
    }

    #[inline]
    fn set(&mut self, q: usize) {
        self.0[q >> 6] |= 1u64 << (q & 63);
    }

    #[inline]
    fn clear(&mut self, q: usize) {
        self.0[q >> 6] &= !(1u64 << (q & 63));
    }

    #[inline]
    fn xor_assign(&mut self, rhs: Self) {
        self.0[0] ^= rhs.0[0];
        self.0[1] ^= rhs.0[1];
    }

    #[inline]
    fn xor(self, rhs: Self) -> Self {
        Self([self.0[0] ^ rhs.0[0], self.0[1] ^ rhs.0[1]])
    }

    #[inline]
    fn and(self, rhs: Self) -> Self {
        Self([self.0[0] & rhs.0[0], self.0[1] & rhs.0[1]])
    }

    #[inline]
    fn or(self, rhs: Self) -> Self {
        Self([self.0[0] | rhs.0[0], self.0[1] | rhs.0[1]])
    }

    #[inline]
    fn is_zero(self) -> bool {
        (self.0[0] | self.0[1]) == 0
    }

    #[inline]
    fn count_ones(self) -> u32 {
        self.0[0].count_ones() + self.0[1].count_ones()
    }

    #[inline]
    fn parity(self) -> u8 {
        ((self.0[0] ^ self.0[1]).count_ones() & 1) as u8
    }

    #[inline]
    fn lowest_bit(self) -> Option<usize> {
        if self.0[0] != 0 {
            Some(self.0[0].trailing_zeros() as usize)
        } else if self.0[1] != 0 {
            Some(64 + self.0[1].trailing_zeros() as usize)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SignedPauli {
    x: Bits128,
    z: Bits128,
    neg: bool,
}

impl SignedPauli {
    fn identity() -> Self {
        Self {
            x: Bits128::ZERO,
            z: Bits128::ZERO,
            neg: false,
        }
    }

    fn single(q: usize, axis: PauliAxis) -> Self {
        let mut p = Self::identity();
        match axis {
            PauliAxis::X => p.x.set(q),
            PauliAxis::Z => p.z.set(q),
            PauliAxis::Y => {
                p.x.set(q);
                p.z.set(q);
            }
        }
        p
    }

    fn from_terms(terms: &[PauliTerm]) -> Self {
        let mut p = Self::identity();
        for t in terms {
            match t.axis {
                PauliAxis::X => p.x.set(t.qubit),
                PauliAxis::Z => p.z.set(t.qubit),
                PauliAxis::Y => {
                    p.x.set(t.qubit);
                    p.z.set(t.qubit);
                }
            }
        }
        p
    }

    #[inline]
    fn support(self) -> Bits128 {
        self.x.or(self.z)
    }

    #[inline]
    fn weight(self) -> u32 {
        self.support().count_ones()
    }

    #[inline]
    fn axis_at(self, q: usize) -> Option<PauliAxis> {
        match (self.x.get(q), self.z.get(q)) {
            (false, false) => None,
            (true, false) => Some(PauliAxis::X),
            (false, true) => Some(PauliAxis::Z),
            (true, true) => Some(PauliAxis::Y),
        }
    }

    #[inline]
    fn commutes_with(self, other: Self) -> bool {
        (self.x.and(other.z).parity() ^ self.z.and(other.x).parity()) == 0
    }

    #[inline]
    fn conj_h(&mut self, q: usize) {
        let xq = self.x.get(q);
        let zq = self.z.get(q);
        if xq && zq {
            self.neg = !self.neg;
        } else if xq != zq {
            if xq {
                self.x.clear(q);
                self.z.set(q);
            } else {
                self.z.clear(q);
                self.x.set(q);
            }
        }
    }

    #[inline]
    fn conj_s(&mut self, q: usize, dag: bool) {
        let xq = self.x.get(q);
        let zq = self.z.get(q);
        if xq {
            if !zq {
                self.z.set(q);
                if dag {
                    self.neg = !self.neg;
                }
            } else {
                self.z.clear(q);
                if !dag {
                    self.neg = !self.neg;
                }
            }
        }
    }

    #[inline]
    fn conj_sx(&mut self, q: usize, dag: bool) {
        let xq = self.x.get(q);
        let zq = self.z.get(q);
        if zq {
            if !xq {
                self.x.set(q);
                if !dag {
                    self.neg = !self.neg;
                }
            } else {
                self.x.clear(q);
                if dag {
                    self.neg = !self.neg;
                }
            }
        }
    }

    #[inline]
    fn conj_pauli(&mut self, q: usize, axis: PauliAxis) {
        if let Some(a) = self.axis_at(q)
            && a != axis
        {
            self.neg = !self.neg;
        }
    }

    #[inline]
    fn conj_cx(&mut self, ctrl: usize, tgt: usize) {
        let xc = self.x.get(ctrl);
        let zc = self.z.get(ctrl);
        let xt = self.x.get(tgt);
        let zt = self.z.get(tgt);
        if xc && zt && (zc == xt) {
            self.neg = !self.neg;
        }
        if xc {
            if xt {
                self.x.clear(tgt);
            } else {
                self.x.set(tgt);
            }
        }
        if zt {
            if zc {
                self.z.clear(ctrl);
            } else {
                self.z.set(ctrl);
            }
        }
    }

    #[inline]
    fn conj_cz(&mut self, a: usize, b: usize) {
        let xa = self.x.get(a);
        let za = self.z.get(a);
        let xb = self.x.get(b);
        let zb = self.z.get(b);
        if xa && xb && (za != zb) {
            self.neg = !self.neg;
        }
        if xa {
            if zb {
                self.z.clear(b);
            } else {
                self.z.set(b);
            }
        }
        if xb {
            if za {
                self.z.clear(a);
            } else {
                self.z.set(a);
            }
        }
    }

    #[inline]
    fn conj_swap(&mut self, a: usize, b: usize) {
        let xa = self.x.get(a);
        let za = self.z.get(a);
        let xb = self.x.get(b);
        let zb = self.z.get(b);
        if xb {
            self.x.set(a);
        } else {
            self.x.clear(a);
        }
        if zb {
            self.z.set(a);
        } else {
            self.z.clear(a);
        }
        if xa {
            self.x.set(b);
        } else {
            self.x.clear(b);
        }
        if za {
            self.z.set(b);
        } else {
            self.z.clear(b);
        }
    }
}

fn mul_commuting_hermitian(a: SignedPauli, b: SignedPauli) -> SignedPauli {
    let mut i_pow = 0u32;
    let mut rem = a.support().and(b.support());
    while let Some(q) = rem.lowest_bit() {
        rem.clear(q);
        match (a.axis_at(q), b.axis_at(q)) {
            (Some(PauliAxis::X), Some(PauliAxis::Y))
            | (Some(PauliAxis::Y), Some(PauliAxis::Z))
            | (Some(PauliAxis::Z), Some(PauliAxis::X)) => i_pow += 1,
            (Some(PauliAxis::Y), Some(PauliAxis::X))
            | (Some(PauliAxis::Z), Some(PauliAxis::Y))
            | (Some(PauliAxis::X), Some(PauliAxis::Z)) => i_pow += 3,
            _ => {}
        }
    }
    debug_assert_eq!(i_pow & 1, 0);
    let flip = ((i_pow >> 1) & 1) != 0;
    SignedPauli {
        x: a.x.xor(b.x),
        z: a.z.xor(b.z),
        neg: a.neg ^ b.neg ^ flip,
    }
}

#[derive(Clone, Copy, Debug)]
enum ElemClifford {
    X(usize),
    Y(usize),
    Z(usize),
    H(usize),
    S(usize),
    Sdg(usize),
    SX(usize),
    SXdg(usize),
    Cx(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
}

impl ElemClifford {
    #[inline]
    fn apply_conj(self, p: &mut SignedPauli, inverse: bool) {
        match self {
            Self::X(q) => p.conj_pauli(q, PauliAxis::X),
            Self::Y(q) => p.conj_pauli(q, PauliAxis::Y),
            Self::Z(q) => p.conj_pauli(q, PauliAxis::Z),
            Self::H(q) => p.conj_h(q),
            Self::S(q) => p.conj_s(q, inverse),
            Self::Sdg(q) => p.conj_s(q, !inverse),
            Self::SX(q) => p.conj_sx(q, inverse),
            Self::SXdg(q) => p.conj_sx(q, !inverse),
            Self::Cx(c, t) => p.conj_cx(c, t),
            Self::Cz(a, b) => p.conj_cz(a, b),
            Self::Swap(a, b) => p.conj_swap(a, b),
        }
    }
}

fn conj_by_clifford_dag(ops: &[ElemClifford], mut p: SignedPauli) -> SignedPauli {
    for &op in ops.iter().rev() {
        op.apply_conj(&mut p, true);
    }
    p
}

fn conj_by_clifford_fwd(ops: &[ElemClifford], mut p: SignedPauli) -> SignedPauli {
    for &op in ops {
        op.apply_conj(&mut p, false);
    }
    p
}

struct OnlineGf2 {
    n: usize,
    rank: usize,
    pivots: [Bits128; MAX_TAPER_QUBITS],
    has_pivot: [bool; MAX_TAPER_QUBITS],
}

impl OnlineGf2 {
    fn new(n: usize) -> Self {
        Self {
            n,
            rank: 0,
            pivots: [Bits128::ZERO; MAX_TAPER_QUBITS],
            has_pivot: [false; MAX_TAPER_QUBITS],
        }
    }

    #[inline]
    fn insert(&mut self, mut row: Bits128) -> bool {
        while let Some(p) = row.lowest_bit() {
            if self.has_pivot[p] {
                row.xor_assign(self.pivots[p]);
            } else {
                self.pivots[p] = row;
                self.has_pivot[p] = true;
                self.rank += 1;
                return self.rank == self.n;
            }
        }
        false
    }

    fn nullspace(&mut self) -> Vec<Bits128> {
        let n = self.n;
        for p in (0..n).rev() {
            if !self.has_pivot[p] {
                continue;
            }
            let piv_row = self.pivots[p];
            for q in 0..p {
                if self.has_pivot[q] && self.pivots[q].get(p) {
                    self.pivots[q].xor_assign(piv_row);
                }
            }
        }
        let mut basis = Vec::with_capacity(n - self.rank);
        for free in 0..n {
            if self.has_pivot[free] {
                continue;
            }
            let mut u = Bits128::bit(free);
            for p in 0..n {
                if self.has_pivot[p] && self.pivots[p].get(free) {
                    u.set(p);
                }
            }
            basis.push(u);
        }
        basis
    }
}

enum GateClass {
    Identity,
    Clifford(ElemClifford),
    PauliRotation(SignedPauli, f64),
    MultiPauliRot(Vec<(SignedPauli, f64)>),
    BatchRzz(Vec<(SignedPauli, f64)>),
    NonPauli(Vec<usize>),
}

fn classify_instruction(inst: &Instruction) -> Option<GateClass> {
    match inst {
        Instruction::Gate { gate, targets } => match gate {
            Gate::Id => Some(GateClass::Identity),
            Gate::X => Some(GateClass::Clifford(ElemClifford::X(targets[0]))),
            Gate::Y => Some(GateClass::Clifford(ElemClifford::Y(targets[0]))),
            Gate::Z => Some(GateClass::Clifford(ElemClifford::Z(targets[0]))),
            Gate::H => Some(GateClass::Clifford(ElemClifford::H(targets[0]))),
            Gate::S => Some(GateClass::Clifford(ElemClifford::S(targets[0]))),
            Gate::Sdg => Some(GateClass::Clifford(ElemClifford::Sdg(targets[0]))),
            Gate::SX => Some(GateClass::Clifford(ElemClifford::SX(targets[0]))),
            Gate::SXdg => Some(GateClass::Clifford(ElemClifford::SXdg(targets[0]))),
            Gate::Cx => Some(GateClass::Clifford(ElemClifford::Cx(
                targets[0], targets[1],
            ))),
            Gate::Cz => Some(GateClass::Clifford(ElemClifford::Cz(
                targets[0], targets[1],
            ))),
            Gate::Swap => Some(GateClass::Clifford(ElemClifford::Swap(
                targets[0], targets[1],
            ))),
            Gate::Rx(t) => Some(GateClass::PauliRotation(
                SignedPauli::single(targets[0], PauliAxis::X),
                *t,
            )),
            Gate::Ry(t) => Some(GateClass::PauliRotation(
                SignedPauli::single(targets[0], PauliAxis::Y),
                *t,
            )),
            Gate::Rz(t) | Gate::P(t) => Some(GateClass::PauliRotation(
                SignedPauli::single(targets[0], PauliAxis::Z),
                *t,
            )),
            Gate::T => Some(GateClass::PauliRotation(
                SignedPauli::single(targets[0], PauliAxis::Z),
                std::f64::consts::FRAC_PI_4,
            )),
            Gate::Tdg => Some(GateClass::PauliRotation(
                SignedPauli::single(targets[0], PauliAxis::Z),
                -std::f64::consts::FRAC_PI_4,
            )),
            Gate::Rzz(t) => {
                let mut p = SignedPauli::identity();
                p.z.set(targets[0]);
                p.z.set(targets[1]);
                Some(GateClass::PauliRotation(p, *t))
            }
            Gate::PauliRot(d) => {
                let mut p = SignedPauli::identity();
                for (&q, &ax) in targets.iter().zip(d.axes()) {
                    match ax {
                        PauliAxis::X => p.x.set(q),
                        PauliAxis::Z => p.z.set(q),
                        PauliAxis::Y => {
                            p.x.set(q);
                            p.z.set(q);
                        }
                    }
                }
                Some(GateClass::PauliRotation(p, d.theta()))
            }
            Gate::BatchRzz(d) => {
                let terms = d
                    .edges()
                    .iter()
                    .map(|&(a, b, t)| {
                        let mut p = SignedPauli::identity();
                        p.z.set(a);
                        p.z.set(b);
                        (p, t)
                    })
                    .collect();
                Some(GateClass::BatchRzz(terms))
            }
            Gate::MultiPauliRot(d) => {
                let terms = d
                    .rotations()
                    .iter()
                    .map(|&(xm, zm, t)| {
                        (
                            SignedPauli {
                                x: Bits128([xm as u64, 0]),
                                z: Bits128([zm as u64, 0]),
                                neg: false,
                            },
                            t,
                        )
                    })
                    .collect();
                Some(GateClass::MultiPauliRot(terms))
            }
            Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Unitary(_)
            | Gate::BatchPhase(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. } => {
                if matches!(gate, Gate::QftBlock { .. }) {
                    None
                } else {
                    Some(GateClass::NonPauli(targets.to_vec()))
                }
            }
        },
        Instruction::Barrier { .. } => Some(GateClass::Identity),
        Instruction::Measure { .. }
        | Instruction::Reset { .. }
        | Instruction::Conditional { .. }
        | Instruction::Region(_)
        | Instruction::Save { .. } => None,
    }
}

fn estimate_circuit_cost(c: &Circuit, is_dm: bool) -> f64 {
    let n = c.num_qubits.max(1) as f64;
    let inv_n = 1.0 / n;
    let mut sweeps = 0.0f64;
    for inst in &c.instructions {
        let Instruction::Gate { gate, targets } = inst else {
            continue;
        };
        let u = match gate {
            Gate::Id => 0.0,
            Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::H
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Fused(_) => 1.5 * inv_n,
            Gate::Rzz(_) => 1.0 * inv_n,
            Gate::Cx | Gate::Cz | Gate::Swap | Gate::Fused2q(_) | Gate::Cu(_) => 2.5 * inv_n,
            Gate::PauliRot(_) => {
                let w = targets.len();
                if w <= 1 {
                    1.5 * inv_n
                } else if w == 2 {
                    3.0 * inv_n
                } else {
                    1.6
                }
            }
            Gate::Mcu(_)
            | Gate::Unitary(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::MultiPauliRot(_)
            | Gate::QftBlock { .. } => 1.0,
        };
        sweeps += u;
    }
    let state_scale = if is_dm {
        4.0f64.powi(c.num_qubits as i32)
    } else {
        2.0f64.powi(c.num_qubits as i32)
    };
    sweeps.max(1.0) * state_scale
}

fn signed_pauli_to_terms(p: SignedPauli, n: usize, remap: &[Option<usize>]) -> Vec<PauliTerm> {
    let mut terms = Vec::new();
    for (q, slot) in remap.iter().enumerate().take(n) {
        if let Some(new_q) = *slot
            && let Some(ax) = p.axis_at(q)
        {
            terms.push(PauliTerm::new(new_q, ax));
        }
    }
    terms
}

fn build_tapering_clifford(
    syms: &[SignedPauli],
    pivots: &[usize],
) -> (Vec<ElemClifford>, Vec<(usize, PauliAxis, bool)>) {
    let mut v_ops: Vec<ElemClifford> = Vec::new();
    let mut targets = Vec::with_capacity(syms.len());

    for (&s, &qa) in syms.iter().zip(pivots) {
        let ax_qa = s.axis_at(qa).expect("pivot must lie in symmetry support");
        let is_all_x = s.z.is_zero();
        let is_all_z = s.x.is_zero();

        if is_all_z {
            let mut rem = s.z;
            rem.clear(qa);
            while let Some(j) = rem.lowest_bit() {
                rem.clear(j);
                v_ops.push(ElemClifford::Cx(j, qa));
            }
            targets.push((qa, PauliAxis::Z));
        } else if is_all_x {
            let mut rem = s.x;
            rem.clear(qa);
            while let Some(j) = rem.lowest_bit() {
                rem.clear(j);
                v_ops.push(ElemClifford::Cx(qa, j));
            }
            targets.push((qa, PauliAxis::X));
        } else {
            match ax_qa {
                PauliAxis::Z => {}
                PauliAxis::X => v_ops.push(ElemClifford::H(qa)),
                PauliAxis::Y => v_ops.push(ElemClifford::SX(qa)),
            }
            let mut rem = s.support();
            rem.clear(qa);
            while let Some(j) = rem.lowest_bit() {
                rem.clear(j);
                match s.axis_at(j).expect("support bit has axis") {
                    PauliAxis::Z => v_ops.push(ElemClifford::Cx(j, qa)),
                    PauliAxis::X => {
                        v_ops.push(ElemClifford::H(j));
                        v_ops.push(ElemClifford::Cx(j, qa));
                        v_ops.push(ElemClifford::H(j));
                    }
                    PauliAxis::Y => {
                        v_ops.push(ElemClifford::SX(j));
                        v_ops.push(ElemClifford::Cx(j, qa));
                        v_ops.push(ElemClifford::SXdg(j));
                    }
                }
            }
            targets.push((qa, PauliAxis::Z));
        }
    }

    let mut final_info = Vec::with_capacity(syms.len());
    for (&s, &(qa, expected_ax)) in syms.iter().zip(&targets) {
        let conj = conj_by_clifford_fwd(&v_ops, s);
        debug_assert_eq!(conj.weight(), 1);
        debug_assert_eq!(conj.axis_at(qa), Some(expected_ax));
        final_info.push((qa, expected_ax, conj.neg));
    }
    (v_ops, final_info)
}

fn optimize_basis_and_pivots(
    mut basis_u: Vec<Bits128>,
    pre_stabs: &[SignedPauli],
    body_gens: &[SignedPauli],
    n: usize,
) -> (Vec<SignedPauli>, Vec<usize>) {
    let r = basis_u.len();
    if r == 0 {
        return (Vec::new(), Vec::new());
    }

    let build_sym = |u: Bits128| -> SignedPauli {
        let mut s = SignedPauli::identity();
        let mut rem = u;
        while let Some(q) = rem.lowest_bit() {
            rem.clear(q);
            s = mul_commuting_hermitian(s, pre_stabs[q]);
        }
        s
    };

    let mut syms: Vec<SignedPauli> = basis_u.iter().map(|&u| build_sym(u)).collect();
    for _ in 0..4 {
        let mut improved = false;
        for a in 0..r {
            for b in 0..r {
                if a == b {
                    continue;
                }
                let cand = mul_commuting_hermitian(syms[a], syms[b]);
                if cand.weight() < syms[a].weight() {
                    let ub = basis_u[b];
                    basis_u[a].xor_assign(ub);
                    syms[a] = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    let mut hits_x = vec![0usize; n];
    let mut hits_y = vec![0usize; n];
    let mut hits_z = vec![0usize; n];
    for g in body_gens {
        let mut rem = g.support();
        while let Some(q) = rem.lowest_bit() {
            rem.clear(q);
            match g.axis_at(q) {
                Some(PauliAxis::X) => hits_x[q] += 1,
                Some(PauliAxis::Y) => hits_y[q] += 1,
                Some(PauliAxis::Z) => hits_z[q] += 1,
                None => {}
            }
        }
    }
    let expand_cost = |q: usize, sym_ax: PauliAxis, sym_w: u32| -> usize {
        let expand_hits = match sym_ax {
            PauliAxis::Z => hits_z[q] + hits_y[q],
            PauliAxis::X => hits_x[q] + hits_y[q],
            PauliAxis::Y => hits_x[q] + hits_z[q] + hits_y[q],
        };
        expand_hits * (sym_w.saturating_sub(1) as usize)
    };

    let mut order: Vec<usize> = (0..r).collect();
    order.sort_by_key(|&a| syms[a].weight());

    let mut pivots = vec![0usize; r];
    let mut chosen = Bits128::ZERO;
    for &a in &order {
        let s = syms[a];
        let w = s.weight();
        let mut best_q = None;
        let mut best_score = usize::MAX;
        let mut rem = s.support();
        while let Some(q) = rem.lowest_bit() {
            rem.clear(q);
            if chosen.get(q) {
                continue;
            }
            let ax = s.axis_at(q).expect("support bit has axis");
            let score = expand_cost(q, ax, w);
            if score < best_score {
                best_score = score;
                best_q = Some(q);
            }
        }
        let qa = best_q.expect("independent symmetry must have an unchosen support qubit");
        pivots[a] = qa;
        chosen.set(qa);

        for b in 0..r {
            if b != a && syms[b].support().get(qa) && syms[b].axis_at(qa) == syms[a].axis_at(qa) {
                let ua = basis_u[a];
                basis_u[b].xor_assign(ua);
                syms[b] = build_sym(basis_u[b]);
            }
        }
    }

    (syms, pivots)
}

/// Options governing automatic Z_2 tapering eligibility and cost guarding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TaperOptions {
    pub(crate) min_qubits: usize,
    pub(crate) is_density_matrix: bool,
    pub(crate) cap_qubits: usize,
}

impl TaperOptions {
    pub(crate) fn for_statevector(cap_qubits: usize) -> Self {
        Self {
            min_qubits: MIN_TAPER_SV_QUBITS,
            is_density_matrix: false,
            cap_qubits,
        }
    }

    pub(crate) fn for_density_matrix(cap_qubits: usize) -> Self {
        Self {
            min_qubits: MIN_TAPER_DM_QUBITS,
            is_density_matrix: true,
            cap_qubits,
        }
    }
}

/// Projected single Pauli observable after tapering.
pub(crate) enum TaperedTerm {
    /// Observable anticommutes with a conserved symmetry, so its expectation is 0.
    Zero,
    /// Observable reduces to a scalar sign (+1.0 or -1.0) on the tapered subspace.
    Identity(f64),
    /// Observable maps to `sign * terms` on the tapered qubit register.
    Projected { sign: f64, terms: Vec<PauliTerm> },
}

/// Tapered circuit together with the Clifford projection needed to map observables.
#[derive(Clone)]
pub(crate) struct TaperedCircuit {
    orig_qubits: usize,
    pub(crate) circuit: Circuit,
    syms: Vec<SignedPauli>,
    v_ops: Vec<ElemClifford>,
    target_info: Vec<(usize, PauliAxis, bool)>,
    eigen_neg: Vec<bool>,
    remap: Vec<Option<usize>>,
    running_frame: Vec<ElemClifford>,
}

impl TaperedCircuit {
    /// Project a single Pauli product onto the tapered register.
    pub(crate) fn taper_pauli_term(&self, factors: &[PauliTerm]) -> TaperedTerm {
        if factors.is_empty() {
            return TaperedTerm::Identity(1.0);
        }
        let p = SignedPauli::from_terms(factors);
        let eff_p = if self.running_frame.is_empty() {
            p
        } else {
            conj_by_clifford_dag(&self.running_frame, p)
        };
        if !self.syms.iter().all(|&s| eff_p.commutes_with(s)) {
            return TaperedTerm::Zero;
        }
        let (flip, terms) = self.project_post_frame(eff_p);
        let sign = if flip { -1.0 } else { 1.0 };
        if terms.is_empty() {
            TaperedTerm::Identity(sign)
        } else {
            TaperedTerm::Projected { sign, terms }
        }
    }

    /// Project a weighted Pauli observable onto the tapered register, dropping
    /// anticommuting terms whose exact expectation is zero.
    pub(crate) fn taper_observable(&self, obs: &PauliObservable) -> PauliObservable {
        let mut out = PauliObservable::new();
        for (coeff, factors) in obs.terms() {
            match self.taper_pauli_term(factors) {
                TaperedTerm::Zero => {}
                TaperedTerm::Identity(sign) => {
                    let _ = out.add_term(sign * (*coeff), Vec::new());
                }
                TaperedTerm::Projected { sign, terms } => {
                    let _ = out.add_term(sign * (*coeff), terms);
                }
            }
        }
        out
    }

    /// Project weighted Hamiltonian terms (as raw `(coeff, factors)` slices) for adjoint
    /// gradients.
    pub(crate) fn taper_weighted_terms(
        &self,
        terms: &[(f64, Vec<PauliTerm>)],
    ) -> Vec<(f64, Vec<PauliTerm>)> {
        let mut out = Vec::with_capacity(terms.len());
        for (coeff, factors) in terms {
            match self.taper_pauli_term(factors) {
                TaperedTerm::Zero => {}
                TaperedTerm::Identity(sign) => out.push((sign * (*coeff), Vec::new())),
                TaperedTerm::Projected { sign, terms } => out.push((sign * (*coeff), terms)),
            }
        }
        out
    }

    fn project_post_frame(&self, p: SignedPauli) -> (bool, Vec<PauliTerm>) {
        let mut vp = conj_by_clifford_fwd(&self.v_ops, p);
        for &(qa, ax, _) in &self.target_info {
            if let Some(pa) = vp.axis_at(qa) {
                debug_assert_eq!(pa, ax);
                if self.eigen_neg[qa] {
                    vp.neg = !vp.neg;
                }
                vp.x.clear(qa);
                vp.z.clear(qa);
            }
        }
        (
            vp.neg,
            signed_pauli_to_terms(vp, self.orig_qubits, &self.remap),
        )
    }
}

/// Attempt automatic Z_2 qubit tapering on `circuit` (and optional `params`).
///
/// When `extra_commuting_obs` is provided (for `observable_variance` or exact per-group
/// variances), every discovered symmetry is additionally constrained to commute with all
/// supplied Pauli terms so `V H^2 V^dag == (V H V^dag)^2`.
pub(crate) fn taper_circuit(
    circuit: &Circuit,
    params: Option<&Parameters>,
    extra_commuting_obs: Option<&[Vec<PauliTerm>]>,
    opts: TaperOptions,
) -> Option<(TaperedCircuit, Option<Parameters>)> {
    let n = circuit.num_qubits;
    if n < opts.min_qubits || n > MAX_TAPER_QUBITS {
        return None;
    }
    if !circuit.has_entangling_gates() || circuit.is_clifford_only() {
        return None;
    }

    // Peel leading single-qubit Clifford prefix so C_pre |0^n> stabilizers are weight 1.
    let mut pre_ops: Vec<ElemClifford> = Vec::new();
    let mut body_start = 0usize;
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        match classify_instruction(inst) {
            Some(GateClass::Identity) => body_start = idx + 1,
            Some(GateClass::Clifford(op)) => {
                pre_ops.push(op);
                body_start = idx + 1;
            }
            _ => break,
        }
    }

    let mut pre_stabs: Vec<SignedPauli> = (0..n)
        .map(|q| conj_by_clifford_fwd(&pre_ops, SignedPauli::single(q, PauliAxis::Z)))
        .collect();
    if !pre_stabs.iter().all(|s| s.weight() == 1) {
        pre_ops.clear();
        body_start = 0;
        pre_stabs = (0..n)
            .map(|q| SignedPauli::single(q, PauliAxis::Z))
            .collect();
    }

    let mut gf2 = OnlineGf2::new(n);
    let mut interior_frame: Vec<ElemClifford> = Vec::new();
    let mut body_gens: Vec<SignedPauli> = Vec::new();

    let constraint_row = |p: SignedPauli| -> Bits128 {
        if pre_ops.is_empty() {
            p.x
        } else {
            conj_by_clifford_dag(&pre_ops, p).x
        }
    };

    for inst in &circuit.instructions[body_start..] {
        let cls = classify_instruction(inst)?;
        match cls {
            GateClass::Identity => {}
            GateClass::Clifford(op) => interior_frame.push(op),
            GateClass::PauliRotation(p, _) => {
                let eff_p = if interior_frame.is_empty() {
                    p
                } else {
                    conj_by_clifford_dag(&interior_frame, p)
                };
                if gf2.insert(constraint_row(eff_p)) {
                    return None;
                }
                body_gens.push(eff_p);
            }
            GateClass::MultiPauliRot(terms) | GateClass::BatchRzz(terms) => {
                for (p, _) in terms {
                    let eff_p = if interior_frame.is_empty() {
                        p
                    } else {
                        conj_by_clifford_dag(&interior_frame, p)
                    };
                    if gf2.insert(constraint_row(eff_p)) {
                        return None;
                    }
                    body_gens.push(eff_p);
                }
            }
            GateClass::NonPauli(targets) => {
                for q in targets {
                    let eff_x = if interior_frame.is_empty() {
                        SignedPauli::single(q, PauliAxis::X)
                    } else {
                        conj_by_clifford_dag(&interior_frame, SignedPauli::single(q, PauliAxis::X))
                    };
                    if gf2.insert(constraint_row(eff_x)) {
                        return None;
                    }
                    let eff_z = if interior_frame.is_empty() {
                        SignedPauli::single(q, PauliAxis::Z)
                    } else {
                        conj_by_clifford_dag(&interior_frame, SignedPauli::single(q, PauliAxis::Z))
                    };
                    if gf2.insert(constraint_row(eff_z)) {
                        return None;
                    }
                }
            }
        }
    }

    if let Some(obs_terms) = extra_commuting_obs {
        for factors in obs_terms {
            if factors.is_empty() {
                continue;
            }
            let p = SignedPauli::from_terms(factors);
            let eff_p = if interior_frame.is_empty() {
                p
            } else {
                conj_by_clifford_dag(&interior_frame, p)
            };
            if gf2.insert(constraint_row(eff_p)) {
                return None;
            }
        }
    }

    let basis_u = gf2.nullspace();
    if basis_u.is_empty() {
        return None;
    }

    let (mut syms, mut pivots) = optimize_basis_and_pivots(basis_u, &pre_stabs, &body_gens, n);
    let orig_cost = estimate_circuit_cost(circuit, opts.is_density_matrix);

    let build_candidate =
        |syms: &[SignedPauli], pivots: &[usize]| -> Option<(TaperedCircuit, Option<Parameters>)> {
            let r = syms.len();
            let new_n = n - r;
            if new_n == 0 {
                return None;
            }
            let mut is_tapered = vec![false; n];
            for &q in pivots {
                is_tapered[q] = true;
            }
            let mut remap = vec![None; n];
            let mut next_q = 0usize;
            for q in 0..n {
                if !is_tapered[q] {
                    remap[q] = Some(next_q);
                    next_q += 1;
                }
            }

            let (v_ops, target_info) = build_tapering_clifford(syms, pivots);
            let mut eigen_neg = vec![false; n];
            for &(qa, _, v_neg) in &target_info {
                eigen_neg[qa] = v_neg;
            }

            let mut out_circ = Circuit::new(new_n, 0);
            for &op in &pre_ops {
                match op {
                    ElemClifford::X(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::X, &[nq]);
                        }
                    }
                    ElemClifford::Y(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::Y, &[nq]);
                        }
                    }
                    ElemClifford::Z(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::Z, &[nq]);
                        }
                    }
                    ElemClifford::H(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::H, &[nq]);
                        }
                    }
                    ElemClifford::S(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::S, &[nq]);
                        }
                    }
                    ElemClifford::Sdg(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::Sdg, &[nq]);
                        }
                    }
                    ElemClifford::SX(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::SX, &[nq]);
                        }
                    }
                    ElemClifford::SXdg(q) => {
                        if let Some(nq) = remap[q] {
                            out_circ.add_gate(Gate::SXdg, &[nq]);
                        }
                    }
                    ElemClifford::Cx(_, _) | ElemClifford::Cz(_, _) | ElemClifford::Swap(_, _) => {
                        return None;
                    }
                }
            }

            let mut old_to_param: Vec<Option<(usize, f64, f64)>> =
                vec![None; circuit.instructions.len()];
            if let Some(prms) = params {
                for link in prms.links() {
                    old_to_param[link.instruction] = Some((link.slot, link.scale, link.offset));
                }
            }
            let mut new_params = params.map(|prms| Parameters::new(prms.num_slots()));

            let project_pauli = |p: SignedPauli| -> (bool, Vec<PauliTerm>) {
                let mut vp = conj_by_clifford_fwd(&v_ops, p);
                for &(qa, ax, _) in &target_info {
                    if let Some(pa) = vp.axis_at(qa) {
                        debug_assert_eq!(pa, ax);
                        if eigen_neg[qa] {
                            vp.neg = !vp.neg;
                        }
                        vp.x.clear(qa);
                        vp.z.clear(qa);
                    }
                }
                (vp.neg, signed_pauli_to_terms(vp, n, &remap))
            };

            let mut running_frame: Vec<ElemClifford> = Vec::new();
            for (inst_idx, inst) in circuit.instructions[body_start..].iter().enumerate() {
                let orig_idx = body_start + inst_idx;
                match classify_instruction(inst)? {
                    GateClass::Identity => {}
                    GateClass::Clifford(op) => running_frame.push(op),
                    GateClass::PauliRotation(p, theta) => {
                        let eff_p = if running_frame.is_empty() {
                            p
                        } else {
                            conj_by_clifford_dag(&running_frame, p)
                        };
                        let (flip, terms) = project_pauli(eff_p);
                        if !terms.is_empty() {
                            let sign = if flip { -1.0 } else { 1.0 };
                            let new_inst_idx = out_circ.instructions.len();
                            out_circ.add_pauli_rotation(sign * theta, &terms);
                            if let (Some(np), Some((slot, scale, offset))) =
                                (&mut new_params, old_to_param[orig_idx])
                            {
                                np.link_affine(new_inst_idx, slot, sign * scale, sign * offset);
                            }
                        }
                    }
                    GateClass::MultiPauliRot(rots) | GateClass::BatchRzz(rots) => {
                        if old_to_param[orig_idx].is_some() {
                            return None;
                        }
                        for (p, theta) in rots {
                            let eff_p = if running_frame.is_empty() {
                                p
                            } else {
                                conj_by_clifford_dag(&running_frame, p)
                            };
                            let (flip, terms) = project_pauli(eff_p);
                            if !terms.is_empty() {
                                let sign = if flip { -1.0 } else { 1.0 };
                                out_circ.add_pauli_rotation(sign * theta, &terms);
                            }
                        }
                    }
                    GateClass::NonPauli(targets) => {
                        if !running_frame.is_empty() || old_to_param[orig_idx].is_some() {
                            return None;
                        }
                        let Instruction::Gate { gate, .. } = inst else {
                            return None;
                        };
                        let new_tgts: Vec<usize> = targets
                            .iter()
                            .map(|&q| remap[q])
                            .collect::<Option<Vec<_>>>()?;
                        out_circ.add_gate(gate.clone(), &new_tgts);
                    }
                }
            }

            Some((
                TaperedCircuit {
                    orig_qubits: n,
                    circuit: out_circ,
                    syms: syms.to_vec(),
                    v_ops,
                    target_info,
                    eigen_neg,
                    remap,
                    running_frame,
                },
                new_params,
            ))
        };

    loop {
        if syms.is_empty() {
            return None;
        }
        let (cand, cand_params) = build_candidate(&syms, &pivots)?;
        let tap_cost = estimate_circuit_cost(&cand.circuit, opts.is_density_matrix);
        let unlocks_cap = n > opts.cap_qubits && cand.circuit.num_qubits <= opts.cap_qubits;
        if unlocks_cap || tap_cost < 0.78 * orig_cost {
            return Some((cand, cand_params));
        }
        let worst = (0..syms.len())
            .max_by_key(|&a| syms[a].weight())
            .expect("non-empty symmetries");
        syms.remove(worst);
        pivots.remove(worst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CircuitBuilder;
    use crate::gates::{adjoint_4x4, kron_2x2, mat_mul_4x4};
    use crate::sim::gradient::run_expectation_gradient;
    use crate::test_support::{assert_mat_close, pauli_matrix};
    use crate::{BackendKind, Limits, simulate};

    fn z2_gauge_fixture(n: usize, r_sym: usize) -> (Circuit, Parameters, PauliObservable) {
        let block = n / r_sym;
        let mut b = CircuitBuilder::new(n);
        for s in 0..r_sym {
            if s % 2 == 1 {
                b.x(s * block);
            }
        }
        let mut slot = 0usize;
        for l in 0..2 {
            let base_ang = 0.17 + 0.09 * (l as f64);
            for q in 0..n {
                b.rz(base_ang * ((q % 5) as f64 + 1.0), q).param(slot);
                slot += 1;
            }
            for s in 0..r_sym {
                let base = s * block;
                for k in 0..(block - 1) {
                    b.pauli_rotation(
                        0.23 * ((k + s + 1) as f64),
                        &[PauliTerm::x(base + k), PauliTerm::x(base + k + 1)],
                    )
                    .param(slot);
                    slot += 1;
                }
            }
            for s in 0..r_sym {
                let b0 = s * block;
                let b1 = ((s + 1) % r_sym) * block;
                b.pauli_rotation(
                    -0.19 * ((s + 1) as f64),
                    &[
                        PauliTerm::x(b0),
                        PauliTerm::x(b0 + 1),
                        PauliTerm::x(b1),
                        PauliTerm::x(b1 + 1),
                    ],
                )
                .param(slot);
                slot += 1;
            }
        }
        let (circ, params) = b.build_parametric();
        let mut obs = PauliObservable::new();
        for q in 0..n {
            let _ = obs.add_term(0.11 * ((q as f64) - 3.5), vec![PauliTerm::z(q)]);
        }
        for s in 0..r_sym {
            let base = s * block;
            let _ = obs.add_term(0.31, vec![PauliTerm::x(base), PauliTerm::x(base + 1)]);
        }
        let _ = obs.add_term(0.45, vec![PauliTerm::x(0)]);
        (circ, params, obs)
    }

    #[test]
    fn clifford_conjugation_matches_matrices() {
        let dense = |p: SignedPauli| {
            let [hi, lo] = [0, 1].map(|q| pauli_matrix(p.x.get(q), p.z.get(q)));
            let sign = if p.neg { -1.0 } else { 1.0 };
            kron_2x2(&hi, &lo).map(|row| row.map(|v| v * sign))
        };
        let cases = [
            (ElemClifford::X(0), Gate::X),
            (ElemClifford::Y(0), Gate::Y),
            (ElemClifford::Z(0), Gate::Z),
            (ElemClifford::H(0), Gate::H),
            (ElemClifford::S(0), Gate::S),
            (ElemClifford::Sdg(0), Gate::Sdg),
            (ElemClifford::SX(0), Gate::SX),
            (ElemClifford::SXdg(0), Gate::SXdg),
            (ElemClifford::Cx(0, 1), Gate::Cx),
            (ElemClifford::Cz(0, 1), Gate::Cz),
            (ElemClifford::Swap(0, 1), Gate::Swap),
        ];
        for (op, gate) in cases {
            let u = match gate.num_qubits() {
                1 => kron_2x2(&gate.matrix_2x2(), &Gate::Id.matrix_2x2()),
                _ => gate.matrix_4x4(),
            };
            for (l, r, inverse) in [(u, adjoint_4x4(&u), false), (adjoint_4x4(&u), u, true)] {
                for bits in 0..16u64 {
                    let mut p = SignedPauli::identity();
                    (p.x, p.z) = (Bits128([bits & 3, 0]), Bits128([bits >> 2, 0]));
                    let want = mat_mul_4x4(&mat_mul_4x4(&l, &dense(p)), &r);
                    op.apply_conj(&mut p, inverse);
                    assert_mat_close(&dense(p), &want, 1e-14);
                }
            }
        }
    }

    #[test]
    fn z2_gauge_taper_matches_statevector_and_gradient() {
        let (circ, params, obs) = z2_gauge_fixture(12, 3);
        let opts = TaperOptions {
            min_qubits: 4,
            is_density_matrix: false,
            cap_qubits: 28,
        };
        let (tapered, t_params) = taper_circuit(&circ, Some(&params), None, opts).unwrap();
        assert_eq!(tapered.circuit.num_qubits, 9);
        let t_obs = tapered.taper_observable(&obs);

        let ref_val = simulate(&circ)
            .backend(BackendKind::Statevector)
            .seed(42)
            .observable_expectation(&obs)
            .unwrap()
            .mean;
        let tap_val = simulate(&tapered.circuit)
            .backend(BackendKind::Statevector)
            .seed(42)
            .observable_expectation(&t_obs)
            .unwrap()
            .mean;
        assert!((ref_val - tap_val).abs() < 1e-13);

        let ref_grad = run_expectation_gradient(&circ, &obs, &params, 42).unwrap();
        let tap_grad =
            run_expectation_gradient(&tapered.circuit, &t_obs, t_params.as_ref().unwrap(), 42)
                .unwrap();
        assert!((ref_grad.value - tap_grad.value).abs() < 1e-13);
        for (a, b) in ref_grad.gradient.iter().zip(&tap_grad.gradient) {
            assert!((a - b).abs() < 1e-13);
        }
    }

    #[test]
    fn variance_tapering_constrains_anticommuting_terms() {
        let (circ, _, obs) = z2_gauge_fixture(12, 3);
        let opts = TaperOptions {
            min_qubits: 4,
            is_density_matrix: false,
            cap_qubits: 28,
        };
        let obs_vecs: Vec<Vec<PauliTerm>> = obs.terms().iter().map(|(_, f)| f.clone()).collect();
        // obs has X(0), which breaks star 0's symmetry for H^2; sectors 1 and 2 remain!
        let (tapered, _) = taper_circuit(&circ, None, Some(&obs_vecs), opts).unwrap();
        assert_eq!(tapered.circuit.num_qubits, 10);
        let t_obs = tapered.taper_observable(&obs);

        let ref_var = simulate(&circ)
            .backend(BackendKind::Statevector)
            .seed(42)
            .observable_variance(&obs)
            .unwrap();
        let tap_var = simulate(&tapered.circuit)
            .backend(BackendKind::Statevector)
            .seed(42)
            .observable_variance(&t_obs)
            .unwrap();
        assert!((ref_var.mean - tap_var.mean).abs() < 1e-13);
        assert!((ref_var.variance - tap_var.variance).abs() < 1e-13);
    }

    #[test]
    fn adversarial_all_hub_fillin_is_aborted_by_cost_guard() {
        let n = 14;
        let mut b = CircuitBuilder::new(n);
        for q in 0..n {
            b.h(q);
        }
        for _ in 0..20 {
            for q in 0..(n - 1) {
                b.rzz(0.21, q, q + 1);
            }
            for q in 0..n {
                b.rx(0.17, q);
            }
        }
        let circ = b.build();
        let opts = TaperOptions {
            min_qubits: 4,
            is_density_matrix: false,
            cap_qubits: 28,
        };
        assert!(taper_circuit(&circ, None, None, opts).is_none());
    }

    #[test]
    fn non_entangling_and_unsymmetric_circuits_abort() {
        let mut b = CircuitBuilder::new(14);
        b.ry(0.2, 0);
        assert!(taper_circuit(&b.build(), None, None, TaperOptions::for_statevector(2)).is_none());

        let mut b2 = CircuitBuilder::new(12);
        for q in 0..12 {
            b2.rx(0.3, q);
            b2.ry(0.2, q);
            b2.rz(0.4, q);
        }
        for q in 0..11 {
            b2.cx(q, q + 1);
        }
        let opts = TaperOptions {
            min_qubits: 4,
            is_density_matrix: false,
            cap_qubits: 28,
        };
        assert!(taper_circuit(&b2.build(), None, None, opts).is_none());
    }

    #[test]
    fn density_matrix_tapering_lifts_past_cap() {
        let (circ, _, obs) = z2_gauge_fixture(12, 3);
        let dm_lim = Limits::new().max_density_matrix_qubits(9);
        let ref_val = simulate(&circ)
            .backend(BackendKind::Statevector)
            .seed(42)
            .observable_expectation(&obs)
            .unwrap()
            .mean;
        let tap_dm = simulate(&circ)
            .backend(BackendKind::DensityMatrix)
            .limits(dm_lim)
            .seed(42)
            .observable_expectation(&obs)
            .unwrap();
        assert!((ref_val - tap_dm.mean).abs() < 1e-13);
    }
}
