//! Multi-symmetry prefix scanner and planner for `U(1)^k` (`k <= 4`) and `Z_2`
//! (`Z`-frame and Hadamard `H`-frame) block-sparse parallel TEBD.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;

use super::detect::{U1Gate2q, U1Layer, U1Plan};
use crate::backend::mps::gates::pauli_rot_2q_matrix;
use crate::backend::mps::linalg::swap_gate_qubits;
use crate::backend::mps::{ONE, ZERO};
use crate::circuit::Instruction;
use crate::gates::{Gate, cu_matrix_4x4, mat_mul_2x2, mat_mul_4x4};
use crate::pauli::PauliAxis;

/// Maximum off-block entry magnitude admitted for a symmetry-conserving gate.
const SYM_TOL: f64 = 1e-14;
const SYM_TOL_SQ: f64 = SYM_TOL * SYM_TOL;

/// Minimum chain width routed to the symmetry block-sparse path.
const MIN_SYM_QUBITS: usize = 4;

/// Minimum number of two-qubit gates in the conserving prefix to justify block-sparse setup.
const MIN_SYM_2Q_GATES: usize = 2;

/// Maximum number of conserved `U(1)` components kept in the inline 8-byte charge key.
const MAX_U1_COMPONENTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum U1GateKind {
    Diagonal,
    PhasedSwap,
    Exchange,
}

/// `U(1)`-conserving adjacent two-qubit gate classified for multi-component wire tracking.
#[derive(Clone, Copy, Debug)]
pub(super) struct U1MultiGate2q {
    pub(super) g00: Complex64,
    pub(super) g11: Complex64,
    pub(super) g_mid: [[Complex64; 2]; 2],
    pub(super) kind: U1GateKind,
}

impl U1MultiGate2q {
    #[inline(always)]
    fn swap() -> Self {
        Self {
            g00: ONE,
            g11: ONE,
            g_mid: [[ZERO, ONE], [ONE, ZERO]],
            kind: U1GateKind::PhasedSwap,
        }
    }

    #[inline(always)]
    fn swap_qubits(self) -> Self {
        Self {
            g00: self.g00,
            g11: self.g11,
            g_mid: [
                [self.g_mid[1][1], self.g_mid[1][0]],
                [self.g_mid[0][1], self.g_mid[0][0]],
            ],
            kind: self.kind,
        }
    }

    #[inline(always)]
    fn absorb_right_diag(&mut self, dl: [Complex64; 2], dr: [Complex64; 2]) {
        self.g00 *= dl[0] * dr[0];
        self.g11 *= dl[1] * dr[1];
        let d01 = dl[0] * dr[1];
        let d10 = dl[1] * dr[0];
        self.g_mid[0][0] *= d01;
        self.g_mid[0][1] *= d10;
        self.g_mid[1][0] *= d01;
        self.g_mid[1][1] *= d10;
    }

    #[inline(always)]
    fn into_single(self) -> U1Gate2q {
        U1Gate2q {
            g00: self.g00,
            g11: self.g11,
            g_mid: self.g_mid,
            is_diagonal: self.kind == U1GateKind::Diagonal,
        }
    }
}

/// `Z_2`-conserving adjacent two-qubit gate split into even `{|00>, |11>}` and odd
/// `{|01>, |10>}` parity blocks.
#[derive(Clone, Copy, Debug)]
pub(super) struct Z2Gate2q {
    pub(super) g_even: [[Complex64; 2]; 2],
    pub(super) g_odd: [[Complex64; 2]; 2],
    pub(super) is_diagonal: bool,
}

impl Z2Gate2q {
    #[inline(always)]
    fn swap() -> Self {
        Self {
            g_even: [[ONE, ZERO], [ZERO, ONE]],
            g_odd: [[ZERO, ONE], [ONE, ZERO]],
            is_diagonal: false,
        }
    }

    #[inline(always)]
    fn swap_qubits(self) -> Self {
        Self {
            g_even: self.g_even,
            g_odd: [
                [self.g_odd[1][1], self.g_odd[1][0]],
                [self.g_odd[0][1], self.g_odd[0][0]],
            ],
            is_diagonal: self.is_diagonal,
        }
    }

    #[inline(always)]
    fn conjugate_x(self, x0: bool, x1: bool) -> Self {
        let rev = |m: [[Complex64; 2]; 2]| [[m[1][1], m[1][0]], [m[0][1], m[0][0]]];
        match (x0, x1) {
            (false, false) => self,
            (true, true) => Self {
                g_even: rev(self.g_even),
                g_odd: rev(self.g_odd),
                is_diagonal: self.is_diagonal,
            },
            (true, false) => Self {
                g_even: rev(self.g_odd),
                g_odd: rev(self.g_even),
                is_diagonal: self.is_diagonal,
            },
            (false, true) => Self {
                g_even: self.g_odd,
                g_odd: self.g_even,
                is_diagonal: self.is_diagonal,
            },
        }
    }

    #[inline(always)]
    fn absorb_right_diag(&mut self, dl: [Complex64; 2], dr: [Complex64; 2]) {
        let d00 = dl[0] * dr[0];
        let d01 = dl[0] * dr[1];
        let d10 = dl[1] * dr[0];
        let d11 = dl[1] * dr[1];
        self.g_even[0][0] *= d00;
        self.g_even[0][1] *= d11;
        self.g_even[1][0] *= d00;
        self.g_even[1][1] *= d11;
        self.g_odd[0][0] *= d01;
        self.g_odd[0][1] *= d10;
        self.g_odd[1][0] *= d01;
        self.g_odd[1][1] *= d10;
    }
}

/// Symmetry-specific layer stream and boundary transforms for multi-symmetry TEBD.
#[derive(Debug)]
pub(super) enum MultiLayers {
    U1Multi {
        #[allow(dead_code)]
        num_components: usize,
        init_bits: Vec<u8>,
        init_site_comp: Vec<u8>,
        layers: Vec<Vec<(usize, U1MultiGate2q)>>,
        post_diag: Vec<(usize, [Complex64; 2])>,
    },
    Z2 {
        #[allow(dead_code)]
        h_frame: bool,
        init_frame: Vec<[Complex64; 2]>,
        layers: Vec<Vec<(usize, Z2Gate2q)>>,
        post_1q: Vec<Option<[[Complex64; 2]; 2]>>,
    },
}

/// Planned `U(1)^k` (`k in 2..=4`) or `Z_2` conserving prefix ready for block-sparse TEBD.
#[derive(Debug)]
pub(super) struct MultiSymPlan {
    pub(super) consumed: usize,
    pub(super) global_phase: Complex64,
    pub(super) final_logical_to_site: Vec<usize>,
    pub(super) final_site_to_logical: Vec<usize>,
    pub(super) payload: MultiLayers,
}

/// Selected symmetry plan: single-`U(1)` delegates to the specialized `u16` engine.
#[derive(Debug)]
pub(super) enum SymPlan {
    U1Single(U1Plan),
    Multi(MultiSymPlan),
}

#[inline(always)]
fn c_finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

#[inline(always)]
fn mat2_finite(u: &[[Complex64; 2]; 2]) -> bool {
    c_finite(u[0][0]) && c_finite(u[0][1]) && c_finite(u[1][0]) && c_finite(u[1][1])
}

#[inline(always)]
fn mat4_finite(m: &[[Complex64; 4]; 4]) -> bool {
    for row in m {
        for &z in row {
            if !c_finite(z) {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
fn is_1q_diag(u: &[[Complex64; 2]; 2]) -> bool {
    mat2_finite(u) && u[0][1].norm_sqr() <= SYM_TOL_SQ && u[1][0].norm_sqr() <= SYM_TOL_SQ
}

#[inline(always)]
fn is_1q_antidiag(u: &[[Complex64; 2]; 2]) -> bool {
    mat2_finite(u) && u[0][0].norm_sqr() <= SYM_TOL_SQ && u[1][1].norm_sqr() <= SYM_TOL_SQ
}

#[inline(always)]
fn is_z_basis_vec(v: [Complex64; 2]) -> bool {
    v[0].norm_sqr() <= SYM_TOL_SQ || v[1].norm_sqr() <= SYM_TOL_SQ
}

#[inline(always)]
fn is_h_basis_vec(v: [Complex64; 2]) -> bool {
    let p = (v[0] + v[1]).norm_sqr();
    let m = (v[0] - v[1]).norm_sqr();
    p <= 2.0 * SYM_TOL_SQ || m <= 2.0 * SYM_TOL_SQ
}

#[inline(always)]
fn is_h_prep_1q(u: &[[Complex64; 2]; 2]) -> bool {
    mat2_finite(u) && is_h_basis_vec([u[0][0], u[1][0]])
}

#[inline(always)]
fn apply_2x2(u: &[[Complex64; 2]; 2], v: [Complex64; 2]) -> [Complex64; 2] {
    [
        u[0][0] * v[0] + u[0][1] * v[1],
        u[1][0] * v[0] + u[1][1] * v[1],
    ]
}

#[inline(always)]
fn apply_h_vec(v: [Complex64; 2]) -> [Complex64; 2] {
    [(v[0] + v[1]) * FRAC_1_SQRT_2, (v[0] - v[1]) * FRAC_1_SQRT_2]
}

/// Compute `H * u * H` for a 2x2 matrix.
#[inline(always)]
fn conjugate_2x2_h(u: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    let a = u[0][0] + u[0][1];
    let b = u[0][0] - u[0][1];
    let c = u[1][0] + u[1][1];
    let d = u[1][0] - u[1][1];
    [
        [(a + c) * 0.5, (b + d) * 0.5],
        [(a - c) * 0.5, (b - d) * 0.5],
    ]
}

#[inline(always)]
fn wht4(v: [Complex64; 4]) -> [Complex64; 4] {
    let a0 = v[0] + v[1];
    let a1 = v[0] - v[1];
    let a2 = v[2] + v[3];
    let a3 = v[2] - v[3];
    [a0 + a2, a1 + a3, a0 - a2, a1 - a3]
}

/// Compute `(H x H) * m * (H x H)` using two 4-point Walsh-Hadamard passes.
#[inline]
fn conjugate_4x4_hh(m: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut tmp = [[ZERO; 4]; 4];
    for (dst, &src) in tmp.iter_mut().zip(m) {
        *dst = wht4(src);
    }
    let mut out = [[ZERO; 4]; 4];
    for c in 0..4 {
        let col = wht4([tmp[0][c], tmp[1][c], tmp[2][c], tmp[3][c]]);
        for (row, &val) in out.iter_mut().zip(&col) {
            row[c] = val * 0.25;
        }
    }
    out
}

/// Right-multiply a 4x4 matrix by `H^{h0} x H^{h1}`.
#[inline]
fn right_mul_4x4_h(m: &[[Complex64; 4]; 4], h0: bool, h1: bool) -> [[Complex64; 4]; 4] {
    let mut out = [[ZERO; 4]; 4];
    match (h0, h1) {
        (false, false) => *m,
        (false, true) => {
            for (dst, src) in out.iter_mut().zip(m) {
                dst[0] = (src[0] + src[1]) * FRAC_1_SQRT_2;
                dst[1] = (src[0] - src[1]) * FRAC_1_SQRT_2;
                dst[2] = (src[2] + src[3]) * FRAC_1_SQRT_2;
                dst[3] = (src[2] - src[3]) * FRAC_1_SQRT_2;
            }
            out
        }
        (true, false) => {
            for (dst, src) in out.iter_mut().zip(m) {
                dst[0] = (src[0] + src[2]) * FRAC_1_SQRT_2;
                dst[2] = (src[0] - src[2]) * FRAC_1_SQRT_2;
                dst[1] = (src[1] + src[3]) * FRAC_1_SQRT_2;
                dst[3] = (src[1] - src[3]) * FRAC_1_SQRT_2;
            }
            out
        }
        (true, true) => {
            for (dst, &src) in out.iter_mut().zip(m) {
                let w = wht4(src);
                for (d, s) in dst.iter_mut().zip(w) {
                    *d = s * 0.5;
                }
            }
            out
        }
    }
}

/// Test whether `m * (X^{f0} x X^{f1})` conserves `U(1)` charge for an allowed flip mask.
#[inline]
fn match_2q_u1_multi(
    m: &[[Complex64; 4]; 4],
    allow_flip0: bool,
    allow_flip1: bool,
) -> Option<(u8, u8, U1MultiGate2q)> {
    if !mat4_finite(m) {
        return None;
    }
    let f0_max = u8::from(allow_flip0);
    let f1_max = u8::from(allow_flip1);
    for f0 in 0..=f0_max {
        for f1 in 0..=f1_max {
            let mask = ((f0 << 1) | f1) as usize;
            let off_ok = m[0][1 ^ mask].norm_sqr() <= SYM_TOL_SQ
                && m[0][2 ^ mask].norm_sqr() <= SYM_TOL_SQ
                && m[0][3 ^ mask].norm_sqr() <= SYM_TOL_SQ
                && m[1][mask].norm_sqr() <= SYM_TOL_SQ
                && m[1][3 ^ mask].norm_sqr() <= SYM_TOL_SQ
                && m[2][mask].norm_sqr() <= SYM_TOL_SQ
                && m[2][3 ^ mask].norm_sqr() <= SYM_TOL_SQ
                && m[3][mask].norm_sqr() <= SYM_TOL_SQ
                && m[3][1 ^ mask].norm_sqr() <= SYM_TOL_SQ
                && m[3][2 ^ mask].norm_sqr() <= SYM_TOL_SQ;
            if off_ok {
                let g01 = m[1][1 ^ mask];
                let g02 = m[1][2 ^ mask];
                let g10 = m[2][1 ^ mask];
                let g11_mid = m[2][2 ^ mask];
                let is_diag = g02.norm_sqr() <= SYM_TOL_SQ && g10.norm_sqr() <= SYM_TOL_SQ;
                let is_pswap =
                    !is_diag && g01.norm_sqr() <= SYM_TOL_SQ && g11_mid.norm_sqr() <= SYM_TOL_SQ;
                let (kind, g_mid) = if is_diag {
                    (U1GateKind::Diagonal, [[g01, ZERO], [ZERO, g11_mid]])
                } else if is_pswap {
                    (U1GateKind::PhasedSwap, [[ZERO, g02], [g10, ZERO]])
                } else {
                    (U1GateKind::Exchange, [[g01, g02], [g10, g11_mid]])
                };
                return Some((
                    f0,
                    f1,
                    U1MultiGate2q {
                        g00: m[0][mask],
                        g11: m[3][3 ^ mask],
                        g_mid,
                        kind,
                    },
                ));
            }
        }
    }
    None
}

/// Test whether `m * (X^{f0} x X^{f1})` conserves `Z_2` parity in `{|00>, |11>}` and
/// `{|01>, |10>}` blocks.
#[inline]
fn match_2q_z2(
    m: &[[Complex64; 4]; 4],
    allow_flip0: bool,
    allow_flip1: bool,
) -> Option<(u8, u8, Z2Gate2q)> {
    if !mat4_finite(m) {
        return None;
    }
    let masks: &[(u8, u8)] = match (allow_flip0, allow_flip1) {
        (false, false) => &[(0, 0)],
        (true, false) => &[(0, 0), (1, 0)],
        (false, true) => &[(0, 0), (0, 1)],
        (true, true) => &[(0, 0), (1, 0), (0, 1)],
    };
    for &(f0, f1) in masks {
        let mask = ((f0 << 1) | f1) as usize;
        let off_ok = m[0][1 ^ mask].norm_sqr() <= SYM_TOL_SQ
            && m[0][2 ^ mask].norm_sqr() <= SYM_TOL_SQ
            && m[3][1 ^ mask].norm_sqr() <= SYM_TOL_SQ
            && m[3][2 ^ mask].norm_sqr() <= SYM_TOL_SQ
            && m[1][mask].norm_sqr() <= SYM_TOL_SQ
            && m[1][3 ^ mask].norm_sqr() <= SYM_TOL_SQ
            && m[2][mask].norm_sqr() <= SYM_TOL_SQ
            && m[2][3 ^ mask].norm_sqr() <= SYM_TOL_SQ;
        if off_ok {
            let e00 = m[0][mask];
            let e01 = m[0][3 ^ mask];
            let e10 = m[3][mask];
            let e11 = m[3][3 ^ mask];
            let o00 = m[1][1 ^ mask];
            let o01 = m[1][2 ^ mask];
            let o10 = m[2][1 ^ mask];
            let o11 = m[2][2 ^ mask];
            let is_diagonal = e01.norm_sqr() <= SYM_TOL_SQ
                && e10.norm_sqr() <= SYM_TOL_SQ
                && o01.norm_sqr() <= SYM_TOL_SQ
                && o10.norm_sqr() <= SYM_TOL_SQ;
            let (g_even, g_odd) = if is_diagonal {
                ([[e00, ZERO], [ZERO, e11]], [[o00, ZERO], [ZERO, o11]])
            } else {
                ([[e00, e01], [e10, e11]], [[o00, o01], [o10, o11]])
            };
            return Some((
                f0,
                f1,
                Z2Gate2q {
                    g_even,
                    g_odd,
                    is_diagonal,
                },
            ));
        }
    }
    None
}

/// Test whether `(H x H) * m * (H x H) * (H^{h0} x H^{h1})` conserves `Z_2` parity.
#[inline]
fn match_2q_z2_hframe(
    m: &[[Complex64; 4]; 4],
    allow_h0: bool,
    allow_h1: bool,
) -> Option<(bool, bool, Z2Gate2q)> {
    if !mat4_finite(m) {
        return None;
    }
    let m_h = conjugate_4x4_hh(m);
    if let Some((_, _, gate)) = match_2q_z2(&m_h, false, false) {
        return Some((false, false, gate));
    }
    if !allow_h0 && !allow_h1 {
        return None;
    }
    let h0_max = u8::from(allow_h0);
    let h1_max = u8::from(allow_h1);
    for h0 in 0..=h0_max {
        for h1 in 0..=h1_max {
            if h0 == 0 && h1 == 0 {
                continue;
            }
            let test = right_mul_4x4_h(&m_h, h0 != 0, h1 != 0);
            if let Some((_, _, gate)) = match_2q_z2(&test, false, false) {
                return Some((h0 != 0, h1 != 0, gate));
            }
        }
    }
    None
}

#[inline]
fn check_1q_plausibility(u: &[[Complex64; 2]; 2]) -> (bool, bool) {
    if !mat2_finite(u) {
        return (false, false);
    }
    let z = is_1q_diag(u) || is_1q_antidiag(u);
    let uh = conjugate_2x2_h(u);
    let h = z || is_1q_diag(&uh) || is_1q_antidiag(&uh) || is_h_prep_1q(u);
    (z, h)
}

#[inline]
fn check_2q_plausibility(m: &[[Complex64; 4]; 4]) -> (bool, bool) {
    if !mat4_finite(m) {
        return (false, false);
    }
    let z = match_2q_z2(m, true, true).is_some();
    let h = match_2q_z2_hframe(m, true, true).is_some();
    (z, h)
}

#[inline]
fn pauli_rot_plausibility(theta: f64, axes: &[PauliAxis]) -> (bool, bool) {
    if !theta.is_finite() {
        return (false, false);
    }
    match axes.len() {
        1 => match axes[0] {
            PauliAxis::X => {
                let u = Gate::Rx(theta).matrix_2x2();
                (is_1q_diag(&u) || is_1q_antidiag(&u), true)
            }
            PauliAxis::Y => check_1q_plausibility(&Gate::Ry(theta).matrix_2x2()),
            PauliAxis::Z => (true, true),
        },
        2 => {
            let m = pauli_rot_2q_matrix(theta, axes[0], axes[1]);
            check_2q_plausibility(&m)
        }
        _ => (false, false),
    }
}

/// Check in O(1) time without allocation whether `instruction` can open a `Z`-frame
/// (`U(1)^k` or `Z_2`) or `H`-frame (`Z_2`) symmetry-conserving prefix.
#[inline]
fn first_instruction_plausibility(instruction: &Instruction) -> (bool, bool) {
    match instruction {
        Instruction::Barrier { .. } => (true, true),
        Instruction::Measure { .. }
        | Instruction::Reset { .. }
        | Instruction::Save { .. }
        | Instruction::Conditional { .. }
        | Instruction::Region(_) => (false, false),
        Instruction::Gate { gate, .. } => match gate {
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::Swap
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_) => (true, true),
            Gate::Rz(theta) | Gate::P(theta) | Gate::Rzz(theta) => {
                let ok = theta.is_finite();
                (ok, ok)
            }
            Gate::Cz | Gate::BatchPhase(_) => (true, false),
            Gate::H | Gate::SX | Gate::SXdg => (false, true),
            Gate::Rx(theta) => {
                if !theta.is_finite() {
                    return (false, false);
                }
                let u = gate.matrix_2x2();
                (is_1q_diag(&u) || is_1q_antidiag(&u), true)
            }
            Gate::Ry(theta) => {
                if !theta.is_finite() {
                    return (false, false);
                }
                check_1q_plausibility(&gate.matrix_2x2())
            }
            Gate::Fused(u) => check_1q_plausibility(u),
            Gate::MultiFused(data) => data
                .gates
                .first()
                .map_or((true, true), |(_, u)| check_1q_plausibility(u)),
            Gate::Cu(u) => {
                if !mat2_finite(u) {
                    return (false, false);
                }
                (is_1q_diag(u), false)
            }
            Gate::Fused2q(m) => check_2q_plausibility(m),
            Gate::Multi2q(data) => data
                .gates
                .first()
                .map_or((true, true), |(_, _, m)| check_2q_plausibility(m)),
            Gate::PauliRot(data) => pauli_rot_plausibility(data.theta(), data.axes()),
            Gate::MultiPauliRot(data) => {
                let Some(&(xmask, zmask, theta)) = data.rotations().first() else {
                    return (true, true);
                };
                if !theta.is_finite() {
                    return (false, false);
                }
                let mut rest = xmask | zmask;
                let weight = rest.count_ones();
                if weight == 0 || weight > 2 {
                    return (false, false);
                }
                let mut axes = [PauliAxis::Z; 2];
                let mut idx = 0usize;
                while rest != 0 {
                    let q = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    axes[idx] = match ((xmask >> q) & 1, (zmask >> q) & 1) {
                        (1, 1) => PauliAxis::Y,
                        (1, _) => PauliAxis::X,
                        _ => PauliAxis::Z,
                    };
                    idx += 1;
                }
                pauli_rot_plausibility(theta, &axes[..idx])
            }
            Gate::Cx | Gate::Mcu(_) | Gate::QftBlock { .. } | Gate::Unitary(_) => (false, false),
        },
    }
}

#[inline]
fn rzz_matrix_4x4(theta: f64) -> [[Complex64; 4]; 4] {
    let half = 0.5 * theta;
    let em = Complex64::from_polar(1.0, -half);
    let ep = Complex64::from_polar(1.0, half);
    [
        [em, ZERO, ZERO, ZERO],
        [ZERO, ep, ZERO, ZERO],
        [ZERO, ZERO, ep, ZERO],
        [ZERO, ZERO, ZERO, em],
    ]
}

#[inline]
fn cphase_matrix_4x4(phase: Complex64) -> [[Complex64; 4]; 4] {
    [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, ONE, ZERO, ZERO],
        [ZERO, ZERO, ONE, ZERO],
        [ZERO, ZERO, ZERO, phase],
    ]
}

#[derive(Clone)]
struct U1PendingPair {
    a: usize,
    b: usize,
    mat: [[Complex64; 4]; 4],
    is_u1: bool,
}

#[derive(Clone)]
struct U1PlannerState {
    logical_to_site: Vec<usize>,
    site_to_logical: Vec<usize>,
    touched: Vec<bool>,
    init_bits: Vec<u8>,
    global_phase: Complex64,
    pending_diag: Vec<[Complex64; 2]>,
    occupied: Vec<bool>,
    current_layer: Vec<(usize, U1MultiGate2q)>,
    layers_len: usize,
    two_qubit_count: usize,
    pending_slot: Vec<Option<usize>>,
    pending_ops: Vec<Option<U1PendingPair>>,
    active_pending: usize,
    non_u1_pending: usize,
}

struct U1Planner {
    n: usize,
    state: U1PlannerState,
    layers: Vec<Vec<(usize, U1MultiGate2q)>>,
    clean_snap: Option<Box<U1PlannerState>>,
}

struct U1Candidate {
    consumed: usize,
    init_bits: Vec<u8>,
    global_phase: Complex64,
    final_logical_to_site: Vec<usize>,
    final_site_to_logical: Vec<usize>,
    layers: Vec<Vec<(usize, U1MultiGate2q)>>,
    post_diag: Vec<(usize, [Complex64; 2])>,
}

impl U1Planner {
    fn new(n: usize) -> Self {
        Self {
            n,
            state: U1PlannerState {
                logical_to_site: (0..n).collect(),
                site_to_logical: (0..n).collect(),
                touched: vec![false; n],
                init_bits: vec![0; n],
                global_phase: ONE,
                pending_diag: vec![[ONE, ONE]; n],
                occupied: vec![false; n],
                current_layer: Vec::new(),
                layers_len: 0,
                two_qubit_count: 0,
                pending_slot: vec![None; n],
                pending_ops: Vec::new(),
                active_pending: 0,
                non_u1_pending: 0,
            },
            layers: Vec::new(),
            clean_snap: None,
        }
    }

    fn rollback(&mut self, snap: U1PlannerState) {
        self.layers.truncate(snap.layers_len);
        self.state = snap;
    }

    fn flush_layer(&mut self) {
        if self.state.current_layer.is_empty() {
            return;
        }
        let mut gates = std::mem::take(&mut self.state.current_layer);
        gates.sort_unstable_by_key(|&(left_site, _)| left_site);
        self.layers.push(gates);
        self.state.layers_len = self.layers.len();
        self.state.occupied.fill(false);
    }

    fn emit_diag_1q(&mut self, site: usize, d0: Complex64, d1: Complex64) {
        if !self.state.touched[site] {
            let b = self.state.init_bits[site] as usize;
            self.state.global_phase *= if b == 0 { d0 } else { d1 };
            return;
        }
        self.state.pending_diag[site][0] *= d0;
        self.state.pending_diag[site][1] *= d1;
    }

    fn emit_adjacent_2q(&mut self, left_site: usize, mut gate: U1MultiGate2q) {
        let right_site = left_site + 1;
        if self.state.occupied[left_site] || self.state.occupied[right_site] {
            self.flush_layer();
        }
        let dl = self.state.pending_diag[left_site];
        let dr = self.state.pending_diag[right_site];
        if dl != [ONE, ONE] || dr != [ONE, ONE] {
            gate.absorb_right_diag(dl, dr);
            self.state.pending_diag[left_site] = [ONE, ONE];
            self.state.pending_diag[right_site] = [ONE, ONE];
        }
        self.state.occupied[left_site] = true;
        self.state.occupied[right_site] = true;
        self.state.touched[left_site] = true;
        self.state.touched[right_site] = true;
        self.state.current_layer.push((left_site, gate));
        self.state.two_qubit_count += 1;
    }

    fn emit_virtual_swap(&mut self, left_site: usize) {
        self.emit_adjacent_2q(left_site, U1MultiGate2q::swap());
        let right_site = left_site + 1;
        let q_left = self.state.site_to_logical[left_site];
        let q_right = self.state.site_to_logical[right_site];
        self.state.site_to_logical.swap(left_site, right_site);
        self.state.logical_to_site[q_left] = right_site;
        self.state.logical_to_site[q_right] = left_site;
    }

    fn emit_routed_2q(&mut self, q0: usize, q1: usize, gate: U1MultiGate2q) {
        let p0 = self.state.logical_to_site[q0];
        let p1 = self.state.logical_to_site[q1];
        let k = p0.min(p1);
        let m = p0.max(p1);
        let aligned = if p0 < p1 { gate } else { gate.swap_qubits() };
        if m - k > 1 {
            for s in (k + 1..m).rev() {
                self.emit_virtual_swap(s);
            }
        }
        self.emit_adjacent_2q(k, aligned);
    }

    fn commit_2q_matrix(&mut self, a: usize, b: usize, mat: &[[Complex64; 4]; 4]) -> bool {
        let p0 = self.state.logical_to_site[a];
        let p1 = self.state.logical_to_site[b];
        let Some((f0, f1, gate)) =
            match_2q_u1_multi(mat, !self.state.touched[p0], !self.state.touched[p1])
        else {
            return false;
        };
        if f0 != 0 {
            self.state.init_bits[p0] ^= 1;
        }
        if f1 != 0 {
            self.state.init_bits[p1] ^= 1;
        }
        self.state.touched[p0] = true;
        self.state.touched[p1] = true;
        self.emit_routed_2q(a, b, gate);
        true
    }

    fn flush_qubit(&mut self, q: usize) -> bool {
        let Some(slot) = self.state.pending_slot[q] else {
            return true;
        };
        let op = self.state.pending_ops[slot]
            .take()
            .expect("pending slot must hold an active pair");
        self.state.pending_slot[op.a] = None;
        self.state.pending_slot[op.b] = None;
        self.state.active_pending -= 1;
        if !op.is_u1 {
            self.state.non_u1_pending -= 1;
        }
        if self.state.active_pending == 0 {
            self.state.pending_ops.clear();
        }
        self.commit_2q_matrix(op.a, op.b, &op.mat)
    }

    fn flush_all_pending(&mut self) -> bool {
        for slot in 0..self.state.pending_ops.len() {
            if let Some(op) = self.state.pending_ops[slot].take() {
                self.state.pending_slot[op.a] = None;
                self.state.pending_slot[op.b] = None;
                self.state.active_pending -= 1;
                if !op.is_u1 {
                    self.state.non_u1_pending -= 1;
                }
                if !self.commit_2q_matrix(op.a, op.b, &op.mat) {
                    return false;
                }
            }
        }
        self.state.pending_ops.clear();
        true
    }

    fn try_apply_1q(&mut self, qubit: usize, u: &[[Complex64; 2]; 2]) -> bool {
        if qubit >= self.n || !mat2_finite(u) {
            return false;
        }
        let diag = is_1q_diag(u);
        let antidiag = !diag && is_1q_antidiag(u);
        if !diag && !antidiag {
            return false;
        }
        if antidiag
            && (self.state.touched[self.state.logical_to_site[qubit]]
                || self.state.pending_slot[qubit].is_some())
        {
            return false;
        }
        if !self.flush_qubit(qubit) {
            return false;
        }
        let site = self.state.logical_to_site[qubit];
        if diag {
            self.emit_diag_1q(site, u[0][0], u[1][1]);
            return true;
        }
        let old_b = self.state.init_bits[site] as usize;
        let new_b = 1 - old_b;
        self.state.global_phase *= u[new_b][old_b];
        self.state.init_bits[site] = new_b as u8;
        true
    }

    fn push_2q_matrix(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) -> bool {
        if q0 == q1 || q0 >= self.n || q1 >= self.n || !mat4_finite(mat) {
            return false;
        }
        let (a, b, canon) = if q0 < q1 {
            (q0, q1, *mat)
        } else {
            (q1, q0, swap_gate_qubits(mat))
        };

        if let Some(slot) = self.state.pending_slot[a]
            && self.state.pending_slot[b] == Some(slot)
        {
            let p0 = self.state.logical_to_site[a];
            let p1 = self.state.logical_to_site[b];
            let allow0 = !self.state.touched[p0];
            let allow1 = !self.state.touched[p1];
            let old_op = self.state.pending_ops[slot]
                .as_ref()
                .expect("active pending pair");
            let merged = mat_mul_4x4(&canon, &old_op.mat);
            let new_u1 = match_2q_u1_multi(&merged, allow0, allow1).is_some();
            if !new_u1 && match_2q_z2(&merged, allow0, allow1).is_none() {
                return false;
            }
            if !new_u1 && self.state.non_u1_pending == 0 && self.clean_snap.is_none() {
                self.clean_snap = Some(Box::new(self.state.clone()));
            }
            let op = self.state.pending_ops[slot]
                .as_mut()
                .expect("active pending pair");
            if op.is_u1 && !new_u1 {
                self.state.non_u1_pending += 1;
            } else if !op.is_u1 && new_u1 {
                self.state.non_u1_pending -= 1;
            }
            op.mat = merged;
            op.is_u1 = new_u1;
            return true;
        }

        let p0 = self.state.logical_to_site[a];
        let p1 = self.state.logical_to_site[b];
        let allow0 = !self.state.touched[p0] && self.state.pending_slot[a].is_none();
        let allow1 = !self.state.touched[p1] && self.state.pending_slot[b].is_none();
        let is_u1 = match_2q_u1_multi(&canon, allow0, allow1).is_some();
        if !is_u1 && match_2q_z2(&canon, allow0, allow1).is_none() {
            return false;
        }

        if !self.flush_qubit(a) || !self.flush_qubit(b) {
            return false;
        }

        if !is_u1 && self.state.non_u1_pending == 0 && self.clean_snap.is_none() {
            self.clean_snap = Some(Box::new(self.state.clone()));
        }

        let slot = self.state.pending_ops.len();
        self.state.pending_ops.push(Some(U1PendingPair {
            a,
            b,
            mat: canon,
            is_u1,
        }));
        self.state.pending_slot[a] = Some(slot);
        self.state.pending_slot[b] = Some(slot);
        self.state.active_pending += 1;
        if !is_u1 {
            self.state.non_u1_pending += 1;
        }
        true
    }

    fn apply_pauli_rot(&mut self, theta: f64, targets: &[usize], axes: &[PauliAxis]) -> bool {
        if !theta.is_finite() {
            return false;
        }
        match axes.len() {
            1 => {
                let u = match axes[0] {
                    PauliAxis::X => Gate::Rx(theta).matrix_2x2(),
                    PauliAxis::Y => Gate::Ry(theta).matrix_2x2(),
                    PauliAxis::Z => Gate::Rz(theta).matrix_2x2(),
                };
                self.try_apply_1q(targets[0], &u)
            }
            2 => {
                let mat = pauli_rot_2q_matrix(theta, axes[0], axes[1]);
                self.push_2q_matrix(targets[0], targets[1], &mat)
            }
            _ => false,
        }
    }

    fn try_atomic_batch<F>(&mut self, body: F) -> bool
    where
        F: FnOnce(&mut Self) -> bool,
    {
        let had_clean_snap = self.clean_snap.is_some();
        let batch_snap = self.state.clone();
        if !body(self) {
            if !had_clean_snap {
                self.clean_snap = None;
                self.rollback(batch_snap);
            }
            return false;
        }
        if self.state.non_u1_pending > 0 && !had_clean_snap {
            self.clean_snap = Some(Box::new(batch_snap));
        }
        true
    }

    fn try_instruction(&mut self, instruction: &Instruction) -> bool {
        match instruction {
            Instruction::Barrier { .. } => true,
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Save { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => false,
            Instruction::Gate { gate, targets } => match gate {
                Gate::Id => true,
                Gate::X | Gate::Y => self.try_apply_1q(targets[0], &gate.matrix_2x2()),
                Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg => {
                    self.try_apply_1q(targets[0], &gate.matrix_2x2())
                }
                Gate::Rz(theta) | Gate::P(theta) | Gate::Rx(theta) | Gate::Ry(theta) => {
                    if !theta.is_finite() {
                        return false;
                    }
                    self.try_apply_1q(targets[0], &gate.matrix_2x2())
                }
                Gate::Fused(u) => self.try_apply_1q(targets[0], u),
                Gate::MultiFused(data) => self.try_atomic_batch(|p| {
                    for &(q, ref u) in &data.gates {
                        if !p.try_apply_1q(q, u) {
                            return false;
                        }
                    }
                    true
                }),
                Gate::Cz => self.push_2q_matrix(targets[0], targets[1], &Gate::Cz.matrix_4x4()),
                Gate::Swap => self.push_2q_matrix(targets[0], targets[1], &Gate::Swap.matrix_4x4()),
                Gate::Rzz(theta) => {
                    if !theta.is_finite() {
                        return false;
                    }
                    let mat = rzz_matrix_4x4(*theta);
                    self.push_2q_matrix(targets[0], targets[1], &mat)
                }
                Gate::Cu(u) => {
                    if !is_1q_diag(u) {
                        return false;
                    }
                    let mat = cu_matrix_4x4(u);
                    self.push_2q_matrix(targets[0], targets[1], &mat)
                }
                Gate::BatchPhase(data) => {
                    let ctrl = targets[0];
                    self.try_atomic_batch(|p| {
                        for &(target, phase) in &data.phases {
                            if !c_finite(phase) {
                                return false;
                            }
                            let mat = cphase_matrix_4x4(phase);
                            if !p.push_2q_matrix(ctrl, target, &mat) {
                                return false;
                            }
                        }
                        true
                    })
                }
                Gate::BatchRzz(data) => self.try_atomic_batch(|p| {
                    for &(q0, q1, theta) in &data.edges {
                        if !theta.is_finite() {
                            return false;
                        }
                        let mat = rzz_matrix_4x4(theta);
                        if !p.push_2q_matrix(q0, q1, &mat) {
                            return false;
                        }
                    }
                    true
                }),
                Gate::DiagonalBatch(data) => self.try_atomic_batch(|p| {
                    for entry in &data.entries {
                        if let Some((q, mat)) = entry.as_1q_matrix() {
                            if !p.try_apply_1q(q, &mat) {
                                return false;
                            }
                        } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                            if !p.push_2q_matrix(q0, q1, &mat) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    true
                }),
                Gate::Fused2q(mat) => self.push_2q_matrix(targets[0], targets[1], mat),
                Gate::Multi2q(data) => self.try_atomic_batch(|p| {
                    for &(q0, q1, ref mat) in &data.gates {
                        if !p.push_2q_matrix(q0, q1, mat) {
                            return false;
                        }
                    }
                    true
                }),
                Gate::PauliRot(data) => self.apply_pauli_rot(data.theta(), targets, data.axes()),
                Gate::MultiPauliRot(data) => self.try_atomic_batch(|p| {
                    let mut ok = true;
                    data.for_each_rotation(|theta, rot_targets, axes| {
                        if ok && !p.apply_pauli_rot(theta, rot_targets, axes) {
                            ok = false;
                        }
                    });
                    ok
                }),
                Gate::H
                | Gate::SX
                | Gate::SXdg
                | Gate::Cx
                | Gate::Mcu(_)
                | Gate::QftBlock { .. }
                | Gate::Unitary(_) => false,
            },
        }
    }

    fn finish(mut self, consumed: usize) -> Option<U1Candidate> {
        if !self.flush_all_pending() {
            return None;
        }
        if self.state.two_qubit_count < MIN_SYM_2Q_GATES {
            return None;
        }
        self.flush_layer();
        let mut post_diag = Vec::new();
        for (site, &d) in self.state.pending_diag.iter().enumerate() {
            if d != [ONE, ONE] {
                post_diag.push((site, d));
            }
        }
        Some(U1Candidate {
            consumed,
            init_bits: self.state.init_bits,
            global_phase: self.state.global_phase,
            final_logical_to_site: self.state.logical_to_site,
            final_site_to_logical: self.state.site_to_logical,
            layers: self.layers,
            post_diag,
        })
    }
}

fn plan_u1_multi(num_qubits: usize, instructions: &[Instruction]) -> Option<U1Candidate> {
    let mut planner = U1Planner::new(num_qubits);
    let mut clean_consumed = 0usize;

    for (idx, instr) in instructions.iter().enumerate() {
        if planner.try_instruction(instr) {
            if planner.state.non_u1_pending == 0 {
                clean_consumed = idx + 1;
                planner.clean_snap = None;
            }
        } else {
            if let Some(snap) = planner.clean_snap.take() {
                planner.rollback(*snap);
            }
            break;
        }
    }

    if planner.state.non_u1_pending > 0
        && let Some(snap) = planner.clean_snap.take()
    {
        planner.rollback(*snap);
    }

    planner.finish(clean_consumed)
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }
}

/// Discover conserved `U(1)` components by tracking initial particle wires across
/// `PhasedSwap` gates and unioning components coupled by `Exchange` gates.
///
/// Returns `None` when the circuit has a single connected component (`k == 1`), or
/// `Some((k, init_site_comp))` with `2 <= k <= MAX_U1_COMPONENTS`.
fn discover_u1_components(
    n: usize,
    layers: &[Vec<(usize, U1MultiGate2q)>],
) -> Option<(usize, Vec<u8>)> {
    let mut site_particle: Vec<usize> = (0..n).collect();
    let mut uf = UnionFind::new(n);

    for layer in layers {
        for &(left_site, gate) in layer {
            match gate.kind {
                U1GateKind::Diagonal => {}
                U1GateKind::PhasedSwap => {
                    site_particle.swap(left_site, left_site + 1);
                }
                U1GateKind::Exchange => {
                    uf.union(site_particle[left_site], site_particle[left_site + 1]);
                }
            }
        }
    }

    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut root_to_group: Vec<Option<usize>> = vec![None; n];
    for p in 0..n {
        let r = uf.find(p);
        if let Some(gid) = root_to_group[r] {
            groups[gid].1.push(p);
        } else {
            let gid = groups.len();
            root_to_group[r] = Some(gid);
            groups.push((p, vec![p]));
        }
    }

    if groups.len() <= 1 {
        return None;
    }

    while groups.len() > MAX_U1_COMPONENTS {
        groups.sort_by_key(|(min_p, members)| (members.len(), *min_p));
        let second = groups.remove(1);
        let first = &mut groups[0];
        first.0 = first.0.min(second.0);
        first.1.extend(second.1);
    }

    groups.sort_by_key(|(min_p, _)| *min_p);
    let mut init_site_comp = vec![0u8; n];
    for (cid, (_, members)) in groups.iter().enumerate() {
        for &p in members {
            init_site_comp[p] = cid as u8;
        }
    }

    Some((groups.len(), init_site_comp))
}

fn finalize_u1_candidate(cand: U1Candidate) -> SymPlan {
    let n = cand.init_bits.len();
    if let Some((num_components, init_site_comp)) = discover_u1_components(n, &cand.layers) {
        SymPlan::Multi(MultiSymPlan {
            consumed: cand.consumed,
            global_phase: cand.global_phase,
            final_logical_to_site: cand.final_logical_to_site,
            final_site_to_logical: cand.final_site_to_logical,
            payload: MultiLayers::U1Multi {
                num_components,
                init_bits: cand.init_bits,
                init_site_comp,
                layers: cand.layers,
                post_diag: cand.post_diag,
            },
        })
    } else {
        let layers = cand
            .layers
            .into_iter()
            .map(|layer| U1Layer {
                gates: layer
                    .into_iter()
                    .map(|(s, g)| (s, g.into_single()))
                    .collect(),
            })
            .collect();
        SymPlan::U1Single(U1Plan {
            consumed: cand.consumed,
            init_bits: cand.init_bits,
            global_phase: cand.global_phase,
            final_logical_to_site: cand.final_logical_to_site,
            final_site_to_logical: cand.final_site_to_logical,
            layers,
            post_diag: cand.post_diag,
        })
    }
}

#[derive(Clone)]
struct Z2PendingPair {
    a: usize,
    b: usize,
    mat: [[Complex64; 4]; 4],
}

#[derive(Clone)]
struct Z2PlannerState {
    logical_to_site: Vec<usize>,
    site_to_logical: Vec<usize>,
    touched: Vec<bool>,
    init_comp: Vec<[Complex64; 2]>,
    pending_diag: Vec<[Complex64; 2]>,
    x_flip: Vec<bool>,
    occupied: Vec<bool>,
    current_layer: Vec<(usize, Z2Gate2q)>,
    layers_len: usize,
    two_qubit_count: usize,
    pending_slot: Vec<Option<usize>>,
    pending_ops: Vec<Option<Z2PendingPair>>,
    active_pending: usize,
}

struct Z2Planner {
    n: usize,
    h_frame: bool,
    state: Z2PlannerState,
    layers: Vec<Vec<(usize, Z2Gate2q)>>,
}

impl Z2Planner {
    fn new(n: usize, h_frame: bool) -> Self {
        Self {
            n,
            h_frame,
            state: Z2PlannerState {
                logical_to_site: (0..n).collect(),
                site_to_logical: (0..n).collect(),
                touched: vec![false; n],
                init_comp: vec![[ONE, ZERO]; n],
                pending_diag: vec![[ONE, ONE]; n],
                x_flip: vec![false; n],
                occupied: vec![false; n],
                current_layer: Vec::new(),
                layers_len: 0,
                two_qubit_count: 0,
                pending_slot: vec![None; n],
                pending_ops: Vec::new(),
                active_pending: 0,
            },
            layers: Vec::new(),
        }
    }

    fn rollback(&mut self, snap: Z2PlannerState) {
        self.layers.truncate(snap.layers_len);
        self.state = snap;
    }

    fn flush_layer(&mut self) {
        if self.state.current_layer.is_empty() {
            return;
        }
        let mut gates = std::mem::take(&mut self.state.current_layer);
        gates.sort_unstable_by_key(|&(left_site, _)| left_site);
        self.layers.push(gates);
        self.state.layers_len = self.layers.len();
        self.state.occupied.fill(false);
    }

    fn emit_adjacent_2q(&mut self, left_site: usize, mut gate: Z2Gate2q) {
        let right_site = left_site + 1;
        if self.state.occupied[left_site] || self.state.occupied[right_site] {
            self.flush_layer();
        }
        let dl = self.state.pending_diag[left_site];
        let dr = self.state.pending_diag[right_site];
        if dl != [ONE, ONE] || dr != [ONE, ONE] {
            gate.absorb_right_diag(dl, dr);
            self.state.pending_diag[left_site] = [ONE, ONE];
            self.state.pending_diag[right_site] = [ONE, ONE];
        }
        self.state.occupied[left_site] = true;
        self.state.occupied[right_site] = true;
        self.state.touched[left_site] = true;
        self.state.touched[right_site] = true;
        self.state.current_layer.push((left_site, gate));
        self.state.two_qubit_count += 1;
    }

    fn emit_virtual_swap(&mut self, left_site: usize) {
        self.emit_adjacent_2q(left_site, Z2Gate2q::swap());
        let right_site = left_site + 1;
        self.state.x_flip.swap(left_site, right_site);
        let q_left = self.state.site_to_logical[left_site];
        let q_right = self.state.site_to_logical[right_site];
        self.state.site_to_logical.swap(left_site, right_site);
        self.state.logical_to_site[q_left] = right_site;
        self.state.logical_to_site[q_right] = left_site;
    }

    fn emit_routed_2q(&mut self, q0: usize, q1: usize, gate: Z2Gate2q) {
        let p0 = self.state.logical_to_site[q0];
        let p1 = self.state.logical_to_site[q1];
        let k = p0.min(p1);
        let m = p0.max(p1);
        let aligned = if p0 < p1 { gate } else { gate.swap_qubits() };
        if m - k > 1 {
            for s in (k + 1..m).rev() {
                self.emit_virtual_swap(s);
            }
        }
        self.emit_adjacent_2q(k, aligned);
    }

    fn validate_2q(&self, mat: &[[Complex64; 4]; 4], allow0: bool, allow1: bool) -> bool {
        if self.h_frame {
            match_2q_z2_hframe(mat, allow0, allow1).is_some()
        } else {
            match_2q_z2(mat, allow0, allow1).is_some()
        }
    }

    fn commit_2q_matrix(&mut self, a: usize, b: usize, mat: &[[Complex64; 4]; 4]) -> bool {
        let p0 = self.state.logical_to_site[a];
        let p1 = self.state.logical_to_site[b];
        let mut gate = if self.h_frame {
            let Some((h0, h1, g)) =
                match_2q_z2_hframe(mat, !self.state.touched[p0], !self.state.touched[p1])
            else {
                return false;
            };
            if h0 {
                self.state.init_comp[p0] = apply_h_vec(self.state.init_comp[p0]);
            }
            if h1 {
                self.state.init_comp[p1] = apply_h_vec(self.state.init_comp[p1]);
            }
            g
        } else {
            let Some((f0, f1, g)) =
                match_2q_z2(mat, !self.state.touched[p0], !self.state.touched[p1])
            else {
                return false;
            };
            if f0 != 0 {
                self.state.init_comp[p0].swap(0, 1);
            }
            if f1 != 0 {
                self.state.init_comp[p1].swap(0, 1);
            }
            g
        };

        self.state.touched[p0] = true;
        self.state.touched[p1] = true;
        gate = gate.conjugate_x(self.state.x_flip[p0], self.state.x_flip[p1]);
        self.emit_routed_2q(a, b, gate);
        true
    }

    fn flush_qubit(&mut self, q: usize) -> bool {
        let Some(slot) = self.state.pending_slot[q] else {
            return true;
        };
        let op = self.state.pending_ops[slot]
            .take()
            .expect("pending slot must hold an active pair");
        self.state.pending_slot[op.a] = None;
        self.state.pending_slot[op.b] = None;
        self.state.active_pending -= 1;
        if self.state.active_pending == 0 {
            self.state.pending_ops.clear();
        }
        self.commit_2q_matrix(op.a, op.b, &op.mat)
    }

    fn flush_all_pending(&mut self) -> bool {
        for slot in 0..self.state.pending_ops.len() {
            if let Some(op) = self.state.pending_ops[slot].take() {
                self.state.pending_slot[op.a] = None;
                self.state.pending_slot[op.b] = None;
                self.state.active_pending -= 1;
                if !self.commit_2q_matrix(op.a, op.b, &op.mat) {
                    return false;
                }
            }
        }
        self.state.pending_ops.clear();
        true
    }

    fn try_apply_1q(&mut self, qubit: usize, u: &[[Complex64; 2]; 2]) -> bool {
        if qubit >= self.n || !mat2_finite(u) {
            return false;
        }
        let site_now = self.state.logical_to_site[qubit];
        let untouched = !self.state.touched[site_now] && self.state.pending_slot[qubit].is_none();

        if untouched {
            if !self.h_frame {
                if !is_1q_diag(u) && !is_1q_antidiag(u) {
                    return false;
                }
                self.state.init_comp[site_now] = apply_2x2(u, self.state.init_comp[site_now]);
                return true;
            }
            let uh = conjugate_2x2_h(u);
            let next_vec = apply_2x2(u, self.state.init_comp[site_now]);
            let ok = is_1q_diag(&uh)
                || is_1q_antidiag(&uh)
                || is_h_basis_vec(next_vec)
                || (is_z_basis_vec(self.state.init_comp[site_now])
                    && (is_1q_diag(u) || is_1q_antidiag(u)));
            if !ok {
                return false;
            }
            self.state.init_comp[site_now] = next_vec;
            return true;
        }

        let u_frame = if self.h_frame { conjugate_2x2_h(u) } else { *u };
        if !is_1q_diag(&u_frame) && !is_1q_antidiag(&u_frame) {
            return false;
        }
        if !self.flush_qubit(qubit) {
            return false;
        }
        let site = self.state.logical_to_site[qubit];
        let u_eff = if self.state.x_flip[site] {
            [
                [u_frame[1][1], u_frame[1][0]],
                [u_frame[0][1], u_frame[0][0]],
            ]
        } else {
            u_frame
        };
        if is_1q_diag(&u_eff) {
            self.state.pending_diag[site][0] *= u_eff[0][0];
            self.state.pending_diag[site][1] *= u_eff[1][1];
            return true;
        }
        // Antidiagonal `[[0, a], [b, 0]] = X * diag(b, a)`.
        self.state.pending_diag[site][0] *= u_eff[1][0];
        self.state.pending_diag[site][1] *= u_eff[0][1];
        self.state.x_flip[site] = !self.state.x_flip[site];
        true
    }

    fn push_2q_matrix(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) -> bool {
        if q0 == q1 || q0 >= self.n || q1 >= self.n || !mat4_finite(mat) {
            return false;
        }
        let (a, b, canon) = if q0 < q1 {
            (q0, q1, *mat)
        } else {
            (q1, q0, swap_gate_qubits(mat))
        };

        if let Some(slot) = self.state.pending_slot[a]
            && self.state.pending_slot[b] == Some(slot)
        {
            let p0 = self.state.logical_to_site[a];
            let p1 = self.state.logical_to_site[b];
            let old = self.state.pending_ops[slot]
                .as_ref()
                .expect("active pending pair");
            let merged = mat_mul_4x4(&canon, &old.mat);
            if !self.validate_2q(&merged, !self.state.touched[p0], !self.state.touched[p1]) {
                return false;
            }
            self.state.pending_ops[slot]
                .as_mut()
                .expect("active pending pair")
                .mat = merged;
            return true;
        }

        let p0 = self.state.logical_to_site[a];
        let p1 = self.state.logical_to_site[b];
        let allow0 = !self.state.touched[p0] && self.state.pending_slot[a].is_none();
        let allow1 = !self.state.touched[p1] && self.state.pending_slot[b].is_none();
        if !self.validate_2q(&canon, allow0, allow1) {
            return false;
        }

        if !self.flush_qubit(a) || !self.flush_qubit(b) {
            return false;
        }

        let slot = self.state.pending_ops.len();
        self.state
            .pending_ops
            .push(Some(Z2PendingPair { a, b, mat: canon }));
        self.state.pending_slot[a] = Some(slot);
        self.state.pending_slot[b] = Some(slot);
        self.state.active_pending += 1;
        true
    }

    fn apply_pauli_rot(&mut self, theta: f64, targets: &[usize], axes: &[PauliAxis]) -> bool {
        if !theta.is_finite() {
            return false;
        }
        match axes.len() {
            1 => {
                let u = match axes[0] {
                    PauliAxis::X => Gate::Rx(theta).matrix_2x2(),
                    PauliAxis::Y => Gate::Ry(theta).matrix_2x2(),
                    PauliAxis::Z => Gate::Rz(theta).matrix_2x2(),
                };
                self.try_apply_1q(targets[0], &u)
            }
            2 => {
                let mat = pauli_rot_2q_matrix(theta, axes[0], axes[1]);
                self.push_2q_matrix(targets[0], targets[1], &mat)
            }
            _ => false,
        }
    }

    fn try_atomic_batch<F>(&mut self, body: F) -> bool
    where
        F: FnOnce(&mut Self) -> bool,
    {
        let snap = self.state.clone();
        if !body(self) {
            self.rollback(snap);
            return false;
        }
        true
    }

    fn try_instruction(&mut self, instruction: &Instruction) -> bool {
        match instruction {
            Instruction::Barrier { .. } => true,
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Save { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => false,
            Instruction::Gate { gate, targets } => match gate {
                Gate::Id => true,
                Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::T
                | Gate::Tdg
                | Gate::SX
                | Gate::SXdg => self.try_apply_1q(targets[0], &gate.matrix_2x2()),
                Gate::Rx(theta) | Gate::Ry(theta) | Gate::Rz(theta) | Gate::P(theta) => {
                    if !theta.is_finite() {
                        return false;
                    }
                    self.try_apply_1q(targets[0], &gate.matrix_2x2())
                }
                Gate::Fused(u) => self.try_apply_1q(targets[0], u),
                Gate::MultiFused(data) => self.try_atomic_batch(|p| {
                    for &(q, ref u) in &data.gates {
                        if !p.try_apply_1q(q, u) {
                            return false;
                        }
                    }
                    true
                }),
                Gate::Cz => self.push_2q_matrix(targets[0], targets[1], &Gate::Cz.matrix_4x4()),
                Gate::Swap => self.push_2q_matrix(targets[0], targets[1], &Gate::Swap.matrix_4x4()),
                Gate::Rzz(theta) => {
                    if !theta.is_finite() {
                        return false;
                    }
                    let mat = rzz_matrix_4x4(*theta);
                    self.push_2q_matrix(targets[0], targets[1], &mat)
                }
                Gate::Cu(u) => {
                    if !mat2_finite(u) {
                        return false;
                    }
                    let mat = cu_matrix_4x4(u);
                    self.push_2q_matrix(targets[0], targets[1], &mat)
                }
                Gate::BatchPhase(data) => {
                    let ctrl = targets[0];
                    self.try_atomic_batch(|p| {
                        for &(target, phase) in &data.phases {
                            if !c_finite(phase) {
                                return false;
                            }
                            let mat = cphase_matrix_4x4(phase);
                            if !p.push_2q_matrix(ctrl, target, &mat) {
                                return false;
                            }
                        }
                        true
                    })
                }
                Gate::BatchRzz(data) => self.try_atomic_batch(|p| {
                    for &(q0, q1, theta) in &data.edges {
                        if !theta.is_finite() {
                            return false;
                        }
                        let mat = rzz_matrix_4x4(theta);
                        if !p.push_2q_matrix(q0, q1, &mat) {
                            return false;
                        }
                    }
                    true
                }),
                Gate::DiagonalBatch(data) => self.try_atomic_batch(|p| {
                    for entry in &data.entries {
                        if let Some((q, mat)) = entry.as_1q_matrix() {
                            if !p.try_apply_1q(q, &mat) {
                                return false;
                            }
                        } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                            if !p.push_2q_matrix(q0, q1, &mat) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    true
                }),
                Gate::Fused2q(mat) => self.push_2q_matrix(targets[0], targets[1], mat),
                Gate::Multi2q(data) => self.try_atomic_batch(|p| {
                    for &(q0, q1, ref mat) in &data.gates {
                        if !p.push_2q_matrix(q0, q1, mat) {
                            return false;
                        }
                    }
                    true
                }),
                Gate::PauliRot(data) => self.apply_pauli_rot(data.theta(), targets, data.axes()),
                Gate::MultiPauliRot(data) => self.try_atomic_batch(|p| {
                    let mut ok = true;
                    data.for_each_rotation(|theta, rot_targets, axes| {
                        if ok && !p.apply_pauli_rot(theta, rot_targets, axes) {
                            ok = false;
                        }
                    });
                    ok
                }),
                Gate::Cx | Gate::Mcu(_) | Gate::QftBlock { .. } | Gate::Unitary(_) => false,
            },
        }
    }

    fn finish(mut self, consumed: usize) -> Option<MultiSymPlan> {
        if !self.flush_all_pending() {
            return None;
        }
        if self.state.two_qubit_count < MIN_SYM_2Q_GATES {
            return None;
        }
        self.flush_layer();

        let h_mat = Gate::H.matrix_2x2();
        let init_frame: Vec<[Complex64; 2]> = self
            .state
            .init_comp
            .into_iter()
            .map(|v| if self.h_frame { apply_h_vec(v) } else { v })
            .collect();

        let mut post_1q = Vec::with_capacity(self.n);
        for (&d, &xf) in self.state.pending_diag.iter().zip(&self.state.x_flip) {
            if !self.h_frame && !xf && d == [ONE, ONE] {
                post_1q.push(None);
                continue;
            }
            let base = if xf {
                [[ZERO, d[1]], [d[0], ZERO]]
            } else {
                [[d[0], ZERO], [ZERO, d[1]]]
            };
            let mat = if self.h_frame {
                mat_mul_2x2(&h_mat, &base)
            } else {
                base
            };
            post_1q.push(Some(mat));
        }

        Some(MultiSymPlan {
            consumed,
            global_phase: ONE,
            final_logical_to_site: self.state.logical_to_site,
            final_site_to_logical: self.state.site_to_logical,
            payload: MultiLayers::Z2 {
                h_frame: self.h_frame,
                init_frame,
                layers: self.layers,
                post_1q,
            },
        })
    }
}

fn plan_z2(num_qubits: usize, instructions: &[Instruction], h_frame: bool) -> Option<MultiSymPlan> {
    let mut planner = Z2Planner::new(num_qubits, h_frame);
    let mut consumed = 0usize;
    for instr in instructions {
        if planner.try_instruction(instr) {
            consumed += 1;
        } else {
            break;
        }
    }
    planner.finish(consumed)
}

/// Scan `instructions` from index 0 and pick the highest-priority symmetry plan
/// (`U(1)^k` with `k <= 4`, then `Z`-frame `Z_2`, then `H`-frame `Z_2`), short-circuiting
/// as soon as a higher-priority symmetry covers the full stream.
pub(super) fn detect_sym_prefix(
    num_qubits: usize,
    instructions: &[Instruction],
) -> Option<SymPlan> {
    if num_qubits < MIN_SYM_QUBITS || num_qubits >= u16::MAX as usize || instructions.is_empty() {
        return None;
    }
    let (z_plausible, h_plausible) = first_instruction_plausibility(&instructions[0]);
    if !z_plausible && !h_plausible {
        return None;
    }

    let u1_cand = if z_plausible {
        plan_u1_multi(num_qubits, instructions)
    } else {
        None
    };
    let u1_consumed = u1_cand.as_ref().map_or(0, |c| c.consumed);
    if u1_consumed == instructions.len() {
        return u1_cand.map(finalize_u1_candidate);
    }

    let z2_cand = if z_plausible {
        plan_z2(num_qubits, instructions, false)
    } else {
        None
    };
    let z2_consumed = z2_cand.as_ref().map_or(0, |p| p.consumed);
    if z2_consumed == instructions.len() && z2_consumed > u1_consumed {
        return z2_cand.map(SymPlan::Multi);
    }

    let h_cand = if h_plausible {
        plan_z2(num_qubits, instructions, true)
    } else {
        None
    };
    let h_consumed = h_cand.as_ref().map_or(0, |p| p.consumed);

    if u1_cand.is_some() && u1_consumed >= z2_consumed && u1_consumed >= h_consumed {
        u1_cand.map(finalize_u1_candidate)
    } else if z2_cand.is_some() && z2_consumed >= h_consumed {
        z2_cand.map(SymPlan::Multi)
    } else {
        h_cand.map(SymPlan::Multi)
    }
}
