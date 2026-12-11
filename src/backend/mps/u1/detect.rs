//! Exact `U(1)` symmetry prefix scanner and planner for disjoint layers.

use num_complex::Complex64;

#[cfg(test)]
use crate::backend::mps::{ONE, ZERO};
#[cfg(test)]
use crate::circuit::Instruction;
#[cfg(test)]
use crate::gates::Gate;

#[cfg(test)]
const U1_TOL: f64 = 1e-14;
#[cfg(test)]
const U1_TOL_SQ: f64 = U1_TOL * U1_TOL;

#[cfg(test)]
const MIN_U1_QUBITS: usize = 4;

#[cfg(test)]
const MIN_U1_2Q_GATES: usize = 2;

/// `U(1)`-conserving two-qubit gate acting on adjacent sites `(left_site, left_site + 1)`:
/// block-diagonal in `{|00>}`, `{|01>, |10>}`, and `{|11>}`.
#[derive(Clone, Copy, Debug)]
pub(super) struct U1Gate2q {
    pub(super) g00: Complex64,
    pub(super) g11: Complex64,
    pub(super) g_mid: [[Complex64; 2]; 2],
    pub(super) is_diagonal: bool,
}

impl U1Gate2q {
    #[cfg(test)]
    #[inline(always)]
    pub(super) fn swap() -> Self {
        Self {
            g00: ONE,
            g11: ONE,
            g_mid: [[ZERO, ONE], [ONE, ZERO]],
            is_diagonal: false,
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn from_diagonal_phases(
        g00: Complex64,
        g01: Complex64,
        g10: Complex64,
        g11: Complex64,
    ) -> Self {
        Self {
            g00,
            g11,
            g_mid: [[g01, ZERO], [ZERO, g10]],
            is_diagonal: true,
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn swap_qubits(self) -> Self {
        Self {
            g00: self.g00,
            g11: self.g11,
            g_mid: [
                [self.g_mid[1][1], self.g_mid[1][0]],
                [self.g_mid[0][1], self.g_mid[0][0]],
            ],
            is_diagonal: self.is_diagonal,
        }
    }

    #[cfg(test)]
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
}

/// One layer of pairwise disjoint adjacent two-qubit `U(1)` gates.
#[derive(Debug)]
pub(super) struct U1Layer {
    pub(super) gates: Vec<(usize, U1Gate2q)>,
}

/// Planned `U(1)` conserving prefix ready for block-sparse parallel TEBD.
#[derive(Debug)]
pub(super) struct U1Plan {
    pub(super) consumed: usize,
    pub(super) init_bits: Vec<u8>,
    pub(super) global_phase: Complex64,
    pub(super) final_logical_to_site: Vec<usize>,
    pub(super) final_site_to_logical: Vec<usize>,
    pub(super) layers: Vec<U1Layer>,
    pub(super) post_diag: Vec<(usize, [Complex64; 2])>,
}

#[cfg(test)]
pub(super) use legacy_detect::detect_u1_prefix;

#[cfg(test)]
mod legacy_detect {
    use super::*;

    #[inline(always)]
    fn c_finite(z: Complex64) -> bool {
        z.re.is_finite() && z.im.is_finite()
    }

    /// Check in O(1) time without allocation whether the first instruction can open a `U(1)`
    /// conserving prefix.
    #[inline(always)]
    fn first_instruction_plausible(instruction: &Instruction) -> bool {
        match instruction {
            Instruction::Barrier { .. } => true,
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Save { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => false,
            Instruction::Gate { gate, .. } => match gate {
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
                | Gate::Cz
                | Gate::Swap
                | Gate::BatchPhase(_)
                | Gate::BatchRzz(_)
                | Gate::DiagonalBatch(_) => true,
                Gate::Rx(_) | Gate::Ry(_) => {
                    let u = gate.matrix_2x2();
                    is_1q_diag(&u) || is_1q_antidiag(&u)
                }
                Gate::Fused(u) => is_1q_diag(u) || is_1q_antidiag(u),
                Gate::MultiFused(data) => data
                    .gates
                    .first()
                    .is_none_or(|(_, u)| is_1q_diag(u) || is_1q_antidiag(u)),
                Gate::Cu(u) => is_1q_diag(u),
                Gate::Fused2q(m) => match_2q_u1(m, true, true).is_some(),
                Gate::Multi2q(data) => data
                    .gates
                    .first()
                    .is_none_or(|(_, _, m)| match_2q_u1(m, true, true).is_some()),
                Gate::H
                | Gate::SX
                | Gate::SXdg
                | Gate::Cx
                | Gate::Mcu(_)
                | Gate::QftBlock { .. }
                | Gate::PauliRot(_)
                | Gate::MultiPauliRot(_)
                | Gate::Unitary(_) => false,
            },
        }
    }

    #[inline(always)]
    fn is_1q_diag(u: &[[Complex64; 2]; 2]) -> bool {
        c_finite(u[0][0])
            && c_finite(u[0][1])
            && c_finite(u[1][0])
            && c_finite(u[1][1])
            && u[0][1].norm_sqr() <= U1_TOL_SQ
            && u[1][0].norm_sqr() <= U1_TOL_SQ
    }

    #[inline(always)]
    fn is_1q_antidiag(u: &[[Complex64; 2]; 2]) -> bool {
        c_finite(u[0][0])
            && c_finite(u[0][1])
            && c_finite(u[1][0])
            && c_finite(u[1][1])
            && u[0][0].norm_sqr() <= U1_TOL_SQ
            && u[1][1].norm_sqr() <= U1_TOL_SQ
    }

    /// Test whether unitary `m * (X^{f0} x X^{f1})` conserves `U(1)` charge for an allowed
    /// flip mask `(f0, f1)` where `f0` may be 1 only if `allow_flip0` and `f1` only if
    /// `allow_flip1`.
    #[inline]
    fn match_2q_u1(
        m: &[[Complex64; 4]; 4],
        allow_flip0: bool,
        allow_flip1: bool,
    ) -> Option<(u8, u8, U1Gate2q)> {
        for row in m {
            for &z in row {
                if !c_finite(z) {
                    return None;
                }
            }
        }
        let f0_max = u8::from(allow_flip0);
        let f1_max = u8::from(allow_flip1);
        for f0 in 0..=f0_max {
            for f1 in 0..=f1_max {
                let mask = ((f0 << 1) | f1) as usize;
                let off_ok = m[0][1 ^ mask].norm_sqr() <= U1_TOL_SQ
                    && m[0][2 ^ mask].norm_sqr() <= U1_TOL_SQ
                    && m[0][3 ^ mask].norm_sqr() <= U1_TOL_SQ
                    && m[1][mask].norm_sqr() <= U1_TOL_SQ
                    && m[1][3 ^ mask].norm_sqr() <= U1_TOL_SQ
                    && m[2][mask].norm_sqr() <= U1_TOL_SQ
                    && m[2][3 ^ mask].norm_sqr() <= U1_TOL_SQ
                    && m[3][mask].norm_sqr() <= U1_TOL_SQ
                    && m[3][1 ^ mask].norm_sqr() <= U1_TOL_SQ
                    && m[3][2 ^ mask].norm_sqr() <= U1_TOL_SQ;
                if off_ok {
                    let g01 = m[1][1 ^ mask];
                    let g02 = m[1][2 ^ mask];
                    let g10 = m[2][1 ^ mask];
                    let g11_mid = m[2][2 ^ mask];
                    let is_diagonal = g02.norm_sqr() <= U1_TOL_SQ && g10.norm_sqr() <= U1_TOL_SQ;
                    let gate = U1Gate2q {
                        g00: m[0][mask],
                        g11: m[3][3 ^ mask],
                        g_mid: if is_diagonal {
                            [[g01, ZERO], [ZERO, g11_mid]]
                        } else {
                            [[g01, g02], [g10, g11_mid]]
                        },
                        is_diagonal,
                    };
                    return Some((f0, f1, gate));
                }
            }
        }
        None
    }

    #[derive(Clone)]
    struct PlannerState {
        logical_to_site: Vec<usize>,
        site_to_logical: Vec<usize>,
        touched: Vec<bool>,
        init_bits: Vec<u8>,
        global_phase: Complex64,
        pending_diag: Vec<[Complex64; 2]>,
        occupied: Vec<bool>,
        current_layer: Vec<(usize, U1Gate2q)>,
        layers_len: usize,
        two_qubit_count: usize,
    }

    struct Planner {
        n: usize,
        state: PlannerState,
        layers: Vec<U1Layer>,
    }

    impl Planner {
        fn new(n: usize) -> Self {
            Self {
                n,
                state: PlannerState {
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
                },
                layers: Vec::new(),
            }
        }

        fn snapshot(&self) -> PlannerState {
            self.state.clone()
        }

        fn rollback(&mut self, snap: PlannerState) {
            self.layers.truncate(snap.layers_len);
            self.state = snap;
        }

        fn flush_layer(&mut self) {
            if self.state.current_layer.is_empty() {
                return;
            }
            let mut gates = std::mem::take(&mut self.state.current_layer);
            gates.sort_unstable_by_key(|&(left_site, _)| left_site);
            self.layers.push(U1Layer { gates });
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

        fn try_apply_1q(&mut self, qubit: usize, u: &[[Complex64; 2]; 2]) -> bool {
            if qubit >= self.n {
                return false;
            }
            let site = self.state.logical_to_site[qubit];
            if is_1q_diag(u) {
                self.emit_diag_1q(site, u[0][0], u[1][1]);
                return true;
            }
            if !self.state.touched[site] && is_1q_antidiag(u) {
                let old_b = self.state.init_bits[site] as usize;
                let new_b = 1 - old_b;
                self.state.global_phase *= u[new_b][old_b];
                self.state.init_bits[site] = new_b as u8;
                return true;
            }
            false
        }

        fn emit_adjacent_2q(&mut self, left_site: usize, mut gate: U1Gate2q) {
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
            self.emit_adjacent_2q(left_site, U1Gate2q::swap());
            let right_site = left_site + 1;
            let q_left = self.state.site_to_logical[left_site];
            let q_right = self.state.site_to_logical[right_site];
            self.state.site_to_logical.swap(left_site, right_site);
            self.state.logical_to_site[q_left] = right_site;
            self.state.logical_to_site[q_right] = left_site;
        }

        fn try_emit_routed_2q(&mut self, q0: usize, q1: usize, gate: U1Gate2q) -> bool {
            if q0 == q1 || q0 >= self.n || q1 >= self.n {
                return false;
            }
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
            true
        }

        fn try_apply_2q_matrix(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) -> bool {
            if q0 == q1 || q0 >= self.n || q1 >= self.n {
                return false;
            }
            let p0 = self.state.logical_to_site[q0];
            let p1 = self.state.logical_to_site[q1];
            let Some((f0, f1, gate)) =
                match_2q_u1(mat, !self.state.touched[p0], !self.state.touched[p1])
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
            self.try_emit_routed_2q(q0, q1, gate)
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
                    Gate::Z => {
                        let s = self.state.logical_to_site[targets[0]];
                        self.emit_diag_1q(s, ONE, Complex64::new(-1.0, 0.0));
                        true
                    }
                    Gate::S => {
                        let s = self.state.logical_to_site[targets[0]];
                        self.emit_diag_1q(s, ONE, Complex64::new(0.0, 1.0));
                        true
                    }
                    Gate::Sdg => {
                        let s = self.state.logical_to_site[targets[0]];
                        self.emit_diag_1q(s, ONE, Complex64::new(0.0, -1.0));
                        true
                    }
                    Gate::T | Gate::Tdg => {
                        let u = gate.matrix_2x2();
                        let s = self.state.logical_to_site[targets[0]];
                        self.emit_diag_1q(s, u[0][0], u[1][1]);
                        true
                    }
                    Gate::Rz(theta) => {
                        if !theta.is_finite() {
                            return false;
                        }
                        let u = gate.matrix_2x2();
                        let s = self.state.logical_to_site[targets[0]];
                        self.emit_diag_1q(s, u[0][0], u[1][1]);
                        true
                    }
                    Gate::P(theta) => {
                        if !theta.is_finite() {
                            return false;
                        }
                        let u = gate.matrix_2x2();
                        let s = self.state.logical_to_site[targets[0]];
                        self.emit_diag_1q(s, u[0][0], u[1][1]);
                        true
                    }
                    Gate::Rx(theta) | Gate::Ry(theta) => {
                        if !theta.is_finite() {
                            return false;
                        }
                        self.try_apply_1q(targets[0], &gate.matrix_2x2())
                    }
                    Gate::Fused(u) => self.try_apply_1q(targets[0], u),
                    Gate::MultiFused(data) => {
                        let snap = self.snapshot();
                        for &(q, ref u) in &data.gates {
                            if !self.try_apply_1q(q, u) {
                                self.rollback(snap);
                                return false;
                            }
                        }
                        true
                    }
                    Gate::Cz => self.try_emit_routed_2q(
                        targets[0],
                        targets[1],
                        U1Gate2q::from_diagonal_phases(ONE, ONE, ONE, Complex64::new(-1.0, 0.0)),
                    ),
                    Gate::Swap => self.try_emit_routed_2q(targets[0], targets[1], U1Gate2q::swap()),
                    Gate::Rzz(theta) => {
                        if !theta.is_finite() {
                            return false;
                        }
                        let half = 0.5 * theta;
                        let em = Complex64::from_polar(1.0, -half);
                        let ep = Complex64::from_polar(1.0, half);
                        self.try_emit_routed_2q(
                            targets[0],
                            targets[1],
                            U1Gate2q::from_diagonal_phases(em, ep, ep, em),
                        )
                    }
                    Gate::Cu(u) => {
                        if !is_1q_diag(u) {
                            return false;
                        }
                        self.try_emit_routed_2q(
                            targets[0],
                            targets[1],
                            U1Gate2q::from_diagonal_phases(ONE, ONE, u[0][0], u[1][1]),
                        )
                    }
                    Gate::BatchPhase(data) => {
                        let snap = self.snapshot();
                        let ctrl = targets[0];
                        for &(target, phase) in &data.phases {
                            if !c_finite(phase)
                                || !self.try_emit_routed_2q(
                                    ctrl,
                                    target,
                                    U1Gate2q::from_diagonal_phases(ONE, ONE, ONE, phase),
                                )
                            {
                                self.rollback(snap);
                                return false;
                            }
                        }
                        true
                    }
                    Gate::BatchRzz(data) => {
                        let snap = self.snapshot();
                        for &(q0, q1, theta) in &data.edges {
                            if !theta.is_finite() {
                                self.rollback(snap);
                                return false;
                            }
                            let half = 0.5 * theta;
                            let em = Complex64::from_polar(1.0, -half);
                            let ep = Complex64::from_polar(1.0, half);
                            if !self.try_emit_routed_2q(
                                q0,
                                q1,
                                U1Gate2q::from_diagonal_phases(em, ep, ep, em),
                            ) {
                                self.rollback(snap);
                                return false;
                            }
                        }
                        true
                    }
                    Gate::DiagonalBatch(data) => {
                        let snap = self.snapshot();
                        for entry in &data.entries {
                            if let Some((q, mat)) = entry.as_1q_matrix() {
                                if !self.try_apply_1q(q, &mat) {
                                    self.rollback(snap);
                                    return false;
                                }
                            } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                                if !self.try_apply_2q_matrix(q0, q1, &mat) {
                                    self.rollback(snap);
                                    return false;
                                }
                            } else {
                                self.rollback(snap);
                                return false;
                            }
                        }
                        true
                    }
                    Gate::Fused2q(mat) => self.try_apply_2q_matrix(targets[0], targets[1], mat),
                    Gate::Multi2q(data) => {
                        let snap = self.snapshot();
                        for &(q0, q1, ref mat) in &data.gates {
                            if !self.try_apply_2q_matrix(q0, q1, mat) {
                                self.rollback(snap);
                                return false;
                            }
                        }
                        true
                    }
                    Gate::H
                    | Gate::SX
                    | Gate::SXdg
                    | Gate::Cx
                    | Gate::Mcu(_)
                    | Gate::QftBlock { .. }
                    | Gate::PauliRot(_)
                    | Gate::MultiPauliRot(_)
                    | Gate::Unitary(_) => false,
                },
            }
        }

        fn finish(mut self, consumed: usize) -> Option<U1Plan> {
            if self.state.two_qubit_count < MIN_U1_2Q_GATES {
                return None;
            }
            self.flush_layer();
            let mut post_diag = Vec::new();
            for site in 0..self.n {
                let d = self.state.pending_diag[site];
                if d != [ONE, ONE] {
                    post_diag.push((site, d));
                }
            }
            Some(U1Plan {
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

    pub(in super::super) fn detect_u1_prefix(
        num_qubits: usize,
        instructions: &[Instruction],
    ) -> Option<U1Plan> {
        if num_qubits < MIN_U1_QUBITS || num_qubits > u16::MAX as usize || instructions.is_empty() {
            return None;
        }
        if !first_instruction_plausible(&instructions[0]) {
            return None;
        }
        let mut planner = Planner::new(num_qubits);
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
}
