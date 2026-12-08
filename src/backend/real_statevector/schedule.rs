//! Mixed tile stream scheduling for CPU [`super::RealStatevectorBackend`].
//!
//! Shares the pure bitmask greedy stage planner from [`crate::backend::statevector::schedule`]
//! and executes each stage inside L2 real `f64` tiles without generic tile bodies.

use crate::backend::statevector::schedule::{OPAQUE_KIND, Shape};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::{DiagEntry, Gate, pauli_rot_masks};

use super::kernels::{
    REAL_SUBCUBE_LOW_BITS, RealSubcubePlan, apply_1q_real_in_tile, apply_2q_canonical_in_tile,
    apply_cx_real_in_tile, apply_diag_real_in_tile, apply_multi_1q_real, apply_multi_2q_real,
    apply_pauli_real_in_tile, apply_swap_real_in_tile, canonicalize_2q_matrix, plan_real_subcube,
    real_high_budget_for, real_tile_bits_for, subcube_base, with_real_subcube_tile,
};
use super::{REAL_EPS, RealStatevectorBackend, c_to_real, mat2_to_real, mat4_to_real};

/// Tolerance for classifying a real gate matrix as diagonal (matches GPU `SPECIALIZE_EPS` so
/// small rotations near `REAL_EPS` are never silently elided).
const DIAG_SPECIALIZE_EPS: f64 = 1e-15;

#[cfg(feature = "parallel")]
use crate::backend::{SendMutPtr, kernel_parallel_qubits};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum RealAction {
    One(usize, [[f64; 2]; 2]),
    Two(usize, usize, [[f64; 4]; 4]),
    Cx(usize, usize),
    Swap(usize, usize),
    Diagonal(usize, usize, [f64; 4]),
    Pauli(usize, usize, f64),
    Opaque(usize),
}

impl RealAction {
    #[inline]
    fn shape(&self) -> Shape {
        let (touched, moved, kind) = match *self {
            Self::One(q, _) => (1u64 << q, 1u64 << q, 0),
            Self::Two(a, b, _) => ((1u64 << a) | (1u64 << b), (1u64 << a) | (1u64 << b), 1),
            Self::Diagonal(a, b, _) => ((1u64 << a) | (1u64 << b), 0, 2),
            Self::Pauli(x, z, _) => ((x | z) as u64, x as u64, 3),
            Self::Opaque(i) => (i as u64, 0, OPAQUE_KIND),
            Self::Cx(a, b) => ((1u64 << a) | (1u64 << b), 1u64 << b, 5),
            Self::Swap(a, b) => ((1u64 << a) | (1u64 << b), (1u64 << a) | (1u64 << b), 6),
        };
        Shape {
            touched,
            moved,
            kind,
        }
    }
}

#[inline]
fn mat_mul_2x2_real(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

#[inline]
fn push_real_one(out: &mut Vec<RealAction>, q: usize, m: [[f64; 2]; 2]) {
    if m[0][1].abs() <= DIAG_SPECIALIZE_EPS && m[1][0].abs() <= DIAG_SPECIALIZE_EPS {
        out.push(RealAction::Diagonal(
            q,
            q,
            [m[0][0], m[0][0], m[1][1], m[1][1]],
        ));
    } else {
        out.push(RealAction::One(q, m));
    }
}

#[inline]
fn push_real_two(out: &mut Vec<RealAction>, a: usize, b: usize, m: [[f64; 4]; 4]) {
    let mut is_diag = true;
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if r != c && (v.is_nan() || v.abs() > DIAG_SPECIALIZE_EPS) {
                is_diag = false;
                break;
            }
        }
        if !is_diag {
            break;
        }
    }
    if is_diag {
        out.push(RealAction::Diagonal(
            a,
            b,
            [m[0][0], m[1][1], m[2][2], m[3][3]],
        ));
    } else {
        out.push(RealAction::Two(a, b, m));
    }
}

#[inline]
fn lower_pauli_rot(
    out: &mut Vec<RealAction>,
    x: usize,
    z: usize,
    theta: f64,
    num_qubits: usize,
    low_bits: usize,
    budget: usize,
) -> bool {
    if !theta.is_finite() {
        return false;
    }
    let state_len = 1usize << num_qubits;
    if x >= state_len || z >= state_len {
        return false;
    }
    let num_y = (x & z).count_ones() as usize;
    if num_y.is_multiple_of(2) {
        let sin_h = (theta / 2.0).sin();
        if sin_h.abs() > REAL_EPS {
            return false;
        }
        if (theta / 2.0).cos() < 0.0 {
            out.push(RealAction::Diagonal(0, 0, [-1.0, -1.0, -1.0, -1.0]));
        }
        return true;
    }
    if ((x >> low_bits) as u64).count_ones() as usize > budget {
        return false;
    }
    out.push(RealAction::Pauli(x, z, theta));
    true
}

fn lower_real(
    out: &mut Vec<RealAction>,
    inst: &Instruction,
    num_qubits: usize,
    low_bits: usize,
    budget: usize,
) -> bool {
    let Instruction::Gate { gate, targets } = inst else {
        return false;
    };
    let mark = out.len();
    let ok = match gate {
        Gate::Id => true,
        Gate::X
        | Gate::Z
        | Gate::H
        | Gate::Ry(_)
        | Gate::Rx(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Fused(_) => {
            if targets.is_empty() || targets[0] >= num_qubits {
                false
            } else if let Some(rm) = mat2_to_real(&gate.matrix_2x2()) {
                push_real_one(out, targets[0], rm);
                true
            } else {
                false
            }
        }
        Gate::Cx => {
            if targets.len() < 2
                || targets[0] == targets[1]
                || targets[0] >= num_qubits
                || targets[1] >= num_qubits
            {
                false
            } else {
                out.push(RealAction::Cx(targets[0], targets[1]));
                true
            }
        }
        Gate::Swap => {
            if targets.len() < 2
                || targets[0] == targets[1]
                || targets[0] >= num_qubits
                || targets[1] >= num_qubits
            {
                false
            } else {
                out.push(RealAction::Swap(targets[0], targets[1]));
                true
            }
        }
        Gate::Cz => {
            if targets.len() < 2
                || targets[0] == targets[1]
                || targets[0] >= num_qubits
                || targets[1] >= num_qubits
            {
                false
            } else {
                out.push(RealAction::Diagonal(
                    targets[0],
                    targets[1],
                    [1.0, 1.0, 1.0, -1.0],
                ));
                true
            }
        }
        Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
            if targets.len() < 2
                || targets[0] == targets[1]
                || targets[0] >= num_qubits
                || targets[1] >= num_qubits
            {
                false
            } else if let Some(rm) = mat4_to_real(&gate.matrix_4x4()) {
                push_real_two(out, targets[0], targets[1], rm);
                true
            } else {
                false
            }
        }
        Gate::MultiFused(data) => {
            let mut ok = true;
            for &(q, ref m) in &data.gates {
                if q >= num_qubits {
                    ok = false;
                    break;
                }
                let Some(rm) = mat2_to_real(m) else {
                    ok = false;
                    break;
                };
                push_real_one(out, q, rm);
            }
            ok
        }
        Gate::Multi2q(data) => {
            let mut ok = true;
            for &(a, b, ref m) in data.gates() {
                if a == b || a >= num_qubits || b >= num_qubits {
                    ok = false;
                    break;
                }
                let Some(rm) = mat4_to_real(m) else {
                    ok = false;
                    break;
                };
                push_real_two(out, a, b, rm);
            }
            ok
        }
        Gate::BatchPhase(data) => {
            if targets.is_empty() || targets[0] >= num_qubits {
                false
            } else {
                let ctrl = targets[0];
                let mut ok = true;
                for &(q, phase) in &data.phases {
                    if q == ctrl || q >= num_qubits {
                        ok = false;
                        break;
                    }
                    let Some(r) = c_to_real(phase) else {
                        ok = false;
                        break;
                    };
                    if (r - 1.0).abs() > REAL_EPS {
                        out.push(RealAction::Diagonal(ctrl, q, [1.0, 1.0, 1.0, r]));
                    }
                }
                ok
            }
        }
        Gate::BatchRzz(data) => {
            let mut ok = true;
            for &(a, b, theta) in &data.edges {
                if a == b || a >= num_qubits || b >= num_qubits {
                    ok = false;
                    break;
                }
                let m = Gate::Rzz(theta).matrix_4x4();
                let Some(rm) = mat4_to_real(&m) else {
                    ok = false;
                    break;
                };
                push_real_two(out, a, b, rm);
            }
            ok
        }
        Gate::DiagonalBatch(data) => {
            let mut ok = true;
            for entry in &data.entries {
                match *entry {
                    DiagEntry::Phase1q { qubit, d0, d1 } => {
                        if qubit >= num_qubits {
                            ok = false;
                            break;
                        }
                        let (Some(r0), Some(r1)) = (c_to_real(d0), c_to_real(d1)) else {
                            ok = false;
                            break;
                        };
                        out.push(RealAction::Diagonal(qubit, qubit, [r0, r0, r1, r1]));
                    }
                    DiagEntry::Phase2q { q0, q1, phase } => {
                        if q0 == q1 || q0 >= num_qubits || q1 >= num_qubits {
                            ok = false;
                            break;
                        }
                        let Some(rp) = c_to_real(phase) else {
                            ok = false;
                            break;
                        };
                        out.push(RealAction::Diagonal(q0, q1, [1.0, 1.0, 1.0, rp]));
                    }
                    DiagEntry::Parity2q { q0, q1, same, diff } => {
                        if q0 == q1 || q0 >= num_qubits || q1 >= num_qubits {
                            ok = false;
                            break;
                        }
                        let (Some(rs), Some(rd)) = (c_to_real(same), c_to_real(diff)) else {
                            ok = false;
                            break;
                        };
                        out.push(RealAction::Diagonal(q0, q1, [rs, rd, rd, rs]));
                    }
                }
            }
            ok
        }
        Gate::PauliRot(data) => {
            if targets.iter().any(|&q| q >= num_qubits) {
                false
            } else {
                let (x, z, _) = pauli_rot_masks(targets, data.axes());
                lower_pauli_rot(out, x, z, data.theta, num_qubits, low_bits, budget)
            }
        }
        Gate::MultiPauliRot(data) => {
            let mut ok = true;
            for &(x, z, theta) in &data.rotations {
                if !lower_pauli_rot(out, x, z, theta, num_qubits, low_bits, budget) {
                    ok = false;
                    break;
                }
            }
            ok
        }
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Mcu(_)
        | Gate::Unitary(_)
        | Gate::QftBlock { .. } => false,
    };
    if !ok {
        out.truncate(mark);
    }
    ok
}

fn lower_stream(
    instructions: &[Instruction],
    num_qubits: usize,
    low_bits: usize,
    budget: usize,
) -> Vec<RealAction> {
    let mut out = Vec::with_capacity(instructions.len());
    for (i, inst) in instructions.iter().enumerate() {
        if !lower_real(&mut out, inst, num_qubits, low_bits, budget) {
            out.push(RealAction::Opaque(i));
        }
    }
    out
}

/// Bypass the greedy scheduler only when every non-opaque instruction is already a pure
/// `Multi2q` batch (already tiled by `apply_multi_2q_real`) or there are no tileable actions.
fn only_pretiled_multi_2q(instructions: &[Instruction], actions: &[RealAction]) -> bool {
    let has_non_opaque = actions.iter().any(|a| !matches!(a, RealAction::Opaque(_)));
    if !has_non_opaque {
        return true;
    }
    instructions.iter().all(|inst| {
        matches!(
            inst,
            Instruction::Gate {
                gate: Gate::Multi2q(_),
                ..
            } | Instruction::Barrier { .. }
        )
    }) && actions
        .iter()
        .all(|a| matches!(a, RealAction::Two(..) | RealAction::Opaque(_)))
}

#[allow(clippy::large_enum_variant)]
enum RealPrepared {
    One(usize, [[f64; 2]; 2]),
    Two(usize, usize, [[f64; 4]; 4]),
    Cx {
        ctrl_in_tile: Option<usize>,
        outer_ctrl: usize,
        tgt_bit: usize,
    },
    Swap(usize, usize),
    Diagonal {
        a_mask: usize,
        b_mask: usize,
        outer_a: usize,
        outer_b: usize,
        phases: [f64; 4],
    },
    Pauli {
        x_in_tile: usize,
        z_in_tile: usize,
        z_outer: usize,
        cos: f64,
        coeff: f64,
    },
}

#[inline(always)]
fn apply_prepared_ops(tile: &mut [f64], base: usize, ops: &[RealPrepared]) {
    for op in ops {
        match op {
            RealPrepared::One(q, m) => apply_1q_real_in_tile(tile, *q, m),
            RealPrepared::Two(lo, hi, cm) => apply_2q_canonical_in_tile(tile, *lo, *hi, cm),
            RealPrepared::Cx {
                ctrl_in_tile,
                outer_ctrl,
                tgt_bit,
            } => apply_cx_real_in_tile(tile, *ctrl_in_tile, *outer_ctrl, *tgt_bit, base),
            RealPrepared::Swap(a, b) => apply_swap_real_in_tile(tile, *a, *b),
            RealPrepared::Diagonal {
                a_mask,
                b_mask,
                outer_a,
                outer_b,
                phases,
            } => apply_diag_real_in_tile(tile, *a_mask, *b_mask, *outer_a, *outer_b, phases, base),
            RealPrepared::Pauli {
                x_in_tile,
                z_in_tile,
                z_outer,
                cos,
                coeff,
            } => {
                apply_pauli_real_in_tile(tile, *x_in_tile, *z_in_tile, *z_outer, *cos, *coeff, base)
            }
        }
    }
}

fn collapse_one_gates(actions: &[RealAction], indices: &[usize]) -> Vec<(usize, [[f64; 2]; 2])> {
    let mut gates: Vec<(usize, [[f64; 2]; 2])> = Vec::new();
    for &i in indices {
        let RealAction::One(q, m) = actions[i] else {
            unreachable!()
        };
        if let Some((_, prior)) = gates.iter_mut().find(|(target, _)| *target == q) {
            *prior = mat_mul_2x2_real(&m, prior);
        } else {
            gates.push((q, m));
        }
    }
    gates
}

impl RealStatevectorBackend {
    pub(super) fn apply_stream_cpu(&mut self, instructions: &[Instruction]) -> Result<()> {
        use crate::backend::Backend;
        let n = self.num_qubits;
        if n == 0 || n >= 64 || instructions.is_empty() {
            for inst in instructions {
                self.apply(inst)?;
            }
            return Ok(());
        }
        let low_bits = REAL_SUBCUBE_LOW_BITS.min(n);
        let budget = real_high_budget_for(n);
        let actions = lower_stream(instructions, n, low_bits, budget);
        if only_pretiled_multi_2q(instructions, &actions) {
            for inst in instructions {
                self.apply(inst)?;
            }
            return Ok(());
        }

        let mut schedule = std::mem::take(&mut self.schedule);
        if !schedule.matches_iter(actions.iter().map(RealAction::shape), n, low_bits, budget) {
            let shapes: Vec<Shape> = actions.iter().map(RealAction::shape).collect();
            schedule.update_with(&shapes, n, low_bits, budget);
        }
        let result = (|| {
            for stage in &schedule.stages {
                if let RealAction::Opaque(i) = actions[stage[0]] {
                    self.apply(&instructions[i])?;
                } else {
                    self.apply_real_mixed_stage(&actions, stage);
                }
            }
            Ok(())
        })();
        self.schedule = schedule;
        result
    }

    fn apply_real_mixed_stage(&mut self, actions: &[RealAction], indices: &[usize]) {
        let n = self.num_qubits;
        assert_eq!(
            self.amps.len(),
            1usize << n,
            "real_statevector buffer len {} != 2^{n}",
            self.amps.len()
        );
        if indices
            .iter()
            .all(|&i| matches!(actions[i], RealAction::Two(..)))
        {
            let gates: Vec<_> = indices
                .iter()
                .map(|&i| match actions[i] {
                    RealAction::Two(a, b, m) => (a, b, m),
                    _ => unreachable!(),
                })
                .collect();
            apply_multi_2q_real(&mut self.amps, n, &gates);
            return;
        }
        if indices
            .iter()
            .all(|&i| matches!(actions[i], RealAction::One(..)))
        {
            let gates = collapse_one_gates(actions, indices);
            apply_multi_1q_real(&mut self.amps, n, &gates);
            return;
        }

        let moved = indices.iter().fold(0usize, |mask, &i| {
            mask | match actions[i] {
                RealAction::One(q, _) => 1usize << q,
                RealAction::Two(a, b, _) => (1usize << a) | (1usize << b),
                RealAction::Pauli(x, _, _) => x,
                RealAction::Cx(_, b) => 1usize << b,
                RealAction::Swap(a, b) => (1usize << a) | (1usize << b),
                RealAction::Diagonal(..) | RealAction::Opaque(_) => 0,
            }
        });
        let tile_bits = real_tile_bits_for(n).min(n);
        let plan = if moved == 0 {
            RealSubcubePlan {
                tile_bits,
                low: tile_bits,
                high: smallvec::SmallVec::new(),
                map: (0..n)
                    .map(|q| if q < tile_bits { q } else { usize::MAX })
                    .collect(),
                run_offsets: smallvec::SmallVec::new(),
            }
        } else {
            let qubits: Vec<usize> = (0..n).filter(|q| ((moved >> q) & 1) != 0).collect();
            plan_real_subcube(qubits.iter().copied(), n).unwrap_or_else(|| {
                assert_eq!(
                    moved >> tile_bits,
                    0,
                    "real mixed stage exceeds tile budget"
                );
                RealSubcubePlan {
                    tile_bits,
                    low: tile_bits,
                    high: smallvec::SmallVec::new(),
                    map: (0..n)
                        .map(|q| if q < tile_bits { q } else { usize::MAX })
                        .collect(),
                    run_offsets: smallvec::SmallVec::new(),
                }
            })
        };

        let bit = |q: usize| (plan.map[q] != usize::MAX).then_some(plan.map[q]);
        let prepared: Vec<RealPrepared> = indices
            .iter()
            .map(|&i| match &actions[i] {
                RealAction::One(q, m) => RealPrepared::One(plan.map[*q], *m),
                RealAction::Two(a, b, m) => {
                    let ma = plan.map[*a];
                    let mb = plan.map[*b];
                    RealPrepared::Two(ma.min(mb), ma.max(mb), canonicalize_2q_matrix(ma, mb, m))
                }
                RealAction::Cx(a, b) => RealPrepared::Cx {
                    ctrl_in_tile: bit(*a),
                    outer_ctrl: if bit(*a).is_none() { 1usize << a } else { 0 },
                    tgt_bit: plan.map[*b],
                },
                RealAction::Swap(a, b) => RealPrepared::Swap(plan.map[*a], plan.map[*b]),
                RealAction::Diagonal(a, b, phases) => RealPrepared::Diagonal {
                    a_mask: bit(*a).map_or(0, |tb| 1usize << tb),
                    b_mask: bit(*b).map_or(0, |tb| 1usize << tb),
                    outer_a: if bit(*a).is_none() { 1usize << a } else { 0 },
                    outer_b: if bit(*b).is_none() { 1usize << b } else { 0 },
                    phases: *phases,
                },
                RealAction::Pauli(x, z, theta) => {
                    let mut x_in_tile = 0usize;
                    let mut z_in_tile = 0usize;
                    let mut z_outer = 0usize;
                    for q in 0..n {
                        if ((x >> q) & 1) != 0 {
                            x_in_tile |= 1usize << plan.map[q];
                        }
                        if ((z >> q) & 1) != 0 {
                            if let Some(tb) = bit(q) {
                                z_in_tile |= 1usize << tb;
                            } else {
                                z_outer |= 1usize << q;
                            }
                        }
                    }
                    let num_y = (x & z).count_ones() as usize;
                    let cos = (theta / 2.0).cos();
                    let sin = (theta / 2.0).sin();
                    let coeff = if ((num_y - 1) / 2).is_multiple_of(2) {
                        sin
                    } else {
                        -sin
                    };
                    RealPrepared::Pauli {
                        x_in_tile,
                        z_in_tile,
                        z_outer,
                        cos,
                        coeff,
                    }
                }
                RealAction::Opaque(_) => unreachable!(),
            })
            .collect();

        if plan.high.is_empty() {
            let tile_len = 1usize << plan.tile_bits;
            #[cfg(feature = "parallel")]
            if n >= kernel_parallel_qubits() && self.amps.len() > tile_len {
                self.amps
                    .par_chunks_exact_mut(tile_len)
                    .enumerate()
                    .for_each(|(ti, tile)| {
                        if tile.iter().all(|&a| a == 0.0) {
                            return;
                        }
                        apply_prepared_ops(tile, ti * tile_len, &prepared);
                    });
                return;
            }
            for (ti, tile) in self.amps.chunks_exact_mut(tile_len).enumerate() {
                if tile.iter().all(|&a| a == 0.0) {
                    continue;
                }
                apply_prepared_ops(tile, ti * tile_len, &prepared);
            }
            return;
        }

        let rest = plan.rest(n);
        let n_outer = 1usize << rest.len();
        let run = 1usize << plan.low;
        let active_len = plan.run_offsets.len() << plan.low;

        let run_one = |base: usize, state_ptr: *mut f64| {
            with_real_subcube_tile(plan.tile_bits, |tile| {
                for (c, &off) in plan.run_offsets.iter().enumerate() {
                    // SAFETY: `base | off + run <= amps.len()` and distinct `outer` values
                    // address provably disjoint subcubes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            state_ptr.add(base | off),
                            tile.as_mut_ptr().add(c << plan.low),
                            run,
                        );
                    }
                }
                if tile[..active_len].iter().all(|&a| a == 0.0) {
                    return;
                }
                apply_prepared_ops(&mut tile[..active_len], base, &prepared);
                for (c, &off) in plan.run_offsets.iter().enumerate() {
                    // SAFETY: same disjoint subcube invariant as the gather loop above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            tile.as_ptr().add(c << plan.low),
                            state_ptr.add(base | off),
                            run,
                        );
                    }
                }
            });
        };

        #[cfg(feature = "parallel")]
        if n >= kernel_parallel_qubits() && n_outer >= 4 {
            let ptr = SendMutPtr(self.amps.as_mut_ptr());
            (0..n_outer).into_par_iter().for_each(|outer| {
                run_one(subcube_base(&rest, outer), ptr.ptr());
            });
            return;
        }

        let ptr = self.amps.as_mut_ptr();
        for outer in 0..n_outer {
            run_one(subcube_base(&rest, outer), ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::kernels;
    use super::*;

    #[test]
    fn real_tile_geometry_is_in_bounds() {
        for n in 14..=26 {
            let bits = kernels::real_tile_bits_for(n);
            let budget = kernels::real_high_budget_for(n);
            assert!((kernels::REAL_MIN_TILE_BITS..=kernels::REAL_MAX_TILE_BITS).contains(&bits));
            assert_eq!(budget, bits - REAL_SUBCUBE_LOW_BITS);
        }
    }
}
