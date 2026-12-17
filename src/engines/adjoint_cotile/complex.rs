//! Complex statevector cache-tiled CPU adjoint backward sweep.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::Backend;
use crate::backend::pauli_eval::pauli_sandwiches_from_masks;
use crate::backend::simd::{PreparedGate1q, PreparedGate2q};
use crate::backend::statevector::StatevectorBackend;
use crate::backend::statevector::kernels::{TiledPauliRot, subcube_base};
#[cfg(feature = "parallel")]
use crate::backend::{SendMutPtr, kernel_parallel_qubits};
use crate::circuit::parameter::angle_of;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{Footprint, inverse_instruction};
use crate::error::Result;
use crate::gates::{
    Gate, MULTI_2Q_HIGH_BUDGET, is_diagonal_2x2, multi_2q_low_bits, pauli_rot_masks,
};

use super::{
    ScheduledStage, StageGeometry, SubcubeGeometry, TileBudget, complex_cotile_bits_for, fits_tile,
    instruction_qubits, schedule_cotile_stages, with_complex_cotile_pair,
};

// Complex CPU tiled adjoint.

fn complex_tileable_moved(inst: &Instruction, budget: TileBudget) -> Option<usize> {
    let Instruction::Gate { gate, targets } = inst else {
        return None;
    };
    let moved = match gate {
        Gate::Id => return Some(0),
        Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => 0,
        Gate::Cz | Gate::Rzz(_) => 0,
        Gate::X | Gate::Y | Gate::H | Gate::SX | Gate::SXdg | Gate::Rx(_) | Gate::Ry(_) => {
            1usize << targets[0]
        }
        Gate::Fused(m) => {
            if is_diagonal_2x2(m) {
                0
            } else {
                1usize << targets[0]
            }
        }
        Gate::Cx => 1usize << targets[1],
        Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => {
            (1usize << targets[0]) | (1usize << targets[1])
        }
        Gate::PauliRot(data) => {
            let (xmask, _, _) = pauli_rot_masks(targets, &data.axes);
            xmask
        }
        Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => return None,
    };
    fits_tile(moved, budget).then_some(moved)
}

#[derive(Clone, Copy)]
enum ComplexTileSandwich {
    ZOuter {
        outer_z: usize,
    },
    Z1 {
        local_q: usize,
        outer_z: usize,
    },
    X1 {
        local_q: usize,
    },
    Y1 {
        local_q: usize,
    },
    General {
        local_x: usize,
        local_z: usize,
        outer_z: usize,
        num_y: u32,
    },
}

impl ComplexTileSandwich {
    fn from_masks(
        xmask: usize,
        zmask: usize,
        num_y: u32,
        num_qubits: usize,
        geom: &StageGeometry,
    ) -> Self {
        let mut local_x = 0usize;
        let mut local_z = 0usize;
        let mut outer_z = 0usize;
        for q in 0..num_qubits {
            if ((xmask >> q) & 1) != 0 {
                let b = geom.tile_bit(q).expect("generator X qubit mapped in tile");
                local_x |= 1usize << b;
            }
            if ((zmask >> q) & 1) != 0 {
                if let Some(b) = geom.tile_bit(q) {
                    local_z |= 1usize << b;
                } else {
                    outer_z |= 1usize << q;
                }
            }
        }
        if local_x == 0 && num_y == 0 {
            if local_z == 0 {
                return Self::ZOuter { outer_z };
            }
            if local_z.is_power_of_two() {
                return Self::Z1 {
                    local_q: local_z.trailing_zeros() as usize,
                    outer_z,
                };
            }
        }
        if outer_z == 0 && local_x.is_power_of_two() {
            let lq = local_x.trailing_zeros() as usize;
            if local_z == 0 && num_y == 0 {
                return Self::X1 { local_q: lq };
            }
            if local_z == local_x && num_y == 1 {
                return Self::Y1 { local_q: lq };
            }
        }
        Self::General {
            local_x,
            local_z,
            outer_z,
            num_y,
        }
    }

    #[inline(always)]
    fn eval(self, lam: &[Complex64], phi: &[Complex64], base: usize) -> f64 {
        match self {
            Self::ZOuter { outer_z } => {
                let mut acc = 0.0f64;
                for (l, p) in lam.iter().zip(phi) {
                    acc += l.re * p.im - l.im * p.re;
                }
                if ((base & outer_z).count_ones() & 1) == 1 {
                    -acc
                } else {
                    acc
                }
            }
            Self::Z1 { local_q, outer_z } => {
                let step = 1usize << local_q;
                let block = step << 1;
                let mut acc = 0.0f64;
                for (l_blk, p_blk) in lam.chunks_exact(block).zip(phi.chunks_exact(block)) {
                    for (l, p) in l_blk[..step].iter().zip(&p_blk[..step]) {
                        acc += l.re * p.im - l.im * p.re;
                    }
                    for (l, p) in l_blk[step..].iter().zip(&p_blk[step..]) {
                        acc -= l.re * p.im - l.im * p.re;
                    }
                }
                if ((base & outer_z).count_ones() & 1) == 1 {
                    -acc
                } else {
                    acc
                }
            }
            Self::X1 { local_q } => {
                let step = 1usize << local_q;
                let block = step << 1;
                let mut acc = 0.0f64;
                for (l_blk, p_blk) in lam.chunks_exact(block).zip(phi.chunks_exact(block)) {
                    let (l0, l1) = l_blk.split_at(step);
                    let (p0, p1) = p_blk.split_at(step);
                    for ((&a0, &a1), (&b0, &b1)) in l0.iter().zip(l1).zip(p0.iter().zip(p1)) {
                        acc += (a1.re * b0.im - a1.im * b0.re) + (a0.re * b1.im - a0.im * b1.re);
                    }
                }
                acc
            }
            Self::Y1 { local_q } => {
                let step = 1usize << local_q;
                let block = step << 1;
                let mut acc = 0.0f64;
                for (l_blk, p_blk) in lam.chunks_exact(block).zip(phi.chunks_exact(block)) {
                    let (l0, l1) = l_blk.split_at(step);
                    let (p0, p1) = p_blk.split_at(step);
                    for ((&a0, &a1), (&b0, &b1)) in l0.iter().zip(l1).zip(p0.iter().zip(p1)) {
                        acc += (a1.re * b0.re + a1.im * b0.im) - (a0.re * b1.re + a0.im * b1.im);
                    }
                }
                acc
            }
            Self::General {
                local_x,
                local_z,
                outer_z,
                num_y,
            } => {
                let outer_odd = ((base & outer_z).count_ones() & 1) == 1;
                let mut acc = 0.0f64;
                if num_y.is_multiple_of(2) {
                    for (i, &p) in phi.iter().enumerate() {
                        let l = lam[i ^ local_x];
                        let v = l.re * p.im - l.im * p.re;
                        if ((i & local_z).count_ones() & 1) == 1 {
                            acc -= v;
                        } else {
                            acc += v;
                        }
                    }
                    let y_neg = (num_y % 4) == 2;
                    if y_neg ^ outer_odd { -acc } else { acc }
                } else {
                    for (i, &p) in phi.iter().enumerate() {
                        let l = lam[i ^ local_x];
                        let v = l.re * p.re + l.im * p.im;
                        if ((i & local_z).count_ones() & 1) == 1 {
                            acc -= v;
                        } else {
                            acc += v;
                        }
                    }
                    let y_neg = (num_y % 4) == 3;
                    if y_neg ^ outer_odd { -acc } else { acc }
                }
            }
        }
    }
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum PreparedComplexInv {
    One(usize, PreparedGate1q),
    Two(usize, usize, PreparedGate2q),
    Diag1 {
        local_q: Option<usize>,
        outer_mask: usize,
        d0: Complex64,
        d1: Complex64,
    },
    Cz {
        a_mask: usize,
        b_mask: usize,
        outer_a: usize,
        outer_b: usize,
    },
    Pauli(TiledPauliRot),
    Cx {
        control: usize,
        outer: usize,
        target: usize,
    },
    Swap(usize, usize),
}

#[derive(Clone, Copy)]
enum ComplexPatchKind {
    Rx,
    Ry,
    Rz,
    Phase,
    Rzz,
    PauliRot,
}

#[derive(Clone, Copy)]
struct ComplexAnglePatch {
    op_idx: usize,
    inst_idx: usize,
    kind: ComplexPatchKind,
}

#[derive(Clone)]
struct ComplexTileOp {
    eval: Option<(usize, ComplexTileSandwich)>,
    inv: Option<PreparedComplexInv>,
}

#[derive(Clone)]
enum ComplexCoTileStep {
    Tile {
        geometry: StageGeometry,
        ops: Vec<ComplexTileOp>,
        has_inv: bool,
        grad_sweep_indices: Vec<usize>,
        angle_patches: Vec<ComplexAnglePatch>,
    },
    Global {
        sweep_idx: usize,
        inst_idx: usize,
        eval: Option<(usize, usize, u32)>,
        invert: bool,
    },
}

/// Precomputed CPU complex tiled backward sweep plan, reusable across parameter bindings
/// via [`patch_angles`](Self::patch_angles).
#[derive(Clone)]
pub(crate) struct ComplexCoTilePlan {
    num_qubits: usize,
    steps: Vec<ComplexCoTileStep>,
}

fn build_complex_inv_op(
    inst: &Instruction,
    geom: &StageGeometry,
) -> (PreparedComplexInv, Option<ComplexPatchKind>) {
    let Instruction::Gate { gate, targets } = inst else {
        unreachable!("the light cone keeps gate instructions only")
    };
    let inv_inst = inverse_instruction(inst);
    let Instruction::Gate { gate: inv_gate, .. } = &inv_inst else {
        unreachable!("inverse of gate is gate")
    };
    match gate {
        Gate::Rx(_) => {
            let lq = geom.tile_bit(targets[0]).expect("Rx qubit in tile");
            (
                PreparedComplexInv::One(lq, PreparedGate1q::new(&inv_gate.matrix_2x2())),
                Some(ComplexPatchKind::Rx),
            )
        }
        Gate::Ry(_) => {
            let lq = geom.tile_bit(targets[0]).expect("Ry qubit in tile");
            (
                PreparedComplexInv::One(lq, PreparedGate1q::new(&inv_gate.matrix_2x2())),
                Some(ComplexPatchKind::Ry),
            )
        }
        Gate::Rz(theta) => (
            PreparedComplexInv::Pauli(TiledPauliRot::new(0, 1usize << targets[0], -theta, |q| {
                geom.tile_bit(q)
            })),
            Some(ComplexPatchKind::Rz),
        ),
        Gate::P(theta) => {
            let q = targets[0];
            let (sn, cs) = (-theta).sin_cos();
            let local_q = geom.tile_bit(q);
            let outer_mask = if local_q.is_none() { 1usize << q } else { 0 };
            (
                PreparedComplexInv::Diag1 {
                    local_q,
                    outer_mask,
                    d0: Complex64::new(1.0, 0.0),
                    d1: Complex64::new(cs, sn),
                },
                Some(ComplexPatchKind::Phase),
            )
        }
        Gate::Rzz(theta) => (
            PreparedComplexInv::Pauli(TiledPauliRot::new(
                0,
                (1usize << targets[0]) | (1usize << targets[1]),
                -theta,
                |q| geom.tile_bit(q),
            )),
            Some(ComplexPatchKind::Rzz),
        ),
        Gate::PauliRot(data) => {
            let (xmask, zmask, _) = pauli_rot_masks(targets, &data.axes);
            (
                PreparedComplexInv::Pauli(TiledPauliRot::new(xmask, zmask, -data.theta, |q| {
                    geom.tile_bit(q)
                })),
                Some(ComplexPatchKind::PauliRot),
            )
        }
        Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg => {
            let q = targets[0];
            let m = inv_gate.matrix_2x2();
            let local_q = geom.tile_bit(q);
            let outer_mask = if local_q.is_none() { 1usize << q } else { 0 };
            (
                PreparedComplexInv::Diag1 {
                    local_q,
                    outer_mask,
                    d0: m[0][0],
                    d1: m[1][1],
                },
                None,
            )
        }
        Gate::Fused(_) => {
            let q = targets[0];
            let m = inv_gate.matrix_2x2();
            if is_diagonal_2x2(&m) {
                let local_q = geom.tile_bit(q);
                let outer_mask = if local_q.is_none() { 1usize << q } else { 0 };
                (
                    PreparedComplexInv::Diag1 {
                        local_q,
                        outer_mask,
                        d0: m[0][0],
                        d1: m[1][1],
                    },
                    None,
                )
            } else {
                let lq = geom.tile_bit(q).expect("Fused qubit in tile");
                (PreparedComplexInv::One(lq, PreparedGate1q::new(&m)), None)
            }
        }
        Gate::X | Gate::Y | Gate::H | Gate::SX | Gate::SXdg => {
            let lq = geom.tile_bit(targets[0]).expect("1q qubit in tile");
            (
                PreparedComplexInv::One(lq, PreparedGate1q::new(&inv_gate.matrix_2x2())),
                None,
            )
        }
        Gate::Cz => {
            let a = targets[0];
            let b = targets[1];
            let a_bit = geom.tile_bit(a);
            let b_bit = geom.tile_bit(b);
            (
                PreparedComplexInv::Cz {
                    a_mask: a_bit.map_or(0, |t| 1usize << t),
                    b_mask: b_bit.map_or(0, |t| 1usize << t),
                    outer_a: if a_bit.is_none() { 1usize << a } else { 0 },
                    outer_b: if b_bit.is_none() { 1usize << b } else { 0 },
                },
                None,
            )
        }
        Gate::Cx => {
            let c = targets[0];
            let t = targets[1];
            let c_bit = geom.tile_bit(c);
            let t_bit = geom.tile_bit(t).expect("Cx target in tile");
            (
                PreparedComplexInv::Cx {
                    control: c_bit.map_or(0, |b| 1usize << b),
                    outer: if c_bit.is_none() { 1usize << c } else { 0 },
                    target: 1usize << t_bit,
                },
                None,
            )
        }
        Gate::Swap => {
            let a = geom.tile_bit(targets[0]).expect("Swap q0 in tile");
            let b = geom.tile_bit(targets[1]).expect("Swap q1 in tile");
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            (PreparedComplexInv::Swap(1usize << lo, 1usize << hi), None)
        }
        Gate::Cu(_) | Gate::Fused2q(_) => {
            let a = geom.tile_bit(targets[0]).expect("2q q0 in tile");
            let b = geom.tile_bit(targets[1]).expect("2q q1 in tile");
            (
                PreparedComplexInv::Two(a, b, PreparedGate2q::new(&inv_gate.matrix_4x4())),
                None,
            )
        }
        Gate::Id
        | Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => unreachable!("non-tileable gate reached tile builder"),
    }
}

#[inline(always)]
fn apply_complex_inv(tile: &mut [Complex64], bits: usize, base: usize, inv: &PreparedComplexInv) {
    match inv {
        PreparedComplexInv::One(q, gate) => gate.apply_tiled(tile, *q),
        PreparedComplexInv::Two(a, b, gate) => gate.apply_tiled(tile, bits, *a, *b),
        PreparedComplexInv::Pauli(rot) => rot.apply(tile, base),
        PreparedComplexInv::Diag1 {
            local_q,
            outer_mask,
            d0,
            d1,
        } => match *local_q {
            None => {
                let phase = if (base & *outer_mask) != 0 { *d1 } else { *d0 };
                if phase != Complex64::new(1.0, 0.0) {
                    for v in tile {
                        *v *= phase;
                    }
                }
            }
            Some(lq) => {
                let step = 1usize << lq;
                let block = step << 1;
                let p0 = *d0;
                let p1 = *d1;
                let do_0 = p0 != Complex64::new(1.0, 0.0);
                let do_1 = p1 != Complex64::new(1.0, 0.0);
                for blk in tile.chunks_exact_mut(block) {
                    if do_0 {
                        for v in &mut blk[..step] {
                            *v *= p0;
                        }
                    }
                    if do_1 {
                        for v in &mut blk[step..] {
                            *v *= p1;
                        }
                    }
                }
            }
        },
        PreparedComplexInv::Cz {
            a_mask,
            b_mask,
            outer_a,
            outer_b,
        } => {
            if (*outer_a != 0 && (base & *outer_a) == 0)
                || (*outer_b != 0 && (base & *outer_b) == 0)
            {
                return;
            }
            let a = *a_mask;
            let b = *b_mask;
            if a == 0 && b == 0 {
                for v in tile {
                    *v = -*v;
                }
            } else if a == 0 || b == 0 {
                let step = a | b;
                for blk in tile.chunks_exact_mut(step << 1) {
                    for v in &mut blk[step..] {
                        *v = -*v;
                    }
                }
            } else {
                let lo = a.min(b);
                let hi = a.max(b);
                for hi_blk in tile.chunks_exact_mut(hi << 1) {
                    for lo_blk in hi_blk[hi..].chunks_exact_mut(lo << 1) {
                        for v in &mut lo_blk[lo..] {
                            *v = -*v;
                        }
                    }
                }
            }
        }
        PreparedComplexInv::Cx {
            control,
            outer,
            target,
        } => {
            let control = *control;
            let outer = *outer;
            let target = *target;
            if outer != 0 {
                if (base & outer) == 0 {
                    return;
                }
                for pair in tile.chunks_exact_mut(target << 1) {
                    let (lo, hi) = pair.split_at_mut(target);
                    lo.swap_with_slice(hi);
                }
            } else if control > target {
                for blk in tile.chunks_exact_mut(control << 1) {
                    for pair in blk[control..].chunks_exact_mut(target << 1) {
                        let (lo, hi) = pair.split_at_mut(target);
                        lo.swap_with_slice(hi);
                    }
                }
            } else {
                for pair in tile.chunks_exact_mut(target << 1) {
                    let (t0, t1) = pair.split_at_mut(target);
                    for (c0, c1) in t0
                        .chunks_exact_mut(control << 1)
                        .zip(t1.chunks_exact_mut(control << 1))
                    {
                        c0[control..].swap_with_slice(&mut c1[control..]);
                    }
                }
            }
        }
        PreparedComplexInv::Swap(lo, hi) => {
            let lo = *lo;
            let hi = *hi;
            for pair in tile.chunks_exact_mut(hi << 1) {
                let (h0, h1) = pair.split_at_mut(hi);
                for (c0, c1) in h0
                    .chunks_exact_mut(lo << 1)
                    .zip(h1.chunks_exact_mut(lo << 1))
                {
                    c0[lo..].swap_with_slice(&mut c1[..lo]);
                }
            }
        }
    }
}

#[inline(always)]
fn run_complex_tile_ops(
    tile_phi: &mut [Complex64],
    tile_lam: &mut [Complex64],
    bits: usize,
    base: usize,
    ops: &[ComplexTileOp],
    has_inv: bool,
    grads: &mut [f64],
) -> (bool, bool) {
    let phi_zero = tile_phi.iter().all(|z| z.re == 0.0 && z.im == 0.0);
    let lam_zero = tile_lam.iter().all(|z| z.re == 0.0 && z.im == 0.0);
    if !has_inv {
        if phi_zero || lam_zero {
            return (false, false);
        }
        for op in ops {
            if let Some((gidx, sw)) = op.eval {
                grads[gidx] += sw.eval(tile_lam, tile_phi, base);
            }
        }
        return (false, false);
    }
    if phi_zero && lam_zero {
        return (false, false);
    }
    if phi_zero {
        for op in ops {
            if let Some(inv) = &op.inv {
                apply_complex_inv(tile_lam, bits, base, inv);
            }
        }
        return (false, true);
    }
    if lam_zero {
        for op in ops {
            if let Some(inv) = &op.inv {
                apply_complex_inv(tile_phi, bits, base, inv);
            }
        }
        return (true, false);
    }
    for op in ops {
        if let Some((gidx, sw)) = op.eval {
            grads[gidx] += sw.eval(tile_lam, tile_phi, base);
        }
        if let Some(inv) = &op.inv {
            apply_complex_inv(tile_phi, bits, base, inv);
            apply_complex_inv(tile_lam, bits, base, inv);
        }
    }
    (true, true)
}

impl ComplexCoTilePlan {
    pub(crate) fn build(circuit: &Circuit, sweep: &[usize], trainable: &[bool]) -> Self {
        let n = circuit.num_qubits;
        let tile_bits = complex_cotile_bits_for(n).min(n);
        let low_bits = multi_2q_low_bits().min(tile_bits.saturating_sub(1));
        let high_budget = tile_bits.saturating_sub(low_bits).min(MULTI_2Q_HIGH_BUDGET);
        Self::build_with(
            circuit,
            sweep,
            trainable,
            TileBudget {
                tile_bits,
                low_bits,
                high_budget,
            },
        )
    }

    pub(super) fn build_with(
        circuit: &Circuit,
        sweep: &[usize],
        trainable: &[bool],
        budget: TileBudget,
    ) -> Self {
        let n = circuit.num_qubits;
        let len = sweep.len();
        let mut qubits_of = Vec::with_capacity(len);
        let mut is_id = Vec::with_capacity(len);
        let mut tileable_moved = Vec::with_capacity(len);
        for &inst_idx in sweep {
            let inst = &circuit.instructions[inst_idx];
            qubits_of.push(instruction_qubits(inst));
            is_id.push(matches!(inst, Instruction::Gate { gate: Gate::Id, .. }));
            tileable_moved.push(complex_tileable_moved(inst, budget));
        }

        let scheduled =
            schedule_cotile_stages(n, &qubits_of, trainable, &is_id, &tileable_moved, budget);

        let mut steps = Vec::with_capacity(scheduled.len());
        for stage in scheduled {
            match stage {
                ScheduledStage::Global {
                    sweep_idx,
                    eval,
                    invert,
                } => {
                    let inst_idx = sweep[sweep_idx];
                    let eval_masks = eval.then(|| {
                        let Instruction::Gate { gate, targets } = &circuit.instructions[inst_idx]
                        else {
                            unreachable!("the light cone keeps gate instructions only")
                        };
                        let f = Footprint::of(gate, targets);
                        (f.xmask, f.zmask, f.num_y)
                    });
                    steps.push(ComplexCoTileStep::Global {
                        sweep_idx,
                        inst_idx,
                        eval: eval_masks,
                        invert,
                    });
                }
                ScheduledStage::Tile { geometry, ops } => {
                    let mut tile_ops = Vec::with_capacity(ops.len());
                    let mut grad_sweep_indices = Vec::new();
                    let mut angle_patches = Vec::new();
                    for op in ops {
                        let inst_idx = sweep[op.sweep_idx];
                        let inst = &circuit.instructions[inst_idx];
                        let eval = op.eval.then(|| {
                            let Instruction::Gate { gate, targets } = inst else {
                                unreachable!("the light cone keeps gate instructions only")
                            };
                            let f = Footprint::of(gate, targets);
                            let gidx = grad_sweep_indices.len();
                            grad_sweep_indices.push(op.sweep_idx);
                            let sw = ComplexTileSandwich::from_masks(
                                f.xmask, f.zmask, f.num_y, n, &geometry,
                            );
                            (gidx, sw)
                        });
                        let inv = op.invert.then(|| {
                            let (inv_op, patch_kind) = build_complex_inv_op(inst, &geometry);
                            if op.eval
                                && let Some(kind) = patch_kind
                            {
                                angle_patches.push(ComplexAnglePatch {
                                    op_idx: tile_ops.len(),
                                    inst_idx,
                                    kind,
                                });
                            }
                            inv_op
                        });
                        tile_ops.push(ComplexTileOp { eval, inv });
                    }
                    let has_inv = tile_ops.iter().any(|op| op.inv.is_some());
                    steps.push(ComplexCoTileStep::Tile {
                        geometry,
                        ops: tile_ops,
                        has_inv,
                        grad_sweep_indices,
                        angle_patches,
                    });
                }
            }
        }

        Self {
            num_qubits: n,
            steps,
        }
    }

    /// Update parameterized inverse ops in place from the currently bound `circuit`.
    pub(crate) fn patch_angles(&mut self, circuit: &Circuit) {
        for step in &mut self.steps {
            let ComplexCoTileStep::Tile {
                ops, angle_patches, ..
            } = step
            else {
                continue;
            };
            for patch in angle_patches.iter() {
                let theta = angle_of(&circuit.instructions[patch.inst_idx]);
                let Some(inv) = ops[patch.op_idx].inv.as_mut() else {
                    continue;
                };
                match (patch.kind, inv) {
                    (ComplexPatchKind::Rx, PreparedComplexInv::One(_, gate)) => {
                        *gate = PreparedGate1q::new(&Gate::Rx(-theta).matrix_2x2());
                    }
                    (ComplexPatchKind::Ry, PreparedComplexInv::One(_, gate)) => {
                        *gate = PreparedGate1q::new(&Gate::Ry(-theta).matrix_2x2());
                    }
                    (ComplexPatchKind::Rz, PreparedComplexInv::Pauli(rot))
                    | (ComplexPatchKind::Rzz, PreparedComplexInv::Pauli(rot))
                    | (ComplexPatchKind::PauliRot, PreparedComplexInv::Pauli(rot)) => {
                        rot.set_theta(-theta);
                    }
                    (ComplexPatchKind::Phase, PreparedComplexInv::Diag1 { d1, .. }) => {
                        let (sn, cs) = (-theta).sin_cos();
                        *d1 = Complex64::new(cs, sn);
                    }
                    _ => unreachable!("angle patch kind matches inverse op variant"),
                }
            }
        }
    }

    /// Execute the tiled backward sweep on `phi` and `lambda`, accumulating exact
    /// gradients via `accumulate(sweep_idx, im_val)`.
    pub(crate) fn execute(
        &self,
        circuit: &Circuit,
        phi: &mut StatevectorBackend,
        lambda: &mut StatevectorBackend,
        mut accumulate: impl FnMut(usize, f64),
    ) -> Result<()> {
        let n = self.num_qubits;
        let expected_len = 1usize << n;
        for step in &self.steps {
            match step {
                ComplexCoTileStep::Global {
                    sweep_idx,
                    inst_idx,
                    eval,
                    invert,
                } => {
                    if let Some(masks) = *eval {
                        let vals = pauli_sandwiches_from_masks(
                            lambda.state_vector(),
                            phi.state_vector(),
                            &[masks],
                        );
                        accumulate(*sweep_idx, vals[0].im);
                    }
                    if *invert {
                        let inv = [inverse_instruction(&circuit.instructions[*inst_idx])];
                        phi.apply_instructions(&inv)?;
                        lambda.apply_instructions(&inv)?;
                    }
                }
                ComplexCoTileStep::Tile {
                    geometry,
                    ops,
                    has_inv,
                    grad_sweep_indices,
                    ..
                } => {
                    let num_grads = grad_sweep_indices.len();
                    let tile_bits = geometry.tile_bits();
                    let phi_slice = phi.state_vector_mut();
                    let lam_slice = lambda.state_vector_mut();
                    assert_eq!(
                        phi_slice.len(),
                        expected_len,
                        "complex cotile phi buffer len {} != 2^{n}",
                        phi_slice.len()
                    );
                    assert_eq!(
                        lam_slice.len(),
                        expected_len,
                        "complex cotile lambda buffer len {} != 2^{n}",
                        lam_slice.len()
                    );

                    let grads = match geometry {
                        StageGeometry::Contiguous { tile_bits } => {
                            let tile_len = 1usize << *tile_bits;
                            #[cfg(feature = "parallel")]
                            let par = n >= kernel_parallel_qubits() && phi_slice.len() > tile_len;
                            #[cfg(not(feature = "parallel"))]
                            let par = false;

                            if par {
                                #[cfg(feature = "parallel")]
                                {
                                    phi_slice
                                        .par_chunks_exact_mut(tile_len)
                                        .zip(lam_slice.par_chunks_exact_mut(tile_len))
                                        .enumerate()
                                        .fold(
                                            || vec![0.0f64; num_grads],
                                            |mut acc, (chunk_idx, (p_tile, l_tile))| {
                                                run_complex_tile_ops(
                                                    p_tile,
                                                    l_tile,
                                                    *tile_bits,
                                                    chunk_idx * tile_len,
                                                    ops,
                                                    *has_inv,
                                                    &mut acc,
                                                );
                                                acc
                                            },
                                        )
                                        .reduce(
                                            || vec![0.0f64; num_grads],
                                            |mut a, b| {
                                                for (dst, src) in a.iter_mut().zip(b) {
                                                    *dst += src;
                                                }
                                                a
                                            },
                                        )
                                }
                                #[cfg(not(feature = "parallel"))]
                                unreachable!()
                            } else {
                                let mut acc = vec![0.0f64; num_grads];
                                for (chunk_idx, (p_tile, l_tile)) in phi_slice
                                    .chunks_exact_mut(tile_len)
                                    .zip(lam_slice.chunks_exact_mut(tile_len))
                                    .enumerate()
                                {
                                    run_complex_tile_ops(
                                        p_tile,
                                        l_tile,
                                        *tile_bits,
                                        chunk_idx * tile_len,
                                        ops,
                                        *has_inv,
                                        &mut acc,
                                    );
                                }
                                acc
                            }
                        }
                        StageGeometry::Subcube(sub) => {
                            let SubcubeGeometry {
                                plan,
                                rest,
                                run_offsets,
                            } = sub.as_ref();
                            let n_outer = 1usize << rest.len();
                            let run = 1usize << plan.low;
                            let run_one =
                                |base: usize,
                                 phi_ptr: *mut Complex64,
                                 lam_ptr: *mut Complex64,
                                 acc: &mut [f64]| {
                                    with_complex_cotile_pair(tile_bits, |t_phi, t_lam| {
                                        for (c, &off) in run_offsets.iter().enumerate() {
                                            // SAFETY: `phi_slice` and `lam_slice` were asserted to have
                                            // length `2^n`, `base | off` is aligned to `run` within
                                            // `2^n`, and distinct `outer` indices address disjoint
                                            // subcubes.
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    phi_ptr.add(base | off),
                                                    t_phi.as_mut_ptr().add(c << plan.low),
                                                    run,
                                                );
                                                std::ptr::copy_nonoverlapping(
                                                    lam_ptr.add(base | off),
                                                    t_lam.as_mut_ptr().add(c << plan.low),
                                                    run,
                                                );
                                            }
                                        }
                                        let (write_phi, write_lam) = run_complex_tile_ops(
                                            t_phi, t_lam, tile_bits, base, ops, *has_inv, acc,
                                        );
                                        if write_phi {
                                            for (c, &off) in run_offsets.iter().enumerate() {
                                                // SAFETY: same disjoint subcube invariant as gather.
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        t_phi.as_ptr().add(c << plan.low),
                                                        phi_ptr.add(base | off),
                                                        run,
                                                    );
                                                }
                                            }
                                        }
                                        if write_lam {
                                            for (c, &off) in run_offsets.iter().enumerate() {
                                                // SAFETY: same disjoint subcube invariant as gather.
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        t_lam.as_ptr().add(c << plan.low),
                                                        lam_ptr.add(base | off),
                                                        run,
                                                    );
                                                }
                                            }
                                        }
                                    });
                                };

                            #[cfg(feature = "parallel")]
                            let par = n >= kernel_parallel_qubits() && n_outer >= 4;
                            #[cfg(not(feature = "parallel"))]
                            let par = false;

                            if par {
                                #[cfg(feature = "parallel")]
                                {
                                    let p_ptr = SendMutPtr(phi_slice.as_mut_ptr());
                                    let l_ptr = SendMutPtr(lam_slice.as_mut_ptr());
                                    (0..n_outer)
                                        .into_par_iter()
                                        .fold(
                                            || vec![0.0f64; num_grads],
                                            |mut acc, outer| {
                                                run_one(
                                                    subcube_base(rest, outer),
                                                    p_ptr.ptr(),
                                                    l_ptr.ptr(),
                                                    &mut acc,
                                                );
                                                acc
                                            },
                                        )
                                        .reduce(
                                            || vec![0.0f64; num_grads],
                                            |mut a, b| {
                                                for (dst, src) in a.iter_mut().zip(b) {
                                                    *dst += src;
                                                }
                                                a
                                            },
                                        )
                                }
                                #[cfg(not(feature = "parallel"))]
                                unreachable!()
                            } else {
                                let mut acc = vec![0.0f64; num_grads];
                                let p_ptr = phi_slice.as_mut_ptr();
                                let l_ptr = lam_slice.as_mut_ptr();
                                for outer in 0..n_outer {
                                    run_one(subcube_base(rest, outer), p_ptr, l_ptr, &mut acc);
                                }
                                acc
                            }
                        }
                    };

                    for (&s, val) in grad_sweep_indices.iter().zip(grads) {
                        accumulate(s, val);
                    }
                }
            }
        }
        Ok(())
    }
}
