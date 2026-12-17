//! Real statevector cache-tiled CPU adjoint backward sweep.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::Backend;
use crate::backend::pauli_eval::{pauli_sandwiches_real_im, ry_tile_sandwich};
use crate::backend::real_statevector::RealStatevectorBackend;
use crate::backend::real_statevector::kernels::{
    REAL_MAX_HIGH_BUDGET, REAL_SUBCUBE_LOW_BITS, apply_1q_real_in_tile, apply_2q_canonical_in_tile,
    apply_cx_real_in_tile, apply_diag_real_in_tile, apply_pauli_real_in_tile,
    apply_swap_real_in_tile, canonicalize_2q_matrix,
};
use crate::backend::statevector::kernels::subcube_base;
#[cfg(feature = "parallel")]
use crate::backend::{SendMutPtr, kernel_parallel_qubits};
use crate::circuit::parameter::angle_of;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{Footprint, inverse_instruction};
use crate::error::Result;
use crate::gates::{Gate, is_diagonal_2x2, mat2_to_real, mat4_to_real, pauli_rot_masks};

use super::{
    ScheduledStage, StageGeometry, SubcubeGeometry, TileBudget, fits_tile, instruction_qubits,
    real_cotile_bits_for, schedule_cotile_stages, with_real_cotile_pair,
};

// Real CPU tiled adjoint.

fn real_tileable_moved(inst: &Instruction, budget: TileBudget) -> Option<usize> {
    let Instruction::Gate { gate, targets } = inst else {
        return None;
    };
    let moved = match gate {
        Gate::Id => return Some(0),
        Gate::Z | Gate::Cz => 0,
        Gate::H | Gate::X | Gate::Ry(_) => 1usize << targets[0],
        Gate::Fused(m) => {
            mat2_to_real(m)?;
            if is_diagonal_2x2(m) {
                0
            } else {
                1usize << targets[0]
            }
        }
        Gate::Cx => 1usize << targets[1],
        Gate::Swap => (1usize << targets[0]) | (1usize << targets[1]),
        Gate::Cu(m) => {
            mat2_to_real(m)?;
            (1usize << targets[0]) | (1usize << targets[1])
        }
        Gate::Fused2q(m) => {
            mat4_to_real(m)?;
            (1usize << targets[0]) | (1usize << targets[1])
        }
        Gate::PauliRot(data) => {
            let (xmask, _, num_y) = pauli_rot_masks(targets, &data.axes);
            if num_y.is_multiple_of(2) || xmask == 0 {
                return None;
            }
            xmask
        }
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Mcu(_)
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
enum RealTileSandwich {
    Zero,
    Ry {
        local_q: usize,
    },
    OddY {
        local_x: usize,
        local_z: usize,
        outer_z: usize,
        y_neg: bool,
    },
}

impl RealTileSandwich {
    fn from_masks(
        xmask: usize,
        zmask: usize,
        num_y: u32,
        num_qubits: usize,
        geom: &StageGeometry,
    ) -> Self {
        if num_y.is_multiple_of(2) {
            return Self::Zero;
        }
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
        if outer_z == 0 && local_x == local_z && local_x.is_power_of_two() && num_y == 1 {
            return Self::Ry {
                local_q: local_x.trailing_zeros() as usize,
            };
        }
        Self::OddY {
            local_x,
            local_z,
            outer_z,
            y_neg: (num_y % 4) == 3,
        }
    }

    #[inline(always)]
    fn eval(self, lam: &[f64], phi: &[f64], base: usize) -> f64 {
        match self {
            Self::Zero => 0.0,
            Self::Ry { local_q } => ry_tile_sandwich(lam, phi, local_q),
            Self::OddY {
                local_x,
                local_z,
                outer_z,
                y_neg,
            } => {
                let outer_odd = ((base & outer_z).count_ones() & 1) == 1;
                let mut acc = 0.0f64;
                for (i, &p) in phi.iter().enumerate() {
                    let v = lam[i ^ local_x] * p;
                    if ((i & local_z).count_ones() & 1) == 1 {
                        acc -= v;
                    } else {
                        acc += v;
                    }
                }
                if y_neg ^ outer_odd { -acc } else { acc }
            }
        }
    }
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum RealInvOp {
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
        y_neg: bool,
    },
}

#[derive(Clone, Copy)]
enum RealPatchKind {
    Ry,
    PauliRot,
}

#[derive(Clone, Copy)]
struct RealAnglePatch {
    op_idx: usize,
    inst_idx: usize,
    kind: RealPatchKind,
}

#[derive(Clone)]
struct RealTileOp {
    eval: Option<(usize, RealTileSandwich)>,
    inv: Option<RealInvOp>,
}

#[derive(Clone)]
enum RealCoTileStep {
    Tile {
        geometry: StageGeometry,
        ops: Vec<RealTileOp>,
        has_inv: bool,
        grad_sweep_indices: Vec<usize>,
        angle_patches: Vec<RealAnglePatch>,
    },
    Global {
        sweep_idx: usize,
        inst_idx: usize,
        eval: Option<(usize, usize, u32)>,
        invert: bool,
    },
}

/// Precomputed CPU real tiled backward sweep plan, reusable across parameter bindings
/// via [`patch_angles`](Self::patch_angles).
#[derive(Clone)]
pub(crate) struct RealCoTilePlan {
    num_qubits: usize,
    steps: Vec<RealCoTileStep>,
}

fn build_real_inv_op(
    inst: &Instruction,
    num_qubits: usize,
    geom: &StageGeometry,
) -> (RealInvOp, Option<RealPatchKind>) {
    let Instruction::Gate { gate, targets } = inst else {
        unreachable!("the light cone keeps gate instructions only")
    };
    let inv_inst = inverse_instruction(inst);
    let Instruction::Gate { gate: inv_gate, .. } = &inv_inst else {
        unreachable!("inverse of gate is gate")
    };
    match gate {
        Gate::Ry(theta) => {
            let lq = geom.tile_bit(targets[0]).expect("Ry qubit in tile");
            let (sn, cs) = (-theta * 0.5).sin_cos();
            (
                RealInvOp::One(lq, [[cs, -sn], [sn, cs]]),
                Some(RealPatchKind::Ry),
            )
        }
        Gate::H | Gate::X => {
            let lq = geom.tile_bit(targets[0]).expect("1q qubit in tile");
            let rm = mat2_to_real(&inv_gate.matrix_2x2()).expect("real 1q inverse");
            (RealInvOp::One(lq, rm), None)
        }
        Gate::Z => {
            let q = targets[0];
            let bit = geom.tile_bit(q);
            let mask = bit.map_or(0, |b| 1usize << b);
            let outer = if bit.is_none() { 1usize << q } else { 0 };
            (
                RealInvOp::Diagonal {
                    a_mask: mask,
                    b_mask: mask,
                    outer_a: outer,
                    outer_b: outer,
                    phases: [1.0, 1.0, 1.0, -1.0],
                },
                None,
            )
        }
        Gate::Fused(_) => {
            let q = targets[0];
            let m = inv_gate.matrix_2x2();
            let rm = mat2_to_real(&m).expect("real Fused inverse");
            if is_diagonal_2x2(&m) {
                let bit = geom.tile_bit(q);
                let mask = bit.map_or(0, |b| 1usize << b);
                let outer = if bit.is_none() { 1usize << q } else { 0 };
                (
                    RealInvOp::Diagonal {
                        a_mask: mask,
                        b_mask: mask,
                        outer_a: outer,
                        outer_b: outer,
                        phases: [rm[0][0], rm[0][0], rm[1][1], rm[1][1]],
                    },
                    None,
                )
            } else {
                let lq = geom.tile_bit(q).expect("Fused qubit in tile");
                (RealInvOp::One(lq, rm), None)
            }
        }
        Gate::Cz => {
            let a = targets[0];
            let b = targets[1];
            let a_bit = geom.tile_bit(a);
            let b_bit = geom.tile_bit(b);
            (
                RealInvOp::Diagonal {
                    a_mask: a_bit.map_or(0, |t| 1usize << t),
                    b_mask: b_bit.map_or(0, |t| 1usize << t),
                    outer_a: if a_bit.is_none() { 1usize << a } else { 0 },
                    outer_b: if b_bit.is_none() { 1usize << b } else { 0 },
                    phases: [1.0, 1.0, 1.0, -1.0],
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
                RealInvOp::Cx {
                    ctrl_in_tile: c_bit,
                    outer_ctrl: if c_bit.is_none() { 1usize << c } else { 0 },
                    tgt_bit: t_bit,
                },
                None,
            )
        }
        Gate::Swap => {
            let a = geom.tile_bit(targets[0]).expect("Swap q0 in tile");
            let b = geom.tile_bit(targets[1]).expect("Swap q1 in tile");
            (RealInvOp::Swap(a, b), None)
        }
        Gate::Cu(_) | Gate::Fused2q(_) => {
            let a = geom.tile_bit(targets[0]).expect("2q q0 in tile");
            let b = geom.tile_bit(targets[1]).expect("2q q1 in tile");
            let rm = mat4_to_real(&inv_gate.matrix_4x4()).expect("real 2q inverse");
            (
                RealInvOp::Two(a.min(b), a.max(b), canonicalize_2q_matrix(a, b, &rm)),
                None,
            )
        }
        Gate::PauliRot(data) => {
            let (xmask, zmask, num_y) = pauli_rot_masks(targets, &data.axes);
            let mut x_in_tile = 0usize;
            let mut z_in_tile = 0usize;
            let mut z_outer = 0usize;
            for q in 0..num_qubits {
                if ((xmask >> q) & 1) != 0 {
                    x_in_tile |= 1usize << geom.tile_bit(q).expect("PauliRot X qubit in tile");
                }
                if ((zmask >> q) & 1) != 0 {
                    if let Some(b) = geom.tile_bit(q) {
                        z_in_tile |= 1usize << b;
                    } else {
                        z_outer |= 1usize << q;
                    }
                }
            }
            let (sn, cs) = (-data.theta * 0.5).sin_cos();
            let y_neg = !((num_y as usize - 1) / 2).is_multiple_of(2);
            let coeff = if y_neg { -sn } else { sn };
            (
                RealInvOp::Pauli {
                    x_in_tile,
                    z_in_tile,
                    z_outer,
                    cos: cs,
                    coeff,
                    y_neg,
                },
                Some(RealPatchKind::PauliRot),
            )
        }
        Gate::Id
        | Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => unreachable!("non-tileable real gate reached tile builder"),
    }
}

#[inline(always)]
fn apply_real_inv(tile: &mut [f64], base: usize, inv: &RealInvOp) {
    match inv {
        RealInvOp::One(q, m) => apply_1q_real_in_tile(tile, *q, m),
        RealInvOp::Two(lo, hi, cm) => apply_2q_canonical_in_tile(tile, *lo, *hi, cm),
        RealInvOp::Cx {
            ctrl_in_tile,
            outer_ctrl,
            tgt_bit,
        } => apply_cx_real_in_tile(tile, *ctrl_in_tile, *outer_ctrl, *tgt_bit, base),
        RealInvOp::Swap(a, b) => apply_swap_real_in_tile(tile, *a, *b),
        RealInvOp::Diagonal {
            a_mask,
            b_mask,
            outer_a,
            outer_b,
            phases,
        } => apply_diag_real_in_tile(tile, *a_mask, *b_mask, *outer_a, *outer_b, phases, base),
        RealInvOp::Pauli {
            x_in_tile,
            z_in_tile,
            z_outer,
            cos,
            coeff,
            ..
        } => apply_pauli_real_in_tile(tile, *x_in_tile, *z_in_tile, *z_outer, *cos, *coeff, base),
    }
}

#[inline(always)]
fn run_real_tile_ops(
    tile_phi: &mut [f64],
    tile_lam: &mut [f64],
    base: usize,
    ops: &[RealTileOp],
    has_inv: bool,
    grads: &mut [f64],
) -> (bool, bool) {
    let phi_zero = tile_phi.iter().all(|&a| a == 0.0);
    let lam_zero = tile_lam.iter().all(|&a| a == 0.0);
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
                apply_real_inv(tile_lam, base, inv);
            }
        }
        return (false, true);
    }
    if lam_zero {
        for op in ops {
            if let Some(inv) = &op.inv {
                apply_real_inv(tile_phi, base, inv);
            }
        }
        return (true, false);
    }
    for op in ops {
        if let Some((gidx, sw)) = op.eval {
            grads[gidx] += sw.eval(tile_lam, tile_phi, base);
        }
        if let Some(inv) = &op.inv {
            apply_real_inv(tile_phi, base, inv);
            apply_real_inv(tile_lam, base, inv);
        }
    }
    (true, true)
}

impl RealCoTilePlan {
    pub(crate) fn build(circuit: &Circuit, sweep: &[usize], trainable: &[bool]) -> Self {
        let n = circuit.num_qubits;
        let tile_bits = real_cotile_bits_for(n).min(n);
        let low_bits = REAL_SUBCUBE_LOW_BITS.min(tile_bits.saturating_sub(1));
        let high_budget = tile_bits.saturating_sub(low_bits).min(REAL_MAX_HIGH_BUDGET);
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
            tileable_moved.push(real_tileable_moved(inst, budget));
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
                    steps.push(RealCoTileStep::Global {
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
                            let sw = RealTileSandwich::from_masks(
                                f.xmask, f.zmask, f.num_y, n, &geometry,
                            );
                            (gidx, sw)
                        });
                        let inv = op.invert.then(|| {
                            let (inv_op, patch_kind) = build_real_inv_op(inst, n, &geometry);
                            if op.eval
                                && let Some(kind) = patch_kind
                            {
                                angle_patches.push(RealAnglePatch {
                                    op_idx: tile_ops.len(),
                                    inst_idx,
                                    kind,
                                });
                            }
                            inv_op
                        });
                        tile_ops.push(RealTileOp { eval, inv });
                    }
                    let has_inv = tile_ops.iter().any(|op| op.inv.is_some());
                    steps.push(RealCoTileStep::Tile {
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
            let RealCoTileStep::Tile {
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
                    (RealPatchKind::Ry, RealInvOp::One(_, m)) => {
                        let (sn, cs) = (-theta * 0.5).sin_cos();
                        *m = [[cs, -sn], [sn, cs]];
                    }
                    (
                        RealPatchKind::PauliRot,
                        RealInvOp::Pauli {
                            cos, coeff, y_neg, ..
                        },
                    ) => {
                        let (sn, cs) = (-theta * 0.5).sin_cos();
                        *cos = cs;
                        *coeff = if *y_neg { -sn } else { sn };
                    }
                    _ => unreachable!("real angle patch kind matches inverse op variant"),
                }
            }
        }
    }

    /// Execute the real tiled backward sweep on `phi` and `lambda`, accumulating exact
    /// gradients via `accumulate(sweep_idx, im_val)`.
    pub(crate) fn execute(
        &self,
        circuit: &Circuit,
        phi: &mut RealStatevectorBackend,
        lambda: &mut RealStatevectorBackend,
        mut accumulate: impl FnMut(usize, f64),
    ) -> Result<()> {
        let n = self.num_qubits;
        let expected_len = 1usize << n;
        for step in &self.steps {
            match step {
                RealCoTileStep::Global {
                    sweep_idx,
                    inst_idx,
                    eval,
                    invert,
                } => {
                    if let Some(masks) = *eval {
                        let vals = pauli_sandwiches_real_im(
                            lambda.real_state_vector(),
                            phi.real_state_vector(),
                            &[masks],
                        );
                        accumulate(*sweep_idx, vals[0]);
                    }
                    if *invert {
                        let inv = [inverse_instruction(&circuit.instructions[*inst_idx])];
                        phi.apply_instructions(&inv)?;
                        lambda.apply_instructions(&inv)?;
                    }
                }
                RealCoTileStep::Tile {
                    geometry,
                    ops,
                    has_inv,
                    grad_sweep_indices,
                    ..
                } => {
                    let num_grads = grad_sweep_indices.len();
                    let tile_bits = geometry.tile_bits();
                    let phi_slice = phi.real_state_vector_mut();
                    let lam_slice = lambda.real_state_vector_mut();
                    assert_eq!(
                        phi_slice.len(),
                        expected_len,
                        "real cotile phi buffer len {} != 2^{n}",
                        phi_slice.len()
                    );
                    assert_eq!(
                        lam_slice.len(),
                        expected_len,
                        "real cotile lambda buffer len {} != 2^{n}",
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
                                                run_real_tile_ops(
                                                    p_tile,
                                                    l_tile,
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
                                    run_real_tile_ops(
                                        p_tile,
                                        l_tile,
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
                                 phi_ptr: *mut f64,
                                 lam_ptr: *mut f64,
                                 acc: &mut [f64]| {
                                    with_real_cotile_pair(tile_bits, |t_phi, t_lam| {
                                        for (c, &off) in run_offsets.iter().enumerate() {
                                            // SAFETY: `phi_slice` and `lam_slice` were asserted to
                                            // have length `2^n`, `base | off` is aligned to `run`
                                            // within `2^n`, and distinct `outer` indices address
                                            // disjoint subcubes.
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
                                        let (write_phi, write_lam) = run_real_tile_ops(
                                            t_phi, t_lam, base, ops, *has_inv, acc,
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
