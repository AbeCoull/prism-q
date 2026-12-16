//! Cache-tiled CPU adjoint backward sweeps for complex and real statevectors.
//!
//! Partitions the reverse sweep DAG into L2 tile stages so `phi`, `lambda`, and local
//! generator sandwiches share one DRAM pass per stage instead of separate sweeps for
//! sandwiches, `phi` inversion, and `lambda` inversion.

use std::collections::VecDeque;

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::backend::Backend;
use crate::backend::pauli_eval::{
    pauli_sandwiches_from_masks, pauli_sandwiches_real_im, ry_tile_sandwich,
};
use crate::backend::real_statevector::RealStatevectorBackend;
use crate::backend::real_statevector::kernels::{
    REAL_MAX_HIGH_BUDGET, REAL_SUBCUBE_LOW_BITS, apply_1q_real_in_tile, apply_2q_canonical_in_tile,
    apply_cx_real_in_tile, apply_diag_real_in_tile, apply_pauli_real_in_tile,
    apply_swap_real_in_tile, canonicalize_2q_matrix,
};
use crate::backend::simd::{PreparedGate1q, PreparedGate2q};
use crate::backend::statevector::StatevectorBackend;
use crate::backend::statevector::kernels::{
    SubcubePlan, TiledPauliRot, qubit_subcube_plan_with, subcube_base,
};
#[cfg(feature = "parallel")]
use crate::backend::{SendMutPtr, kernel_parallel_qubits};
use crate::circuit::parameter::angle_of;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{Footprint, inverse_instruction};
use crate::error::Result;
use crate::gates::{
    Gate, MULTI_2Q_HIGH_BUDGET, is_diagonal_2x2, mat2_to_real, mat4_to_real, multi_2q_low_bits,
    pauli_rot_masks,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const COMPLEX_COTILE_MIN_BITS: usize = 11;
const COMPLEX_COTILE_MAX_BITS: usize = 16;

const REAL_COTILE_MIN_BITS: usize = 12;
const REAL_COTILE_MAX_BITS: usize = 17;

/// L2 tile width (in qubits) where both `tile_phi` and `tile_lambda` fit together in the
/// core's L2 tile budget for complex `Complex64` statevectors.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
fn complex_cotile_bits_for(num_qubits: usize) -> usize {
    static BASE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let base = *BASE.get_or_init(|| {
        (crate::platform::cache::tile_budget_bytes() / (2 * size_of::<Complex64>()))
            .ilog2()
            .clamp(
                COMPLEX_COTILE_MIN_BITS as u32,
                COMPLEX_COTILE_MAX_BITS as u32,
            ) as usize
    });
    #[cfg(feature = "parallel")]
    if num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
        let pool_bits = num_qubits
            .saturating_sub(crate::platform::cache::min_parallel_tiles().ilog2() as usize);
        return base.min(pool_bits).max(COMPLEX_COTILE_MIN_BITS);
    }
    base
}

/// L2 tile width (in qubits) where both `tile_phi` and `tile_lambda` fit together in the
/// core's L2 tile budget for real `f64` statevectors.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
fn real_cotile_bits_for(num_qubits: usize) -> usize {
    static BASE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let base = *BASE.get_or_init(|| {
        (crate::platform::cache::tile_budget_bytes() / (2 * size_of::<f64>()))
            .ilog2()
            .clamp(REAL_COTILE_MIN_BITS as u32, REAL_COTILE_MAX_BITS as u32) as usize
    });
    #[cfg(feature = "parallel")]
    if num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
        let pool_bits = num_qubits
            .saturating_sub(crate::platform::cache::min_parallel_tiles().ilog2() as usize);
        return base.min(pool_bits).max(REAL_COTILE_MIN_BITS);
    }
    base
}

/// True when the complex adjoint state pair exceeds one L2 tile pair.
#[inline]
pub(crate) fn should_cotile_complex(num_qubits: usize) -> bool {
    num_qubits > complex_cotile_bits_for(num_qubits)
}

/// True when the real adjoint state pair exceeds one L2 tile pair.
#[inline]
pub(crate) fn should_cotile_real(num_qubits: usize) -> bool {
    num_qubits > real_cotile_bits_for(num_qubits)
}

thread_local! {
    static COMPLEX_COTILE_PAIR: std::cell::RefCell<(Vec<Complex64>, Vec<Complex64>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    static REAL_COTILE_PAIR: std::cell::RefCell<(Vec<f64>, Vec<f64>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

fn with_complex_cotile_pair<R>(
    tile_bits: usize,
    f: impl FnOnce(&mut [Complex64], &mut [Complex64]) -> R,
) -> R {
    COMPLEX_COTILE_PAIR.with(|cell| {
        let mut guard = cell.borrow_mut();
        let len = 1usize << tile_bits;
        if guard.0.len() != len {
            guard.0.resize(len, Complex64::new(0.0, 0.0));
        }
        if guard.1.len() != len {
            guard.1.resize(len, Complex64::new(0.0, 0.0));
        }
        let (phi, lam) = &mut *guard;
        f(phi, lam)
    })
}

fn with_real_cotile_pair<R>(tile_bits: usize, f: impl FnOnce(&mut [f64], &mut [f64]) -> R) -> R {
    REAL_COTILE_PAIR.with(|cell| {
        let mut guard = cell.borrow_mut();
        let len = 1usize << tile_bits;
        if guard.0.len() != len {
            guard.0.resize(len, 0.0);
        }
        if guard.1.len() != len {
            guard.1.resize(len, 0.0);
        }
        let (phi, lam) = &mut *guard;
        f(phi, lam)
    })
}

#[inline(always)]
fn subcube_run_offset(high: &[usize], c: usize) -> usize {
    let mut off = 0usize;
    for (j, &h) in high.iter().enumerate() {
        off |= ((c >> j) & 1) << h;
    }
    off
}

#[derive(Clone, Copy)]
struct TileBudget {
    tile_bits: usize,
    low_bits: usize,
    high_budget: usize,
}

#[inline(always)]
fn fits_tile(moved_mask: usize, budget: TileBudget) -> bool {
    if (moved_mask >> budget.tile_bits) == 0 {
        return true;
    }
    ((moved_mask >> budget.low_bits).count_ones() as usize) <= budget.high_budget
}

#[derive(Clone)]
struct SubcubeGeometry {
    plan: SubcubePlan,
    rest: Vec<usize>,
    run_offsets: Vec<usize>,
}

#[derive(Clone)]
enum StageGeometry {
    Contiguous { tile_bits: usize },
    Subcube(Box<SubcubeGeometry>),
}

impl StageGeometry {
    fn from_moved(moved_mask: usize, num_qubits: usize, budget: TileBudget) -> Self {
        if (moved_mask >> budget.tile_bits) == 0 {
            return Self::Contiguous {
                tile_bits: budget.tile_bits,
            };
        }
        let qubits = (0..num_qubits).filter(|&q| ((moved_mask >> q) & 1) != 0);
        let plan = qubit_subcube_plan_with(
            qubits,
            num_qubits,
            budget.tile_bits,
            budget.low_bits,
            budget.high_budget,
        )
        .expect("stage moved_mask fits tile geometry");
        let rest = plan.rest(num_qubits);
        let runs = 1usize << plan.high.len();
        let mut run_offsets = Vec::with_capacity(runs);
        for c in 0..runs {
            run_offsets.push(subcube_run_offset(&plan.high, c));
        }
        Self::Subcube(Box::new(SubcubeGeometry {
            plan,
            rest,
            run_offsets,
        }))
    }

    #[inline]
    fn tile_bit(&self, q: usize) -> Option<usize> {
        match self {
            Self::Contiguous { tile_bits } => (q < *tile_bits).then_some(q),
            Self::Subcube(sub) => {
                let b = sub.plan.map[q];
                (b != usize::MAX).then_some(b)
            }
        }
    }

    #[inline]
    fn tile_bits(&self) -> usize {
        match self {
            Self::Contiguous { tile_bits } => *tile_bits,
            Self::Subcube(sub) => sub.plan.tile_bits,
        }
    }
}

struct ScheduledOp {
    sweep_idx: usize,
    eval: bool,
    invert: bool,
}

enum ScheduledStage {
    Tile {
        geometry: StageGeometry,
        ops: Vec<ScheduledOp>,
    },
    Global {
        sweep_idx: usize,
        eval: bool,
        invert: bool,
    },
}

fn instruction_qubits(inst: &Instruction) -> SmallVec<[usize; 4]> {
    let Instruction::Gate { gate, targets } = inst else {
        unreachable!("the light cone keeps gate instructions only")
    };
    let mut qubits: SmallVec<[usize; 4]> = targets.iter().copied().collect();
    if let Gate::BatchPhase(data) = gate {
        for &(q, _) in &data.phases {
            if !qubits.contains(&q) {
                qubits.push(q);
            }
        }
    }
    qubits
}

/// Partition the reverse sweep DAG into greedy L2 tile stages and global fallbacks.
///
/// Drops gates whose inverse cannot affect any earlier trainable gate, and enforces exact
/// per-qubit reverse ordering across every gate sharing a qubit.
fn schedule_cotile_stages(
    num_qubits: usize,
    qubits_of: &[SmallVec<[usize; 4]>],
    trainable: &[bool],
    is_id: &[bool],
    tileable_moved: &[Option<usize>],
    budget: TileBudget,
) -> Vec<ScheduledStage> {
    let len = qubits_of.len();
    let mut qubit_has_needed = vec![false; num_qubits];
    let mut needs_invert = vec![false; len];
    let mut active = vec![false; len];
    for s in 0..len {
        if is_id[s] {
            continue;
        }
        let below_needs = qubits_of[s].iter().any(|&q| qubit_has_needed[q]);
        needs_invert[s] = below_needs;
        if below_needs || trainable[s] {
            active[s] = true;
            for &q in &qubits_of[s] {
                qubit_has_needed[q] = true;
            }
        }
    }

    let mut queues: Vec<VecDeque<usize>> = vec![VecDeque::new(); num_qubits];
    let mut remaining_trainable = 0usize;
    for s in (0..len).rev() {
        if !active[s] {
            continue;
        }
        if trainable[s] {
            remaining_trainable += 1;
        }
        for &q in &qubits_of[s] {
            queues[q].push_back(s);
        }
    }

    let mut scheduled = vec![false; len];
    let mut stages = Vec::new();
    let mut ready: Vec<usize> = Vec::new();

    let is_ready = |s: usize, queues: &[VecDeque<usize>]| -> bool {
        qubits_of[s].iter().all(|&q| queues[q].front() == Some(&s))
    };

    let refresh_ready = |queues: &[VecDeque<usize>], scheduled: &[bool], out: &mut Vec<usize>| {
        out.clear();
        for q_deque in queues {
            if let Some(&s) = q_deque.front()
                && !scheduled[s]
                && is_ready(s, queues)
                && !out.contains(&s)
            {
                out.push(s);
            }
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
    };

    while remaining_trainable > 0 {
        refresh_ready(&queues, &scheduled, &mut ready);
        if ready.is_empty() {
            break;
        }

        // Prefer a ready tileable seed that keeps the stage contiguous (zero gather/scatter).
        let seed = ready
            .iter()
            .copied()
            .find(|&s| tileable_moved[s].is_some_and(|m| (m >> budget.tile_bits) == 0))
            .or_else(|| ready.iter().copied().find(|&s| tileable_moved[s].is_some()));

        let Some(seed_op) = seed else {
            let s = ready[0];
            scheduled[s] = true;
            if trainable[s] {
                remaining_trainable -= 1;
            }
            for &q in &qubits_of[s] {
                queues[q].pop_front();
            }
            stages.push(ScheduledStage::Global {
                sweep_idx: s,
                eval: trainable[s],
                invert: needs_invert[s],
            });
            continue;
        };

        let mut stage_moved = tileable_moved[seed_op].expect("seed is tileable");
        let mut stage_ops = Vec::new();

        scheduled[seed_op] = true;
        if trainable[seed_op] {
            remaining_trainable -= 1;
        }
        for &q in &qubits_of[seed_op] {
            queues[q].pop_front();
        }
        stage_ops.push(ScheduledOp {
            sweep_idx: seed_op,
            eval: trainable[seed_op],
            invert: needs_invert[seed_op],
        });

        while remaining_trainable > 0 {
            refresh_ready(&queues, &scheduled, &mut ready);
            let cur_contig = (stage_moved >> budget.tile_bits) == 0;

            let mut best: Option<(usize, u8, u32)> = None;
            for &s in &ready {
                let Some(op_moved) = tileable_moved[s] else {
                    continue;
                };
                let joined = stage_moved | op_moved;
                if !fits_tile(joined, budget) {
                    continue;
                }
                let added = (joined & !stage_moved).count_ones();
                let joined_contig = (joined >> budget.tile_bits) == 0;
                let rank = if added == 0 {
                    0
                } else if cur_contig && joined_contig {
                    1
                } else if cur_contig && !joined_contig {
                    3
                } else {
                    2
                };
                let replace = match best {
                    None => true,
                    Some((_, best_rank, best_added)) => (rank, added) < (best_rank, best_added),
                };
                if replace {
                    best = Some((s, rank, added));
                    if rank == 0 {
                        break;
                    }
                }
            }

            let Some((chosen, rank, _)) = best else {
                break;
            };
            if rank == 3 && (stage_moved != 0 || stage_ops.len() >= 4) {
                break;
            }
            let op_moved = tileable_moved[chosen].expect("chosen op is tileable");
            stage_moved |= op_moved;
            scheduled[chosen] = true;
            if trainable[chosen] {
                remaining_trainable -= 1;
            }
            for &q in &qubits_of[chosen] {
                queues[q].pop_front();
            }
            stage_ops.push(ScheduledOp {
                sweep_idx: chosen,
                eval: trainable[chosen],
                invert: needs_invert[chosen],
            });
        }

        let geometry = StageGeometry::from_moved(stage_moved, num_qubits, budget);
        stages.push(ScheduledStage::Tile {
            geometry,
            ops: stage_ops,
        });
    }

    stages
}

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

    fn build_with(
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

    fn build_with(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Parameters;
    use crate::engines::adjoint_gradient::{
        SweepSetup, build_lambda_and_value, build_lambda_and_value_real, reduce_adjoint_observable,
        run_forward_pass_from, run_planned_backward_sweep,
    };
    use crate::limits::ResolvedLimits;
    use crate::observable::PauliObservable;
    use crate::pauli::PauliTerm;

    #[test]
    fn complex_cotile_matches_planned_sweep_across_tile_boundaries() {
        // 10-qubit circuit forced onto 5-qubit tiles (low_bits=2, high_budget=3) covering
        // contiguous, subcube, diagonal, PauliRot (num_y=0,1,2,3 and wide global fallback),
        // Cx (inner, outer control, and control > target), Cz, Swap, Cu, Fused, Fused2q,
        // Id, non-trainable rotations, sparse zero-subcube skips, and angle patching.
        let n = 10;
        let mut c = Circuit::new(n, 0);
        // Sparse prefix so some subcubes remain all-zero before entanglers spread amplitude.
        for q in [0, 3, 7] {
            c.add_gate(Gate::H, &[q]);
        }
        let mut params = Parameters::new(5);
        for layer in 0..2 {
            c.add_gate(Gate::Id, &[layer]);
            // Fixed (unlinked) rotation alongside trainable rotations.
            c.add_gate(Gate::Rx(0.27), &[1]);
            for q in 0..n {
                c.add_gate(Gate::Ry(0.25 + 0.07 * (layer * n + q) as f64), &[q]);
                params.link_affine(c.instructions.len() - 1, (layer + q) % 5, 1.3, -0.1);
                c.add_gate(Gate::Rz(0.31 + 0.05 * q as f64), &[q]);
                params.link(c.instructions.len() - 1, (layer + q + 1) % 5);
                c.add_gate(Gate::Rx(-0.4 + 0.06 * q as f64), &[q]);
                params.link(c.instructions.len() - 1, (layer + q + 2) % 5);
            }
            for q in 0..n - 1 {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
            // Outer control and control > target Cx.
            c.add_gate(Gate::Cx, &[n - 1, 0]);
            c.add_gate(Gate::Swap, &[1, n - 2]);
            c.add_gate(Gate::Cz, &[0, n - 1]);
            c.add_gate(Gate::Cz, &[n - 2, n - 1]);
            c.add_gate(Gate::P(0.53), &[n - 1]);
            params.link(c.instructions.len() - 1, 4);
            // Fused diagonal, Fused non-diagonal, Cu, and Fused2q (both target orders).
            c.add_gate(Gate::Fused(Box::new(Gate::Rz(0.41).matrix_2x2())), &[2]);
            c.add_gate(Gate::Fused(Box::new(Gate::Rx(0.37).matrix_2x2())), &[6]);
            c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.55).matrix_2x2())), &[0, 4]);
            c.add_gate(
                Gate::Fused2q(Box::new(Gate::Rzz(0.33).matrix_4x4())),
                &[4, 2],
            );
            c.add_gate(
                Gate::Fused2q(Box::new(
                    Gate::Cu(Box::new(Gate::Rx(0.29).matrix_2x2())).matrix_4x4(),
                )),
                &[6, 8],
            );
            for q in 0..n - 1 {
                c.add_gate(Gate::Rzz(0.19 + 0.04 * q as f64), &[q, q + 1]);
                params.link(c.instructions.len() - 1, (q + 3) % 5);
            }
            // PauliRot: num_y = 0 (with outer_z), 1, 2, 3, and wide global fallback (> high_budget).
            c.add_pauli_rotation(0.38, &[PauliTerm::x(0), PauliTerm::x(5), PauliTerm::z(9)]);
            params.link(c.instructions.len() - 1, 0);
            c.add_pauli_rotation(0.42, &[PauliTerm::x(0), PauliTerm::y(5), PauliTerm::z(9)]);
            params.link(c.instructions.len() - 1, 1);
            c.add_pauli_rotation(0.29, &[PauliTerm::y(1), PauliTerm::y(6)]);
            params.link(c.instructions.len() - 1, 2);
            c.add_pauli_rotation(-0.31, &[PauliTerm::y(0), PauliTerm::y(5), PauliTerm::y(8)]);
            params.link(c.instructions.len() - 1, 3);
            c.add_pauli_rotation(
                0.22,
                &[
                    PauliTerm::x(2),
                    PauliTerm::y(4),
                    PauliTerm::x(6),
                    PauliTerm::y(8),
                ],
            );
            params.link(c.instructions.len() - 1, 4);
            c.add_gate(
                Gate::Mcu(Box::new(crate::gates::McuData {
                    num_controls: 2,
                    mat: Gate::Rx(0.6).matrix_2x2(),
                })),
                &[0, 5, 9],
            );
        }

        let obs = PauliObservable::from_terms([
            (1.0, vec![PauliTerm::z(0), PauliTerm::x(5), PauliTerm::y(9)]),
            (-0.6, vec![PauliTerm::x(2), PauliTerm::z(7)]),
            (0.4, vec![PauliTerm::z(4)]),
        ])
        .unwrap();

        let limits = ResolvedLimits::process_default();
        let (masked, in_cone, kept) = reduce_adjoint_observable(&c, obs.terms()).unwrap();
        let setup = SweepSetup::build(&params, &in_cone, &kept).unwrap();
        let mut plan = ComplexCoTilePlan::build_with(
            &c,
            setup.sweep,
            &setup.trainable,
            TileBudget {
                tile_bits: 5,
                low_bits: 2,
                high_budget: 3,
            },
        );

        let mut phi_ref = StatevectorBackend::with_limits(42, &limits);
        let mut lam_ref = StatevectorBackend::with_limits(42, &limits);
        let mut phi_co = StatevectorBackend::with_limits(42, &limits);
        let mut lam_co = StatevectorBackend::with_limits(42, &limits);

        let test_circuits = [
            ("initial", c.clone()),
            (
                "rebound",
                params.bind(&c, &[-0.7, 0.4, 1.2, -0.3, 0.9]).unwrap(),
            ),
            (
                "zeros",
                params.bind(&c, &[0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            ),
        ];
        for (label, cur) in &test_circuits {
            plan.patch_angles(cur);
            run_forward_pass_from(&mut phi_ref, cur, &kept, None, None).unwrap();
            let (_, lam_vec) = build_lambda_and_value(phi_ref.state_vector(), &masked).unwrap();
            lam_ref.init_from_state(lam_vec.clone(), 0).unwrap();
            phi_co
                .init_from_state(phi_ref.state_vector().to_vec(), 0)
                .unwrap();
            lam_co.init_from_state(lam_vec, 0).unwrap();

            let mut grad_ref = vec![0.0; params.num_slots()];
            run_planned_backward_sweep(
                cur,
                &setup,
                &mut phi_ref,
                &mut lam_ref,
                &mut grad_ref,
                |lam, st, masks| {
                    Ok(pauli_sandwiches_from_masks(
                        lam.state_vector(),
                        st.state_vector(),
                        masks,
                    ))
                },
            )
            .unwrap();

            let mut grad_co = vec![0.0; params.num_slots()];
            plan.execute(cur, &mut phi_co, &mut lam_co, |s, im| {
                setup.accumulate(s, im, &mut grad_co);
            })
            .unwrap();

            for (slot, (&got, &want)) in grad_co.iter().zip(&grad_ref).enumerate() {
                assert!(
                    (got - want).abs() < 1e-11,
                    "complex cotile {label} slot {slot}: got {got}, want {want}"
                );
            }
        }
    }

    #[test]
    fn real_cotile_matches_planned_sweep_across_tile_boundaries() {
        let n = 10;
        let mut c = Circuit::new(n, 0);
        // Sparse prefix to exercise zero-subcube skip paths.
        for q in [0, 4, 8] {
            c.add_gate(Gate::H, &[q]);
        }
        let mut params = Parameters::new(4);
        for layer in 0..2 {
            c.add_gate(Gate::Id, &[layer]);
            c.add_gate(Gate::Ry(0.31), &[1]);
            for q in 0..n {
                c.add_gate(Gate::Ry(0.2 + 0.08 * (layer * n + q) as f64), &[q]);
                params.link_affine(c.instructions.len() - 1, (layer + q) % 4, 1.1, 0.05);
            }
            for q in 0..n - 1 {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
            c.add_gate(Gate::Cx, &[n - 1, 0]);
            c.add_gate(Gate::Cz, &[0, n - 1]);
            c.add_gate(Gate::Swap, &[2, n - 2]);
            c.add_gate(Gate::Z, &[n - 1]);
            c.add_gate(Gate::Fused(Box::new(Gate::Z.matrix_2x2())), &[3]);
            c.add_gate(Gate::Fused(Box::new(Gate::Ry(0.39).matrix_2x2())), &[6]);
            c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.51).matrix_2x2())), &[0, 4]);
            c.add_gate(
                Gate::Fused2q(Box::new(
                    Gate::Cu(Box::new(Gate::Ry(0.27).matrix_2x2())).matrix_4x4(),
                )),
                &[4, 2],
            );
            c.add_gate(
                Gate::Fused2q(Box::new(
                    Gate::Cu(Box::new(Gate::Ry(0.44).matrix_2x2())).matrix_4x4(),
                )),
                &[6, 8],
            );
            // Odd-Y PauliRot: num_y = 1, num_y = 3 (y_neg = true), and wide global fallback.
            c.add_pauli_rotation(0.35, &[PauliTerm::x(1), PauliTerm::y(6), PauliTerm::z(9)]);
            params.link(c.instructions.len() - 1, 1);
            c.add_pauli_rotation(-0.28, &[PauliTerm::y(0), PauliTerm::y(5), PauliTerm::y(8)]);
            params.link(c.instructions.len() - 1, 2);
            c.add_pauli_rotation(
                0.24,
                &[
                    PauliTerm::y(2),
                    PauliTerm::x(4),
                    PauliTerm::x(6),
                    PauliTerm::x(8),
                ],
            );
            params.link(c.instructions.len() - 1, 3);
            c.add_gate(
                Gate::Mcu(Box::new(crate::gates::McuData {
                    num_controls: 2,
                    mat: Gate::Ry(0.45).matrix_2x2(),
                })),
                &[0, 5, 9],
            );
        }

        let obs = PauliObservable::from_terms([
            (1.0, vec![PauliTerm::z(0), PauliTerm::z(5), PauliTerm::x(9)]),
            (-0.7, vec![PauliTerm::x(2), PauliTerm::x(7)]),
            (0.5, vec![PauliTerm::z(4)]),
        ])
        .unwrap();

        let limits = ResolvedLimits::process_default();
        let (masked, in_cone, kept) = reduce_adjoint_observable(&c, obs.terms()).unwrap();
        let setup = SweepSetup::build(&params, &in_cone, &kept).unwrap();
        let mut plan = RealCoTilePlan::build_with(
            &c,
            setup.sweep,
            &setup.trainable,
            TileBudget {
                tile_bits: 5,
                low_bits: 2,
                high_budget: 3,
            },
        );

        let mut phi_ref = RealStatevectorBackend::with_limits(42, &limits);
        let mut lam_ref = RealStatevectorBackend::with_limits(42, &limits);
        let mut phi_co = RealStatevectorBackend::with_limits(42, &limits);
        let mut lam_co = RealStatevectorBackend::with_limits(42, &limits);

        let test_circuits = [
            ("initial", c.clone()),
            ("rebound", params.bind(&c, &[-0.6, 0.9, -1.1, 0.3]).unwrap()),
            ("zeros", params.bind(&c, &[0.0, 0.0, 0.0, 0.0]).unwrap()),
        ];
        for (label, cur) in &test_circuits {
            plan.patch_angles(cur);
            run_forward_pass_from(&mut phi_ref, cur, &kept, None, None).unwrap();
            let (_, lam_vec) =
                build_lambda_and_value_real(phi_ref.real_state_vector(), &masked).unwrap();
            lam_ref.init_from_real_state(lam_vec.clone(), 0).unwrap();
            phi_co
                .init_from_real_state(phi_ref.real_state_vector().to_vec(), 0)
                .unwrap();
            lam_co.init_from_real_state(lam_vec, 0).unwrap();

            let mut grad_ref = vec![0.0; params.num_slots()];
            run_planned_backward_sweep(
                cur,
                &setup,
                &mut phi_ref,
                &mut lam_ref,
                &mut grad_ref,
                |lam, st, masks| {
                    Ok(pauli_sandwiches_real_im(
                        lam.real_state_vector(),
                        st.real_state_vector(),
                        masks,
                    ))
                },
            )
            .unwrap();

            let mut grad_co = vec![0.0; params.num_slots()];
            plan.execute(cur, &mut phi_co, &mut lam_co, |s, im| {
                setup.accumulate(s, im, &mut grad_co);
            })
            .unwrap();

            for (slot, (&got, &want)) in grad_co.iter().zip(&grad_ref).enumerate() {
                assert!(
                    (got - want).abs() < 1e-11,
                    "real cotile {label} slot {slot}: got {got}, want {want}"
                );
            }
        }
    }
}
