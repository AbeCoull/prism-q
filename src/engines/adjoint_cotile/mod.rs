//! Cache-tiled CPU adjoint backward sweeps for complex and real statevectors.
//!
//! Partitions the reverse sweep DAG into L2 tile stages so `phi`, `lambda`, and local
//! generator sandwiches share one DRAM pass per stage instead of separate sweeps for
//! sandwiches, `phi` inversion, and `lambda` inversion.

mod complex;
mod real;
#[cfg(test)]
mod tests;

pub(crate) use complex::ComplexCoTilePlan;
pub(crate) use real::RealCoTilePlan;

use std::collections::VecDeque;

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::backend::statevector::kernels::{SubcubePlan, qubit_subcube_plan_with};
use crate::circuit::Instruction;
use crate::gates::Gate;

const COMPLEX_COTILE_MIN_BITS: usize = 11;
const COMPLEX_COTILE_MAX_BITS: usize = 16;

const REAL_COTILE_MIN_BITS: usize = 12;
const REAL_COTILE_MAX_BITS: usize = 17;

/// L2 tile width (in qubits) where both `tile_phi` and `tile_lambda` fit together in the
/// core's L2 tile budget for complex `Complex64` statevectors.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(super) fn complex_cotile_bits_for(num_qubits: usize) -> usize {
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
pub(super) fn real_cotile_bits_for(num_qubits: usize) -> usize {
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

pub(super) fn with_complex_cotile_pair<R>(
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

pub(super) fn with_real_cotile_pair<R>(
    tile_bits: usize,
    f: impl FnOnce(&mut [f64], &mut [f64]) -> R,
) -> R {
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
pub(super) struct TileBudget {
    pub(super) tile_bits: usize,
    pub(super) low_bits: usize,
    pub(super) high_budget: usize,
}

#[inline(always)]
pub(super) fn fits_tile(moved_mask: usize, budget: TileBudget) -> bool {
    if (moved_mask >> budget.tile_bits) == 0 {
        return true;
    }
    ((moved_mask >> budget.low_bits).count_ones() as usize) <= budget.high_budget
}

#[derive(Clone)]
pub(super) struct SubcubeGeometry {
    pub(super) plan: SubcubePlan,
    pub(super) rest: Vec<usize>,
    pub(super) run_offsets: Vec<usize>,
}

#[derive(Clone)]
pub(super) enum StageGeometry {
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
    pub(super) fn tile_bit(&self, q: usize) -> Option<usize> {
        match self {
            Self::Contiguous { tile_bits } => (q < *tile_bits).then_some(q),
            Self::Subcube(sub) => {
                let b = sub.plan.map[q];
                (b != usize::MAX).then_some(b)
            }
        }
    }

    #[inline]
    pub(super) fn tile_bits(&self) -> usize {
        match self {
            Self::Contiguous { tile_bits } => *tile_bits,
            Self::Subcube(sub) => sub.plan.tile_bits,
        }
    }
}

pub(super) struct ScheduledOp {
    pub(super) sweep_idx: usize,
    pub(super) eval: bool,
    pub(super) invert: bool,
}

pub(super) enum ScheduledStage {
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

pub(super) fn instruction_qubits(inst: &Instruction) -> SmallVec<[usize; 4]> {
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
pub(super) fn schedule_cotile_stages(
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
