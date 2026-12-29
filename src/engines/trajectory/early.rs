//! Pauli noise shots that measure and drop each qubit as soon as its gates finish.
//!
//! Terminal measurements commute with everything that acts on other qubits, so a
//! shallow circuit can run one light cone at a time on a register as wide as the
//! qubits still in use. Instructions that share a qubit keep their order, and an
//! instruction moves together with its noise events, so every error lands between the
//! gates it landed between before.
//!
//! The early outcomes make the state depend on the shot. An error pattern many shots
//! share is therefore still cheaper as one dense run, and each pattern takes whichever
//! costs less.

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::{SmallVec, smallvec};

use crate::backend::Backend;
use crate::backend::factored::FactoredBackend;
use crate::circuit::noise::NoiseModel;
use crate::circuit::{Circuit, Instruction};
use crate::engines::shots::ShotsResult;
use crate::error::Result;
use crate::gates::{Gate, is_diagonal_2x2, mat_mul_2x2};
use crate::limits::ResolvedLimits;
use crate::metadata::{ResolvedBackend, RunMetadata};

use super::grouped::{
    GroupReadout, GroupRunCtx, Insertion, PauliGroups, pauli_group_prefix, run_host_groups,
};
use super::prepared::{PauliOp, apply_readout_errors, written_readout};

/// Narrowest register worth scheduling.
const MIN_EARLY_QUBITS: usize = 14;

/// Cost of an amplitude an early shot visits over one a dense group visits, which fuses
/// its gates and never merges registers. On an 8P+16E host, circuits of 14 to 20 qubits
/// ran 1000 shots at least twice as fast where a shot visits 16 times fewer amplitudes,
/// even at 8.5 times fewer, and slower at 2.7 times fewer.
const EARLY_AMPLITUDE_COST: f64 = 9.0;

/// Fewest shots worth running early. They split across workers one per task, where a
/// dense run of a wide register splits its own kernels.
const MIN_EARLY_SHOTS: usize = 16;

/// Widest register an early shot may hold. Every worker holds one, and at 19 qubits they
/// outgrew the cache and lost to dense runs threefold.
pub(super) const MAX_EARLY_WIDTH: usize = 18;

/// Tie-breaking orders the greedy schedule tries, keeping the cheapest.
const SCHEDULE_TRIES: usize = 16;

type Matrix2 = [[Complex64; 2]; 2];

pub(super) struct Step {
    pub(super) instruction: usize,
    /// The instruction's noise events, by ordinal: `first_event..end_event`.
    first_event: usize,
    end_event: usize,
    /// Target and matrix of a one-qubit gate.
    single: Option<(usize, Matrix2)>,
    /// Qubits no later instruction touches.
    pub(super) retired: SmallVec<[usize; 2]>,
}

/// An instruction order that retires each qubit as soon as possible.
pub(crate) struct EarlySchedule {
    /// Weight of an amplitude an early shot visits.
    cost: f64,
    pub(super) prefix: usize,
    pub(super) steps: Vec<Step>,
    /// Widest register a shot holds.
    pub(super) peak: usize,
    /// Amplitudes one shot visits.
    work: f64,
    /// Qubits a shot measures, one uniform each.
    measured: usize,
}

/// An instruction's qubits, its noise events' included, and the last earlier
/// instruction on each of them.
struct Slot {
    qubits: u64,
    entangles: bool,
    before: SmallVec<[usize; 4]>,
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (mask != 0).then(|| {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            bit
        })
    })
}

impl EarlySchedule {
    /// The cheapest schedule found, `None` where one shot would not beat its dense run or
    /// holds more than [`MAX_EARLY_WIDTH`] qubits.
    pub(crate) fn plan(
        circuit: &Circuit,
        noise: &NoiseModel,
        num_shots: usize,
        limits: &ResolvedLimits,
    ) -> Option<Self> {
        if circuit.num_qubits < MIN_EARLY_QUBITS || num_shots < MIN_EARLY_SHOTS {
            return None;
        }
        let schedule = Self::with_cost(EARLY_AMPLITUDE_COST, circuit, noise, limits)?;
        (schedule.peak <= MAX_EARLY_WIDTH).then_some(schedule)
    }

    /// [`plan`](Self::plan) without its width bounds, weighing amplitudes by `cost`.
    pub(super) fn with_cost(
        cost: f64,
        circuit: &Circuit,
        noise: &NoiseModel,
        limits: &ResolvedLimits,
    ) -> Option<Self> {
        let n = circuit.num_qubits;
        if n >= 64 {
            return None;
        }
        let prefix = pauli_group_prefix(circuit, noise)?;
        let mut last = vec![usize::MAX; n];
        let mut slots = Vec::with_capacity(prefix);
        for (index, (instruction, events)) in circuit.instructions[..prefix]
            .iter()
            .zip(&noise.after_gate)
            .enumerate()
        {
            let mut qubits = 0u64;
            match instruction {
                Instruction::Gate { gate, targets } if keeps_targets(gate) => {
                    targets.iter().for_each(|&q| qubits |= 1 << q);
                }
                Instruction::Barrier { .. } => {}
                _ => return None,
            }
            let entangles = qubits.count_ones() > 1;
            for event in events {
                event.qubits.iter().for_each(|&q| qubits |= 1 << q);
            }
            let mut before = SmallVec::new();
            for q in bits(qubits) {
                if last[q] != usize::MAX && !before.contains(&last[q]) {
                    before.push(last[q]);
                }
                last[q] = index;
            }
            slots.push(Slot {
                qubits,
                entangles,
                before,
            });
        }

        let dense = prefix as f64 * (1u64 << n) as f64;
        let mut budget = dense / cost;
        let mut best = None;
        for attempt in 0..SCHEDULE_TRIES {
            match greedy_order(&slots, &last, attempt as u64, budget) {
                Some(order) => {
                    budget = order.work;
                    best = Some(order);
                }
                None if best.is_none() => return None,
                None => {}
            }
        }
        let Order { order, peak, work } = best?;
        if peak > limits.factored_merge_qubits.value {
            return None;
        }

        let mut first_event = Vec::with_capacity(prefix + 1);
        first_event.push(0);
        for events in &noise.after_gate[..prefix] {
            first_event.push(first_event.last().unwrap() + events.len());
        }
        let steps: Vec<Step> = order
            .into_iter()
            .map(|index| Step {
                instruction: index,
                first_event: first_event[index],
                end_event: first_event[index + 1],
                single: match &circuit.instructions[index] {
                    Instruction::Gate { gate, targets } if targets.len() == 1 => {
                        gate.try_matrix_2x2().map(|matrix| (targets[0], matrix))
                    }
                    _ => None,
                },
                retired: bits(slots[index].qubits)
                    .filter(|&q| last[q] == index)
                    .collect(),
            })
            .collect();
        let measured = steps.iter().map(|step| step.retired.len()).sum();
        Some(Self {
            cost,
            prefix,
            steps,
            peak,
            work,
            measured,
        })
    }

    /// Whether `group`'s members cost less one by one than as one dense run.
    pub(super) fn beats_dense(
        &self,
        groups: &PauliGroups,
        group: usize,
        num_qubits: usize,
    ) -> bool {
        let replayed = if groups.patterns[group].is_empty() {
            self.prefix
        } else {
            self.prefix - groups.starts[group]
        };
        groups.members(group).len() as f64 * self.work * self.cost
            < replayed as f64 * (1u64 << num_qubits) as f64
    }

    /// Evolve one shot with `pattern`'s errors and leave qubit `q`'s outcome in
    /// classical bit `q` of `backend`.
    fn run_shot(
        &self,
        backend: &mut FactoredBackend,
        circuit: &Circuit,
        noise: &NoiseModel,
        pattern: &[Insertion],
        pending: &mut [Option<Matrix2>],
    ) -> Result<()> {
        backend.init(circuit.num_qubits, circuit.num_qubits)?;
        for step in &self.steps {
            let instruction = &circuit.instructions[step.instruction];
            if let Some((qubit, matrix)) = &step.single {
                join(&mut pending[*qubit], matrix);
            } else if let Instruction::Gate { targets, .. } = instruction {
                for &qubit in targets {
                    flush(backend, qubit, &mut pending[qubit])?;
                }
                backend.apply(instruction)?;
            }
            let from = pattern.partition_point(|hit| hit.event < step.first_event);
            for hit in pattern[from..]
                .iter()
                .take_while(|hit| hit.event < step.end_event)
            {
                let event = &noise.after_gate[step.instruction][hit.event - step.first_event];
                for (&qubit, &letter) in event.qubits.iter().zip(&hit.letters) {
                    if let Some(matrix) = letter_matrix(letter) {
                        join(&mut pending[qubit], &matrix);
                    }
                }
            }
            for &qubit in &step.retired {
                match pending[qubit].take() {
                    Some(matrix) if !is_diagonal_2x2(&matrix) => {
                        flush(backend, qubit, &mut Some(matrix))?;
                    }
                    _ => {}
                }
                backend.apply(&Instruction::Measure {
                    qubit,
                    classical_bit: qubit,
                })?;
            }
        }
        Ok(())
    }
}

/// Whether the instruction's targets name every qubit the gate acts on and the
/// factored register applies it without a rewrite.
fn keeps_targets(gate: &Gate) -> bool {
    !matches!(
        gate,
        Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::BatchRzz(_)
            | Gate::BatchPhase(_)
            | Gate::DiagonalBatch(_)
    )
}

fn letter_matrix(letter: PauliOp) -> Option<Matrix2> {
    match letter {
        PauliOp::X => Gate::X.try_matrix_2x2(),
        PauliOp::Y => Gate::Y.try_matrix_2x2(),
        PauliOp::Z => Gate::Z.try_matrix_2x2(),
        PauliOp::I => None,
    }
}

fn join(pending: &mut Option<Matrix2>, matrix: &Matrix2) {
    *pending = Some(match pending {
        Some(held) => mat_mul_2x2(matrix, held),
        None => *matrix,
    });
}

fn flush(backend: &mut FactoredBackend, qubit: usize, pending: &mut Option<Matrix2>) -> Result<()> {
    match pending.take() {
        Some(matrix) => backend.apply(&Instruction::Gate {
            gate: Gate::Fused(Box::new(matrix)),
            targets: smallvec![qubit],
        }),
        None => Ok(()),
    }
}

struct Order {
    order: Vec<usize>,
    peak: usize,
    work: f64,
}

/// Finish the qubit whose remaining light cone brings the fewest new qubits into the
/// register, then the fewest instructions, until none is left. `None` once the
/// amplitudes visited reach `budget`. Attempt 0 breaks ties by qubit index and later
/// attempts at random.
fn greedy_order(slots: &[Slot], last: &[usize], attempt: u64, budget: f64) -> Option<Order> {
    let mut rng = ChaCha8Rng::seed_from_u64(attempt);
    let mut done = vec![false; slots.len()];
    let mut stamp = vec![usize::MAX; slots.len()];
    let mut visit = 0usize;
    let mut stack = Vec::new();
    let mut open = 0u64;
    for (q, &index) in last.iter().enumerate() {
        open |= u64::from(index != usize::MAX) << q;
    }
    let mut live = 0u64;
    let mut plan = Order {
        order: Vec::with_capacity(slots.len()),
        peak: 0,
        work: 0.0,
    };
    let mut cone = Vec::new();
    let mut best_cone = Vec::new();
    while open != 0 {
        let mut best = (u32::MAX, usize::MAX, u64::MAX);
        for q in bits(open) {
            cone.clear();
            stack.push(last[q]);
            stamp[last[q]] = visit;
            let mut joins = 0u64;
            while let Some(index) = stack.pop() {
                cone.push(index);
                if slots[index].entangles {
                    joins |= slots[index].qubits;
                }
                for &earlier in &slots[index].before {
                    if !done[earlier] && stamp[earlier] != visit {
                        stamp[earlier] = visit;
                        stack.push(earlier);
                    }
                }
            }
            visit += 1;
            let tie = if attempt == 0 {
                q as u64
            } else {
                rand::RngExt::random(&mut rng)
            };
            let key = ((joins & !live).count_ones(), cone.len(), tie);
            if key < best {
                best = key;
                std::mem::swap(&mut cone, &mut best_cone);
            }
        }
        best_cone.sort_unstable();
        for &index in &best_cone {
            let slot = &slots[index];
            done[index] = true;
            if slot.entangles {
                live |= slot.qubits;
            }
            let width = live.count_ones() as usize;
            plan.peak = plan.peak.max(width);
            if slot.qubits & live != 0 {
                plan.work += (1u64 << width) as f64;
                if plan.work >= budget {
                    return None;
                }
            }
            for q in bits(slot.qubits).filter(|&q| last[q] == index) {
                live &= !(1 << q);
                open &= !(1 << q);
            }
            plan.order.push(index);
        }
    }
    Some(plan)
}

/// Run every shot under `schedule` and return them in index order.
///
/// Each shot draws its errors from the stream a trajectory draws them from. A group
/// that keeps its dense run draws its records as [`super::run_pauli_groups`] does. An
/// early shot draws one uniform per measured qubit and then its readout flips from
/// `ChaCha8Rng::seed_from_u64(mix_seed(seed, shot))`. The split between the two depends
/// on the circuit, the model and the shots alone, so the result does not depend on the
/// thread count.
pub(crate) fn run_early_shots(
    schedule: &EarlySchedule,
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
    route: ResolvedBackend,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let groups = PauliGroups::sample_every(schedule.prefix, noise, num_shots, seed);
    let meas_map = circuit.measurement_map();
    let readout = written_readout(circuit, &noise.readout);
    let (mut early, mut dense): (Vec<usize>, Vec<usize>) = (0..groups.num_groups())
        .partition(|&group| schedule.beats_dense(&groups, group, circuit.num_qubits));

    let early_shots: usize = early.iter().map(|&group| groups.members(group).len()).sum();
    if early_shots < MIN_EARLY_SHOTS {
        dense.append(&mut early);
    }

    let mut shots = vec![Vec::new(); num_shots];
    dense.sort_by_key(|&group| groups.starts[group]);
    let ctx = GroupRunCtx {
        groups: &groups,
        circuit,
        noise,
        seed,
    };
    let readout_ctx = GroupReadout {
        meas_map: &meas_map,
        readout: &readout,
    };
    for (group, records, _) in run_host_groups(ctx, readout_ctx, &dense, route, limits)? {
        for (&shot, record) in groups.members(group).iter().zip(records) {
            shots[shot] = record;
        }
    }

    let has_readout = readout.iter().any(Option::is_some);
    let jobs: Vec<(usize, usize)> = early
        .iter()
        .flat_map(|&group| groups.members(group).iter().map(move |&shot| (group, shot)))
        .collect();
    let run = |pending: &mut Vec<Option<Matrix2>>, &(group, shot): &(usize, usize)| {
        let shot_seed = crate::rng::mix_seed(seed, shot);
        let mut backend = FactoredBackend::with_limits(shot_seed, limits);
        schedule.run_shot(
            &mut backend,
            circuit,
            noise,
            &groups.patterns[group],
            pending,
        )?;
        let outcomes = backend.classical_results();
        let mut record = vec![false; circuit.num_classical_bits];
        for &(qubit, bit) in &meas_map {
            record[bit] = outcomes[qubit];
        }
        if has_readout {
            let mut rng = ChaCha8Rng::seed_from_u64(shot_seed);
            for _ in 0..schedule.measured {
                let _: f64 = rand::RngExt::random(&mut rng);
            }
            apply_readout_errors(&mut record, &readout, &mut rng);
        }
        Ok((shot, record))
    };
    let idle = || vec![None; circuit.num_qubits];
    #[cfg(feature = "parallel")]
    if jobs.len() > 1 {
        let runs: Result<Vec<(usize, Vec<bool>)>> = jobs
            .par_iter()
            .map_init(idle, |pending, job| {
                crate::backend::with_serial_kernels(|| run(pending, job))
            })
            .collect();
        for (shot, record) in runs? {
            shots[shot] = record;
        }
        return Ok(finish(shots, circuit, route));
    }
    let mut pending = idle();
    for job in &jobs {
        let (shot, record) = run(&mut pending, job)?;
        shots[shot] = record;
    }
    Ok(finish(shots, circuit, route))
}

fn finish(shots: Vec<Vec<bool>>, circuit: &Circuit, route: ResolvedBackend) -> ShotsResult {
    ShotsResult::from_shots(shots, circuit.num_classical_bits)
        .with_metadata(RunMetadata::exact(route))
}
