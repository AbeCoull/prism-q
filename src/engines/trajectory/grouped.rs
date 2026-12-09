//! Pauli pattern grouping, checkpointed statevector and GPU chunking, and replayed groups.

use std::collections::{BTreeMap, HashMap};

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "gpu")]
use smallvec::smallvec;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::noise::{NoiseModel, ReadoutError};
use crate::circuit::{Circuit, Instruction};
use crate::engines::shots::ShotsResult;
use crate::error::Result;
#[cfg(feature = "gpu")]
use crate::gates::Gate;
use crate::limits::ResolvedLimits;

use super::channels::draw_two_qubit_depolarizing;
use super::evolve::finish_trajectory;
use super::prepared::{
    PauliOp, PreparedChannel, PreparedEvent, PreparedNoise, ShotReadout, TWO_QUBIT_PAULIS,
    apply_pauli_op, apply_readout_errors, noise_rng, written_readout,
};
#[cfg(feature = "parallel")]
use super::trajectories_split;

/// One sampled Pauli error: the ordinal of the event that fired, counting the
/// events before the first measurement in instruction order, and the letter it
/// applies to each of the event's qubits (`I` in the second slot for a one-qubit
/// event).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Insertion {
    event: usize,
    letters: [PauliOp; 2],
}

/// Every shot's Pauli error pattern, drawn up front and grouped so each distinct
/// pattern is simulated once.
///
/// A Pauli channel's branch weights do not depend on the state, and on a
/// circuit whose measurements are all terminal no draw depends on an outcome,
/// so the whole pattern of a shot can be drawn before anything is simulated.
/// Conditioned on its pattern a shot ends in one pure state, and its record is
/// a Born-rule draw from that state followed by readout error. Drawing the
/// pattern first and the record second is therefore the distribution of the
/// per-shot trajectory, at one simulation per pattern rather than per shot.
pub(crate) struct PauliGroups {
    /// Instructions before the first measurement, where evolution stops.
    pub(super) prefix: usize,
    pub(super) patterns: Vec<Vec<Insertion>>,
    /// Instruction whose events hold each group's first insertion, `prefix` for
    /// the error-free group. Every instruction before it runs noiselessly.
    pub(super) starts: Vec<usize>,
    /// Instruction whose events hold each group's last insertion, `prefix` for
    /// the error-free group. Every instruction after it runs noiselessly.
    lasts: Vec<usize>,
    /// Shot indices ordered by group, ascending within each group.
    pub(super) members: Vec<usize>,
    /// Group index for each shot `0..num_shots`, in original shot order.
    shot_group: Vec<usize>,
    /// The model the patterns were drawn from.
    prepared: PreparedNoise,
    /// Group `g` owns `members[offsets[g]..offsets[g + 1]]`.
    offsets: Vec<usize>,
}

/// Instructions before the first measurement when every shot's error pattern can
/// be drawn up front, `None` otherwise.
///
/// Requires Pauli-frame channels only, no reset, measurements that are all
/// terminal (which rules out conditionals and regions), at least one
/// measurement, and no live event after the first measurement. A reset or a
/// damping or Kraus channel draws against the state, and a later event would
/// sit between measurements whose records it can split.
fn pauli_group_prefix(circuit: &Circuit, noise: &NoiseModel) -> Option<usize> {
    if !noise.has_only_pauli_channels()
        || circuit.has_resets()
        || !circuit.has_terminal_measurements_only()
    {
        return None;
    }
    let prefix = circuit
        .instructions
        .iter()
        .position(|inst| matches!(inst, Instruction::Measure { .. }))?;
    noise.after_gate[prefix..]
        .iter()
        .flatten()
        .all(|event| event.channel.is_inert())
        .then_some(prefix)
}

fn draw_frame_branch(event: &PreparedEvent, rng: &mut ChaCha8Rng) -> Option<[PauliOp; 2]> {
    match &event.channel {
        PreparedChannel::PauliPair { p, branch_width } => {
            let (a, b) = TWO_QUBIT_PAULIS[draw_two_qubit_depolarizing(*p, *branch_width, rng)?];
            Some([a, b])
        }
        PreparedChannel::Pauli(thresholds) => thresholds.draw(rng).map(|op| [op, PauliOp::I]),
        _ => unreachable!("grouped patterns draw Pauli-frame channels only"),
    }
}

impl PauliGroups {
    /// Draw the error pattern of each of `num_shots` shots and group them.
    ///
    /// Shot `i` draws from `noise_rng(mix_seed(seed, i))`, one uniform per event
    /// in instruction order, which is the draw sequence the per-shot trajectory
    /// makes, so a shot fires the same errors on either path. `None` when the
    /// circuit or model fails [`pauli_group_prefix`], or once distinct patterns
    /// pass nine tenths of the shots, where grouping saves too few simulations
    /// to pay for the pattern table.
    pub(crate) fn sample(
        circuit: &Circuit,
        noise: &NoiseModel,
        num_shots: usize,
        seed: u64,
    ) -> Option<Self> {
        Self::group(pauli_group_prefix(circuit, noise)?, noise, num_shots, seed)
    }

    /// [`sample`](Self::sample) for a circuit it declines, grouping the gates
    /// before the first instruction that is not a gate or barrier, `None` when
    /// there is no such gate or `sample` would accept the circuit.
    ///
    /// Every channel must be a Pauli-frame channel, so a shot's draws before
    /// that point are the ones [`sample`](Self::sample) makes.
    pub(crate) fn sample_replayed(
        circuit: &Circuit,
        noise: &NoiseModel,
        num_shots: usize,
        seed: u64,
    ) -> Option<Self> {
        if !noise.has_only_pauli_channels() || pauli_group_prefix(circuit, noise).is_some() {
            return None;
        }
        let prefix = circuit
            .instructions
            .iter()
            .position(|inst| {
                !matches!(inst, Instruction::Gate { .. } | Instruction::Barrier { .. })
            })
            .filter(|&prefix| prefix > 0)?;
        Self::group(prefix, noise, num_shots, seed)
    }

    /// Group error patterns for a unitary circuit without measurements or resets under
    /// Pauli channels (used by sampled expectation trajectories).
    pub(super) fn sample_unitary(
        circuit: &Circuit,
        noise: &NoiseModel,
        num_shots: usize,
        seed: u64,
    ) -> Option<Self> {
        if !noise.has_only_pauli_channels()
            || circuit.instructions.is_empty()
            || !circuit
                .instructions
                .iter()
                .all(|inst| matches!(inst, Instruction::Gate { .. } | Instruction::Barrier { .. }))
        {
            return None;
        }
        Self::group(circuit.instructions.len(), noise, num_shots, seed)
    }

    fn group(prefix: usize, noise: &NoiseModel, num_shots: usize, seed: u64) -> Option<Self> {
        let prepared = PreparedNoise::new(noise);
        let mut index: HashMap<Vec<Insertion>, usize> = HashMap::new();
        let mut starts = Vec::new();
        let mut lasts = Vec::new();
        let mut shot_group = Vec::with_capacity(num_shots);
        let mut pattern = Vec::new();
        for shot in 0..num_shots {
            let mut rng = noise_rng(crate::rng::mix_seed(seed, shot));
            pattern.clear();
            let mut start = prefix;
            let mut last = prefix;
            let mut event = 0usize;
            for (instruction, events) in prepared.slots_from(0).take(prefix).enumerate() {
                for noise_event in events {
                    if let Some(letters) = draw_frame_branch(noise_event, &mut rng) {
                        if pattern.is_empty() {
                            start = instruction;
                        }
                        last = instruction;
                        pattern.push(Insertion { event, letters });
                    }
                    event += 1;
                }
            }
            let group = match index.get(pattern.as_slice()) {
                Some(&group) => group,
                None => {
                    let group = index.len();
                    if (group + 1) * 10 > num_shots * 9 {
                        return None;
                    }
                    index.insert(pattern.clone(), group);
                    starts.push(start);
                    lasts.push(last);
                    group
                }
            };
            shot_group.push(group);
        }

        let mut patterns = vec![Vec::new(); index.len()];
        for (pattern, group) in index {
            patterns[group] = pattern;
        }
        let mut offsets = vec![0usize; patterns.len() + 1];
        for &group in &shot_group {
            offsets[group + 1] += 1;
        }
        for group in 0..patterns.len() {
            offsets[group + 1] += offsets[group];
        }
        let mut cursor = offsets.clone();
        let mut members = vec![0usize; num_shots];
        for (shot, &group) in shot_group.iter().enumerate() {
            members[cursor[group]] = shot;
            cursor[group] += 1;
        }
        Some(Self {
            prefix,
            patterns,
            starts,
            lasts,
            members,
            shot_group,
            offsets,
            prepared,
        })
    }

    pub(crate) fn num_groups(&self) -> usize {
        self.patterns.len()
    }

    pub(super) fn members(&self, group: usize) -> &[usize] {
        &self.members[self.offsets[group]..self.offsets[group + 1]]
    }
}

/// Builds the backend a group evolves on, from the group's first member seed.
pub(crate) type GroupBackendFactory<'a> = &'a (dyn Fn(u64) -> Box<dyn Backend + Send> + Sync);

/// One group's index, member records in member order, and backend metadata.
pub(super) type GroupRun = (usize, Vec<Vec<bool>>, crate::metadata::RunMetadata);

/// Draw the record of each member shot of `group` from the state's
/// distribution, `weights` in basis order.
///
/// Member shot `i` draws its outcome and then its readout flips from
/// `ChaCha8Rng::seed_from_u64(mix_seed(seed, i))`, the stream a per-shot
/// trajectory measures on, apart from the stream its errors came from. The
/// outcome is an inverse-CDF draw: the members' uniforms are sorted and matched
/// against one cumulative pass over the distribution.
pub(super) fn group_records(
    groups: &PauliGroups,
    group: usize,
    circuit: &Circuit,
    meas_map: &[(usize, usize)],
    readout: &[Option<ReadoutError>],
    seed: u64,
    weights: impl IntoIterator<Item = f64>,
) -> Vec<Vec<bool>> {
    let members = groups.members(group);
    let mut draws: Vec<(f64, usize)> = members
        .iter()
        .enumerate()
        .map(|(k, &shot)| {
            let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
            (rand::RngExt::random::<f64>(&mut rng), k)
        })
        .collect();
    draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let outcomes = inverse_cdf(&draws, weights);

    let has_readout = readout.iter().any(Option::is_some);
    members
        .iter()
        .zip(&outcomes)
        .map(|(&shot, &basis)| {
            let mut bits = vec![false; circuit.num_classical_bits];
            for &(qubit, cbit) in meas_map {
                bits[cbit] = (basis >> qubit) & 1 == 1;
            }
            if has_readout {
                let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                let _: f64 = rand::RngExt::random(&mut rng);
                apply_readout_errors(&mut bits, readout, &mut rng);
            }
            bits
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct GroupRunCtx<'a> {
    pub(super) groups: &'a PauliGroups,
    pub(super) circuit: &'a Circuit,
    pub(super) noise: &'a NoiseModel,
    pub(super) seed: u64,
}

#[derive(Clone, Copy)]
pub(super) struct GroupReadout<'a> {
    pub(super) meas_map: &'a [(usize, usize)],
    pub(super) readout: &'a [Option<ReadoutError>],
}

#[derive(Clone, Copy)]
pub(super) struct PatternSpan {
    pub(super) group: usize,
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) ordinal: usize,
}

#[cfg(feature = "gpu")]
pub(crate) struct GpuGroupRun<'a> {
    pub(crate) groups: &'a PauliGroups,
    pub(crate) circuit: &'a Circuit,
    pub(crate) noise: &'a NoiseModel,
    pub(crate) seed: u64,
    pub(crate) context: std::sync::Arc<crate::gpu::GpuContext>,
    pub(crate) soft: bool,
    pub(crate) route: crate::metadata::ResolvedBackend,
    pub(crate) limits: &'a ResolvedLimits,
}

/// Evolve one pattern's state on the backend `build` makes from the group's
/// first member seed, then draw its members' records via native basis sampling
/// when supported by MPS or from `probabilities()` otherwise.
fn run_built_group(
    ctx: GroupRunCtx<'_>,
    readout_ctx: GroupReadout<'_>,
    group: usize,
    build: GroupBackendFactory<'_>,
    route: crate::metadata::ResolvedBackend,
) -> Result<GroupRun> {
    let GroupRunCtx {
        groups,
        circuit,
        noise: _,
        seed,
    } = ctx;
    let GroupReadout { meas_map, readout } = readout_ctx;
    let members = groups.members(group);
    let mut backend = build(crate::rng::mix_seed(seed, members[0]));
    if groups.patterns[group].is_empty() {
        evolve_error_free(backend.as_mut(), circuit, groups.prefix)?;
    } else {
        backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
        evolve_pattern(
            backend.as_mut(),
            ctx,
            PatternSpan {
                group,
                from: 0,
                to: groups.prefix,
                ordinal: 0,
            },
        )?;
    }
    let records = if matches!(route, crate::metadata::ResolvedBackend::Mps)
        && backend.supports_native_sampling()
    {
        let samples =
            backend.sample_basis_states(members.len(), crate::rng::mix_seed(seed, members[0]))?;
        let has_readout = readout.iter().any(Option::is_some);
        members
            .iter()
            .enumerate()
            .map(|(k, &shot)| {
                let mut bits = vec![false; circuit.num_classical_bits];
                for &(qubit, cbit) in meas_map {
                    bits[cbit] = samples.bit(k, qubit);
                }
                if has_readout {
                    let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                    let _: f64 = rand::RngExt::random(&mut rng);
                    apply_readout_errors(&mut bits, readout, &mut rng);
                }
                bits
            })
            .collect()
    } else {
        let probabilities = backend.probabilities()?;
        group_records(
            groups,
            group,
            circuit,
            meas_map,
            readout,
            seed,
            probabilities,
        )
    };
    Ok((
        group,
        records,
        crate::backend::backend_metadata(backend.as_ref()),
    ))
}

/// Run `chunk`, groups in ascending start order, on the host statevector.
///
/// A noiseless checkpoint advances once through the raw prefix. Each group with
/// errors copies it at its start and continues raw from there, which is the
/// operation sequence it would apply from |0...0⟩, up to its last insertion.
/// From the fusion width on, the noiseless rest runs as a fused stream shared by
/// every group whose last insertion sits on the same instruction. The weights
/// pass reads the amplitudes, so no `2^n` table is built. At the statevector
/// cap, where a second state would not fit, every group starts from |0...0⟩ and
/// runs raw instead.
pub(super) fn run_statevector_chunk(
    ctx: GroupRunCtx<'_>,
    readout_ctx: GroupReadout<'_>,
    chunk: &[usize],
    limits: &ResolvedLimits,
) -> Result<Vec<GroupRun>> {
    let GroupRunCtx {
        groups,
        circuit,
        noise,
        seed,
    } = ctx;
    let checkpointed = circuit.num_qubits < limits.statevector_qubits.value;
    let mut checkpoint = StatevectorBackend::with_limits(seed, limits);
    if checkpointed {
        checkpoint.init(circuit.num_qubits, circuit.num_classical_bits)?;
    }
    let fused_tails =
        checkpointed && circuit.num_qubits >= crate::circuit::fusion::MIN_QUBITS_FOR_FUSION;
    let mut tails: BTreeMap<usize, Circuit> = BTreeMap::new();
    let mut spans: HashMap<(usize, usize), Circuit> = HashMap::new();
    let mut backend = StatevectorBackend::with_limits(seed, limits);
    let mut at = 0usize;
    let mut ordinal = 0usize;
    let mut runs = Vec::with_capacity(chunk.len());
    for &group in chunk {
        if groups.patterns[group].is_empty() {
            evolve_error_free(&mut backend, circuit, groups.prefix)?;
        } else if !checkpointed {
            backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
            evolve_pattern(
                &mut backend,
                ctx,
                PatternSpan {
                    group,
                    from: 0,
                    to: groups.prefix,
                    ordinal: 0,
                },
            )?;
        } else {
            let start = groups.starts[group];
            for (instruction, events) in circuit.instructions[at..start]
                .iter()
                .zip(&noise.after_gate[at..start])
            {
                checkpoint.apply(instruction)?;
                ordinal += events.len();
            }
            at = start;
            backend.copy_state_from(&checkpoint);
            if fused_tails {
                let tail = groups.lasts[group] + 1;
                evolve_pattern_fused(
                    &mut backend,
                    ctx,
                    PatternSpan {
                        group,
                        from: start,
                        to: tail,
                        ordinal,
                    },
                    &mut spans,
                )?;
                while let Some(entry) = tails.first_entry() {
                    if *entry.key() > start {
                        break;
                    }
                    entry.remove();
                }
                spans.retain(|&(s, _), _| s >= start);
                let fused = tails
                    .entry(tail)
                    .or_insert_with(|| fused_noiseless(&backend, circuit, tail..groups.prefix));
                backend.apply_instructions(&fused.instructions)?;
            } else {
                evolve_pattern(
                    &mut backend,
                    ctx,
                    PatternSpan {
                        group,
                        from: start,
                        to: groups.prefix,
                        ordinal,
                    },
                )?;
            }
        }
        let records = group_records_statevector(ctx, readout_ctx, group, &backend);
        runs.push((group, records, crate::backend::backend_metadata(&backend)));
    }
    Ok(runs)
}

fn evolve_pattern_fused(
    backend: &mut StatevectorBackend,
    ctx: GroupRunCtx<'_>,
    span: PatternSpan,
    spans: &mut HashMap<(usize, usize), Circuit>,
) -> Result<()> {
    let GroupRunCtx {
        groups,
        circuit,
        noise,
        ..
    } = ctx;
    let PatternSpan {
        group,
        from,
        to,
        mut ordinal,
    } = span;
    let mut insertions = groups.patterns[group].iter().peekable();
    let mut idx = from;
    while idx < to {
        let span_start = idx;
        let mut span_ord = ordinal;
        while idx < to {
            let ev_len = noise.after_gate[idx].len();
            let hits = insertions
                .peek()
                .is_some_and(|ins| ins.event < span_ord + ev_len);
            if hits {
                break;
            }
            span_ord += ev_len;
            idx += 1;
        }
        let span_len = idx - span_start;
        if span_len >= 4 {
            let fused = spans
                .entry((span_start, idx))
                .or_insert_with(|| fused_noiseless(backend, circuit, span_start..idx));
            backend.apply_instructions(&fused.instructions)?;
        } else {
            for inst in &circuit.instructions[span_start..idx] {
                backend.apply(inst)?;
            }
        }
        ordinal = span_ord;
        if idx < to {
            backend.apply(&circuit.instructions[idx])?;
            for event in &noise.after_gate[idx] {
                if let Some(insertion) = insertions.next_if(|ins| ins.event == ordinal) {
                    for (&qubit, &letter) in event.qubits.iter().zip(&insertion.letters) {
                        apply_pauli_op(backend, qubit, letter)?;
                    }
                }
                ordinal += 1;
            }
            idx += 1;
        }
    }
    Ok(())
}

pub(super) fn inverse_cdf_statevector(
    draws: &[(f64, usize)],
    backend: &StatevectorBackend,
) -> Vec<usize> {
    let state = backend.state_vector();
    let scale = backend.probability_scale();
    #[cfg(feature = "parallel")]
    if backend.num_qubits() >= crate::backend::kernel_parallel_qubits() && !draws.is_empty() {
        let chunk_size = crate::backend::MIN_PAR_ELEMS;
        let chunk_sums: Vec<f64> = state
            .par_chunks(chunk_size)
            .map(|chunk| chunk.iter().map(|a| a.norm_sqr()).sum::<f64>() * scale)
            .collect();
        let mut outcomes = vec![0usize; draws.len()];
        let mut cumulative = 0.0f64;
        let mut next = 0usize;
        let mut last_nonzero_chunk = None;
        for (c_idx, &sum) in chunk_sums.iter().enumerate() {
            if sum == 0.0 {
                continue;
            }
            last_nonzero_chunk = Some(c_idx);
            let prev = cumulative;
            cumulative += sum;
            let start_next = next;
            while next < draws.len() && draws[next].0 < cumulative {
                next += 1;
            }
            if next > start_next {
                let base = c_idx * chunk_size;
                let mut local_cum = prev;
                let mut cur = start_next;
                let mut last_nz = base;
                for (offset, amp) in state[base..(base + chunk_size).min(state.len())]
                    .iter()
                    .enumerate()
                {
                    let w = amp.norm_sqr() * scale;
                    if w == 0.0 {
                        continue;
                    }
                    local_cum += w;
                    last_nz = base + offset;
                    while cur < next && draws[cur].0 < local_cum {
                        outcomes[draws[cur].1] = last_nz;
                        cur += 1;
                    }
                    if cur == next {
                        break;
                    }
                }
                for &(_, slot) in &draws[cur..next] {
                    outcomes[slot] = last_nz;
                }
            }
            if next == draws.len() {
                break;
            }
        }
        if next < draws.len() {
            let mut last_nz = 0usize;
            if let Some(c_idx) = last_nonzero_chunk {
                let base = c_idx * chunk_size;
                let end = (base + chunk_size).min(state.len());
                for (offset, amp) in state[base..end].iter().enumerate().rev() {
                    if amp.norm_sqr() > 0.0 {
                        last_nz = base + offset;
                        break;
                    }
                }
            }
            for &(_, slot) in &draws[next..] {
                outcomes[slot] = last_nz;
            }
        }
        return outcomes;
    }
    inverse_cdf(draws, state.iter().map(|amp| amp.norm_sqr() * scale))
}

fn group_records_statevector(
    ctx: GroupRunCtx<'_>,
    readout_ctx: GroupReadout<'_>,
    group: usize,
    backend: &StatevectorBackend,
) -> Vec<Vec<bool>> {
    let GroupRunCtx {
        groups,
        circuit,
        seed,
        ..
    } = ctx;
    let GroupReadout { meas_map, readout } = readout_ctx;
    let members = groups.members(group);
    let mut draws: Vec<(f64, usize)> = members
        .iter()
        .enumerate()
        .map(|(k, &shot)| {
            let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
            (rand::RngExt::random::<f64>(&mut rng), k)
        })
        .collect();
    draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let outcomes = inverse_cdf_statevector(&draws, backend);

    let has_readout = readout.iter().any(Option::is_some);
    members
        .iter()
        .zip(&outcomes)
        .map(|(&shot, &basis)| {
            let mut bits = vec![false; circuit.num_classical_bits];
            for &(qubit, cbit) in meas_map {
                bits[cbit] = (basis >> qubit) & 1 == 1;
            }
            if has_readout {
                let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                let _: f64 = rand::RngExt::random(&mut rng);
                apply_readout_errors(&mut bits, readout, &mut rng);
            }
            bits
        })
        .collect()
}

/// Initialize `backend` and run the circuit's first `prefix` instructions through
/// the fused plan a noiseless run takes, which no error insertion splits.
pub(super) fn evolve_error_free(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    prefix: usize,
) -> Result<()> {
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    let fused = fused_noiseless(backend, circuit, 0..prefix);
    backend.apply_instructions(&fused.instructions)
}

/// Instructions `span` of `circuit` as the fused plan a noiseless run of them
/// takes on `backend`.
fn fused_noiseless(
    backend: &dyn Backend,
    circuit: &Circuit,
    span: std::ops::Range<usize>,
) -> Circuit {
    let noiseless = circuit.with_instructions(circuit.instructions[span].to_vec());
    let expanded = crate::backend::expand_for_backend(backend, &noiseless);
    crate::backend::fuse_for_backend(backend, &expanded).into_owned()
}

/// Run instructions `from..to` of the circuit prefix with `group`'s Pauli errors
/// inserted after the events that fired, on a `backend` holding the state
/// before `from` and with `ordinal` events counted before it.
pub(super) fn evolve_pattern<B: Backend + ?Sized>(
    backend: &mut B,
    ctx: GroupRunCtx<'_>,
    span: PatternSpan,
) -> Result<()> {
    let GroupRunCtx {
        groups,
        circuit,
        noise,
        ..
    } = ctx;
    let PatternSpan {
        group,
        from,
        to,
        mut ordinal,
    } = span;
    let mut insertions = groups.patterns[group].iter().peekable();
    for (instruction, events) in circuit.instructions[from..to]
        .iter()
        .zip(&noise.after_gate[from..])
    {
        backend.apply(instruction)?;
        for event in events {
            if let Some(insertion) = insertions.next_if(|ins| ins.event == ordinal) {
                for (&qubit, &letter) in event.qubits.iter().zip(&insertion.letters) {
                    apply_pauli_op(backend, qubit, letter)?;
                }
            }
            ordinal += 1;
        }
    }
    Ok(())
}

/// Basis index each draw lands on, indexed by the draw's member slot, for
/// `draws` sorted by uniform and `weights` in basis order.
///
/// Draws past the last cumulative weight, which roundoff can leave short of
/// one, land on the last basis state with nonzero weight.
pub(super) fn inverse_cdf(
    draws: &[(f64, usize)],
    weights: impl IntoIterator<Item = f64>,
) -> Vec<usize> {
    let mut outcomes = vec![0usize; draws.len()];
    let mut cumulative = 0.0f64;
    let mut last_nonzero = 0usize;
    let mut next = 0usize;
    for (basis, weight) in weights.into_iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        cumulative += weight;
        last_nonzero = basis;
        while next < draws.len() && draws[next].0 < cumulative {
            outcomes[draws[next].1] = basis;
            next += 1;
        }
        if next == draws.len() {
            break;
        }
    }
    for &(_, k) in &draws[next..] {
        outcomes[k] = last_nonzero;
    }
    outcomes
}

/// Split `order` into at most `parts` contiguous runs of about equal work. A
/// group with errors costs the instructions it replays past its start, and the
/// error-free group a whole prefix.
#[cfg(feature = "parallel")]
pub(super) fn work_chunks<'a>(
    groups: &PauliGroups,
    order: &'a [usize],
    parts: usize,
) -> Vec<&'a [usize]> {
    balanced_chunks(order, parts, |&group| {
        if groups.patterns[group].is_empty() {
            groups.prefix
        } else {
            groups.prefix - groups.starts[group]
        }
    })
}

/// Split `items` into at most `parts` contiguous runs of about equal total `cost`.
#[cfg(feature = "parallel")]
pub(super) fn balanced_chunks<T>(
    items: &[T],
    parts: usize,
    cost: impl Fn(&T) -> usize,
) -> Vec<&[T]> {
    let total: usize = items.iter().map(&cost).sum();
    let mut chunks = Vec::with_capacity(parts);
    let mut begin = 0usize;
    let mut done = 0usize;
    for (index, item) in items.iter().enumerate() {
        done += cost(item);
        if done * parts >= total * (chunks.len() + 1) {
            chunks.push(&items[begin..=index]);
            begin = index + 1;
        }
    }
    chunks
}

/// Run Pauli grouped noisy shots on a GPU statevector backend using a device
/// checkpoint, tiled group evolution, and sorted sampling on the device.
#[cfg(feature = "gpu")]
pub(crate) fn run_gpu_statevector_groups(run: GpuGroupRun<'_>) -> Result<ShotsResult> {
    let GpuGroupRun {
        groups,
        circuit,
        noise,
        seed,
        context,
        soft,
        route,
        limits,
    } = run;
    let mut backend = if soft {
        StatevectorBackend::with_limits(seed, limits).with_gpu_auto(context.clone())
    } else {
        StatevectorBackend::with_limits(seed, limits).with_gpu(context.clone())
    };
    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
    if !backend.is_gpu_resident() {
        return run_pauli_groups(groups, circuit, noise, seed, None, route, limits);
    }

    let meas_map = circuit.measurement_map();
    let readout = written_readout(circuit, &noise.readout);
    let has_readout = readout.iter().any(Option::is_some);
    let checkpointed = context
        .fits_statevector_with_scratch(circuit.num_qubits)
        .unwrap_or(false);
    let mut checkpoint = if checkpointed {
        let mut cp = StatevectorBackend::with_limits(seed, limits).with_gpu(context);
        cp.init(circuit.num_qubits, circuit.num_classical_bits)?;
        Some(cp)
    } else {
        None
    };

    let mut order: Vec<usize> = (0..groups.num_groups()).collect();
    order.sort_by_key(|&group| groups.starts[group]);

    let mut at = 0usize;
    let mut ordinal = 0usize;
    let mut group_stream: Vec<Instruction> = Vec::new();
    let mut runs = Vec::with_capacity(order.len());
    let mut error_free_fused: Option<Circuit> = None;

    for (idx_in_order, &group) in order.iter().enumerate() {
        if groups.patterns[group].is_empty() {
            if idx_in_order > 0 {
                backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
            }
            let fused = error_free_fused
                .get_or_insert_with(|| fused_noiseless(&backend, circuit, 0..groups.prefix));
            backend.apply_instructions(&fused.instructions)?;
        } else {
            let (from, start_ord) = if let Some(cp) = checkpoint.as_mut() {
                let start = groups.starts[group];
                if start > at {
                    let span = &circuit.instructions[at..start];
                    if span.len() == 1 {
                        cp.apply(&span[0])?;
                    } else {
                        cp.apply_instructions(span)?;
                    }
                    for events in &noise.after_gate[at..start] {
                        ordinal += events.len();
                    }
                    at = start;
                }
                backend.copy_gpu_state_from(cp)?;
                (start, ordinal)
            } else {
                if idx_in_order > 0 {
                    backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
                }
                (0, 0)
            };

            group_stream.clear();
            let mut insertions = groups.patterns[group].iter().peekable();
            let mut ord = start_ord;
            for (instruction, events) in circuit.instructions[from..groups.prefix]
                .iter()
                .zip(&noise.after_gate[from..])
            {
                group_stream.push(instruction.clone());
                for event in events {
                    if let Some(insertion) = insertions.next_if(|ins| ins.event == ord) {
                        for (&qubit, &letter) in event.qubits.iter().zip(&insertion.letters) {
                            let gate = match letter {
                                PauliOp::X => Gate::X,
                                PauliOp::Y => Gate::Y,
                                PauliOp::Z => Gate::Z,
                                PauliOp::I => continue,
                            };
                            group_stream.push(Instruction::Gate {
                                gate,
                                targets: smallvec![qubit],
                            });
                        }
                    }
                    ord += 1;
                }
            }
            if group_stream.len() == 1 {
                backend.apply(&group_stream[0])?;
            } else if !group_stream.is_empty() {
                backend.apply_instructions(&group_stream)?;
            }
        }

        let members = groups.members(group);
        let records = if backend.walks_on_device(members.len()) {
            let mut draws: Vec<(f64, usize)> = members
                .iter()
                .enumerate()
                .map(|(k, &shot)| {
                    let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                    (rand::RngExt::random::<f64>(&mut rng), k)
                })
                .collect();
            draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let sorted: Vec<f64> = draws.iter().map(|&(u, _)| u).collect();
            match backend.sample_sorted_on_device(&sorted)? {
                Some(indices) => {
                    let mut outcomes = vec![0usize; members.len()];
                    for (&(_, k), &idx) in draws.iter().zip(&indices) {
                        outcomes[k] = idx as usize;
                    }
                    members
                        .iter()
                        .zip(&outcomes)
                        .map(|(&shot, &basis)| {
                            let mut bits = vec![false; circuit.num_classical_bits];
                            for &(qubit, cbit) in &meas_map {
                                bits[cbit] = (basis >> qubit) & 1 == 1;
                            }
                            if has_readout {
                                let mut rng =
                                    ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                                let _: f64 = rand::RngExt::random(&mut rng);
                                apply_readout_errors(&mut bits, &readout, &mut rng);
                            }
                            bits
                        })
                        .collect()
                }
                None => {
                    let probs = backend.probabilities()?;
                    group_records(groups, group, circuit, &meas_map, &readout, seed, probs)
                }
            }
        } else {
            let probs = backend.probabilities()?;
            group_records(groups, group, circuit, &meas_map, &readout, seed, probs)
        };
        runs.push((group, records, crate::backend::backend_metadata(&backend)));
    }

    collect_groups(groups, circuit, route, runs)
}

/// Run every shot of `groups`, one evolution per distinct error pattern, and
/// return the shots in index order.
///
/// `build` is `None` for the host statevector, where groups run in ascending
/// start order off a shared noiseless checkpoint, and otherwise builds the
/// `route` backend each group evolves on from |0...0⟩. Groups split across Rayon
/// workers under the rule the per-shot trajectories use for `route`: on the
/// host statevector as contiguous runs of the start order balanced by work, each
/// worker holding its checkpoint and one group state, and otherwise one group
/// at a time. Every draw depends only on its shot's seed, so the result does
/// not depend on the thread count.
pub(crate) fn run_pauli_groups(
    groups: &PauliGroups,
    circuit: &Circuit,
    noise: &NoiseModel,
    seed: u64,
    build: Option<GroupBackendFactory<'_>>,
    route: crate::metadata::ResolvedBackend,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let meas_map = circuit.measurement_map();
    let readout = written_readout(circuit, &noise.readout);
    let ctx = GroupRunCtx {
        groups,
        circuit,
        noise,
        seed,
    };
    let readout_ctx = GroupReadout {
        meas_map: &meas_map,
        readout: &readout,
    };
    #[cfg(feature = "parallel")]
    let split = groups.num_groups() > 1 && trajectories_split(route, circuit.num_qubits);

    let Some(build) = build else {
        let mut order: Vec<usize> = (0..groups.num_groups()).collect();
        order.sort_by_key(|&group| groups.starts[group]);
        let run = |chunk: &[usize]| run_statevector_chunk(ctx, readout_ctx, chunk, limits);
        #[cfg(feature = "parallel")]
        if split {
            let chunks = work_chunks(groups, &order, rayon::current_num_threads());
            let runs: Result<Vec<Vec<GroupRun>>> = chunks
                .into_par_iter()
                .map(|chunk| crate::backend::with_serial_kernels(|| run(chunk)))
                .collect();
            return collect_groups(groups, circuit, route, runs?.into_iter().flatten());
        }
        return collect_groups(groups, circuit, route, run(&order)?);
    };

    let run = |group: usize| run_built_group(ctx, readout_ctx, group, build, route);
    #[cfg(feature = "parallel")]
    if split {
        let runs: Result<Vec<GroupRun>> = (0..groups.num_groups())
            .into_par_iter()
            .map(|group| crate::backend::with_serial_kernels(|| run(group)))
            .collect();
        return collect_groups(groups, circuit, route, runs?);
    }
    let runs: Result<Vec<GroupRun>> = (0..groups.num_groups()).map(run).collect();
    collect_groups(groups, circuit, route, runs?)
}

/// A run of one group's members, `members(group)[range]`.
pub(super) type Segment = (usize, std::ops::Range<usize>);

/// One shot's index, record, and backend metadata.
pub(super) type ShotRun = (usize, Vec<bool>, crate::metadata::RunMetadata);

/// Run every shot of `groups`, sampled by [`PauliGroups::sample_replayed`], on
/// the host statevector, and return the shots in index order.
///
/// Each distinct error pattern evolves raw off a noiseless checkpoint to the end
/// of the prefix, the operation sequence a trajectory applies from |0...0⟩. Each
/// member shot then copies that state, reseeds the backend with its shot seed,
/// redraws its prefix errors to advance its noise stream, and finishes as its
/// per-shot trajectory would, so it keeps its per-shot bits. Shots split across
/// Rayon workers under the per-shot rule for `route`, as contiguous runs of the
/// start order balanced by work; a group whose members span two runs evolves
/// once in each.
pub(crate) fn run_replayed_groups(
    groups: &PauliGroups,
    circuit: &Circuit,
    noise: &NoiseModel,
    seed: u64,
    route: crate::metadata::ResolvedBackend,
    limits: &ResolvedLimits,
) -> Result<ShotsResult> {
    let readout = ShotReadout::new(circuit, &noise.readout);
    let mut order: Vec<usize> = (0..groups.num_groups()).collect();
    order.sort_by_key(|&group| groups.starts[group]);
    let run = |segments: Vec<Segment>| {
        run_replayed_chunk(groups, &segments, circuit, noise, &readout, seed, limits)
    };
    let num_shots = groups.members.len();
    #[cfg(feature = "parallel")]
    if num_shots >= 4 && trajectories_split(route, circuit.num_qubits) {
        let suffix = circuit.instructions.len() - groups.prefix;
        let chunks = replay_chunks(groups, &order, rayon::current_num_threads(), suffix);
        let runs: Result<Vec<Vec<ShotRun>>> = chunks
            .into_par_iter()
            .map(|chunk| crate::backend::with_serial_kernels(|| run(chunk)))
            .collect();
        return fold_replayed(circuit, route, num_shots, runs?.into_iter().flatten());
    }
    let whole = order
        .iter()
        .map(|&group| (group, 0..groups.members(group).len()))
        .collect();
    fold_replayed(circuit, route, num_shots, run(whole)?)
}

/// Split the member shots of `order` into at most `parts` contiguous runs of
/// about equal work: a group's evolution past its start, then `suffix`
/// instructions per member.
#[cfg(feature = "parallel")]
pub(super) fn replay_chunks(
    groups: &PauliGroups,
    order: &[usize],
    parts: usize,
    suffix: usize,
) -> Vec<Vec<Segment>> {
    let total: usize = order
        .iter()
        .map(|&group| groups.prefix - groups.starts[group] + groups.members(group).len() * suffix)
        .sum();
    let mut chunks = Vec::with_capacity(parts);
    let mut current = Vec::new();
    let mut done = 0usize;
    for &group in order {
        done += groups.prefix - groups.starts[group];
        let count = groups.members(group).len();
        let mut first = 0usize;
        for member in 0..count {
            done += suffix;
            if done * parts >= total * (chunks.len() + 1) {
                current.push((group, first..member + 1));
                chunks.push(std::mem::take(&mut current));
                first = member + 1;
            }
        }
        if first < count {
            current.push((group, first..count));
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Run `segments`, in ascending start order, off one noiseless checkpoint.
pub(super) fn run_replayed_chunk(
    groups: &PauliGroups,
    segments: &[Segment],
    circuit: &Circuit,
    noise: &NoiseModel,
    readout: &ShotReadout,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<Vec<ShotRun>> {
    let mut checkpoint = StatevectorBackend::with_limits(seed, limits);
    checkpoint.init(circuit.num_qubits, circuit.num_classical_bits)?;
    let mut state = StatevectorBackend::with_limits(seed, limits);
    let mut backend = StatevectorBackend::with_limits(seed, limits);
    let mut at = 0usize;
    let mut ordinal = 0usize;
    let mut runs = Vec::new();
    for (group, range) in segments {
        let start = groups.starts[*group];
        for (instruction, events) in circuit.instructions[at..start]
            .iter()
            .zip(&noise.after_gate[at..start])
        {
            checkpoint.apply(instruction)?;
            ordinal += events.len();
        }
        at = start;
        state.copy_state_from(&checkpoint);
        evolve_pattern(
            &mut state,
            GroupRunCtx {
                groups,
                circuit,
                noise,
                seed,
            },
            PatternSpan {
                group: *group,
                from: start,
                to: groups.prefix,
                ordinal,
            },
        )?;
        for &shot in &groups.members(*group)[range.clone()] {
            let shot_seed = crate::rng::mix_seed(seed, shot);
            backend.copy_state_from(&state);
            backend.rng = ChaCha8Rng::seed_from_u64(shot_seed);
            let mut rng = noise_rng(shot_seed);
            for event in groups.prepared.events_before(groups.prefix) {
                draw_frame_branch(event, &mut rng);
            }
            let bits = finish_trajectory(
                &mut backend,
                circuit,
                &groups.prepared,
                groups.prefix,
                readout,
                &mut rng,
            )?;
            runs.push((shot, bits, crate::backend::backend_metadata(&backend)));
        }
    }
    Ok(runs)
}

pub(super) fn fold_replayed(
    circuit: &Circuit,
    route: crate::metadata::ResolvedBackend,
    num_shots: usize,
    runs: impl IntoIterator<Item = ShotRun>,
) -> Result<ShotsResult> {
    let mut slots = vec![None; num_shots];
    for (shot, bits, metadata) in runs {
        slots[shot] = Some((bits, metadata));
    }
    crate::engines::shots::fold_shots(
        circuit,
        route,
        slots
            .into_iter()
            .map(|slot| Ok(slot.expect("every shot runs in one segment"))),
    )
}

pub(super) fn collect_groups(
    groups: &PauliGroups,
    circuit: &Circuit,
    route: crate::metadata::ResolvedBackend,
    runs: impl IntoIterator<Item = GroupRun>,
) -> Result<ShotsResult> {
    let mut shots = vec![Vec::new(); groups.members.len()];
    let mut metadata = crate::metadata::RunMetadata::exact(route);
    for (index, (group, records, group_metadata)) in runs.into_iter().enumerate() {
        metadata.fold(index, group_metadata);
        for (&shot, record) in groups.members(group).iter().zip(records) {
            shots[shot] = record;
        }
    }
    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits).with_metadata(metadata))
}

fn init_statevector_for_expectation(
    backend: &mut StatevectorBackend,
    circuit: &Circuit,
    initial_state: Option<&[Complex64]>,
) -> Result<()> {
    match initial_state {
        Some(amps) => backend.init_from_amplitudes(amps.to_vec(), circuit.num_classical_bits),
        None => backend.init(circuit.num_qubits, circuit.num_classical_bits),
    }
}

fn run_statevector_expectation_chunk(
    ctx: GroupRunCtx<'_>,
    chunk: &[usize],
    initial_state: Option<&[Complex64]>,
    observables: &[Vec<crate::engines::unified_pauli::PauliTerm>],
    limits: &ResolvedLimits,
) -> Result<Vec<(usize, Vec<f64>)>> {
    let GroupRunCtx {
        groups,
        circuit,
        noise,
        seed,
    } = ctx;
    let checkpointed = circuit.num_qubits < limits.statevector_qubits.value;
    let mut checkpoint = StatevectorBackend::with_limits(seed, limits);
    let mut checkpoint_ready = false;
    let fused_tails =
        checkpointed && circuit.num_qubits >= crate::circuit::fusion::MIN_QUBITS_FOR_FUSION;
    let mut tails: BTreeMap<usize, Circuit> = BTreeMap::new();
    let mut spans: HashMap<(usize, usize), Circuit> = HashMap::new();
    let mut backend = StatevectorBackend::with_limits(seed, limits);
    let mut at = 0usize;
    let mut ordinal = 0usize;
    let mut out = Vec::with_capacity(chunk.len());

    for &group in chunk {
        if groups.patterns[group].is_empty() {
            init_statevector_for_expectation(&mut backend, circuit, initial_state)?;
            let fused = fused_noiseless(&backend, circuit, 0..groups.prefix);
            backend.apply_instructions(&fused.instructions)?;
        } else if !checkpointed {
            init_statevector_for_expectation(&mut backend, circuit, initial_state)?;
            evolve_pattern(
                &mut backend,
                ctx,
                PatternSpan {
                    group,
                    from: 0,
                    to: groups.prefix,
                    ordinal: 0,
                },
            )?;
        } else {
            if !checkpoint_ready {
                init_statevector_for_expectation(&mut checkpoint, circuit, initial_state)?;
                checkpoint_ready = true;
            }
            let start = groups.starts[group];
            for (instruction, events) in circuit.instructions[at..start]
                .iter()
                .zip(&noise.after_gate[at..start])
            {
                checkpoint.apply(instruction)?;
                ordinal += events.len();
            }
            at = start;
            backend.copy_state_from(&checkpoint);
            if fused_tails {
                let tail = groups.lasts[group] + 1;
                evolve_pattern_fused(
                    &mut backend,
                    ctx,
                    PatternSpan {
                        group,
                        from: start,
                        to: tail,
                        ordinal,
                    },
                    &mut spans,
                )?;
                while let Some(entry) = tails.first_entry() {
                    if *entry.key() > start {
                        break;
                    }
                    entry.remove();
                }
                spans.retain(|&(s, _), _| s >= start);
                let fused = tails
                    .entry(tail)
                    .or_insert_with(|| fused_noiseless(&backend, circuit, tail..groups.prefix));
                backend.apply_instructions(&fused.instructions)?;
            } else {
                evolve_pattern(
                    &mut backend,
                    ctx,
                    PatternSpan {
                        group,
                        from: start,
                        to: groups.prefix,
                        ordinal,
                    },
                )?;
            }
        }
        let values = if observables.is_empty() {
            Vec::new()
        } else {
            backend.pauli_expectations(observables)?
        };
        out.push((group, values));
    }
    Ok(out)
}

/// Evaluate Pauli expectations across `groups` on the host statevector. Each distinct
/// error pattern runs once, and Welford statistics accumulate in exact shot order.
pub(super) fn run_pauli_groups_expectations(
    ctx: GroupRunCtx<'_>,
    initial_state: Option<&[Complex64]>,
    observables: &[Vec<crate::engines::unified_pauli::PauliTerm>],
    trajectories: usize,
    route: crate::metadata::ResolvedBackend,
    limits: &ResolvedLimits,
) -> Result<crate::metadata::ExpectationResult> {
    let groups = ctx.groups;
    let mut order: Vec<usize> = (0..groups.num_groups()).collect();
    order.sort_by_key(|&group| groups.starts[group]);

    let run = |chunk: &[usize]| {
        run_statevector_expectation_chunk(ctx, chunk, initial_state, observables, limits)
    };

    #[cfg(feature = "parallel")]
    let group_runs: Vec<(usize, Vec<f64>)> =
        if groups.num_groups() > 1 && trajectories_split(route, ctx.circuit.num_qubits) {
            type GroupBatch = Vec<(usize, Vec<f64>)>;
            let chunks = work_chunks(groups, &order, rayon::current_num_threads());
            let runs: Result<Vec<GroupBatch>> = chunks
                .into_par_iter()
                .map(|chunk| crate::backend::with_serial_kernels(|| run(chunk)))
                .collect();
            runs?.into_iter().flatten().collect()
        } else {
            crate::backend::hybrid::on_narrow_pool(
                crate::backend::hybrid::route_wants_narrow_pool(route, ctx.circuit.num_qubits),
                || run(&order),
            )?
        };
    #[cfg(not(feature = "parallel"))]
    let group_runs: Vec<(usize, Vec<f64>)> = run(&order)?;

    let mut group_values: Vec<Vec<f64>> = vec![Vec::new(); groups.num_groups()];
    for (group, vals) in group_runs {
        group_values[group] = vals;
    }

    let mut stats = vec![crate::engines::unified_pauli::Welford::default(); observables.len()];
    for &group in &groups.shot_group {
        for (stat, &val) in stats.iter_mut().zip(&group_values[group]) {
            stat.push(val);
        }
    }

    let values: Vec<f64> = stats.iter().map(|s| s.mean()).collect();
    let std_errors: Vec<f64> = stats.iter().map(|s| s.std_error()).collect();
    let metadata = crate::metadata::RunMetadata::approximate(route)
        .with_shots(trajectories)
        .with_reason(crate::metadata::RouteRule::PerShot);
    Ok(crate::metadata::ExpectationResult {
        values,
        std_errors: Some(std_errors),
        metadata,
    })
}
