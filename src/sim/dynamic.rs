//! Per-shot execution of a [`DynamicProgram`].

use std::sync::Arc;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::branching::{self, BranchLimits};
use super::dispatch::{BackendPlan, ExecutionPlan, is_low_bond_trial, with_low_bond_fallback};
use super::noise::{NoiseBuilder, NoiseEvent, NoiseModel, ReadoutError};
#[cfg(feature = "parallel")]
use super::thresholds::{DYNAMIC_SPLIT_MIN_WORKERS, DYNAMIC_SPLIT_SHOTS_PER_WORKER};
use super::trajectory::{self, MemorySpec, PreparedNoise, ShotMemory};
use super::{
    BackendKind, CountsResult, RunMetadata, Seeded, ShotsResult, Unseeded, backend_metadata,
    decide_noisy_program, expand_for_backend, fuse_for_backend, mix_seed, resolve_held,
    run_counts_with, run_shots_with, run_shots_with_noise, validate_explicit_backend,
};
use crate::backend::Backend;
#[cfg(feature = "parallel")]
use crate::backend::PARALLEL_THRESHOLD_QUBITS;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::dynamic::{
    Action, BasicBlock, ClassicalValue, DynamicProgram, RotationKind, Terminator,
};
use crate::circuit::reorder::LinearOrder1d;
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::limits::{Limits, ResolvedLimits};

/// Blocks a shot may run before [`SimulateProgram::shots`] stops it, unless
/// [`SimulateProgram::max_steps`] sets another bound.
const DEFAULT_MAX_STEPS: u64 = 1_000_000;

/// Builder for running a [`DynamicProgram`], the counterpart of
/// [`Simulate`](super::Simulate) for programs with runtime control flow.
pub struct SimulateProgram<'p, SeedState> {
    program: &'p DynamicProgram,
    kind: BackendKind,
    seed: SeedState,
    max_steps: u64,
    noise: Option<&'p NoiseBuilder>,
    limits: Option<Limits>,
}

/// Start a run of `program` on [`BackendKind::Auto`].
///
/// A program with no runtime control flow runs as its one circuit does, through
/// [`simulate`](super::simulate), so it keeps every sampling shortcut and the
/// same seeded shots. Any other program has each block fused for the backend
/// once. On the host statevector the shots then walk the graph together,
/// splitting binomially at each measurement as circuits with mid-circuit
/// measurements do, so the program evolves once per distinct outcome history.
/// On any other backend every shot walks the graph on a fresh state, seeded as
/// the per-shot circuit routes seed shot `i`.
///
/// Auto routing reads every block at once, so a program holding only Clifford
/// gates runs on the stabilizer tableau, and a runtime rotation counts as a
/// non-Clifford gate. Stabilizer rank, Pauli propagation, and the distributed
/// statevector have no per-shot state to walk a graph on and decline.
pub fn simulate_program(program: &DynamicProgram) -> SimulateProgram<'_, Unseeded> {
    SimulateProgram {
        program,
        kind: BackendKind::Auto,
        seed: Unseeded,
        max_steps: DEFAULT_MAX_STEPS,
        noise: None,
        limits: None,
    }
}

impl<'p, SeedState> SimulateProgram<'p, SeedState> {
    pub fn backend(mut self, kind: BackendKind) -> Self {
        self.kind = kind;
        self
    }

    /// Run under `limits` instead of the process default ([`set_default_limits`]).
    ///
    /// Values `limits` leaves unset come from the process default, then the
    /// `PRISM_MAX_*` variables, then detection; see [`Limits`] for how a memory
    /// budget interacts with the per-cap values below it. A cap the run exceeds
    /// reports [`PrismError::ResourceLimit`] naming the field to raise.
    ///
    /// [`set_default_limits`]: crate::set_default_limits
    #[inline]
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = Some(limits);
        self
    }

    /// Blocks one shot may run before it stops with
    /// [`PrismError::StepLimit`], one million by default. Every block entered
    /// counts, the empty test at the head of a loop included.
    pub fn max_steps(mut self, max_steps: u64) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sample one noisy trajectory per shot, `rules` compiled against each block's
    /// circuit and each runtime rotation. Readout error flips a bit as a
    /// measurement writes it, so a branch reads the noisy bit and a classical write
    /// stores its value unflipped. Leak flags and quasi-static draws last the
    /// whole shot, across every block it enters, and [`ShotsResult::leaked`]
    /// records the qubits each shot leaked.
    pub fn noise(mut self, rules: &'p NoiseBuilder) -> Self {
        self.noise = Some(rules);
        self
    }

    fn resolved_limits(&self) -> Result<ResolvedLimits> {
        let limits = ResolvedLimits::resolve(self.limits.as_ref());
        limits.validate()?;
        Ok(limits)
    }
}

impl<'p> SimulateProgram<'p, Unseeded> {
    pub fn seed(self, seed: u64) -> SimulateProgram<'p, Seeded> {
        SimulateProgram {
            program: self.program,
            kind: self.kind,
            seed: Seeded { seed },
            max_steps: self.max_steps,
            noise: self.noise,
            limits: self.limits,
        }
    }
}

impl SimulateProgram<'_, Seeded> {
    /// Run `num_shots` shots and collect each one's classical bits.
    ///
    /// # Errors
    ///
    /// [`PrismError::StepLimit`] when a shot runs past the step bound,
    /// [`PrismError::IncompatibleBackend`] for a backend that cannot walk the
    /// graph or hold the program's gates, and anything a block's execution
    /// raises. Under [`SimulateProgram::noise`], also anything
    /// [`NoiseBuilder::build`] reports for a block, and
    /// [`PrismError::IncompatibleBackend`] for the density matrix, for a channel
    /// the backend cannot sample, and for an over-rotation rule matching a runtime
    /// rotation.
    pub fn shots(self, num_shots: usize) -> Result<ShotsResult> {
        let seed = self.seed.seed;
        let limits = &self.resolved_limits()?;
        if let Some(circuit) = self.program.static_circuit() {
            return match self.noise {
                Some(rules) => run_shots_with_noise(
                    self.kind,
                    circuit,
                    &rules.build(circuit)?,
                    num_shots,
                    seed,
                    limits,
                ),
                None => run_shots_with(self.kind, circuit, num_shots, seed, limits),
            };
        }
        let mut prepared = Prepared::new(
            self.program,
            &self.kind,
            seed,
            self.max_steps,
            limits,
            self.noise,
        )?;
        if prepared.noise.is_none() {
            return prepared.run(&self.kind, num_shots, seed);
        }
        let (plan, width) = (prepared.plan.clone(), self.program.num_qubits());
        with_low_bond_fallback(&self.kind, &plan, width, limits, |plan, limits| {
            prepared.plan = plan.clone();
            prepared.limits = *limits;
            prepared.run(&self.kind, num_shots, seed)
        })
    }

    /// Run `num_shots` shots and count each distinct outcome.
    ///
    /// # Errors
    ///
    /// Same conditions as [`SimulateProgram::shots`].
    pub fn sample_counts(self, num_shots: usize) -> Result<CountsResult> {
        let num_classical_bits = self.program.num_classical_bits();
        if self.noise.is_none()
            && let Some(circuit) = self.program.static_circuit()
        {
            let limits = self.resolved_limits()?;
            let (counts, metadata) =
                run_counts_with(self.kind, circuit, num_shots, self.seed.seed, &limits)?;
            return Ok(CountsResult {
                counts,
                num_classical_bits,
                metadata,
            });
        }
        let shots = self.shots(num_shots)?;
        Ok(CountsResult {
            counts: shots.counts(),
            num_classical_bits,
            metadata: shots.metadata,
        })
    }
}

struct PreparedBlock<'p> {
    instructions: Vec<Instruction>,
    block: &'p BasicBlock,
}

/// A program fused for one backend plan, ready to run any number of shots.
pub(super) struct Prepared<'p> {
    program: &'p DynamicProgram,
    plan: BackendPlan,
    blocks: Vec<PreparedBlock<'p>>,
    initial: Vec<ClassicalValue>,
    max_steps: u64,
    pub(super) limits: ResolvedLimits,
    noise: Option<ProgramNoise>,
    /// Chain order of a noisy MPS run over every block, which no single block shows.
    site_order: Option<Arc<LinearOrder1d>>,
}

/// A program's noise rules compiled block by block for its trajectories.
struct ProgramNoise {
    /// Each block's events in the slot layout of its own circuit.
    blocks: Vec<PreparedNoise>,
    /// Each block's events with one slot per action, empty but for rotations.
    actions: Vec<PreparedNoise>,
    /// Flipped as each measurement writes its bit.
    readout: Vec<Option<ReadoutError>>,
    /// What each shot keeps from block to block: leak flags, quasi-static draws.
    memory: Option<MemorySpec>,
}

impl ProgramNoise {
    /// Compile `rules` for `program`, also returning every event in one model
    /// for the route to read.
    fn compile(program: &DynamicProgram, rules: &NoiseBuilder) -> Result<(Self, NoiseModel)> {
        let mut built = Vec::with_capacity(program.blocks().len());
        let mut readout = Vec::new();
        for block in program.blocks() {
            let mut model = rules.build(&block.circuit)?;
            let mut rotations = Vec::with_capacity(block.actions.len());
            for action in &block.actions {
                rotations.push(match action {
                    Action::Rotation { kind, targets, .. } => {
                        rotation_events(program, rules, *kind, targets)?
                    }
                    Action::Assign { .. } | Action::WriteBits { .. } => Vec::new(),
                });
            }
            readout = std::mem::take(&mut model.readout);
            let rotations = NoiseModel {
                after_gate: rotations,
                readout: Vec::new(),
            };
            built.push((model, rotations));
        }
        let sources = PreparedNoise::compact_sources(
            built
                .iter()
                .flat_map(|(model, rotations)| [model, rotations]),
        );
        let mut blocks = Vec::with_capacity(built.len());
        let mut actions = Vec::with_capacity(built.len());
        let mut channels = Vec::new();
        for (model, rotations) in built {
            blocks.push(PreparedNoise::from_model(&model, &sources));
            actions.push(PreparedNoise::from_model(&rotations, &sources));
            channels.extend(model.after_gate);
            channels.extend(rotations.after_gate);
        }
        let channels = NoiseModel {
            after_gate: channels,
            readout: Vec::new(),
        };
        let compiled = Self {
            blocks,
            actions,
            readout: trajectory::flippable_readout(&readout),
            memory: MemorySpec::with_sources(channels.has_leakage(), sources.len()),
        };
        Ok((compiled, channels))
    }
}

/// The events `rules` place after a runtime `kind` rotation on `targets`,
/// compiled as a one-gate circuit.
fn rotation_events(
    program: &DynamicProgram,
    rules: &NoiseBuilder,
    kind: RotationKind,
    targets: &[usize],
) -> Result<Vec<NoiseEvent>> {
    let events_at = |angle: f64| -> Result<Vec<NoiseEvent>> {
        let mut circuit = Circuit::new(program.num_qubits(), program.num_held_bits());
        circuit.add_gate(kind.gate(angle), targets);
        Ok(rules.build(&circuit)?.after_gate.swap_remove(0))
    };
    let events = events_at(1.0)?;
    // A rule reading the angle emits different events at another one, and a
    // runtime angle exists only once the shot evaluates it.
    if events != events_at(2.0)? {
        return Err(PrismError::IncompatibleBackend {
            backend: "NoiseBuilder".into(),
            reason: format!(
                "an over-rotation rule scales with the angle of the gate it follows, and \
                 a runtime {kind:?} angle is known only once each shot evaluates it"
            ),
        });
    }
    Ok(events)
}

#[cfg(feature = "distributed")]
const DISTRIBUTED_LOCKSTEP: &str =
    "the distributed statevector runs its ranks in lockstep on one circuit";

impl<'p> Prepared<'p> {
    pub(super) fn new(
        program: &'p DynamicProgram,
        kind: &BackendKind,
        seed: u64,
        max_steps: u64,
        limits: &ResolvedLimits,
        rules: Option<&NoiseBuilder>,
    ) -> Result<Self> {
        let summary = program.summary_circuit();
        let (plan, noise) = match rules {
            None => (Self::plan(kind, &summary, limits)?, None),
            Some(rules) => {
                let (noise, plan) = Self::noisy_plan(program, kind, &summary, limits, rules)?;
                (plan, Some(noise))
            }
        };
        let site_order = noise
            .is_some()
            .then(|| plan.trajectory_site_order(&summary))
            .flatten();
        let blocks = if noise.is_some() {
            program
                .blocks()
                .iter()
                .map(|block| PreparedBlock {
                    instructions: block.circuit.instructions.clone(),
                    block,
                })
                .collect()
        } else {
            let probe = plan.build(seed, limits);
            program
                .blocks()
                .iter()
                .map(|block| {
                    let expanded = expand_for_backend(&*probe, &block.circuit);
                    let fused = fuse_for_backend(&*probe, &expanded);
                    PreparedBlock {
                        instructions: fused.into_owned().instructions,
                        block,
                    }
                })
                .collect()
        };
        Ok(Self {
            program,
            plan,
            blocks,
            initial: program
                .variables()
                .iter()
                .map(|variable| variable.initial)
                .collect(),
            max_steps,
            limits: *limits,
            noise,
            site_order,
        })
    }

    fn plan(kind: &BackendKind, summary: &Circuit, limits: &ResolvedLimits) -> Result<BackendPlan> {
        validate_explicit_backend(kind, summary, limits)?;
        match resolve_held(kind, summary, false, limits) {
            #[cfg(feature = "distributed")]
            ExecutionPlan::Backend(BackendPlan::Distributed(_)) => {
                Err(decline(kind, DISTRIBUTED_LOCKSTEP))
            }
            ExecutionPlan::Backend(mut plan) => {
                if kind.is_auto()
                    && matches!(
                        plan,
                        BackendPlan::RealStatevector {
                            accel: super::dispatch::Accel::Cpu
                        }
                    )
                    && summary.num_qubits <= limits.statevector_qubits.value
                {
                    plan = super::plan_for_family(
                        kind,
                        super::Family::Statevector,
                        summary.num_qubits,
                        limits,
                    );
                }
                Ok(plan)
            }
            _ => Err(decline(
                kind,
                "this engine keeps no per-shot state to walk a control-flow graph on",
            )),
        }
    }

    /// Compile `rules` and pick the trajectory backend that runs them.
    fn noisy_plan(
        program: &DynamicProgram,
        kind: &BackendKind,
        summary: &Circuit,
        limits: &ResolvedLimits,
        rules: &NoiseBuilder,
    ) -> Result<(ProgramNoise, BackendPlan)> {
        let incompatible = |reason: &str| PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: reason.into(),
        };
        if kind.is_density_matrix() {
            return Err(incompatible(
                "noise on a dynamic program runs one trajectory per shot, and the density \
                 matrix holds the mixture instead of a trajectory",
            ));
        }
        let (noise, channels) = ProgramNoise::compile(program, rules)?;
        let mut plan = decide_noisy_program(kind, summary, &channels, limits)?;
        // The summary holds a loop body once, so a bond bound read off it does not cover
        // the passes that follow.
        if is_low_bond_trial(kind, &plan, summary.num_qubits, limits) && program.has_loop() {
            plan = super::plan_for_family(
                kind,
                super::Family::Statevector,
                summary.num_qubits,
                limits,
            );
        }
        #[cfg(feature = "distributed")]
        if matches!(plan, BackendPlan::Distributed(_)) {
            return Err(decline(kind, DISTRIBUTED_LOCKSTEP));
        }
        Ok((noise, plan))
    }

    fn run(&self, kind: &BackendKind, num_shots: usize, seed: u64) -> Result<ShotsResult> {
        let num_qubits = self.program.num_qubits();
        if self.noise.is_none()
            && self.plan.is_host_statevector()
            && num_qubits < self.limits.statevector_qubits.value
        {
            #[cfg(feature = "parallel")]
            let parallel =
                super::shots_split_across_workers(kind, &[(self.plan.resolved(), num_qubits)])
                    && num_qubits >= branching::MIN_QUBITS_FOR_PARALLEL_SPLITS;
            #[cfg(not(feature = "parallel"))]
            let parallel = false;
            let branch_limits = BranchLimits::for_width(num_qubits, parallel, &self.limits);
            return branching::branch_program_shots(self, num_shots, seed, &branch_limits)
                .map(|result| self.without_private_bits(result));
        }
        self.run_per_shot(kind, num_shots, seed)
            .map(|result| self.without_private_bits(result))
    }

    /// `result` with each shot cut to the bits the program reports.
    fn without_private_bits(&self, mut result: ShotsResult) -> ShotsResult {
        let reported = self.program.num_classical_bits();
        if self.program.num_private_bits() > 0 {
            for shot in &mut result.shots {
                shot.truncate(reported);
            }
            result.num_classical_bits = reported;
        }
        result
    }

    fn run_per_shot(&self, kind: &BackendKind, num_shots: usize, seed: u64) -> Result<ShotsResult> {
        let reuse_sv = self.plan.is_host_statevector();
        let stab_lazy = self.plan.host_stabilizer_lazy();
        if self.noise.is_none() && stab_lazy.is_some() {
            let block_instructions: Vec<&[Instruction]> = self
                .blocks
                .iter()
                .map(|block| block.instructions.as_slice())
                .collect();
            if crate::engines::hyper_tableau::program_eligible(
                self.program,
                &block_instructions,
                num_shots,
                &self.limits,
            ) {
                return crate::engines::hyper_tableau::run_program_shots(
                    self.program,
                    &block_instructions,
                    &self.initial,
                    self.max_steps,
                    num_shots,
                    seed,
                    &self.limits,
                );
            }
        }
        let shot = |state: &mut ShotState, i: usize| -> Result<ShotRun> {
            let shot_seed = mix_seed(seed, i);
            if reuse_sv {
                let backend = state.statevector.get_or_insert_with(|| {
                    StatevectorBackend::with_limits(shot_seed, &self.limits)
                });
                backend.rng = ChaCha8Rng::seed_from_u64(shot_seed);
                let (bits, leaked) = self.run_shot(backend, &mut state.vars, shot_seed)?;
                return Ok((bits, leaked, backend_metadata(backend)));
            }
            if let Some(lazy) = stab_lazy {
                let backend = state
                    .stabilizer
                    .get_or_insert_with(|| StabilizerBackend::with_limits(shot_seed, &self.limits));
                backend.prepare_for_shot(shot_seed, lazy);
                let (bits, leaked) = self.run_shot(backend, &mut state.vars, shot_seed)?;
                return Ok((bits, leaked, backend_metadata(backend)));
            }
            let mut backend =
                self.plan
                    .build_in_order(shot_seed, &self.limits, self.site_order.as_ref());
            let (bits, leaked) = self.run_shot(&mut *backend, &mut state.vars, shot_seed)?;
            Ok((bits, leaked, backend_metadata(&*backend)))
        };

        #[cfg(feature = "parallel")]
        if self.shots_split(kind, num_shots) {
            use rayon::prelude::*;
            let runs: Vec<Result<ShotRun>> = (0..num_shots)
                .into_par_iter()
                .map_init(ShotState::default, |state, i| {
                    crate::backend::with_serial_shot(|| shot(state, i))
                })
                .collect();
            return self.fold(runs);
        }
        #[cfg(not(feature = "parallel"))]
        let _ = kind;
        let mut state = ShotState::default();
        self.fold((0..num_shots).map(|i| shot(&mut state, i)))
    }

    /// Whether [`Prepared::run_per_shot`] splits `num_shots` shots across workers.
    ///
    /// Where the kernels go parallel, a noisy host statevector still splits below the
    /// trajectory width, from [`DYNAMIC_SPLIT_SHOTS_PER_WORKER`] and if the memory budget
    /// holds a state for each worker.
    #[cfg(feature = "parallel")]
    fn shots_split(&self, kind: &BackendKind, num_shots: usize) -> bool {
        let num_qubits = self.program.num_qubits();
        if num_shots <= 1 {
            return false;
        }
        if self.plan.host_stabilizer_lazy().is_some() {
            return super::batch::stabilizer_shots_split_across_workers(
                num_qubits,
                num_shots,
                &self.limits,
            );
        }
        if super::shots_split_across_workers(kind, &[(self.plan.resolved(), num_qubits)]) {
            return true;
        }
        let widths = PARALLEL_THRESHOLD_QUBITS..trajectory::SPLIT_STATEVECTOR_QUBITS;
        if self.noise.is_none()
            || !self.plan.is_host_statevector()
            || super::batch::bound_to_one_context(kind, num_qubits)
            || !widths.contains(&num_qubits)
        {
            return false;
        }
        let workers = rayon::current_num_threads();
        let shots_at_widest = num_shots << (widths.end - 1 - num_qubits);
        shots_at_widest >= DYNAMIC_SPLIT_SHOTS_PER_WORKER * workers.max(DYNAMIC_SPLIT_MIN_WORKERS)
            && workers.min(num_shots)
                <= BranchLimits::for_width(num_qubits, false, &self.limits).max_live_states
    }

    fn fold(&self, runs: impl IntoIterator<Item = Result<ShotRun>>) -> Result<ShotsResult> {
        trajectory::collect_trajectory_shots(
            self.program.num_held_bits(),
            self.noise.as_ref().and_then(|noise| noise.memory),
            self.plan.resolved(),
            runs,
        )
    }

    /// Walk the graph once from a fresh state, returning the classical bits and
    /// the qubits the shot leaked (empty unless the noise carries leakage). A
    /// noisy program draws its noise from the stream of `shot_seed` a circuit
    /// trajectory uses.
    fn run_shot(
        &self,
        backend: &mut dyn Backend,
        vars: &mut Vec<ClassicalValue>,
        shot_seed: u64,
    ) -> Result<(Vec<bool>, Vec<bool>)> {
        backend.init(self.program.num_qubits(), self.program.num_held_bits())?;
        vars.clear();
        vars.extend_from_slice(&self.initial);
        let mut steps = 0;
        self.count_step(0, &mut steps)?;
        if let Some(noise) = &self.noise {
            let mut rng = trajectory::noise_rng(shot_seed);
            return self.run_noisy_shot(noise, steps, backend, vars, &mut rng);
        }
        self.apply_block(0, backend)?;
        self.run_from(0, steps, backend, vars)?;
        Ok((backend.classical_results().to_vec(), Vec::new()))
    }

    /// [`Prepared::run_shot`] past the entry's step count, firing each block's
    /// events after their instructions and readout error as each measurement writes.
    /// Leak flags and quasi-static draws carry from each block to the next, so a
    /// shot draws them in the order a circuit trajectory over the same
    /// instructions does.
    fn run_noisy_shot(
        &self,
        noise: &ProgramNoise,
        mut steps: u64,
        backend: &mut dyn Backend,
        vars: &mut [ClassicalValue],
        rng: &mut ChaCha8Rng,
    ) -> Result<(Vec<bool>, Vec<bool>)> {
        let mut memory = noise
            .memory
            .map(|spec| ShotMemory::new(self.program.num_qubits(), spec, rng));
        let mut at = 0;
        loop {
            let circuit = &self.blocks[at].block.circuit;
            let events = &noise.blocks[at];
            match &mut memory {
                Some(memory) => trajectory::evolve_with_memory(
                    backend,
                    circuit,
                    events,
                    memory,
                    &noise.readout,
                    rng,
                )?,
                None => trajectory::evolve_noisy(backend, circuit, events, 0, &noise.readout, rng)?,
            }
            let rotations = Some((&noise.actions[at], memory.as_mut(), &mut *rng));
            let Some(next) = self.finish_block_with(at, backend, vars, rotations)? else {
                break;
            };
            self.count_step(next, &mut steps)?;
            at = next;
        }
        let bits = backend.classical_results().to_vec();
        let leaked = memory.map(ShotMemory::into_ever_leaked).unwrap_or_default();
        Ok((bits, leaked))
    }

    /// Carry a shot whose state has run block `at`'s circuit to the end of the
    /// graph, `steps` blocks entered so far.
    pub(super) fn run_from(
        &self,
        mut at: usize,
        mut steps: u64,
        backend: &mut dyn Backend,
        vars: &mut [ClassicalValue],
    ) -> Result<()> {
        while let Some(next) = self.finish_block(at, backend, vars)? {
            self.count_step(next, &mut steps)?;
            self.apply_block(next, backend)?;
            at = next;
        }
        Ok(())
    }

    fn apply_block(&self, at: usize, backend: &mut dyn Backend) -> Result<()> {
        let instructions = &self.blocks[at].instructions;
        if !instructions.is_empty() {
            backend.apply_instructions(instructions)?;
        }
        Ok(())
    }

    /// Count entry into block `at` against the step bound.
    pub(super) fn count_step(&self, at: usize, steps: &mut u64) -> Result<()> {
        if *steps == self.max_steps {
            return Err(self.step_limit(at));
        }
        *steps += 1;
        Ok(())
    }

    /// Run block `at`'s actions and terminator, returning the next block or
    /// `None` at the end of the graph.
    pub(super) fn finish_block(
        &self,
        at: usize,
        backend: &mut dyn Backend,
        vars: &mut [ClassicalValue],
    ) -> Result<Option<usize>> {
        self.finish_block_with(at, backend, vars, None)
    }

    /// [`Prepared::finish_block`], firing slot `i` of `rotation_noise` after
    /// action `i` when it is a rotation, through the shot's memory when it keeps
    /// one.
    fn finish_block_with(
        &self,
        at: usize,
        backend: &mut dyn Backend,
        vars: &mut [ClassicalValue],
        mut rotation_noise: Option<(&PreparedNoise, Option<&mut ShotMemory>, &mut ChaCha8Rng)>,
    ) -> Result<Option<usize>> {
        let block = self.blocks[at].block;
        let variables = self.program.variables();
        for (index, action) in block.actions.iter().enumerate() {
            match action {
                Action::Assign { var, value } => {
                    let evaluated = value.eval(backend.classical_results(), vars)?;
                    vars[var.index()] = variables[var.index()].ty.store(evaluated);
                }
                Action::Rotation {
                    kind,
                    targets,
                    angle,
                } => {
                    let angle = angle.eval(backend.classical_results(), vars)?.to_float();
                    if !angle.is_finite() {
                        return Err(PrismError::InvalidParameter {
                            message: format!(
                                "a runtime {kind:?} angle evaluated to {angle}, which no \
                                 gate can carry"
                            ),
                        });
                    }
                    let rotation = Instruction::Gate {
                        gate: kind.gate(angle),
                        targets: targets.clone(),
                    };
                    match rotation_noise.as_mut() {
                        Some((noise, memory, rng)) => trajectory::apply_and_fire(
                            backend,
                            &rotation,
                            noise,
                            index,
                            memory.as_deref_mut(),
                            rng,
                        )?,
                        None => backend.apply(&rotation)?,
                    }
                }
                Action::WriteBits { bits, value } => {
                    let word = value.eval(backend.classical_results(), vars)?.to_int();
                    for (at, &bit) in bits.iter().enumerate() {
                        backend.set_classical_bit(bit, (word >> at) & 1 == 1)?;
                    }
                }
            }
        }
        Ok(match &block.terminator {
            Terminator::Jump(target) => Some(target.index()),
            Terminator::Branch {
                condition,
                then,
                otherwise,
            } => {
                if condition.eval(backend.classical_results(), vars)?.truthy() {
                    Some(then.index())
                } else {
                    Some(otherwise.index())
                }
            }
            Terminator::End => None,
        })
    }

    /// Block `at`'s fused circuit, and whether the shot ends with it: no
    /// actions follow and its terminator ends the graph.
    pub(super) fn block_body(&self, at: usize) -> (&[Instruction], bool) {
        let prepared = &self.blocks[at];
        let ends =
            prepared.block.actions.is_empty() && prepared.block.terminator == Terminator::End;
        (&prepared.instructions, ends)
    }

    pub(super) fn initial_vars(&self) -> &[ClassicalValue] {
        &self.initial
    }

    pub(super) fn num_qubits(&self) -> usize {
        self.program.num_qubits()
    }

    pub(super) fn num_held_bits(&self) -> usize {
        self.program.num_held_bits()
    }

    fn step_limit(&self, at: usize) -> PrismError {
        PrismError::StepLimit {
            region: match &self.blocks[at].block.loop_name {
                Some(name) => format!("loop `{name}`"),
                None => format!("block {at}"),
            },
            max_steps: self.max_steps,
        }
    }
}

/// One shot's classical bits, leaked qubits, and metadata.
type ShotRun = (Vec<bool>, Vec<bool>, RunMetadata);

/// What one worker keeps across the shots it runs.
#[derive(Default)]
struct ShotState {
    statevector: Option<StatevectorBackend>,
    stabilizer: Option<StabilizerBackend>,
    vars: Vec<ClassicalValue>,
}

fn decline(kind: &BackendKind, reason: &str) -> PrismError {
    PrismError::IncompatibleBackend {
        backend: format!("{kind:?}"),
        reason: format!("a dynamic program runs once per shot, and {reason}"),
    }
}

#[cfg(test)]
#[path = "dynamic_tests.rs"]
mod tests;
