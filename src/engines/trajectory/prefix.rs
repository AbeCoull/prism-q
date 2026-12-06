//! Shared-prefix no-jump trajectory walking on the host statevector.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::noise::NoiseModel;
use crate::circuit::{Circuit, Instruction};
use crate::engines::shots::ShotsResult;
use crate::error::Result;
use crate::limits::ResolvedLimits;

use super::channels::apply_noise_event;
use super::evolve::finish_trajectory;
#[cfg(feature = "parallel")]
use super::grouped::balanced_chunks;
use super::grouped::{ShotRun, fold_replayed, inverse_cdf_statevector};
use super::prepared::{
    Damping, PreparedChannel, PreparedEvent, PreparedNoise, ShotReadout, apply_readout_errors,
    noise_rng, written_readout,
};
#[cfg(feature = "parallel")]
use super::trajectories_split;

/// Headroom over one in the `P(1)` a no-jump pass reads, which rounding can lift past
/// one. A damping draw at or above `gamma * (1 + P1_HEADROOM)` takes the no-jump pass
/// for any such `P(1)`.
const P1_HEADROOM: f64 = 1e-6;

/// What every shot still on a [`SharedPrefix`] does at one of its events.
#[derive(Clone, Copy)]
enum SharedEvent {
    /// Draws nothing and leaves the state alone.
    Silent,
    /// A Pauli channel, the identity on a draw at or above `bound`.
    Pauli { bound: f64 },
    /// Damping on `qubit`, the no-jump pass on a draw at or above `bound`.
    Damping {
        qubit: usize,
        damping: Damping,
        bound: f64,
    },
}

impl SharedEvent {
    fn of(event: &PreparedEvent) -> Option<Self> {
        Some(match &event.channel {
            PreparedChannel::Identity => Self::Silent,
            PreparedChannel::Pauli(thresholds) => Self::Pauli {
                bound: thresholds.xyz,
            },
            PreparedChannel::PauliPair { p, .. } => Self::Pauli { bound: *p },
            PreparedChannel::AmplitudeDamping(damping) | PreparedChannel::PhaseDamping(damping) => {
                Self::Damping {
                    qubit: event.qubits[0],
                    damping: *damping,
                    bound: damping.gamma * (1.0 + P1_HEADROOM),
                }
            }
            PreparedChannel::Thermal(branches)
                if branches.excited == 0.0 && branches.cold_keep > 0.0 =>
            {
                let gamma = branches.relax + branches.dephase;
                Self::Damping {
                    qubit: event.qubits[0],
                    damping: Damping {
                        gamma,
                        keep: branches.cold_keep,
                    },
                    bound: gamma * (1.0 + P1_HEADROOM),
                }
            }
            _ => return None,
        })
    }

    /// Draw the event's uniform, the one its channel draws, and report whether the shot
    /// leaves the shared state on it.
    #[inline]
    fn leaves(self, rng: &mut ChaCha8Rng) -> bool {
        match self {
            Self::Silent => false,
            Self::Pauli { bound } | Self::Damping { bound, .. } => {
                rand::RngExt::random::<f64>(rng) < bound
            }
        }
    }
}

/// The gates a damping run's shots share on the host statevector until each draws its
/// first branch.
///
/// Up to the first instruction that is not a gate or barrier, or whose slot holds a
/// channel other than Pauli, depolarizing, damping, or cold thermal relaxation,
/// a shot whose draws stay at or above each event's bound applies what every other such
/// shot applies: a Pauli channel's identity and the no-jump damping pass. Which event a
/// shot leaves on reads its noise stream alone, and the walk checks each `P(1)` it reads
/// against [`P1_HEADROOM`].
struct SharedPrefix<'a> {
    circuit: &'a Circuit,
    noise: &'a PreparedNoise,
    readout: &'a ShotReadout,
    seed: u64,
    limits: &'a ResolvedLimits,
    /// Instructions shared.
    len: usize,
    /// Every event of slots `..len`, in firing order.
    events: Vec<SharedEvent>,
}

/// The state of a [`SharedPrefix`] with instructions `..at` applied and the shared
/// branch of every event before `ordinal` taken.
struct SharedWalk {
    state: StatevectorBackend,
    at: usize,
    ordinal: usize,
}

impl SharedPrefix<'_> {
    fn start(&self) -> Result<SharedWalk> {
        let mut state = StatevectorBackend::with_limits(self.seed, self.limits);
        state.init(self.circuit.num_qubits, self.circuit.num_classical_bits)?;
        Ok(SharedWalk {
            state,
            at: 0,
            ordinal: 0,
        })
    }

    /// Advance `walk` until event `target` fires next, or to the end of the prefix for
    /// `events.len()`. `false` once a no-jump pass reads `P(1)` past its headroom.
    fn advance(&self, walk: &mut SharedWalk, target: usize) -> Result<bool> {
        let offsets = &self.noise.offsets;
        while walk.at < self.len && offsets[walk.at] <= target {
            if !self.fire(walk, offsets[walk.at]) {
                return Ok(false);
            }
            walk.state.apply(&self.circuit.instructions[walk.at])?;
            walk.at += 1;
        }
        Ok(self.fire(walk, target))
    }

    fn fire(&self, walk: &mut SharedWalk, to: usize) -> bool {
        use crate::backend::sealed::Sealed;
        for event in &self.events[walk.ordinal..to] {
            if let SharedEvent::Damping {
                qubit,
                damping,
                bound,
            } = *event
            {
                match walk.state.damp_no_jump(qubit, damping.gamma, damping.keep) {
                    Some(p1) if damping.gamma * p1 <= bound => {}
                    _ => return false,
                }
            }
        }
        walk.ordinal = to;
        true
    }

    /// Run `shot` on `backend` from where `walk` stands: its state, the shot's own
    /// measurement seed, and its noise stream redrawn past the events before
    /// `walk.ordinal`, then the rest of the slot and the circuit as its trajectory runs
    /// them.
    fn resume(
        &self,
        walk: &SharedWalk,
        backend: &mut StatevectorBackend,
        shot: usize,
    ) -> Result<ShotRun> {
        let shot_seed = crate::rng::mix_seed(self.seed, shot);
        backend.copy_state_from(&walk.state);
        backend.rng = ChaCha8Rng::seed_from_u64(shot_seed);
        let mut rng = noise_rng(shot_seed);
        for event in &self.events[..walk.ordinal] {
            event.leaves(&mut rng);
        }
        for event in &self.noise.events[walk.ordinal..self.noise.offsets[walk.at]] {
            apply_noise_event(backend, event, &mut rng)?;
        }
        let bits = finish_trajectory(
            backend,
            self.circuit,
            self.noise,
            walk.at,
            self.readout,
            &mut rng,
        )?;
        Ok((shot, bits, crate::backend::backend_metadata(backend)))
    }

    /// Resume each of `forks`, `(event, shot)` pairs in event order, where it leaves.
    fn run_forks(
        &self,
        walk: &mut SharedWalk,
        backend: &mut StatevectorBackend,
        forks: &[(usize, usize)],
        runs: &mut Vec<ShotRun>,
    ) -> Result<bool> {
        for &(ordinal, shot) in forks {
            if !self.advance(walk, ordinal)? {
                return Ok(false);
            }
            runs.push(self.resume(walk, backend, shot)?);
        }
        Ok(true)
    }

    /// Walk to the end of the prefix and resume each of `terminal` there, in at most
    /// `parts` runs that each hold a copy of the walked state.
    #[cfg(feature = "parallel")]
    fn run_terminal_split(&self, terminal: &[usize], parts: usize) -> Result<Option<Vec<ShotRun>>> {
        if terminal.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut walk = self.start()?;
        if !self.advance(&mut walk, self.events.len())? {
            return Ok(None);
        }
        let runs: Vec<&[usize]> = terminal.chunks(terminal.len().div_ceil(parts)).collect();
        let mut walks: Vec<SharedWalk> = (1..runs.len())
            .map(|_| {
                let mut state = StatevectorBackend::with_limits(self.seed, self.limits);
                state.copy_state_from(&walk.state);
                SharedWalk {
                    state,
                    at: walk.at,
                    ordinal: walk.ordinal,
                }
            })
            .collect();
        walks.push(walk);
        let resumed = walks
            .into_par_iter()
            .zip(runs)
            .map(|(walk, shots)| {
                let mut backend = StatevectorBackend::with_limits(self.seed, self.limits);
                shots
                    .iter()
                    .map(|&shot| self.resume(&walk, &mut backend, shot))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(resumed.into_iter().flatten().collect()))
    }

    /// Instructions a shot leaving on event `ordinal` runs on its own.
    #[cfg(feature = "parallel")]
    fn fork_cost(&self, ordinal: usize) -> usize {
        self.circuit.instructions.len() + 1
            - self
                .noise
                .offsets
                .partition_point(|&offset| offset <= ordinal)
    }
}

/// Run `num_shots` trajectories of a damping model on the host statevector, with the
/// records [`super::run_trajectories`] draws, by walking their shared no-jump state once.
/// `None` when no damping event falls in the [`SharedPrefix`], or once the walk reads a
/// `P(1)` past its headroom.
///
/// Each shot copies the walked state at the event it leaves on, or at the end of the
/// prefix, reseeds the backend with its shot seed, redraws its noise stream that far,
/// and finishes as its per-shot trajectory would, so it keeps its per-shot bits. Shots
/// split across Rayon workers under the per-shot rule for `route`: those that leave
/// inside the prefix as contiguous runs of their leave order balanced by work, each run
/// walking a state as far as its last shot, and those that reach the end off one walk.
pub(crate) fn run_shared_prefix(
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
    route: crate::metadata::ResolvedBackend,
    limits: &ResolvedLimits,
) -> Result<Option<ShotsResult>> {
    if noise.has_leakage() || noise.has_quasi_static() {
        return Ok(None);
    }
    let prepared = PreparedNoise::new(noise);
    let len = circuit
        .instructions
        .iter()
        .zip(prepared.slots_from(0))
        .position(|(instruction, slot)| {
            !matches!(
                instruction,
                Instruction::Gate { .. } | Instruction::Barrier { .. }
            ) || slot.iter().any(|event| SharedEvent::of(event).is_none())
        })
        .unwrap_or(circuit.instructions.len());
    let events: Vec<SharedEvent> = prepared
        .events_before(len)
        .iter()
        .filter_map(SharedEvent::of)
        .collect();
    if !events
        .iter()
        .any(|event| matches!(event, SharedEvent::Damping { .. }))
    {
        return Ok(None);
    }

    let end = events.len();
    let terminal_only = prepared.events.len() == end
        && circuit.instructions[len..].iter().all(|inst| {
            matches!(
                inst,
                Instruction::Measure { .. } | Instruction::Barrier { .. }
            )
        });

    #[cfg(feature = "parallel")]
    let split = num_shots >= 4 && trajectories_split(route, circuit.num_qubits);
    let leaves_on = |shot: usize| {
        let mut rng = noise_rng(crate::rng::mix_seed(seed, shot));
        events.iter().position(|event| event.leaves(&mut rng))
    };
    #[cfg(feature = "parallel")]
    let left: Vec<Option<usize>> = if split {
        (0..num_shots).into_par_iter().map(leaves_on).collect()
    } else {
        (0..num_shots).map(leaves_on).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let left: Vec<Option<usize>> = (0..num_shots).map(leaves_on).collect();
    let mut forks = Vec::new();
    let mut terminal = Vec::new();
    for (shot, ordinal) in left.into_iter().enumerate() {
        match ordinal {
            Some(ordinal) => forks.push((ordinal, shot)),
            None => terminal.push(shot),
        }
    }
    forks.sort_by_key(|&(ordinal, _)| ordinal);

    let readout = ShotReadout::new(circuit, &noise.readout);
    let prefix = SharedPrefix {
        circuit,
        noise: &prepared,
        readout: &readout,
        seed,
        limits,
        len,
        events,
    };
    let shot_backend = || StatevectorBackend::with_limits(seed, limits);
    let meas_map = terminal_only.then(|| circuit.measurement_map());
    let written_ro = terminal_only.then(|| written_readout(circuit, &noise.readout));

    let sample_terminal = |walk: &SharedWalk, shots: &[usize]| -> Vec<ShotRun> {
        let meas_map = meas_map
            .as_deref()
            .expect("meas_map built for terminal_only");
        let ro = written_ro
            .as_deref()
            .expect("readout built for terminal_only");
        let mut draws: Vec<(f64, usize)> = shots
            .iter()
            .enumerate()
            .map(|(k, &shot)| {
                let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed, shot));
                (rand::RngExt::random::<f64>(&mut rng), k)
            })
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let outcomes = inverse_cdf_statevector(&draws, &walk.state);
        let meta = crate::backend::backend_metadata(&walk.state);
        let has_readout = ro.iter().any(Option::is_some);
        shots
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
                    apply_readout_errors(&mut bits, ro, &mut rng);
                }
                (shot, bits, meta.clone())
            })
            .collect()
    };

    #[cfg(feature = "parallel")]
    if split {
        let chunks = balanced_chunks(&forks, rayon::current_num_threads(), |&(ordinal, _)| {
            prefix.fork_cost(ordinal)
        });
        let (forked, finished) = rayon::join(
            || {
                chunks
                    .into_par_iter()
                    .map(|chunk| {
                        crate::backend::with_serial_kernels(|| {
                            let mut walk = prefix.start()?;
                            let mut runs = Vec::with_capacity(chunk.len());
                            let shared = prefix.run_forks(
                                &mut walk,
                                &mut shot_backend(),
                                chunk,
                                &mut runs,
                            )?;
                            Ok(shared.then_some(runs))
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            },
            || -> Result<Option<Vec<ShotRun>>> {
                if terminal_only {
                    if terminal.is_empty() {
                        return Ok(Some(Vec::new()));
                    }
                    crate::backend::with_serial_kernels(|| {
                        let mut walk = prefix.start()?;
                        if !prefix.advance(&mut walk, end)? {
                            return Ok(None);
                        }
                        Ok(Some(sample_terminal(&walk, &terminal)))
                    })
                } else {
                    prefix.run_terminal_split(&terminal, rayon::current_num_threads())
                }
            },
        );
        let mut runs = Vec::with_capacity(num_shots);
        for chunk in forked? {
            let Some(chunk) = chunk else {
                return Ok(None);
            };
            runs.extend(chunk);
        }
        let Some(finished) = finished? else {
            return Ok(None);
        };
        runs.extend(finished);
        return fold_replayed(circuit, route, num_shots, runs).map(Some);
    }

    let mut walk = prefix.start()?;
    let mut backend = shot_backend();
    let mut runs = Vec::with_capacity(num_shots);
    if !prefix.run_forks(&mut walk, &mut backend, &forks, &mut runs)? {
        return Ok(None);
    }
    if !terminal.is_empty() && !prefix.advance(&mut walk, end)? {
        return Ok(None);
    }
    if terminal_only && !terminal.is_empty() {
        runs.extend(sample_terminal(&walk, &terminal));
    } else {
        for &shot in &terminal {
            runs.push(prefix.resume(&walk, &mut backend, shot)?);
        }
    }
    fold_replayed(circuit, route, num_shots, runs).map(Some)
}
