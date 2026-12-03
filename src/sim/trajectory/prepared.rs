//! Lowered noise events, precomputed channel branch constants, and readout tables.

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use crate::backend::Backend;
use crate::circuit::{Circuit, Instruction};
use crate::error::Result;
use crate::gates::Gate;
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel, ReadoutError};
use crate::sim::unified_pauli::PauliAxis;

/// Noise sampler for one shot, on a ChaCha stream of its own.
///
/// The backend is seeded from the same shot seed and is also `ChaCha8Rng`, so on
/// the default stream the two emit the same sequence and a branch draw lands on
/// the same value as the measurement draw after it. Amplitude damping at
/// `gamma = 0.15` on `H|0>` read `P(1) = 0.384` over 200k shots against an exact
/// 0.425. A second stream keeps one seed reproducible and the draws independent.
pub(crate) fn noise_rng(shot_seed: u64) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(shot_seed);
    rng.set_stream(1);
    rng
}

/// A [`NoiseModel`]'s events lowered once per run, slot for slot in the
/// [`NoiseModel::after_gate`] layout, so a shot loop reads each channel's
/// constants instead of deriving them per event.
///
/// Each constant is the expression its draw would otherwise evaluate, in the same
/// order, so a seeded run draws the same bits.
pub(crate) struct PreparedNoise {
    pub(super) events: Vec<PreparedEvent>,
    /// Slot `s` holds `events[offsets[s]..offsets[s + 1]]`.
    pub(super) offsets: Vec<usize>,
}

impl PreparedNoise {
    pub(crate) fn new(noise: &NoiseModel) -> Self {
        Self::from_model(noise, &[])
    }

    pub(crate) fn compact_sources<'a>(
        models: impl IntoIterator<Item = &'a NoiseModel>,
    ) -> Vec<usize> {
        let mut sources: Vec<usize> = models
            .into_iter()
            .flat_map(|noise| noise.after_gate.iter().flatten())
            .filter_map(|event| match &event.channel {
                NoiseChannel::QuasiStatic { weights, .. } => {
                    Some(weights.iter().map(|&(source, _)| source))
                }
                _ => None,
            })
            .flatten()
            .collect();
        sources.sort_unstable();
        sources.dedup();
        sources
    }

    pub(crate) fn with_memory(noise: &NoiseModel) -> (Self, Option<MemorySpec>) {
        let sources = Self::compact_sources([noise]);
        let prepared = Self::from_model(noise, &sources);
        let memory = MemorySpec::with_sources(noise.has_leakage(), sources.len());
        (prepared, memory)
    }

    pub(crate) fn from_model(noise: &NoiseModel, sources: &[usize]) -> Self {
        let mut events = Vec::with_capacity(noise.after_gate.iter().map(Vec::len).sum());
        let mut offsets = Vec::with_capacity(noise.after_gate.len() + 1);
        offsets.push(0);
        for slot in &noise.after_gate {
            events.extend(
                slot.iter()
                    .map(|event| PreparedEvent::with_sources(event, sources)),
            );
            offsets.push(events.len());
        }
        Self { events, offsets }
    }

    pub(crate) fn num_slots(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(crate) fn slot(&self, slot: usize) -> &[PreparedEvent] {
        &self.events[self.offsets[slot]..self.offsets[slot + 1]]
    }

    /// Slot `slot`, or no events past the slots the model lays out: a model of one
    /// slot per top-level instruction gives guarded bodies none.
    #[inline]
    pub(crate) fn laid_out_slot(&self, slot: usize) -> &[PreparedEvent] {
        match self.offsets.get(slot + 1) {
            Some(&end) => &self.events[self.offsets[slot]..end],
            None => &[],
        }
    }

    /// Slots `from..` in order.
    #[inline]
    pub(crate) fn slots_from(&self, from: usize) -> impl Iterator<Item = &[PreparedEvent]> {
        self.offsets[from..]
            .windows(2)
            .map(|bounds| &self.events[bounds[0]..bounds[1]])
    }

    /// Every event of slots `..slot`, in slot order.
    pub(super) fn events_before(&self, slot: usize) -> &[PreparedEvent] {
        &self.events[..self.offsets[slot]]
    }
}

pub(crate) struct PreparedEvent {
    pub(crate) channel: PreparedChannel,
    /// Targets in the order the channel indexes them. A one-qubit event repeats
    /// its target, so a leak check over both entries reads that one qubit.
    pub(crate) qubits: [usize; 2],
}

impl PreparedEvent {
    pub(super) fn with_sources(event: &NoiseEvent, sources: &[usize]) -> Self {
        let q0 = event.qubits[0];
        Self {
            channel: PreparedChannel::with_sources(&event.channel, sources),
            qubits: [q0, event.qubits.get(1).copied().unwrap_or(q0)],
        }
    }
}

/// A [`NoiseChannel`] with what its draws read precomputed.
pub(crate) enum PreparedChannel {
    /// Thermal relaxation over a nonpositive time or lifetime, which draws
    /// nothing.
    Identity,
    /// Pauli and depolarizing channels.
    Pauli(PauliThresholds),
    AmplitudeDamping(Damping),
    PhaseDamping(Damping),
    Thermal(Box<ThermalBranches>),
    /// Two-qubit depolarizing at total rate `p`, each of its 15 branches `p / 15`
    /// wide.
    PauliPair {
        p: f64,
        branch_width: f64,
    },
    Unitary1q(Box<[[Complex64; 2]; 2]>),
    Custom(Box<[Kraus1q]>),
    Kraus2q(Box<[Kraus2q]>),
    Leakage(f64),
    Seepage(f64),
    LeakageTransport(f64),
    QuasiStatic {
        axis: PauliAxis,
        weights: Box<[(usize, f64)]>,
    },
}

impl PreparedChannel {
    #[cfg(any(test, feature = "bench-internal"))]
    pub(super) fn new(channel: &NoiseChannel) -> Self {
        Self::with_sources(channel, &[])
    }

    fn with_sources(channel: &NoiseChannel, sources: &[usize]) -> Self {
        match channel {
            NoiseChannel::Pauli { px, py, pz } => Self::Pauli(PauliThresholds::new(*px, *py, *pz)),
            NoiseChannel::Depolarizing { p } => {
                let pp = p / 3.0;
                Self::Pauli(PauliThresholds::new(pp, pp, pp))
            }
            NoiseChannel::AmplitudeDamping { gamma } => {
                Self::AmplitudeDamping(Damping::new(*gamma))
            }
            NoiseChannel::PhaseDamping { gamma } => Self::PhaseDamping(Damping::new(*gamma)),
            NoiseChannel::ThermalRelaxation {
                t1,
                t2,
                gate_time,
                excited_population,
            } => {
                if *t1 <= 0.0 || *t2 <= 0.0 || *gate_time <= 0.0 {
                    return Self::Identity;
                }
                let (gad, gpd) = crate::sim::noise::thermal_relaxation_rates(*t1, *t2, *gate_time);
                Self::Thermal(Box::new(ThermalBranches::new(
                    gad,
                    gpd,
                    *excited_population,
                )))
            }
            NoiseChannel::TwoQubitDepolarizing { p } => Self::PauliPair {
                p: *p,
                branch_width: p / 15.0,
            },
            NoiseChannel::Custom { kraus } => {
                if kraus.len() == 1
                    && crate::sim::noise::validate_kraus_set("custom", kraus).is_ok()
                {
                    Self::Unitary1q(Box::new(kraus[0]))
                } else {
                    Self::Custom(kraus.iter().map(Kraus1q::new).collect())
                }
            }
            NoiseChannel::Kraus2q { kraus } => Self::Kraus2q(
                kraus
                    .iter()
                    .map(|op| Kraus2q {
                        op: *op,
                        effect: kdagger_k(op),
                    })
                    .collect(),
            ),
            NoiseChannel::Leakage { p } => Self::Leakage(*p),
            NoiseChannel::Seepage { p } => Self::Seepage(*p),
            NoiseChannel::LeakageTransport { p } => Self::LeakageTransport(*p),
            NoiseChannel::QuasiStatic { axis, weights } => {
                if weights.is_empty() {
                    Self::Identity
                } else {
                    let mapped: Box<[(usize, f64)]> = if sources.is_empty() {
                        weights.as_slice().into()
                    } else {
                        weights
                            .iter()
                            .map(|&(source, weight)| {
                                (
                                    sources
                                        .binary_search(&source)
                                        .expect("active quasi-static source was collected"),
                                    weight,
                                )
                            })
                            .collect()
                    };
                    Self::QuasiStatic {
                        axis: *axis,
                        weights: mapped,
                    }
                }
            }
        }
    }
}

/// Cumulative branch bounds of a single-qubit Pauli channel: `X` below `x`,
/// `Y` below `xy`, `Z` below `xyz`.
#[derive(Clone, Copy)]
pub(crate) struct PauliThresholds {
    pub(super) x: f64,
    pub(super) xy: f64,
    pub(super) xyz: f64,
}

impl PauliThresholds {
    fn new(px: f64, py: f64, pz: f64) -> Self {
        Self {
            x: px,
            xy: px + py,
            xyz: px + py + pz,
        }
    }

    /// Draw one branch, `None` for the identity.
    #[inline]
    pub(super) fn draw(self, rng: &mut ChaCha8Rng) -> Option<PauliOp> {
        let r: f64 = rand::RngExt::random(rng);
        if r < self.x {
            Some(PauliOp::X)
        } else if r < self.xy {
            Some(PauliOp::Y)
        } else if r < self.xyz {
            Some(PauliOp::Z)
        } else {
            None
        }
    }

    /// Per-axis Pauli rates `(px, py, pz)` recovered from the cumulative bounds.
    #[inline]
    fn probs(self) -> (f64, f64, f64) {
        (
            self.x,
            (self.xy - self.x).max(0.0),
            (self.xyz - self.xy).max(0.0),
        )
    }

    /// Split into `(q_reset, rx, ry, rz)` where `q_reset = 4 * min(p0, px, py, pz)`
    /// is the completely depolarizing weight and `rx, ry, rz` are the residual
    /// Pauli rates, or `None` when no symmetric depolarizing component exists.
    #[inline]
    pub(super) fn depolarizing_parts(self) -> Option<(f64, f64, f64, f64)> {
        let (px, py, pz) = self.probs();
        let p0 = (1.0 - self.xyz).max(0.0);
        let c = p0.min(px).min(py).min(pz);
        if c <= 0.0 {
            return None;
        }
        Some((
            4.0 * c,
            (px - c).max(0.0),
            (py - c).max(0.0),
            (pz - c).max(0.0),
        ))
    }

    #[inline]
    pub(crate) fn apply(
        self,
        backend: &mut dyn Backend,
        qubit: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<()> {
        let (px, py, pz) = self.probs();
        if let Some(res) = backend.depolarizing_1q_trajectory(qubit, px, py, pz, rng) {
            return res;
        }
        match self.draw(rng) {
            Some(op) => apply_pauli_op(backend, qubit, op),
            None => Ok(()),
        }
    }
}

/// Amplitude or phase damping at rate `gamma`, with the no-jump factor
/// `keep = sqrt(1 - gamma)`.
#[derive(Clone, Copy)]
pub(crate) struct Damping {
    pub(super) gamma: f64,
    pub(super) keep: f64,
}

impl Damping {
    pub(super) fn new(gamma: f64) -> Self {
        Self {
            gamma,
            keep: (1.0 - gamma).sqrt(),
        }
    }
}

/// The state-independent factors of [`super::channels::apply_thermal_relaxation`]'s five
/// branch weights and operators.
pub struct ThermalBranches {
    pub(crate) relax: f64,
    pub(crate) dephase: f64,
    pub(crate) excite: f64,
    pub(crate) excited: f64,
    pub(crate) decay_keep: f64,
    pub(crate) dephase_keep: f64,
    pub(crate) hot: [f64; 2],
    pub(crate) cold_scale: f64,
    pub(crate) cold_keep: f64,
}

impl ThermalBranches {
    pub(super) fn new(gad: f64, gpd: f64, excited: f64) -> Self {
        let cold = 1.0 - excited;
        Self {
            relax: cold * gad,
            dephase: ((cold * (1.0 - gad)) + excited) * gpd,
            excite: excited * gad,
            excited,
            decay_keep: 1.0 - gad,
            dephase_keep: 1.0 - gpd,
            hot: [(1.0 - gad).sqrt(), (1.0 - gpd).sqrt()],
            cold_scale: cold.sqrt(),
            cold_keep: ((1.0 - gad) * (1.0 - gpd)).sqrt(),
        }
    }
}

/// A one-qubit Kraus operator with its effect `Kdagger K`.
pub struct Kraus1q {
    pub(crate) op: [[Complex64; 2]; 2],
    pub(crate) effect: [[Complex64; 2]; 2],
    /// Whether [`super::channels::apply_custom_kraus`]'s normalized branch `K / sqrt(p_k)`
    /// meets the backend's diagonal test (both off-diagonal norms below `1e-14`) for every
    /// branch weight `p_k`: `Some(true)` when both off-diagonals are zero, `Some(false)`
    /// when one is at least `1e-12` of the Frobenius norm, `None` when `p_k` decides.
    #[cfg(feature = "gpu")]
    pub(crate) diagonal: Option<bool>,
}

impl Kraus1q {
    pub(super) fn new(op: &[[Complex64; 2]; 2]) -> Self {
        Self {
            op: *op,
            effect: kdagger_k(op),
            #[cfg(feature = "gpu")]
            diagonal: branch_is_diagonal(op),
        }
    }
}

/// [`Kraus1q::diagonal`] for `op`.
#[cfg(feature = "gpu")]
fn branch_is_diagonal(op: &[[Complex64; 2]; 2]) -> Option<bool> {
    let zero = Complex64::new(0.0, 0.0);
    if op[0][1] == zero && op[1][0] == zero {
        return Some(true);
    }
    // p_k = Tr(E rho) <= Tr(E) = |K|_F^2 on a unit trace, so an off-diagonal at
    // 1e-12 |K|_F leaves the normalized one near 1e-12, far above the cut.
    let off = op[0][1].norm().max(op[1][0].norm());
    let frobenius = op
        .iter()
        .flatten()
        .map(|z| z.norm_sqr())
        .sum::<f64>()
        .sqrt();
    (off >= 1e-12 * frobenius).then_some(false)
}

/// A two-qubit Kraus operator, indexed as [`NoiseChannel::Kraus2q`] is, with its
/// effect `Kdagger K`.
pub(crate) struct Kraus2q {
    pub(super) op: [[Complex64; 4]; 4],
    pub(super) effect: [[Complex64; 4]; 4],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PauliOp {
    I,
    X,
    Y,
    Z,
}

pub(super) const TWO_QUBIT_PAULIS: [(PauliOp, PauliOp); 15] = [
    (PauliOp::I, PauliOp::X),
    (PauliOp::I, PauliOp::Y),
    (PauliOp::I, PauliOp::Z),
    (PauliOp::X, PauliOp::I),
    (PauliOp::X, PauliOp::X),
    (PauliOp::X, PauliOp::Y),
    (PauliOp::X, PauliOp::Z),
    (PauliOp::Y, PauliOp::I),
    (PauliOp::Y, PauliOp::X),
    (PauliOp::Y, PauliOp::Y),
    (PauliOp::Y, PauliOp::Z),
    (PauliOp::Z, PauliOp::I),
    (PauliOp::Z, PauliOp::X),
    (PauliOp::Z, PauliOp::Y),
    (PauliOp::Z, PauliOp::Z),
];

pub(super) fn apply_pauli_op<B: Backend + ?Sized>(
    backend: &mut B,
    qubit: usize,
    op: PauliOp,
) -> Result<()> {
    let gate = match op {
        PauliOp::X => Gate::X,
        PauliOp::Y => Gate::Y,
        PauliOp::Z => Gate::Z,
        PauliOp::I => return Ok(()),
    };
    backend.apply(&Instruction::Gate {
        gate,
        targets: smallvec![qubit],
    })
}

/// `Kdagger K`, entry `[i][j] = sum_r conj(K[r][i]) K[r][j]`.
#[inline]
fn kdagger_k<const D: usize>(k: &[[Complex64; D]; D]) -> [[Complex64; D]; D] {
    let mut effect = [[Complex64::new(0.0, 0.0); D]; D];
    for (i, effect_row) in effect.iter_mut().enumerate() {
        for (j, entry) in effect_row.iter_mut().enumerate() {
            for row in k.iter() {
                *entry += row[i].conj() * row[j];
            }
        }
    }
    effect
}

/// What a model asks of each shot beyond its event stream: leak flags when it
/// carries a leakage channel, and `sources` quasi-static standard normal draws.
#[derive(Clone, Copy)]
pub(crate) struct MemorySpec {
    pub(super) leakage: bool,
    pub(super) sources: usize,
}

impl MemorySpec {
    /// `None` for a model whose events need no per-shot memory, which keeps the
    /// trajectory loop and its draws exactly as they were before these channels.
    pub(crate) fn with_sources(leakage: bool, sources: usize) -> Option<Self> {
        (leakage || sources > 0).then_some(Self { leakage, sources })
    }

    #[cfg(test)]
    pub(crate) fn source_count(self) -> usize {
        self.sources
    }
}

/// Readout error restricted to the classical bits a measurement in `circuit`
/// writes. A bit no measurement reaches holds no outcome, so it is outside the
/// readout channel and stays an unwritten zero rather than a noisy one.
pub(crate) fn written_readout(
    circuit: &Circuit,
    readout: &[Option<ReadoutError>],
) -> Vec<Option<ReadoutError>> {
    let mut masked = vec![None; readout.len()];
    for bit in circuit.classical_bit_order() {
        if let Some(err) = readout.get(bit) {
            masked[bit] = err.clone();
        }
    }
    masked
}

/// Readout error as a trajectory applies it. A measurement flips the bit it writes,
/// so a condition reads the noisy bit and each write draws its own flip. When no
/// condition reads a bit that can flip, only each bit's last write reaches the record,
/// so the finished record is flipped instead: the same distribution, on the draws
/// those circuits have always made. One of the two tables is empty.
pub(crate) struct ShotReadout {
    /// Flipped into the finished record, from [`written_readout`].
    pub(crate) record: Vec<Option<ReadoutError>>,
    /// Flipped as each measurement writes its bit, from [`flippable_readout`].
    pub(crate) at_write: Vec<Option<ReadoutError>>,
}

impl ShotReadout {
    pub(crate) fn new(circuit: &Circuit, readout: &[Option<ReadoutError>]) -> Self {
        let at_write = flippable_readout(readout);
        let read = circuit.condition_bits();
        if at_write
            .iter()
            .zip(&read)
            .any(|(err, &read)| read && err.is_some())
        {
            return Self {
                record: Vec::new(),
                at_write,
            };
        }
        Self {
            record: written_readout(circuit, readout),
            at_write: Vec::new(),
        }
    }
}

/// `readout` with each entry that cannot flip a bit cleared, empty when none can.
pub(crate) fn flippable_readout(readout: &[Option<ReadoutError>]) -> Vec<Option<ReadoutError>> {
    if readout.iter().flatten().all(ReadoutError::is_inert) {
        return Vec::new();
    }
    readout
        .iter()
        .map(|err| err.clone().filter(|err| !err.is_inert()))
        .collect()
}

/// Flip the bit `instruction` wrote at its `readout` rate when it is a measurement.
#[inline]
pub(crate) fn flip_written_bit(
    backend: &mut dyn Backend,
    instruction: &Instruction,
    readout: &[Option<ReadoutError>],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if let Instruction::Measure { classical_bit, .. } = instruction
        && let Some(Some(err)) = readout.get(*classical_bit)
    {
        backend.sync_deferred_measurements()?;
        let bit = backend.classical_results()[*classical_bit];
        let r: f64 = rand::RngExt::random(rng);
        if r < if bit { err.p10 } else { err.p01 } {
            backend.set_classical_bit(*classical_bit, !bit)?;
        }
    }
    Ok(())
}

/// `readout` is the output of [`written_readout`], so an unmeasured bit is `None`.
pub(crate) fn apply_readout_errors(
    results: &mut [bool],
    readout: &[Option<ReadoutError>],
    rng: &mut ChaCha8Rng,
) {
    for (bit, ro) in results.iter_mut().zip(readout.iter()) {
        if let Some(err) = ro {
            let r: f64 = rand::RngExt::random(rng);
            if *bit {
                // 1→0 with probability p10
                if r < err.p10 {
                    *bit = false;
                }
            } else {
                // 0→1 with probability p01
                if r < err.p01 {
                    *bit = true;
                }
            }
        }
    }
}
