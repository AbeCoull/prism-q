//! Single-event noise channel application and per-shot memory state.

use num_complex::Complex64;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use crate::backend::Backend;
use crate::circuit::{Instruction, SmallVec};
use crate::engines::noise::pair_branch;
use crate::engines::unified_pauli::PauliAxis;
use crate::error::Result;
use crate::gates::Gate;

use super::prepared::{
    Damping, Kraus1q, Kraus2q, MemorySpec, PauliOp, PreparedChannel, PreparedEvent,
    TWO_QUBIT_PAULIS, ThermalBranches, apply_pauli_op,
};

/// Minimum p_jump for applying the jump branch instead of the no-jump
/// branch. Below this, the jump is numerically indistinguishable from zero and
/// dividing by sqrt(p_jump) produces NaN/inf.
pub(crate) use crate::circuit::noise::JUMP_EPSILON;

/// Apply a single-qubit diagonal Kraus channel with 2 operators of the form:
///   K_0 = diag(1, c), no-jump
///   K_1 = [[0, s01_upper], [0, s11_lower]], jump (AD)
///       or diag(0, s), jump (PD, pass s01_upper=0)
///
/// where c = sqrt(1-gamma). The effective jump probability is gamma * p1, taken
/// when the uniform draw `r` falls below it.
///
/// No `p1` up to one lifts `gamma * p1` past an `r >= gamma`, so there a backend
/// offering [`damp_no_jump`](crate::backend::sealed::Sealed::damp_no_jump) applies
/// the no-jump branch in the pass that reads `p1`. Rounding can leave that `p1` just
/// past one, so the jump test reruns on it, and a jump it then picks undoes the
/// branch's scaling of the `|1>` half.
pub(super) fn apply_diagonal_kraus_2op(
    backend: &mut dyn Backend,
    qubit: usize,
    damping: Damping,
    jump_moves_population: bool,
    r: f64,
) -> Result<()> {
    let Damping { gamma, keep } = damping;
    if r >= gamma
        && let Some(p1) = backend.damp_no_jump(qubit, gamma, keep)
    {
        let p_jump = gamma * p1;
        if r < p_jump && p_jump > JUMP_EPSILON {
            let denom = 1.0 - p_jump;
            let applied = if denom > JUMP_EPSILON {
                keep / denom.sqrt()
            } else {
                1.0
            };
            let s = (gamma / p_jump).sqrt() / applied;
            return apply_damping_jump(backend, qubit, s, jump_moves_population);
        }
        return Ok(());
    }
    apply_damping_two_step(backend, qubit, damping, jump_moves_population, r)
}

/// [`apply_diagonal_kraus_2op`] as a `p1` read followed by a matrix pass, with the
/// branch chosen on the device where the backend can.
pub(super) fn apply_damping_two_step(
    backend: &mut dyn Backend,
    qubit: usize,
    damping: Damping,
    jump_moves_population: bool,
    r: f64,
) -> Result<()> {
    if let Some(applied) =
        backend.damp_on_device(qubit, damping.gamma, damping.keep, jump_moves_population, r)
    {
        return applied;
    }
    damping_host_decided(backend, qubit, damping, jump_moves_population, r)
}

pub(super) fn damping_host_decided(
    backend: &mut dyn Backend,
    qubit: usize,
    Damping { gamma, keep }: Damping,
    jump_moves_population: bool,
    r: f64,
) -> Result<()> {
    let p1 = match backend.damping_probability(qubit) {
        Some(p1) => p1?,
        None => backend.qubit_probability(qubit)?,
    };
    let p_jump = gamma * p1;

    if r < p_jump && p_jump > JUMP_EPSILON {
        let s = (gamma / p_jump).sqrt();
        return apply_damping_jump(backend, qubit, s, jump_moves_population);
    }
    let denom = 1.0 - p_jump;
    if denom <= JUMP_EPSILON {
        return Ok(());
    }
    let inv = 1.0 / denom.sqrt();
    let zero = Complex64::new(0.0, 0.0);
    let mat = [
        [Complex64::new(inv, 0.0), zero],
        [zero, Complex64::new(keep * inv, 0.0)],
    ];
    backend.apply_1q_matrix(qubit, &mat)
}

/// The jump branch scaled by `s`: `|0><1|` when it moves population, `|1><1|` when it
/// dephases.
fn apply_damping_jump(
    backend: &mut dyn Backend,
    qubit: usize,
    s: f64,
    jump_moves_population: bool,
) -> Result<()> {
    let zero = Complex64::new(0.0, 0.0);
    let s = Complex64::new(s, 0.0);
    let mat = if jump_moves_population {
        [[zero, s], [zero, zero]]
    } else {
        [[zero, zero], [zero, s]]
    };
    backend.apply_1q_matrix(qubit, &mat)
}

fn apply_amplitude_damping(
    backend: &mut dyn Backend,
    qubit: usize,
    damping: Damping,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    apply_diagonal_kraus_2op(backend, qubit, damping, true, rand::RngExt::random(rng))
}

fn apply_phase_damping(
    backend: &mut dyn Backend,
    qubit: usize,
    damping: Damping,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    apply_diagonal_kraus_2op(backend, qubit, damping, false, rand::RngExt::random(rng))
}

/// Unravel thermal relaxation as the amplitude-damping and phase-damping
/// composition [`crate::engines::noise::kraus_1q`] lowers it to, so the trajectory
/// average reproduces `exp(-t/t1)` populations and `exp(-t/t2)` coherences. A
/// mixture of reset and `Z` cannot: it needs a negative dephasing probability
/// whenever `t1 < t2 <= 2*t1`.
///
/// Every operator in the composition has a diagonal `Kdagger K`, so the branch
/// probabilities read off `P(1)` alone and need no reduced density matrix. The
/// two that decay are both proportional to `|0><1|` and leave the same
/// normalized state, as are the two that dephase, so each pair merges. That
/// leaves five branches behind one probability read and one matrix pass, and at
/// zero temperature the two that excite or hold the hot steady state carry no
/// weight, leaving the three-branch unraveling.
pub(super) fn apply_thermal_relaxation(
    backend: &mut dyn Backend,
    qubit: usize,
    branches: &ThermalBranches,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let r: f64 = rand::RngExt::random(rng);
    if let Some(applied) = backend.thermal_on_device(qubit, branches, r) {
        return applied;
    }
    if branches.excited == 0.0 && branches.cold_keep > 0.0 {
        let gamma = branches.relax + branches.dephase;
        if r >= gamma
            && let Some(p1) = backend.damp_no_jump(qubit, gamma, branches.cold_keep)
        {
            let p_relax = branches.relax * p1;
            let p_dephase = branches.dephase * p1;
            if r < p_relax + p_dephase {
                let denom = 1.0 - gamma * p1;
                let applied = if denom > JUMP_EPSILON {
                    branches.cold_keep / denom.sqrt()
                } else {
                    1.0
                };
                let s = (1.0 / p1).sqrt() / applied;
                if r < p_relax && p_relax > JUMP_EPSILON {
                    return apply_damping_jump(backend, qubit, s, true);
                }
                if p_dephase > JUMP_EPSILON {
                    return apply_damping_jump(backend, qubit, s, false);
                }
            }
            return Ok(());
        }
    }
    thermal_host_decided(backend, qubit, branches, r)
}

pub(super) fn thermal_host_decided(
    backend: &mut dyn Backend,
    qubit: usize,
    branches: &ThermalBranches,
    r: f64,
) -> Result<()> {
    let p1 = match backend.damping_probability(qubit) {
        Some(p1) => p1?,
        None => backend.qubit_probability(qubit)?,
    };
    let p0 = 1.0 - p1;

    let p_relax = branches.relax * p1;
    let p_dephase = branches.dephase * p1;
    let p_excite = branches.excite * p0;
    let p_hold_hot = branches.excited * (branches.decay_keep * p0 + branches.dephase_keep * p1);

    let zero = Complex64::new(0.0, 0.0);
    let mat = if r < p_relax && p_relax > JUMP_EPSILON {
        let s = (1.0 / p1).sqrt();
        [[zero, Complex64::new(s, 0.0)], [zero, zero]]
    } else if r < p_relax + p_dephase && p_dephase > JUMP_EPSILON {
        let s = (1.0 / p1).sqrt();
        [[zero, zero], [zero, Complex64::new(s, 0.0)]]
    } else if r < p_relax + p_dephase + p_excite && p_excite > JUMP_EPSILON {
        let s = (1.0 / p0).sqrt();
        [[zero, zero], [Complex64::new(s, 0.0), zero]]
    } else if r < p_relax + p_dephase + p_excite + p_hold_hot && p_hold_hot > JUMP_EPSILON {
        let inv = (branches.excited / p_hold_hot).sqrt();
        [
            [Complex64::new(branches.hot[0] * inv, 0.0), zero],
            [zero, Complex64::new(branches.hot[1] * inv, 0.0)],
        ]
    } else {
        let denom = 1.0 - p_relax - p_dephase - p_excite - p_hold_hot;
        if denom <= JUMP_EPSILON {
            return Ok(());
        }
        let inv = branches.cold_scale / denom.sqrt();
        let keep = branches.cold_keep * inv;
        [
            [Complex64::new(inv, 0.0), zero],
            [zero, Complex64::new(keep, 0.0)],
        ]
    };
    backend.apply_1q_matrix(qubit, &mat)
}

/// Draw one branch of symmetric two-qubit depolarizing as an index into
/// [`TWO_QUBIT_PAULIS`], `None` for `I (x) I`. Each of the 15 non-identity
/// products has probability `branch_width = p/15`.
#[inline]
pub(super) fn draw_two_qubit_depolarizing(
    p: f64,
    branch_width: f64,
    rng: &mut ChaCha8Rng,
) -> Option<usize> {
    let r: f64 = rand::RngExt::random(rng);
    if r >= p {
        return None;
    }
    Some(((r / branch_width) as usize).min(14))
}

pub(super) fn apply_two_qubit_depolarizing(
    backend: &mut dyn Backend,
    [q0, q1]: [usize; 2],
    p: f64,
    branch_width: f64,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if let Some(res) = backend.depolarizing_2q_trajectory(q0, q1, p, rng) {
        return res;
    }
    let Some(idx) = draw_two_qubit_depolarizing(p, branch_width, rng) else {
        return Ok(());
    };
    let (pauli0, pauli1) = TWO_QUBIT_PAULIS[idx];
    apply_pauli_op(backend, q0, pauli0)?;
    apply_pauli_op(backend, q1, pauli1)
}

/// `Tr(E rho) = sum_{i,j} E[i][j] rho[j][i]` for a branch effect `E`, clamped
/// at zero.
#[inline]
fn effect_probability<const D: usize>(
    effect: &[[Complex64; D]; D],
    rho: &[[Complex64; D]; D],
) -> f64 {
    let mut p = Complex64::new(0.0, 0.0);
    for i in 0..D {
        for j in 0..D {
            p += effect[i][j] * rho[j][i];
        }
    }
    p.re.max(0.0)
}

/// Draw a branch with probability proportional to its entry of `probs`, returning its
/// index and probability. `None` when the total or the drawn branch is at most
/// [`JUMP_EPSILON`], and a total that small makes no draw.
#[inline]
fn pick_branch(probs: impl Iterator<Item = f64>, rng: &mut ChaCha8Rng) -> Option<(usize, f64)> {
    let mut cumulative: smallvec::SmallVec<[f64; 16]> = smallvec::SmallVec::new();
    let mut total = 0.0;
    for pk in probs {
        total += pk;
        cumulative.push(total);
    }

    if total <= JUMP_EPSILON {
        return None;
    }

    let r: f64 = rand::RngExt::random::<f64>(rng) * total;
    let chosen = cumulative
        .iter()
        .position(|&c| r < c)
        .unwrap_or(cumulative.len() - 1);
    let pk = if chosen == 0 {
        cumulative[0]
    } else {
        cumulative[chosen] - cumulative[chosen - 1]
    };
    // Compared with `<=` so a NaN `pk` still applies the branch.
    if pk <= JUMP_EPSILON {
        None
    } else {
        Some((chosen, pk))
    }
}

/// Sample and apply one of a set of 1-qubit Kraus operators.
///
/// Branch probabilities use `p_k = Tr(Kdagger K rho_q)`, where `rho_q` is
/// the qubit's reduced density matrix. This handles dense Kraus operators
/// whose branch probabilities depend on coherence.
///
/// A backend deciding on the device draws the branch unconditionally, where the host
/// skips the draw at `total <= JUMP_EPSILON`. A trace preserving channel has
/// `total = Tr(rho) = 1`, so the streams part only on a zero state.
pub(super) fn apply_custom_kraus(
    backend: &mut dyn Backend,
    qubit: usize,
    kraus: &[Kraus1q],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if let Some(applied) = backend.kraus_on_device(qubit, kraus, rng) {
        return applied;
    }
    kraus_host_decided(backend, qubit, kraus, rng)
}

pub(super) fn kraus_host_decided(
    backend: &mut dyn Backend,
    qubit: usize,
    kraus: &[Kraus1q],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    backend.sync_deferred_measurements()?;
    backend.prepare_kraus_1q(qubit)?;
    let rho = backend.reduced_density_matrix_1q(qubit)?;

    let probs = kraus.iter().map(|k| effect_probability(&k.effect, &rho));
    let Some((chosen, pk)) = pick_branch(probs, rng) else {
        return Ok(());
    };
    let inv = 1.0 / pk.sqrt();
    let inv_c = Complex64::new(inv, 0.0);
    let k = kraus[chosen].op;
    let normalized = [
        [k[0][0] * inv_c, k[0][1] * inv_c],
        [k[1][0] * inv_c, k[1][1] * inv_c],
    ];

    backend.apply_1q_matrix(qubit, &normalized)
}

/// Sample and apply one of a set of two-qubit Kraus operators, indexed
/// `K[t][t']` with `t = 2 * bit(q0) + bit(q1)`.
///
/// Branch probabilities are `p_k = Tr(Kdagger K rho)` over the pair's reduced
/// density matrix, so a correlated channel sees the coherence between the two
/// qubits and not only their populations. Backends without
/// [`Backend::reduced_density_matrix_2q`] report that rather than sampling a
/// branch from an approximation.
fn apply_custom_kraus_2q(
    backend: &mut dyn Backend,
    [q0, q1]: [usize; 2],
    kraus: &[Kraus2q],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let rho = backend.reduced_density_matrix_2q(q0, q1)?;

    let probs = kraus.iter().map(|k| effect_probability(&k.effect, &rho));
    let Some((chosen, pk)) = pick_branch(probs, rng) else {
        return Ok(());
    };

    let inv = Complex64::new(1.0 / pk.sqrt(), 0.0);
    let mut normalized = kraus[chosen].op;
    for row in normalized.iter_mut() {
        for entry in row.iter_mut() {
            *entry *= inv;
        }
    }
    backend.apply(&Instruction::Gate {
        gate: Gate::Fused2q(Box::new(normalized)),
        targets: smallvec![q0, q1],
    })
}

pub(super) fn apply_noise_event(
    backend: &mut dyn Backend,
    event: &PreparedEvent,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let qubit = event.qubits[0];
    match &event.channel {
        PreparedChannel::Identity => Ok(()),
        PreparedChannel::Pauli(thresholds) => thresholds.apply(backend, qubit, rng),
        PreparedChannel::AmplitudeDamping(damping) => {
            apply_amplitude_damping(backend, qubit, *damping, rng)
        }
        PreparedChannel::PhaseDamping(damping) => {
            apply_phase_damping(backend, qubit, *damping, rng)
        }
        PreparedChannel::Thermal(branches) => {
            apply_thermal_relaxation(backend, qubit, branches, rng)
        }
        PreparedChannel::PauliPair { p, branch_width } => {
            apply_two_qubit_depolarizing(backend, event.qubits, *p, *branch_width, rng)
        }
        PreparedChannel::Unitary1q(matrix) => backend.apply_1q_matrix(qubit, matrix),
        PreparedChannel::Custom(kraus) => apply_custom_kraus(backend, qubit, kraus, rng),
        PreparedChannel::Kraus2q(kraus) => apply_custom_kraus_2q(backend, event.qubits, kraus, rng),
        PreparedChannel::KrausNq(kraus) => {
            if let Some(res) = backend.apply_kraus_nq(&kraus.targets, &kraus.ops, rng) {
                res
            } else {
                Err(crate::error::PrismError::BackendUnsupported {
                    backend: backend.name().into(),
                    operation: format!("{}-qubit Kraus trajectory", kraus.targets.len()),
                })
            }
        }
        PreparedChannel::QuasiStatic { weights, .. } if weights.is_empty() => Ok(()),
        PreparedChannel::Leakage(_)
        | PreparedChannel::Seepage(_)
        | PreparedChannel::LeakageTransport(_)
        | PreparedChannel::QuasiStatic { .. } => {
            unreachable!("channels with per-shot memory run through apply_memory_event")
        }
    }
}

/// How a trajectory fires one noise event.
pub(super) trait EventApplier {
    fn apply(backend: &mut dyn Backend, event: &PreparedEvent, rng: &mut ChaCha8Rng) -> Result<()>;
}

/// Every channel unraveled by [`apply_noise_event`].
pub(super) struct NoiseEvents;

impl EventApplier for NoiseEvents {
    #[inline(always)]
    fn apply(backend: &mut dyn Backend, event: &PreparedEvent, rng: &mut ChaCha8Rng) -> Result<()> {
        apply_noise_event(backend, event, rng)
    }
}

/// Pauli events drawn by [`apply_frame_event`], on the frame sampler's branch stream
/// rather than the [`TWO_QUBIT_PAULIS`] draw.
pub(super) struct FrameEvents;

impl EventApplier for FrameEvents {
    #[inline(always)]
    fn apply(backend: &mut dyn Backend, event: &PreparedEvent, rng: &mut ChaCha8Rng) -> Result<()> {
        apply_frame_event(backend, event, rng)
    }
}

/// Draw one Pauli event and apply the letters it fires.
#[inline]
fn apply_frame_event(
    backend: &mut dyn Backend,
    event: &PreparedEvent,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    match &event.channel {
        PreparedChannel::PauliPair { p, .. } => {
            let r: f64 = rand::RngExt::random(rng);
            if r < *p {
                let (l0, l1) = pair_branch(r / p);
                apply_pauli_letter(backend, event.qubits[0], l0)?;
                apply_pauli_letter(backend, event.qubits[1], l1)?;
            }
            Ok(())
        }
        PreparedChannel::Pauli(thresholds) => thresholds.apply(backend, event.qubits[0], rng),
        _ => unreachable!("frame replay runs Pauli-frame channels only"),
    }
}

/// Apply one letter of a two-qubit branch, indexed as [`pair_branch`] returns
/// it. Identity applies nothing.
fn apply_pauli_letter(backend: &mut dyn Backend, qubit: usize, letter: usize) -> Result<()> {
    let gate = match letter {
        1 => Gate::X,
        2 => Gate::Y,
        3 => Gate::Z,
        _ => return Ok(()),
    };
    backend.apply(&Instruction::Gate {
        gate,
        targets: SmallVec::from_elem(qubit, 1),
    })
}

/// Leak flags and quasi-static draws of one shot.
///
/// A qubit is reset and flipped to `|1>` when it leaks, and nothing acts on it
/// again until it returns. The reset is one trajectory of the channel that
/// traces the qubit out (see [`Backend::reset`]), so averaged over shots every
/// other qubit holds the reduced state it would hold had the qubit left the
/// register. The leaked qubit is then an unentangled `|1>`: measuring it
/// reports 1 and collapses nothing else, and a return to a random basis state
/// takes one coin and at most one `X`.
pub(crate) struct ShotMemory {
    leakage: bool,
    leaked: Vec<bool>,
    pub(super) ever_leaked: Vec<bool>,
    drift: Vec<f64>,
}

impl ShotMemory {
    /// Draw the shot's quasi-static normals from `rng`, before any of its events.
    pub(crate) fn new(num_qubits: usize, spec: MemorySpec, rng: &mut ChaCha8Rng) -> Self {
        let mut drift = vec![0.0; spec.sources];
        standard_normals(rng, &mut drift);
        let flags = if spec.leakage { num_qubits } else { 0 };
        Self {
            leakage: spec.leakage,
            leaked: vec![false; flags],
            ever_leaked: vec![false; flags],
            drift,
        }
    }

    /// Return which qubits leaked at any point of the shot, empty without leakage.
    pub(crate) fn into_ever_leaked(self) -> Vec<bool> {
        self.ever_leaked
    }

    #[inline]
    fn is_leaked(&self, qubit: usize) -> bool {
        self.leaked.get(qubit).copied().unwrap_or(false)
    }

    fn any_leaked(&self, qubits: &[usize]) -> bool {
        qubits.iter().any(|&q| self.is_leaked(q))
    }
}

/// Fill `out` with independent standard normal draws, two per Box-Muller pair
/// of uniforms.
pub(crate) fn standard_normals(rng: &mut ChaCha8Rng, out: &mut [f64]) {
    for pair in out.chunks_mut(2) {
        let u1: f64 = 1.0 - rand::RngExt::random::<f64>(rng);
        let u2: f64 = rand::RngExt::random(rng);
        let radius = (-2.0 * u1.ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * u2).sin_cos();
        pair[0] = radius * cos;
        if let Some(second) = pair.get_mut(1) {
            *second = radius * sin;
        }
    }
}

fn leak(backend: &mut dyn Backend, qubit: usize, memory: &mut ShotMemory) -> Result<()> {
    backend.apply(&Instruction::Reset { qubit })?;
    apply_pauli_op(backend, qubit, PauliOp::X)?;
    memory.leaked[qubit] = true;
    memory.ever_leaked[qubit] = true;
    Ok(())
}

/// Stand in for a gate a leaked target blocks: the gate does not act, and each
/// unleaked target of a multi-qubit gate takes a uniformly random Pauli.
fn apply_blocked_gate(
    backend: &mut dyn Backend,
    targets: &[usize],
    memory: &ShotMemory,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if targets.len() < 2 {
        return Ok(());
    }
    for &qubit in targets {
        if memory.is_leaked(qubit) {
            continue;
        }
        let letter = match rand::RngExt::random::<u64>(rng) >> 62 {
            0 => PauliOp::I,
            1 => PauliOp::X,
            2 => PauliOp::Y,
            _ => PauliOp::Z,
        };
        apply_pauli_op(backend, qubit, letter)?;
    }
    Ok(())
}

fn apply_leaky_instruction(
    backend: &mut dyn Backend,
    instr: &Instruction,
    memory: &mut ShotMemory,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    match instr {
        Instruction::Gate { targets, .. } if memory.any_leaked(targets) => {
            apply_blocked_gate(backend, targets, memory, rng)
        }
        Instruction::Conditional {
            condition, targets, ..
        } if memory.any_leaked(targets) => {
            if condition.evaluate(backend.classical_results()) {
                apply_blocked_gate(backend, targets, memory, rng)
            } else {
                Ok(())
            }
        }
        Instruction::Reset { qubit } => {
            backend.apply(instr)?;
            memory.leaked[*qubit] = false;
            Ok(())
        }
        _ => backend.apply(instr),
    }
}

pub(super) fn apply_memory_instruction(
    backend: &mut dyn Backend,
    instr: &Instruction,
    memory: &mut ShotMemory,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if memory.leakage {
        apply_leaky_instruction(backend, instr, memory, rng)
    } else {
        backend.apply(instr)
    }
}

/// Apply one event on the memory path. A channel without memory of its own
/// skips an event naming a leaked qubit.
pub(super) fn apply_memory_event(
    backend: &mut dyn Backend,
    event: &PreparedEvent,
    memory: &mut ShotMemory,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let qubit = event.qubits[0];
    match &event.channel {
        PreparedChannel::Leakage(p) => {
            if !memory.is_leaked(qubit) && rand::RngExt::random::<f64>(rng) < *p {
                leak(backend, qubit, memory)?;
            }
        }
        PreparedChannel::Seepage(p) => {
            if memory.is_leaked(qubit) && rand::RngExt::random::<f64>(rng) < *p {
                memory.leaked[qubit] = false;
                if rand::RngExt::random::<bool>(rng) {
                    apply_pauli_op(backend, qubit, PauliOp::X)?;
                }
            }
        }
        PreparedChannel::LeakageTransport(p) => {
            let other = event.qubits[1];
            if memory.is_leaked(qubit) != memory.is_leaked(other)
                && rand::RngExt::random::<f64>(rng) < *p
            {
                let target = if memory.is_leaked(qubit) {
                    other
                } else {
                    qubit
                };
                leak(backend, target, memory)?;
            }
        }
        PreparedChannel::QuasiStatic { axis, weights } => {
            if !memory.is_leaked(qubit) {
                let angle: f64 = weights
                    .iter()
                    .map(|&(source, weight)| weight * memory.drift[source])
                    .sum();
                let gate = match axis {
                    PauliAxis::X => Gate::Rx(angle),
                    PauliAxis::Y => Gate::Ry(angle),
                    PauliAxis::Z => Gate::Rz(angle),
                };
                backend.apply(&Instruction::Gate {
                    gate,
                    targets: smallvec![qubit],
                })?;
            }
        }
        _ if memory.any_leaked(&event.qubits) => {}
        _ => apply_noise_event(backend, event, rng)?,
    }
    Ok(())
}
