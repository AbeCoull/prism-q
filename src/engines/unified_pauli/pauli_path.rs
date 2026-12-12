//! Pauli path engine: the SPD weighted sum carried backward through a noise model
//! as well as the circuit.

use num_complex::Complex64;
use smallvec::SmallVec as SmallVecArray;

use super::astar::{ASTAR_TRIGGER_TERMS, ForwardReachability};
use super::spd::{
    InlinePauli, SpdDiscardStats, SpdKey, SpdTruncation, WeightedPauliSum, weighted_sum,
    with_spd_key,
};
use super::{PauliTerm, SPD_MAX_TERMS_CEILING, is_spd_native, spd_term_ceiling_error};
use crate::circuit::clifford_t::lower_to_pauli_forms;
use crate::circuit::noise::{
    AnalyticalPauliChannel, NoiseChannel, NoiseModel, analytical_pauli_channel,
};
use crate::circuit::{Circuit, Instruction, SmallVec};
use crate::engines::compiled::{PauliVec, flip_bit, get_bit};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

const PTM_EPS_SQ: f64 = 1e-30;

pub(super) type PtmRow1q<S = Complex64> = SmallVecArray<[(u8, S); 4]>;
pub(super) type PtmRow2q<S = Complex64> = Vec<(u8, S)>;

/// Backward action of one noise channel on a weighted Pauli sum.
///
/// A unital Pauli channel scales each letter by its own Pauli eigenvalue.
/// Amplitude damping is not unital: its adjoint sends `Z` to
/// `(1 - gamma) Z + gamma I`, and the sum carries that identity branch as a
/// second term rather than dropping it, so the engine stays exact on the
/// channel rather than on its unital part. General 1q and 2q Kraus channels
/// store their sparse adjoint transfer matrix parameterized by scalar type `S`:
/// `Complex64` in the ordered `X^x Z^z` basis, or `f64` in the Hermitian Pauli basis.
pub(super) enum ChannelAction<S = Complex64> {
    /// Eigenvalues for `X`, `Y`, `Z` on one qubit, plus the identity weight the
    /// `Z` letter picks up.
    Local {
        lambda: [f64; 3],
        z_to_identity: f64,
    },
    /// One eigenvalue for every restriction to the pair that is not `I (x) I`.
    Depolarizing2q { lambda: f64 },
    /// Sparse adjoint transfer matrix on 1 qubit (`code` in `0..4`).
    Ptm1q {
        rows: Box<[PtmRow1q<S>; 4]>,
        diagonal: bool,
    },
    /// Sparse adjoint transfer matrix on 2 qubits (`code = (a0 << 2) | a1`).
    Ptm2q {
        rows: Box<[PtmRow2q<S>; 16]>,
        diagonal: bool,
    },
}

impl<S> ChannelAction<S> {
    #[inline]
    pub(super) fn arity(&self) -> usize {
        match self {
            ChannelAction::Local { .. } | ChannelAction::Ptm1q { .. } => 1,
            ChannelAction::Depolarizing2q { .. } | ChannelAction::Ptm2q { .. } => 2,
        }
    }
}

pub(super) trait PtmScalar: Copy {
    fn basis_1q(code: usize) -> [[Complex64; 2]; 2];
    fn from_scaled_trace(tr: Complex64, scale: f64) -> Option<Self>;
}

impl PtmScalar for Complex64 {
    #[inline]
    fn basis_1q(code: usize) -> [[Complex64; 2]; 2] {
        const Z: Complex64 = Complex64::new(0.0, 0.0);
        const P: Complex64 = Complex64::new(1.0, 0.0);
        const N: Complex64 = Complex64::new(-1.0, 0.0);
        match code {
            0 => [[P, Z], [Z, P]],
            1 => [[P, Z], [Z, N]],
            2 => [[Z, P], [P, Z]],
            3 => [[Z, N], [P, Z]],
            _ => unreachable!(),
        }
    }

    #[inline]
    fn from_scaled_trace(tr: Complex64, scale: f64) -> Option<Self> {
        let entry = tr * scale;
        (entry.norm_sqr() > PTM_EPS_SQ).then_some(entry)
    }
}

impl PtmScalar for f64 {
    #[inline]
    fn basis_1q(code: usize) -> [[Complex64; 2]; 2] {
        const Z: Complex64 = Complex64::new(0.0, 0.0);
        const P: Complex64 = Complex64::new(1.0, 0.0);
        const N: Complex64 = Complex64::new(-1.0, 0.0);
        const I: Complex64 = Complex64::new(0.0, 1.0);
        const NI: Complex64 = Complex64::new(0.0, -1.0);
        match code {
            0 => [[P, Z], [Z, P]],
            1 => [[P, Z], [Z, N]],
            2 => [[Z, P], [P, Z]],
            3 => [[Z, NI], [I, Z]],
            _ => unreachable!(),
        }
    }

    #[inline]
    fn from_scaled_trace(tr: Complex64, scale: f64) -> Option<Self> {
        let entry = tr.re * scale;
        (entry * entry > PTM_EPS_SQ).then_some(entry)
    }
}

fn supports_pauli_path_channel(channel: &NoiseChannel) -> bool {
    matches!(
        channel,
        NoiseChannel::Pauli { .. }
            | NoiseChannel::Depolarizing { .. }
            | NoiseChannel::PhaseDamping { .. }
            | NoiseChannel::AmplitudeDamping { .. }
            | NoiseChannel::ThermalRelaxation { .. }
            | NoiseChannel::TwoQubitDepolarizing { .. }
            | NoiseChannel::Custom { .. }
            | NoiseChannel::Kraus2q { .. }
    )
}

fn basis_2q<S: PtmScalar>(code: usize) -> [[Complex64; 4]; 4] {
    let hi = S::basis_1q(code >> 2);
    let lo = S::basis_1q(code & 3);
    let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r0 in 0..2 {
        for r1 in 0..2 {
            for c0 in 0..2 {
                for c1 in 0..2 {
                    out[r0 * 2 + r1][c0 * 2 + c1] = hi[r0][c0] * lo[r1][c1];
                }
            }
        }
    }
    out
}

fn build_ptm_1q<S: PtmScalar>(kraus: &[[[Complex64; 2]; 2]]) -> ChannelAction<S> {
    let basis: [[[Complex64; 2]; 2]; 4] = std::array::from_fn(S::basis_1q);
    let mut rows: [PtmRow1q<S>; 4] = std::array::from_fn(|_| PtmRow1q::new());
    let mut diagonal = true;

    for (a, oa) in basis.iter().enumerate() {
        let mut adj = [[Complex64::new(0.0, 0.0); 2]; 2];
        for k in kraus {
            let mut oak = [[Complex64::new(0.0, 0.0); 2]; 2];
            for r in 0..2 {
                for c in 0..2 {
                    oak[r][c] = oa[r][0] * k[0][c] + oa[r][1] * k[1][c];
                }
            }
            for r in 0..2 {
                for c in 0..2 {
                    adj[r][c] += k[0][r].conj() * oak[0][c] + k[1][r].conj() * oak[1][c];
                }
            }
        }
        for (b, ob) in basis.iter().enumerate() {
            let mut tr = Complex64::new(0.0, 0.0);
            for r in 0..2 {
                for c in 0..2 {
                    tr += ob[r][c].conj() * adj[r][c];
                }
            }
            if let Some(entry) = S::from_scaled_trace(tr, 0.5) {
                if b != a {
                    diagonal = false;
                }
                rows[a].push((b as u8, entry));
            }
        }
    }

    ChannelAction::Ptm1q {
        rows: Box::new(rows),
        diagonal,
    }
}

fn build_ptm_2q<S: PtmScalar>(kraus: &[[[Complex64; 4]; 4]]) -> ChannelAction<S> {
    let basis: [[[Complex64; 4]; 4]; 16] = std::array::from_fn(basis_2q::<S>);
    let mut rows: [PtmRow2q<S>; 16] = std::array::from_fn(|_| Vec::new());
    let mut diagonal = true;

    for (a, oa) in basis.iter().enumerate() {
        let mut adj = [[Complex64::new(0.0, 0.0); 4]; 4];
        for k in kraus {
            let mut oak = [[Complex64::new(0.0, 0.0); 4]; 4];
            for r in 0..4 {
                for m in 0..4 {
                    let o_rm = oa[r][m];
                    if o_rm == Complex64::new(0.0, 0.0) {
                        continue;
                    }
                    for c in 0..4 {
                        oak[r][c] += o_rm * k[m][c];
                    }
                }
            }
            for r in 0..4 {
                for m in 0..4 {
                    let kd_rm = k[m][r].conj();
                    if kd_rm == Complex64::new(0.0, 0.0) {
                        continue;
                    }
                    for c in 0..4 {
                        adj[r][c] += kd_rm * oak[m][c];
                    }
                }
            }
        }
        for (b, ob) in basis.iter().enumerate() {
            let mut tr = Complex64::new(0.0, 0.0);
            for r in 0..4 {
                for c in 0..4 {
                    tr += ob[r][c].conj() * adj[r][c];
                }
            }
            if let Some(entry) = S::from_scaled_trace(tr, 0.25) {
                if b != a {
                    diagonal = false;
                }
                rows[a].push((b as u8, entry));
            }
        }
    }

    ChannelAction::Ptm2q {
        rows: Box::new(rows),
        diagonal,
    }
}

/// The backward action of `channel`, or `None` for a channel with no
/// Pauli-basis form.
pub(super) fn channel_action<S: PtmScalar>(channel: &NoiseChannel) -> Option<ChannelAction<S>> {
    if let Some(form) = analytical_pauli_channel(channel) {
        return Some(match form {
            AnalyticalPauliChannel::Local1q { lambda, z_shift } => ChannelAction::Local {
                lambda,
                z_to_identity: z_shift,
            },
            AnalyticalPauliChannel::Depolarizing2q { lambda } => {
                ChannelAction::Depolarizing2q { lambda }
            }
        });
    }
    match channel {
        NoiseChannel::Custom { kraus } => Some(build_ptm_1q::<S>(kraus)),
        NoiseChannel::Kraus2q { kraus } => Some(build_ptm_2q::<S>(kraus)),
        _ => None,
    }
}

pub(super) fn validate_channel_event_qubits(
    qubits: &[usize],
    arity: usize,
    num_qubits: usize,
) -> Result<()> {
    if qubits.len() != arity {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "noise channel expects {arity} qubit(s), got {}",
                qubits.len()
            ),
        });
    }
    for &q in qubits {
        if q >= num_qubits {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: num_qubits,
            });
        }
    }
    if arity == 2 && qubits[0] == qubits[1] {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "2-qubit noise channel requires distinct qubits, got [{}, {}]",
                qubits[0], qubits[1]
            ),
        });
    }
    Ok(())
}

/// Ordered-basis code `(x << 1) | z` for `qubit` (`0=I, 1=Z, 2=X, 3=XZ`).
#[inline(always)]
pub(super) fn ordered_code<K: SpdKey>(pauli: &K, qubit: usize) -> usize {
    ((get_bit(pauli.x(), qubit) as usize) << 1) | (get_bit(pauli.z(), qubit) as usize)
}

#[inline(always)]
fn set_bit(words: &mut [u64], qubit: usize, val: bool) {
    let w = &mut words[qubit / 64];
    let mask = 1u64 << (qubit % 64);
    if val {
        *w |= mask;
    } else {
        *w &= !mask;
    }
}

#[inline(always)]
pub(super) fn set_ordered_code<K: SpdKey>(pauli: &mut K, qubit: usize, code: u8) {
    let (x, z) = pauli.words_mut();
    set_bit(x, qubit, (code & 2) != 0);
    set_bit(z, qubit, (code & 1) != 0);
}

/// Index into [`ChannelAction::Local`]'s eigenvalue triple for the letter on
/// `qubit`, or `None` for the identity letter.
#[inline]
pub(super) fn pauli_letter<K: SpdKey>(pauli: &K, qubit: usize) -> Option<usize> {
    match (get_bit(pauli.x(), qubit), get_bit(pauli.z(), qubit)) {
        (false, false) => None,
        (true, false) => Some(0),
        (true, true) => Some(1),
        (false, true) => Some(2),
    }
}

impl<K: SpdKey> WeightedPauliSum<K> {
    /// Backward-apply one noise channel.
    ///
    /// The unital part scales coefficients in place. The amplitude-damping
    /// identity branch merges into a term already present or appends one.
    fn apply_backward_channel(&mut self, action: &ChannelAction, qubits: &[usize]) {
        match action {
            &ChannelAction::Local {
                lambda,
                z_to_identity,
            } => {
                let q = qubits[0];
                let len = self.terms.len();
                if z_to_identity != 0.0 {
                    self.add_identity_branches(q, z_to_identity);
                }
                for (pauli, coeff) in self.terms[..len].iter_mut() {
                    if let Some(letter) = pauli_letter(pauli, q) {
                        *coeff *= lambda[letter];
                    }
                }
            }
            &ChannelAction::Depolarizing2q { lambda } => {
                let (a, b) = (qubits[0], qubits[1]);
                for (pauli, coeff) in self.terms.iter_mut() {
                    if pauli_letter(pauli, a).is_some() || pauli_letter(pauli, b).is_some() {
                        *coeff *= lambda;
                    }
                }
            }
            ChannelAction::Ptm1q { rows, diagonal } => {
                let q = qubits[0];
                if *diagonal {
                    for (pauli, coeff) in self.terms.iter_mut() {
                        let a = ordered_code(pauli, q);
                        *coeff *= rows[a]
                            .first()
                            .map_or(Complex64::new(0.0, 0.0), |&(_, f)| f);
                    }
                    self.terms.retain(|(_, c)| c.norm_sqr() > 0.0);
                    return;
                }
                let prev = std::mem::take(&mut self.terms);
                self.index.clear();
                self.index.reserve(prev.len());
                for (pauli, coeff) in prev {
                    let a = ordered_code(&pauli, q);
                    for &(b, factor) in &rows[a] {
                        let contrib = coeff * factor;
                        if contrib.norm_sqr() == 0.0 {
                            continue;
                        }
                        let mut key = pauli.clone();
                        set_ordered_code(&mut key, q, b);
                        if let Some(&pos) = self.index.get(&key) {
                            self.terms[pos].1 += contrib;
                        } else {
                            let pos = self.terms.len();
                            self.index.insert(key.clone(), pos);
                            self.terms.push((key, contrib));
                        }
                    }
                }
                self.terms.retain(|(_, c)| c.norm_sqr() > 0.0);
            }
            ChannelAction::Ptm2q { rows, diagonal } => {
                let (q0, q1) = (qubits[0], qubits[1]);
                if *diagonal {
                    for (pauli, coeff) in self.terms.iter_mut() {
                        let a = (ordered_code(pauli, q0) << 2) | ordered_code(pauli, q1);
                        *coeff *= rows[a]
                            .first()
                            .map_or(Complex64::new(0.0, 0.0), |&(_, f)| f);
                    }
                    self.terms.retain(|(_, c)| c.norm_sqr() > 0.0);
                    return;
                }
                let prev = std::mem::take(&mut self.terms);
                self.index.clear();
                self.index.reserve(prev.len());
                for (pauli, coeff) in prev {
                    let a = (ordered_code(&pauli, q0) << 2) | ordered_code(&pauli, q1);
                    for &(b, factor) in &rows[a] {
                        let contrib = coeff * factor;
                        if contrib.norm_sqr() == 0.0 {
                            continue;
                        }
                        let mut key = pauli.clone();
                        set_ordered_code(&mut key, q0, b >> 2);
                        set_ordered_code(&mut key, q1, b & 3);
                        if let Some(&pos) = self.index.get(&key) {
                            self.terms[pos].1 += contrib;
                        } else {
                            let pos = self.terms.len();
                            self.index.insert(key.clone(), pos);
                            self.terms.push((key, contrib));
                        }
                    }
                }
                self.terms.retain(|(_, c)| c.norm_sqr() > 0.0);
            }
        }
    }

    /// Add `weight` times the identity branch of every term with a `Z` on
    /// `qubit`, from coefficients not yet scaled by the channel. The branch
    /// clears the qubit's z bit, so it can land only on a term with the identity
    /// letter there; those are probed against the `Z` terms.
    fn add_identity_branches(&mut self, qubit: usize, weight: f64) {
        self.in_support.clear();
        self.in_support.extend(
            self.terms
                .iter()
                .enumerate()
                .filter(|(_, (pauli, _))| pauli_letter(pauli, qubit) == Some(2))
                .map(|(i, _)| i),
        );
        if self.in_support.is_empty() {
            return;
        }
        self.partner.clear();
        self.partner.resize(self.in_support.len(), usize::MAX);
        self.index.clear();
        self.index.reserve(self.in_support.len());
        for (k, &i) in self.in_support.iter().enumerate() {
            self.index.insert(self.terms[i].0.clone(), k);
        }
        for (i, (pauli, _)) in self.terms.iter().enumerate() {
            if pauli_letter(pauli, qubit).is_none() {
                self.probe.clone_from(pauli);
                flip_bit(self.probe.words_mut().1, qubit);
                if let Some(&k) = self.index.get(&self.probe) {
                    self.partner[k] = i;
                }
            }
        }
        for k in 0..self.in_support.len() {
            let i = self.in_support[k];
            let branch = self.terms[i].1 * weight;
            match self.partner[k] {
                usize::MAX => {
                    let mut identity = self.terms[i].0.clone();
                    flip_bit(identity.words_mut().1, qubit);
                    self.terms.push((identity, branch));
                }
                j => self.terms[j].1 += branch,
            }
        }
    }
}

/// One step of the backward walk: a gate to conjugate through, or a channel to
/// apply.
pub(super) enum PathOp {
    Gate(Gate, SmallVec<[usize; 4]>),
    Channel(ChannelAction, SmallVec<[usize; 2]>),
}

pub(crate) fn validate_pauli_path_noise(noise: &NoiseModel, backend: &str) -> Result<()> {
    for events in &noise.after_gate {
        for event in events {
            if !supports_pauli_path_channel(&event.channel) {
                return Err(PrismError::BackendUnsupported {
                    backend: backend.to_string(),
                    operation: format!(
                        "channel `{:?}` has no Pauli-basis form; use BackendKind::DensityMatrix",
                        event.channel
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Flatten `circuit` and `noise` into the ordered step list the backward walk
/// consumes.
///
/// Lowering a `PauliRot` string or a `Fused` matrix rewrites one instruction
/// into several, so the noise events cannot stay indexed by circuit position.
/// Emitting a gate's own channels directly after it sidesteps the remapping.
pub(super) fn pauli_path_ops(
    circuit: &Circuit,
    noise: &NoiseModel,
    backend: &str,
) -> Result<Vec<PathOp>> {
    if noise
        .readout
        .iter()
        .take(circuit.num_classical_bits)
        .any(|r| r.as_ref().is_some_and(|ro| !ro.is_inert()))
    {
        return Err(PrismError::IncompatibleBackend {
            backend: backend.to_string(),
            reason: "readout error has no Pauli-basis form on an expectation value; drop it \
                     from the model or use shots"
                .to_string(),
        });
    }
    let mut ops = Vec::with_capacity(circuit.instructions.len() * 2);
    for (index, inst) in circuit.instructions.iter().enumerate() {
        match inst {
            Instruction::Gate { gate, targets } if is_spd_native(gate) => {
                ops.push(PathOp::Gate(gate.clone(), targets.clone()));
            }
            Instruction::Gate { gate, targets } => {
                lower_to_pauli_forms(gate, targets, &mut |g, tgts| {
                    ops.push(PathOp::Gate(g, SmallVec::from_slice(tgts)));
                })
                .map_err(|operation| PrismError::BackendUnsupported {
                    backend: backend.to_string(),
                    operation,
                })?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { .. }
            | Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: backend.to_string(),
                    reason: "Pauli propagation requires a unitary circuit without measurements, \
                             resets, or conditionals"
                        .to_string(),
                });
            }
        }
        for event in noise.after_gate.get(index).into_iter().flatten() {
            let Some(action) = channel_action::<Complex64>(&event.channel) else {
                return Err(PrismError::BackendUnsupported {
                    backend: backend.to_string(),
                    operation: format!(
                        "channel `{:?}` has no Pauli-basis form; use BackendKind::DensityMatrix",
                        event.channel
                    ),
                });
            };
            validate_channel_event_qubits(&event.qubits, action.arity(), circuit.num_qubits)?;
            ops.push(PathOp::Channel(action, event.qubits.clone()));
        }
    }
    Ok(ops)
}

/// Result of one Pauli path evaluation.
#[derive(Debug, Clone)]
pub struct PauliPathResult {
    /// `Tr(rho P)` on the noisy evolution; exact when nothing was truncated.
    pub mean: f64,
    /// Peak size of the weighted Pauli sum during propagation.
    pub peak_terms: usize,
    /// Total coefficient magnitude discarded by truncation (0 for exact runs).
    pub total_discarded: f64,
}

/// `Tr(rho P)` for a joint Pauli observable on a noisy circuit, by backward
/// Pauli propagation with coefficient truncation.
///
/// The observable propagates back through the circuit as a weighted Pauli sum:
/// Clifford gates conjugate it, `Rz`, `Rzz`, `Rx`, `Ry` and `PauliRot` split
/// each anticommuting term in two, and every noise channel scales the terms by the
/// channel's Pauli eigenvalues. Noise shrinks coefficients while rotations grow
/// the term count, so the sum stays small whenever noise outpaces the branching
/// rotations.
///
/// # Truncation
///
/// With `max_terms == 0` the run is exact and errors at the shared term
/// ceiling. With `max_terms > 0`, terms below `epsilon` are dropped once the sum
/// exceeds the budget and `total_discarded` bounds the error: every channel and
/// every Clifford conjugation is a contraction in the Pauli 1-norm, so a dropped
/// term's remaining contribution is at most its magnitude.
///
/// # Errors
///
/// Rejects a circuit carrying measurements, resets, or conditionals, a gate that
/// is neither Clifford nor a Pauli rotation, and a noise channel with no
/// Pauli-basis form (leakage, seepage, leakage transport, quasi-static drift,
/// readout error). Custom 1q and 2q Kraus channels execute through their exact
/// adjoint Pauli transfer matrix.
pub fn run_pauli_path_observable(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    epsilon: f64,
    max_terms: usize,
) -> Result<PauliPathResult> {
    run_pauli_path_weighted_observable(circuit, noise, &[(1.0, observable)], epsilon, max_terms)
}

/// [`run_pauli_path_observable`] on `Σ weight · P`, propagated as one sum, with
/// truncation and `total_discarded` applying to the merged sum. Falls back to
/// one propagation per term when the merged sum outgrows the term ceiling.
pub(crate) fn run_pauli_path_weighted_observable(
    circuit: &Circuit,
    noise: &NoiseModel,
    terms: &[(f64, &[PauliTerm])],
    epsilon: f64,
    max_terms: usize,
) -> Result<PauliPathResult> {
    let ops = pauli_path_ops(circuit, noise, "PauliPath")?;
    let truncation = SpdTruncation::Threshold { epsilon, max_terms };
    let n = circuit.num_qubits;

    let merged = |terms: &[(f64, &[PauliTerm])]| -> Result<Option<PauliPathResult>> {
        let mut unused_fwd = None;
        with_spd_key!(n, K => Ok(propagate_pauli_path::<false, K>(
            n,
            &ops,
            &mut unused_fwd,
            weighted_sum::<K>(n, terms)?,
            &truncation,
            SPD_MAX_TERMS_CEILING,
            f64::INFINITY,
        )))
    };
    if let Some(result) = merged(terms)? {
        return Ok(result);
    }
    if terms.len() < 2 {
        return Err(spd_term_ceiling_error("PauliPath"));
    }
    let mut folded = PauliPathResult {
        mean: 0.0,
        peak_terms: 0,
        total_discarded: 0.0,
    };
    for &(weight, observable) in terms {
        let result =
            merged(&[(1.0, observable)])?.ok_or_else(|| spd_term_ceiling_error("PauliPath"))?;
        folded.mean += weight * result.mean;
        folded.peak_terms = folded.peak_terms.max(result.peak_terms);
        folded.total_discarded += weight.abs() * result.total_discarded;
    }
    Ok(folded)
}

fn propagate_pauli_path<const CERTIFIED: bool, K: SpdKey>(
    num_qubits: usize,
    ops: &[PathOp],
    shared_fwd: &mut Option<ForwardReachability>,
    mut sum: WeightedPauliSum<K>,
    truncation: &SpdTruncation,
    term_ceiling: usize,
    max_l1_discard: f64,
) -> Option<PauliPathResult> {
    let mut peak_terms = sum.terms.len();
    let mut discard = SpdDiscardStats::default();

    for (t, op) in ops.iter().enumerate().rev() {
        match op {
            PathOp::Gate(gate, targets) => sum.apply_backward(gate, targets),
            PathOp::Channel(action, qubits) => sum.apply_backward_channel(action, qubits),
        }
        truncation.enforce(&mut sum, &mut discard);
        if sum.terms.len() > term_ceiling || (CERTIFIED && discard.total_discarded > max_l1_discard)
        {
            return None;
        }
        if sum.terms.len() > peak_terms {
            peak_terms = sum.terms.len();
            if peak_terms >= ASTAR_TRIGGER_TERMS && t > 0 {
                if !finish_pauli_path_with_astar::<CERTIFIED, K>(
                    num_qubits,
                    ops,
                    shared_fwd,
                    &mut sum,
                    t,
                    truncation,
                    term_ceiling,
                    max_l1_discard,
                    &mut discard,
                    &mut peak_terms,
                ) {
                    return None;
                }
                break;
            }
        }
    }

    truncation.final_sweep(&mut sum, &mut discard);
    if CERTIFIED && discard.total_discarded > max_l1_discard {
        return None;
    }

    Some(PauliPathResult {
        mean: sum.diagonal_expectation(),
        peak_terms,
        total_discarded: discard.total_discarded,
    })
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_pauli_path_with_astar<const CERTIFIED: bool, K: SpdKey>(
    num_qubits: usize,
    ops: &[PathOp],
    shared_fwd: &mut Option<ForwardReachability>,
    sum: &mut WeightedPauliSum<K>,
    limit: usize,
    truncation: &SpdTruncation,
    term_ceiling: usize,
    max_l1_discard: f64,
    discard: &mut SpdDiscardStats,
    peak_terms: &mut usize,
) -> bool {
    let owned_reach;
    let reach = if CERTIFIED {
        shared_fwd
            .get_or_insert_with(|| ForwardReachability::from_path_ops(num_qubits, ops, ops.len()))
    } else {
        owned_reach = ForwardReachability::from_path_ops(num_qubits, ops, limit);
        &owned_reach
    };
    let plan = reach.plan_for_path_ops(ops, limit, &sum.terms);
    let init_filter = plan.filter(limit);
    if init_filter.is_active() {
        sum.terms
            .retain(|(pauli, _)| init_filter.is_alive(pauli, &reach.basis));
    }
    for (t, op) in ops[..limit].iter().enumerate().rev() {
        if sum.terms.is_empty() {
            break;
        }
        if plan.skip_op[t] {
            continue;
        }
        let filter = plan.filter(t);
        match op {
            PathOp::Gate(gate, targets) => {
                sum.apply_backward_filtered(gate, targets, filter, &reach.basis);
            }
            PathOp::Channel(action, qubits) => {
                sum.apply_backward_channel(action, qubits);
                if filter.is_active() {
                    sum.terms
                        .retain(|(pauli, _)| filter.is_alive(pauli, &reach.basis));
                }
            }
        }
        truncation.enforce(sum, discard);
        if sum.terms.len() > term_ceiling || (CERTIFIED && discard.total_discarded > max_l1_discard)
        {
            return false;
        }
        *peak_terms = (*peak_terms).max(sum.terms.len());
    }
    true
}

/// Evaluate each observable through one shared backward op list using budgeted truncation,
/// returning `None` if any observable's certified L1 discard exceeds `max_l1_discard`.
pub(crate) fn run_pauli_path_observables_certified(
    circuit: &Circuit,
    noise: &NoiseModel,
    observables: &[Vec<PauliTerm>],
    max_terms: usize,
    max_l1_discard: f64,
) -> Result<Option<(Vec<f64>, f64)>> {
    let ops = pauli_path_ops(circuit, noise, "PauliPath")?;
    let truncation = SpdTruncation::Budget { max_terms };
    let term_ceiling = max_terms
        .saturating_mul(4)
        .max(SPD_MAX_TERMS_CEILING.min(65_536));
    let n = circuit.num_qubits;
    let mut values = Vec::with_capacity(observables.len());
    let mut max_discarded = 0.0f64;
    let mut shared_fwd: Option<ForwardReachability> = None;

    for obs in observables {
        let terms = [(1.0, obs.as_slice())];
        let res = with_spd_key!(n, K => propagate_pauli_path::<true, K>(
            n,
            &ops,
            &mut shared_fwd,
            weighted_sum::<K>(n, &terms)?,
            &truncation,
            term_ceiling,
            max_l1_discard,
        ));
        let Some(r) = res else {
            return Ok(None);
        };
        max_discarded = max_discarded.max(r.total_discarded);
        values.push(r.mean);
    }

    Ok(Some((values, max_discarded)))
}

/// Evaluate a weighted Pauli observable using budgeted truncation with an L1 error
/// certificate, returning `None` if the certified discard exceeds `max_l1_discard`.
pub(crate) fn run_pauli_path_weighted_certified(
    circuit: &Circuit,
    noise: &NoiseModel,
    terms: &[(f64, &[PauliTerm])],
    max_terms: usize,
    max_l1_discard: f64,
) -> Result<Option<PauliPathResult>> {
    let ops = pauli_path_ops(circuit, noise, "PauliPath")?;
    let truncation = SpdTruncation::Budget { max_terms };
    let term_ceiling = max_terms
        .saturating_mul(4)
        .max(SPD_MAX_TERMS_CEILING.min(65_536));
    let n = circuit.num_qubits;
    let mut shared_fwd: Option<ForwardReachability> = None;
    let res = with_spd_key!(n, K => propagate_pauli_path::<true, K>(
        n,
        &ops,
        &mut shared_fwd,
        weighted_sum::<K>(n, terms)?,
        &truncation,
        term_ceiling,
        max_l1_discard,
    ));
    Ok(res)
}
