//! Pauli path engine: the SPD weighted sum carried backward in the real Hermitian
//! Pauli basis through a noise model and resets as well as the circuit.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec as SmallVecArray;
use std::sync::OnceLock;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicBool, Ordering};

use super::astar::{ASTAR_TRIGGER_TERMS, ForwardReachability};
use super::lower::lower_gate_for_pauli;
#[cfg(feature = "parallel")]
use super::spd::PAR_TERMS_THRESHOLD;
use super::spd::{
    InlinePauli, PrecomputedRot, SpdDiscardStats, SpdKey, SpdTruncation, WeightedPauliSum,
    apply_precomputed_backward, apply_precomputed_backward_filtered, precompute_gate_rotation,
    weighted_sum, with_spd_key,
};
use super::{
    PauliInitialState, PauliTerm, SPD_MAX_TERMS_CEILING, is_spd_native,
    pauli_vec_hermitian_from_terms, spd_term_ceiling_error,
};
use crate::circuit::noise::{
    AnalyticalPauliChannel, NoiseChannel, NoiseModel, analytical_pauli_channel,
};
use crate::circuit::{Circuit, Instruction, SmallVec, smallvec};
use crate::engines::compiled::{flip_bit, get_bit};
use crate::error::{PrismError, Result};
use crate::gates::Gate;

const PTM_EPS_SQ: f64 = 1e-30;
const MAX_SUBSET_MARGINAL_QUBITS: usize = 20;

pub(super) type PtmRow1q<S = f64> = SmallVecArray<[(u8, S); 4]>;
pub(super) type PtmRow2q<S = f64> = Vec<(u8, S)>;

/// Backward action of one noise channel (or local reset) on a weighted Pauli sum.
///
/// A unital Pauli channel scales each letter by its own Pauli eigenvalue.
/// Amplitude damping and qubit reset are non-unital: their adjoints send `Z` to
/// `lambda_z Z + z_to_identity I`, and the sum carries that identity branch as a
/// second term rather than dropping it. General 1q and 2q Kraus channels store
/// their sparse adjoint transfer matrix in the real Hermitian Pauli basis.
pub(super) enum ChannelAction<S = f64> {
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

impl ChannelAction<f64> {
    #[inline]
    fn fixes_identity(&self) -> bool {
        match self {
            ChannelAction::Local { .. } | ChannelAction::Depolarizing2q { .. } => true,
            ChannelAction::Ptm1q { rows, .. } => {
                rows[0].len() == 1 && rows[0][0].0 == 0 && (rows[0][0].1 - 1.0).powi(2) < PTM_EPS_SQ
            }
            ChannelAction::Ptm2q { rows, .. } => {
                rows[0].len() == 1 && rows[0][0].0 == 0 && (rows[0][0].1 - 1.0).powi(2) < PTM_EPS_SQ
            }
        }
    }
}

pub(super) trait PtmScalar: Copy {
    fn basis_1q(code: usize) -> [[Complex64; 2]; 2];
    fn from_scaled_trace(tr: Complex64, scale: f64) -> Option<Self>;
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

/// Hermitian Pauli letter code `(x << 1) | z` for `qubit` (`0=I, 1=Z, 2=X, 3=Y`).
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
    /// Insert or accumulate `(key, contrib)` into `self.terms` using `self.buckets` as a
    /// zero-clone index table, growing `self.buckets` if its load factor exceeds 0.5.
    #[inline]
    fn accumulate_into_buckets(&mut self, key: K, contrib: f64, mask: &mut usize) {
        if self.terms.len() * 2 > *mask {
            let new_mask = self.reset_buckets(self.terms.len() + 1);
            for (pos, (existing, _)) in self.terms.iter().enumerate() {
                let mut slot = (existing.fast_hash() as usize) & new_mask;
                while self.buckets[slot] != u32::MAX {
                    slot = (slot + 1) & new_mask;
                }
                self.buckets[slot] = pos as u32;
            }
            *mask = new_mask;
        }
        let mut slot = (key.fast_hash() as usize) & *mask;
        loop {
            let entry = self.buckets[slot];
            if entry == u32::MAX {
                let pos = self.terms.len();
                self.buckets[slot] = pos as u32;
                self.terms.push((key, contrib));
                return;
            }
            let pos = entry as usize;
            if self.terms[pos].0 == key {
                self.terms[pos].1 += contrib;
                return;
            }
            slot = (slot + 1) & *mask;
        }
    }

    /// Backward-apply one noise channel or local reset.
    ///
    /// The unital part scales coefficients in place. Non-unital identity branches merge
    /// into existing terms or append new ones through the flat reusable index table.
    pub(super) fn apply_backward_channel(&mut self, action: &ChannelAction<f64>, qubits: &[usize]) {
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
                #[cfg(feature = "parallel")]
                if len >= PAR_TERMS_THRESHOLD {
                    self.terms[..len].par_iter_mut().for_each(|(pauli, coeff)| {
                        if let Some(letter) = pauli_letter(pauli, q) {
                            *coeff *= lambda[letter];
                        }
                    });
                } else {
                    for (pauli, coeff) in self.terms[..len].iter_mut() {
                        if let Some(letter) = pauli_letter(pauli, q) {
                            *coeff *= lambda[letter];
                        }
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (pauli, coeff) in self.terms[..len].iter_mut() {
                    if let Some(letter) = pauli_letter(pauli, q) {
                        *coeff *= lambda[letter];
                    }
                }
                if lambda[0] == 0.0 || lambda[1] == 0.0 || lambda[2] == 0.0 {
                    self.terms.retain(|(_, c)| *c != 0.0);
                }
            }
            &ChannelAction::Depolarizing2q { lambda } => {
                let (a, b) = (qubits[0], qubits[1]);
                #[cfg(feature = "parallel")]
                if self.terms.len() >= PAR_TERMS_THRESHOLD {
                    self.terms.par_iter_mut().for_each(|(pauli, coeff)| {
                        if pauli_letter(pauli, a).is_some() || pauli_letter(pauli, b).is_some() {
                            *coeff *= lambda;
                        }
                    });
                } else {
                    for (pauli, coeff) in self.terms.iter_mut() {
                        if pauli_letter(pauli, a).is_some() || pauli_letter(pauli, b).is_some() {
                            *coeff *= lambda;
                        }
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (pauli, coeff) in self.terms.iter_mut() {
                    if pauli_letter(pauli, a).is_some() || pauli_letter(pauli, b).is_some() {
                        *coeff *= lambda;
                    }
                }
                if lambda == 0.0 {
                    self.terms.retain(|(_, c)| *c != 0.0);
                }
            }
            ChannelAction::Ptm1q { rows, diagonal } => {
                let q = qubits[0];
                if *diagonal {
                    #[cfg(feature = "parallel")]
                    if self.terms.len() >= PAR_TERMS_THRESHOLD {
                        self.terms.par_iter_mut().for_each(|(pauli, coeff)| {
                            let a = ordered_code(pauli, q);
                            *coeff *= rows[a].first().map_or(0.0, |&(_, f)| f);
                        });
                    } else {
                        for (pauli, coeff) in self.terms.iter_mut() {
                            let a = ordered_code(pauli, q);
                            *coeff *= rows[a].first().map_or(0.0, |&(_, f)| f);
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    for (pauli, coeff) in self.terms.iter_mut() {
                        let a = ordered_code(pauli, q);
                        *coeff *= rows[a].first().map_or(0.0, |&(_, f)| f);
                    }
                    self.terms.retain(|(_, c)| *c != 0.0);
                    return;
                }
                std::mem::swap(&mut self.terms, &mut self.scratch_terms);
                self.terms.clear();
                let mut mask = self.reset_buckets(self.scratch_terms.len().max(1));
                let mut prev = std::mem::take(&mut self.scratch_terms);
                for (pauli, coeff) in prev.drain(..) {
                    let a = ordered_code(&pauli, q);
                    for &(b, factor) in &rows[a] {
                        let contrib = coeff * factor;
                        if contrib == 0.0 {
                            continue;
                        }
                        let mut key = pauli.clone();
                        set_ordered_code(&mut key, q, b);
                        self.accumulate_into_buckets(key, contrib, &mut mask);
                    }
                }
                self.scratch_terms = prev;
                self.terms.retain(|(_, c)| *c != 0.0);
            }
            ChannelAction::Ptm2q { rows, diagonal } => {
                let (q0, q1) = (qubits[0], qubits[1]);
                if *diagonal {
                    #[cfg(feature = "parallel")]
                    if self.terms.len() >= PAR_TERMS_THRESHOLD {
                        self.terms.par_iter_mut().for_each(|(pauli, coeff)| {
                            let a = (ordered_code(pauli, q0) << 2) | ordered_code(pauli, q1);
                            *coeff *= rows[a].first().map_or(0.0, |&(_, f)| f);
                        });
                    } else {
                        for (pauli, coeff) in self.terms.iter_mut() {
                            let a = (ordered_code(pauli, q0) << 2) | ordered_code(pauli, q1);
                            *coeff *= rows[a].first().map_or(0.0, |&(_, f)| f);
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    for (pauli, coeff) in self.terms.iter_mut() {
                        let a = (ordered_code(pauli, q0) << 2) | ordered_code(pauli, q1);
                        *coeff *= rows[a].first().map_or(0.0, |&(_, f)| f);
                    }
                    self.terms.retain(|(_, c)| *c != 0.0);
                    return;
                }
                std::mem::swap(&mut self.terms, &mut self.scratch_terms);
                self.terms.clear();
                let mut mask = self.reset_buckets(self.scratch_terms.len().max(1));
                let mut prev = std::mem::take(&mut self.scratch_terms);
                for (pauli, coeff) in prev.drain(..) {
                    let a = (ordered_code(&pauli, q0) << 2) | ordered_code(&pauli, q1);
                    for &(b, factor) in &rows[a] {
                        let contrib = coeff * factor;
                        if contrib == 0.0 {
                            continue;
                        }
                        let mut key = pauli.clone();
                        set_ordered_code(&mut key, q0, b >> 2);
                        set_ordered_code(&mut key, q1, b & 3);
                        self.accumulate_into_buckets(key, contrib, &mut mask);
                    }
                }
                self.scratch_terms = prev;
                self.terms.retain(|(_, c)| *c != 0.0);
            }
        }
    }

    /// Add `weight` times the identity branch of every term with a `Z` on
    /// `qubit`, from coefficients not yet scaled by the channel. The branch
    /// clears the qubit's z bit, so it can land only on a term with the identity
    /// letter there; those are probed against the `Z` terms via the flat index table.
    fn add_identity_branches(&mut self, qubit: usize, weight: f64) {
        self.in_support.clear();
        self.in_support.extend(
            self.terms
                .iter()
                .enumerate()
                .filter(|(_, (pauli, _))| pauli_letter(pauli, qubit) == Some(2))
                .map(|(i, _)| i),
        );
        let z_len = self.in_support.len();
        if z_len == 0 {
            return;
        }
        self.partner.clear();
        self.partner.resize(z_len, usize::MAX);
        let mask = self.reset_buckets(z_len);
        for k in 0..z_len {
            let i = self.in_support[k];
            let mut slot = (self.terms[i].0.fast_hash() as usize) & mask;
            while self.buckets[slot] != u32::MAX {
                slot = (slot + 1) & mask;
            }
            self.buckets[slot] = k as u32;
        }
        for i in 0..self.terms.len() {
            if pauli_letter(&self.terms[i].0, qubit).is_none() {
                self.probe.clone_from(&self.terms[i].0);
                flip_bit(self.probe.words_mut().1, qubit);
                let mut slot = (self.probe.fast_hash() as usize) & mask;
                loop {
                    let entry = self.buckets[slot];
                    if entry == u32::MAX {
                        break;
                    }
                    let k = entry as usize;
                    if self.terms[self.in_support[k]].0 == self.probe {
                        self.partner[k] = i;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        for k in 0..z_len {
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
    Channel(ChannelAction<f64>, SmallVec<[usize; 2]>),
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
/// Lowering a `PauliRot`, `Fused`, `Cu`, or `Mcu` gate rewrites one instruction
/// into several, so the noise events cannot stay indexed by circuit position.
/// Emitting a gate's own channels directly after it sidesteps the remapping.
/// `Instruction::Reset` emits the exact local non-unital adjoint channel
/// `I -> I, Z -> I, X -> 0, Y -> 0`.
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
                lower_gate_for_pauli(gate, targets, is_spd_native, &mut |g, tgts| {
                    ops.push(PathOp::Gate(g, SmallVec::from_slice(tgts)));
                })
                .map_err(|operation| PrismError::BackendUnsupported {
                    backend: backend.to_string(),
                    operation,
                })?;
            }
            Instruction::Reset { qubit } => {
                if *qubit >= circuit.num_qubits {
                    return Err(PrismError::InvalidQubit {
                        index: *qubit,
                        register_size: circuit.num_qubits,
                    });
                }
                ops.push(PathOp::Channel(
                    ChannelAction::Local {
                        lambda: [0.0, 0.0, 0.0],
                        z_to_identity: 1.0,
                    },
                    smallvec![*qubit],
                ));
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { .. }
            | Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: backend.to_string(),
                    reason: "Pauli path propagation requires a circuit without measurements or \
                             conditionals"
                        .to_string(),
                });
            }
        }
        for event in noise.after_gate.get(index).into_iter().flatten() {
            let Some(action) = channel_action::<f64>(&event.channel) else {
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

fn inverse_light_cone_path_ops(
    num_qubits: usize,
    ops: &[PathOp],
    observable: &[PauliTerm],
) -> Vec<bool> {
    let mut keep = vec![false; ops.len()];
    let mut cone = vec![0u64; num_qubits.div_ceil(64)];
    for term in observable {
        if let Some(word) = cone.get_mut(term.qubit / 64) {
            *word |= 1u64 << (term.qubit % 64);
        }
    }
    for (idx, op) in ops.iter().enumerate().rev() {
        let (targets, force_keep): (&[usize], bool) = match op {
            PathOp::Gate(_, targets) => (targets, false),
            PathOp::Channel(action, qubits) => (qubits, !action.fixes_identity()),
        };
        let touches = force_keep
            || targets
                .iter()
                .any(|&q| cone.get(q / 64).is_some_and(|&w| (w >> (q % 64)) & 1 != 0));
        if touches {
            keep[idx] = true;
            for &q in targets {
                if let Some(word) = cone.get_mut(q / 64) {
                    *word |= 1u64 << (q % 64);
                }
            }
        }
    }
    keep
}

/// Circuit and noise model lowered once with precomputed rotation trig, PTM tables,
/// and lazily initialized forward reachability shared across observables and threads.
pub(crate) struct PreparedPauliPath {
    num_qubits: usize,
    ops: Vec<PathOp>,
    rotations: OnceLock<Vec<Option<PrecomputedRot>>>,
    fwd: OnceLock<ForwardReachability>,
}

impl PreparedPauliPath {
    pub(crate) fn new(circuit: &Circuit, noise: &NoiseModel, backend: &str) -> Result<Self> {
        let ops = pauli_path_ops(circuit, noise, backend)?;
        Ok(Self {
            num_qubits: circuit.num_qubits,
            ops,
            rotations: OnceLock::new(),
            fwd: OnceLock::new(),
        })
    }

    fn rotations(&self) -> &[Option<PrecomputedRot>] {
        self.rotations.get_or_init(|| {
            let num_words = self.num_qubits.div_ceil(64).max(1);
            self.ops
                .iter()
                .map(|op| match op {
                    PathOp::Gate(gate, targets) => {
                        precompute_gate_rotation(gate, targets, num_words)
                    }
                    PathOp::Channel(_, _) => None,
                })
                .collect()
        })
    }

    pub(crate) fn eval_observable(
        &self,
        observable: &[PauliTerm],
        truncation: &SpdTruncation,
    ) -> Result<PauliPathResult> {
        self.eval_observable_from_state(observable, &PauliInitialState::Zero, truncation)
    }

    pub(crate) fn eval_observable_from_state(
        &self,
        observable: &[PauliTerm],
        initial_state: &PauliInitialState,
        truncation: &SpdTruncation,
    ) -> Result<PauliPathResult> {
        truncation.validate()?;
        initial_state.validate(self.num_qubits)?;
        let obs = pauli_vec_hermitian_from_terms(self.num_qubits, observable)?;
        let keep = inverse_light_cone_path_ops(self.num_qubits, &self.ops, observable);
        let fwd_cell = match initial_state {
            PauliInitialState::Zero | PauliInitialState::ComputationalBasis(_) => Some(&self.fwd),
            PauliInitialState::ProductBloch(_) => None,
        };
        let n = self.num_qubits;
        let res = with_spd_key!(n, K => {
            let mut sum = WeightedPauliSum::<K>::new();
            sum.insert(K::from_words(&obs.x, &obs.z), 1.0);
            propagate_pauli_path::<false, K>(
                &PauliPathCtx {
                    num_qubits: n,
                    ops: &self.ops,
                    rotations: self.rotations.get().map(Vec::as_slice),
                    fwd_cell,
                    keep: Some(&keep),
                    truncation,
                    initial_state,
                    term_ceiling: SPD_MAX_TERMS_CEILING,
                    max_l1_discard: f64::INFINITY,
                },
                sum,
            )
        });
        res.ok_or_else(|| spd_term_ceiling_error("PauliPath"))
    }

    pub(crate) fn eval_observables(
        &self,
        observables: &[Vec<PauliTerm>],
        truncation: &SpdTruncation,
    ) -> Result<Vec<PauliPathResult>> {
        truncation.validate()?;
        if observables.len() > 1 {
            let _ = self.rotations();
            #[cfg(feature = "parallel")]
            return observables
                .par_iter()
                .map(|obs| self.eval_observable(obs, truncation))
                .collect();
        }
        observables
            .iter()
            .map(|obs| self.eval_observable(obs, truncation))
            .collect()
    }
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

/// Per-qubit `(P(0), P(1))` marginal probabilities from a Pauli path run.
#[derive(Debug, Clone)]
pub struct PauliPathMarginalsResult {
    pub marginals: Vec<(f64, f64)>,
    pub peak_terms: usize,
    pub total_discarded: f64,
}

/// Joint `2^k` marginal probability distribution over a qubit subset from a Pauli path run.
#[derive(Debug, Clone)]
pub struct PauliPathSubsetResult {
    pub probabilities: Vec<f64>,
    pub peak_terms: usize,
    pub total_discarded: f64,
}

/// `Tr(rho P)` for a joint Pauli observable on a noisy circuit, by backward
/// Pauli propagation with coefficient truncation.
///
/// The observable propagates back through the circuit as a weighted Pauli sum:
/// Clifford gates conjugate it, `Rz`, `Rzz`, `Rx`, `Ry` and `PauliRot` split
/// each anticommuting term in two, `Instruction::Reset` acts as a local
/// non-unital channel (`I -> I, Z -> I, X -> 0, Y -> 0`), and every noise
/// channel scales the terms by its Pauli eigenvalues or sparse PTM.
///
/// # Truncation
///
/// With `max_terms == 0` the run is exact and errors at the shared term
/// ceiling. With `max_terms > 0`, terms below `epsilon` are dropped once the sum
/// exceeds the budget and `total_discarded` bounds the error.
///
/// # Errors
///
/// Rejects a circuit carrying measurements or conditionals, a gate that cannot
/// lower to Clifford gates and Pauli rotations, and a noise channel with no
/// Pauli-basis form (leakage, seepage, leakage transport, quasi-static drift,
/// readout error).
pub fn run_pauli_path_observable(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    epsilon: f64,
    max_terms: usize,
) -> Result<PauliPathResult> {
    run_pauli_path_observable_with(
        circuit,
        noise,
        observable,
        &SpdTruncation::Threshold { epsilon, max_terms },
    )
}

/// [`run_pauli_path_observable`] under any [`SpdTruncation`] policy, including
/// fixed-budget truncation (`SpdTruncation::Budget`).
pub fn run_pauli_path_observable_with(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    truncation: &SpdTruncation,
) -> Result<PauliPathResult> {
    truncation.validate()?;
    PreparedPauliPath::new(circuit, noise, "PauliPath")?.eval_observable(observable, truncation)
}

/// [`run_pauli_path_observable`] retaining at most `max_terms` largest-magnitude terms
/// after each step via [`SpdTruncation::Budget`].
pub fn run_pauli_path_observable_budgeted(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    max_terms: usize,
) -> Result<PauliPathResult> {
    run_pauli_path_observable_with(
        circuit,
        noise,
        observable,
        &SpdTruncation::Budget { max_terms },
    )
}

/// [`run_pauli_path_observable_with`] starting from an arbitrary product initial state.
pub fn run_pauli_path_observable_from_state(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    initial_state: &PauliInitialState,
    truncation: &SpdTruncation,
) -> Result<PauliPathResult> {
    truncation.validate()?;
    initial_state.validate(circuit.num_qubits)?;
    PreparedPauliPath::new(circuit, noise, "PauliPath")?.eval_observable_from_state(
        observable,
        initial_state,
        truncation,
    )
}

/// Per-qubit `(P(0), P(1))` marginal probabilities via hoisted parallel Pauli path
/// evaluation of `<Z_q>` for each qubit.
pub fn run_pauli_path_marginals(
    circuit: &Circuit,
    noise: &NoiseModel,
    truncation: &SpdTruncation,
) -> Result<PauliPathMarginalsResult> {
    let observables: Vec<Vec<PauliTerm>> = (0..circuit.num_qubits)
        .map(|q| vec![PauliTerm::z(q)])
        .collect();
    let results = run_pauli_path_observables_with(circuit, noise, &observables, truncation)?;
    let mut marginals = Vec::with_capacity(results.len());
    let mut peak_terms = 0usize;
    let mut total_discarded = 0.0f64;
    for r in results {
        let p0 = ((1.0 + r.mean) * 0.5).clamp(0.0, 1.0);
        marginals.push((p0, 1.0 - p0));
        peak_terms = peak_terms.max(r.peak_terms);
        total_discarded = total_discarded.max(r.total_discarded);
    }
    Ok(PauliPathMarginalsResult {
        marginals,
        peak_terms,
        total_discarded,
    })
}

/// Joint `2^k` marginal probability distribution over `qubits` (`qubits[0]` in bit 0)
/// via Pauli expectation expansion `P(o) = 2^-k sum_S (-1)^|o & S| <Z_S>`.
pub fn run_pauli_path_subset_probabilities(
    circuit: &Circuit,
    noise: &NoiseModel,
    qubits: &[usize],
    truncation: &SpdTruncation,
) -> Result<PauliPathSubsetResult> {
    truncation.validate()?;
    crate::backend::schmidt::validate_qubit_set(qubits, circuit.num_qubits)?;
    let k = qubits.len();
    if k > MAX_SUBSET_MARGINAL_QUBITS {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "Pauli path subset marginals support at most {MAX_SUBSET_MARGINAL_QUBITS} qubits, \
                 got {k}"
            ),
        });
    }
    if k == 0 {
        return Ok(PauliPathSubsetResult {
            probabilities: vec![1.0],
            peak_terms: 1,
            total_discarded: 0.0,
        });
    }
    let total_masks = 1usize << k;
    let mut observables: Vec<Vec<PauliTerm>> = Vec::with_capacity(total_masks - 1);
    for mask in 1..total_masks {
        let mut obs = Vec::with_capacity(mask.count_ones() as usize);
        for (bit, &q) in qubits.iter().enumerate() {
            if (mask >> bit) & 1 != 0 {
                obs.push(PauliTerm::z(q));
            }
        }
        observables.push(obs);
    }
    let results = run_pauli_path_observables_with(circuit, noise, &observables, truncation)?;
    let mut table = Vec::with_capacity(total_masks);
    table.push(1.0);
    let mut peak_terms = 0usize;
    let mut total_discarded = 0.0f64;
    for r in results {
        table.push(r.mean);
        peak_terms = peak_terms.max(r.peak_terms);
        total_discarded += r.total_discarded;
    }
    let mut half = 1usize;
    while half < table.len() {
        for block in table.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let scale = 1.0 / table.len() as f64;
    let probabilities = table.into_iter().map(|v| (v * scale).max(0.0)).collect();
    Ok(PauliPathSubsetResult {
        probabilities,
        peak_terms,
        total_discarded: total_discarded * scale,
    })
}

/// Evaluate multiple observables sharing one hoisted circuit/noise preparation and
/// parallelizing across observables.
pub(crate) fn run_pauli_path_observables_with(
    circuit: &Circuit,
    noise: &NoiseModel,
    observables: &[Vec<PauliTerm>],
    truncation: &SpdTruncation,
) -> Result<Vec<PauliPathResult>> {
    truncation.validate()?;
    PreparedPauliPath::new(circuit, noise, "PauliPath")?.eval_observables(observables, truncation)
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
    let truncation = SpdTruncation::Threshold { epsilon, max_terms };
    truncation.validate()?;
    let prepared = PreparedPauliPath::new(circuit, noise, "PauliPath")?;
    let n = prepared.num_qubits;

    let merged_res = with_spd_key!(n, K => {
        let sum = weighted_sum::<K>(n, terms)?;
        Ok::<_, PrismError>(propagate_pauli_path::<false, K>(
            &PauliPathCtx {
                num_qubits: n,
                ops: &prepared.ops,
                rotations: None,
                fwd_cell: Some(&prepared.fwd),
                keep: None,
                truncation: &truncation,
                initial_state: &PauliInitialState::Zero,
                term_ceiling: SPD_MAX_TERMS_CEILING,
                max_l1_discard: f64::INFINITY,
            },
            sum,
        ))
    })?;
    if let Some(result) = merged_res {
        return Ok(result);
    }
    if terms.len() < 2 {
        return Err(spd_term_ceiling_error("PauliPath"));
    }

    #[cfg(feature = "parallel")]
    let per_term: Result<Vec<PauliPathResult>> = terms
        .par_iter()
        .map(|&(_, observable)| prepared.eval_observable(observable, &truncation))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let per_term: Result<Vec<PauliPathResult>> = terms
        .iter()
        .map(|&(_, observable)| prepared.eval_observable(observable, &truncation))
        .collect();
    let per_term = per_term?;

    let mut folded = PauliPathResult {
        mean: 0.0,
        peak_terms: 0,
        total_discarded: 0.0,
    };
    for (&(weight, _), result) in terms.iter().zip(per_term) {
        folded.mean += weight * result.mean;
        folded.peak_terms = folded.peak_terms.max(result.peak_terms);
        folded.total_discarded += weight.abs() * result.total_discarded;
    }
    Ok(folded)
}

struct PauliPathCtx<'a> {
    num_qubits: usize,
    ops: &'a [PathOp],
    rotations: Option<&'a [Option<PrecomputedRot>]>,
    fwd_cell: Option<&'a OnceLock<ForwardReachability>>,
    keep: Option<&'a [bool]>,
    truncation: &'a SpdTruncation,
    initial_state: &'a PauliInitialState,
    term_ceiling: usize,
    max_l1_discard: f64,
}

fn propagate_pauli_path<const CERTIFIED: bool, K: SpdKey>(
    ctx: &PauliPathCtx<'_>,
    mut sum: WeightedPauliSum<K>,
) -> Option<PauliPathResult> {
    let mut peak_terms = sum.terms.len();
    let mut discard = SpdDiscardStats::default();

    for (t, op) in ctx.ops.iter().enumerate().rev() {
        if ctx.keep.is_some_and(|k| !k[t]) {
            continue;
        }
        match op {
            PathOp::Gate(gate, targets) => match ctx.rotations {
                Some(rots) => {
                    apply_precomputed_backward(&mut sum, rots[t].as_ref(), gate, targets);
                }
                None => sum.apply_backward(gate, targets),
            },
            PathOp::Channel(action, qubits) => sum.apply_backward_channel(action, qubits),
        }
        ctx.truncation.enforce(&mut sum, &mut discard);
        if sum.terms.len() > ctx.term_ceiling
            || (CERTIFIED && discard.total_discarded > ctx.max_l1_discard)
        {
            return None;
        }
        if sum.terms.len() > peak_terms {
            peak_terms = sum.terms.len();
            if peak_terms >= ASTAR_TRIGGER_TERMS && t > 0 {
                if !finish_pauli_path_with_astar::<CERTIFIED, K>(
                    ctx,
                    &mut sum,
                    t,
                    &mut discard,
                    &mut peak_terms,
                ) {
                    return None;
                }
                break;
            }
        }
    }

    ctx.truncation.final_sweep(&mut sum, &mut discard);
    if CERTIFIED && discard.total_discarded > ctx.max_l1_discard {
        return None;
    }

    Some(PauliPathResult {
        mean: sum.eval_initial_state(ctx.initial_state),
        peak_terms,
        total_discarded: discard.total_discarded,
    })
}

#[cold]
#[inline(never)]
fn finish_pauli_path_with_astar<const CERTIFIED: bool, K: SpdKey>(
    ctx: &PauliPathCtx<'_>,
    sum: &mut WeightedPauliSum<K>,
    limit: usize,
    discard: &mut SpdDiscardStats,
    peak_terms: &mut usize,
) -> bool {
    let owned_reach;
    let reach = match ctx.fwd_cell {
        Some(cell) => cell.get_or_init(|| {
            ForwardReachability::from_path_ops(ctx.num_qubits, ctx.ops, ctx.ops.len())
        }),
        None => {
            owned_reach = ForwardReachability::from_path_ops_with_state(
                ctx.num_qubits,
                ctx.ops,
                limit,
                ctx.initial_state,
            );
            &owned_reach
        }
    };
    let plan = reach.plan_for_path_ops(ctx.ops, limit, &sum.terms);
    let init_filter = plan.filter(limit);
    if init_filter.is_active() {
        sum.terms
            .retain(|(pauli, _)| init_filter.is_alive(pauli, &reach.basis));
    }
    for (t, op) in ctx.ops[..limit].iter().enumerate().rev() {
        if sum.terms.is_empty() {
            break;
        }
        if ctx.keep.is_some_and(|k| !k[t]) || plan.skip_op[t] {
            continue;
        }
        let filter = plan.filter(t);
        match op {
            PathOp::Gate(gate, targets) => match ctx.rotations {
                Some(rots) => apply_precomputed_backward_filtered(
                    sum,
                    rots[t].as_ref(),
                    gate,
                    targets,
                    filter,
                    &reach.basis,
                ),
                None => sum.apply_backward_filtered(gate, targets, filter, &reach.basis),
            },
            PathOp::Channel(action, qubits) => {
                sum.apply_backward_channel(action, qubits);
                if filter.is_active() {
                    sum.terms
                        .retain(|(pauli, _)| filter.is_alive(pauli, &reach.basis));
                }
            }
        }
        ctx.truncation.enforce(sum, discard);
        if sum.terms.len() > ctx.term_ceiling
            || (CERTIFIED && discard.total_discarded > ctx.max_l1_discard)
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
    let truncation = SpdTruncation::Budget { max_terms };
    truncation.validate()?;
    let prepared = PreparedPauliPath::new(circuit, noise, "PauliPath")?;
    let rots = (observables.len() > 1).then(|| prepared.rotations());
    let term_ceiling = max_terms
        .saturating_mul(4)
        .max(SPD_MAX_TERMS_CEILING.min(65_536));
    let n = prepared.num_qubits;

    let eval_one = |obs: &Vec<PauliTerm>| -> Result<Option<(f64, f64)>> {
        let pv = pauli_vec_hermitian_from_terms(n, obs)?;
        let keep = inverse_light_cone_path_ops(n, &prepared.ops, obs);
        let res = with_spd_key!(n, K => {
            let mut sum = WeightedPauliSum::<K>::new();
            sum.insert(K::from_words(&pv.x, &pv.z), 1.0);
            propagate_pauli_path::<true, K>(
                &PauliPathCtx {
                    num_qubits: n,
                    ops: &prepared.ops,
                    rotations: rots,
                    fwd_cell: Some(&prepared.fwd),
                    keep: Some(&keep),
                    truncation: &truncation,
                    initial_state: &PauliInitialState::Zero,
                    term_ceiling,
                    max_l1_discard,
                },
                sum,
            )
        });
        Ok(res.map(|r| (r.mean, r.total_discarded)))
    };

    #[cfg(feature = "parallel")]
    let per_obs: Result<Vec<Option<(f64, f64)>>> = if observables.len() > 1 {
        let cancelled = AtomicBool::new(false);
        observables
            .par_iter()
            .map(|obs| {
                if cancelled.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let out = eval_one(obs)?;
                if out.is_none() {
                    cancelled.store(true, Ordering::Relaxed);
                }
                Ok(out)
            })
            .collect()
    } else {
        observables.iter().map(eval_one).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let per_obs: Result<Vec<Option<(f64, f64)>>> = {
        let mut out = Vec::with_capacity(observables.len());
        for obs in observables {
            let r = eval_one(obs)?;
            let failed = r.is_none();
            out.push(r);
            if failed {
                break;
            }
        }
        Ok(out)
    };

    let per_obs = per_obs?;
    let mut values = Vec::with_capacity(observables.len());
    let mut max_discarded = 0.0f64;
    for entry in per_obs {
        let Some((mean, disc)) = entry else {
            return Ok(None);
        };
        max_discarded = max_discarded.max(disc);
        values.push(mean);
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
    let truncation = SpdTruncation::Budget { max_terms };
    truncation.validate()?;
    let prepared = PreparedPauliPath::new(circuit, noise, "PauliPath")?;
    let term_ceiling = max_terms
        .saturating_mul(4)
        .max(SPD_MAX_TERMS_CEILING.min(65_536));
    let n = prepared.num_qubits;
    let res = with_spd_key!(n, K => propagate_pauli_path::<true, K>(
        &PauliPathCtx {
            num_qubits: n,
            ops: &prepared.ops,
            rotations: None,
            fwd_cell: Some(&prepared.fwd),
            keep: None,
            truncation: &truncation,
            initial_state: &PauliInitialState::Zero,
            term_ceiling,
            max_l1_discard,
        },
        weighted_sum::<K>(n, terms)?,
    ));
    Ok(res)
}
