//! Deterministic sparse Pauli dynamics (SPD): the full weighted Pauli sum carried
//! backward in the real Hermitian Pauli basis, with optional truncation and a light-cone
//! variant.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use std::borrow::Cow;
use std::sync::OnceLock;

use super::astar::{ASTAR_TRIGGER_TERMS, BasisMasks, ForwardReachability, StepFilter};
#[cfg(feature = "parallel")]
pub(super) use super::sum::PAR_TERMS_THRESHOLD;
pub(super) use super::sum::{
    ActiveFilter, BranchFilter, InlinePauli, NoFilter, SpdDiscardStats, SpdKey, WeightedPauliSum,
    pauli_rotation_words, with_spd_key,
};
use super::{
    PauliInitialState, PauliTerm, SPD_MAX_TERMS_CEILING, check_spd_term_ceiling, is_spd_native,
    pauli_vec_hermitian_from_terms, snapped_sin_cos, spd_term_ceiling_error, validate_and_lower,
    z_rotation_angle, zz_rotation_angle,
};
use crate::circuit::{Circuit, Instruction, SmallVec};
use crate::engines::compiled::flip_bit;
use crate::error::{PrismError, Result};
use crate::gates::Gate;

/// Result of running SPD on a joint Pauli observable.
#[derive(Debug, Clone)]
pub struct SpdObservableResult {
    /// `?P?`; exact when nothing was truncated.
    pub mean: f64,
    pub t_count: usize,
    /// Peak size of the weighted Pauli sum during propagation.
    pub peak_terms: usize,
    /// Total coefficient magnitude discarded by truncation (0 for exact runs).
    pub total_discarded: f64,
}

/// Per-qubit `⟨Z_q⟩` values from a deterministic sparse Pauli dynamics run.
pub struct SpdResult {
    /// `⟨Z_q⟩` per qubit; exact when nothing was truncated.
    pub expectations: Vec<f64>,
    /// Branching gates in the circuit: `T`, `Tdg`, `Rz`, `P`, `Rzz`, `Rx`, `Ry`
    /// and `PauliRot`.
    pub t_count: usize,
    /// Peak size of the weighted Pauli sum across all per-qubit runs, not the
    /// truncation budget passed in.
    pub max_terms: usize,
    /// Total coefficient magnitude discarded by truncation (0 for exact runs).
    pub total_discarded: f64,
}

/// Truncation policy for deterministic sparse Pauli dynamics.
///
/// Both arms report the discarded coefficient magnitude on the result, and
/// that sum bounds the error by `|error| <= sum |discarded|`. Neither is a
/// fidelity bound.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpdTruncation {
    /// Drop terms below `epsilon` whenever the weighted sum exceeds
    /// `max_terms`; `max_terms == 0` disables mid-run pruning. An `epsilon`
    /// too small to hold the growth reaches the internal term ceiling and
    /// errors there rather than returning an over-truncated value.
    Threshold { epsilon: f64, max_terms: usize },
    /// Hold the sum at `max_terms` by dropping the smallest-magnitude surplus
    /// terms, exactly enough to return to the budget. No threshold to guess,
    /// and growth the budget already caps cannot reach the ceiling.
    Budget { max_terms: usize },
}

impl SpdTruncation {
    /// Whether the policy can drop a term. A threshold at or below zero cannot,
    /// since no coefficient magnitude falls under it.
    pub(crate) fn can_discard(&self) -> bool {
        match *self {
            SpdTruncation::Threshold { epsilon, .. } => epsilon > 0.0,
            SpdTruncation::Budget { .. } => true,
        }
    }

    /// Reject a budget that would drop every term or outrun the internal
    /// ceiling. Called by every entry point, so a policy built by hand cannot
    /// reach the propagation loop unchecked.
    pub(crate) fn validate(&self) -> Result<()> {
        if let SpdTruncation::Budget { max_terms } = *self
            && (max_terms == 0 || max_terms > SPD_MAX_TERMS_CEILING)
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "budgeted SPD needs a term budget between 1 and {SPD_MAX_TERMS_CEILING}"
                ),
            });
        }
        Ok(())
    }

    /// Mid-run enforcement after one instruction. Discarded mass accumulates
    /// into `discard` only when a drop fires, so the exact path keeps no
    /// unconditional float add in the per-instruction loop.
    #[inline(always)]
    pub(super) fn enforce<K: SpdKey>(
        &self,
        sum: &mut WeightedPauliSum<K>,
        discard: &mut SpdDiscardStats,
    ) {
        match *self {
            SpdTruncation::Threshold { epsilon, max_terms } => {
                if max_terms > 0 && sum.terms.len() > max_terms {
                    sum.truncate(epsilon, discard);
                }
            }
            SpdTruncation::Budget { max_terms } => {
                if sum.terms.len() > max_terms {
                    sum.truncate_to_budget(max_terms, discard);
                }
            }
        }
    }

    /// Terminal sweep after the backward pass.
    #[inline(always)]
    pub(super) fn final_sweep<K: SpdKey>(
        &self,
        sum: &mut WeightedPauliSum<K>,
        discard: &mut SpdDiscardStats,
    ) {
        if let SpdTruncation::Threshold { epsilon, .. } = *self
            && epsilon > 0.0
        {
            sum.truncate(epsilon, discard);
        }
    }
}

/// Deterministic SPD on a joint Pauli observable.
///
/// Starts with the single weighted term `(observable, 1.0)`, backward-
/// propagates through every gate, splits each term anticommuting with the
/// Pauli string of an `Rz`, `Rzz`, `Rx`, `Ry` or `PauliRot` into `cos(theta)`
/// and `sin(theta)` branches, and truncates terms whose
/// magnitude falls below `epsilon` whenever the sum exceeds `max_terms`.
/// Returns `⟨0^n| U† P U |0^n⟩` as the sum of remaining diagonal-term
/// coefficients.
///
/// # Truncation
///
/// Every rotation with a non-Clifford angle branches, so a variational circuit
/// branches on each of its rotations rather than only on its `T` gates, and the
/// term count is bounded by `2^(in-support rotations)`. With `max_terms == 0`
/// the run is exact and errors once the sum passes an internal ceiling. With
/// `max_terms > 0`, sub-`epsilon` terms are dropped whenever the sum exceeds
/// the budget and `total_discarded` bounds the resulting error, per the
/// composable 1-norm bound `|error| ≤ Σ |discarded|` (each dropped term's
/// exact continuation is unitary conjugation of a unit-norm operator, so its
/// terminal contribution is at most its magnitude). An `epsilon` too small to
/// prune the growth still reaches the ceiling and errors there: the run never
/// returns a silently over-truncated value. See [`run_spd_observable_budgeted`]
/// for the policy with no threshold to guess.
pub fn run_spd_observable(
    circuit: &Circuit,
    observable: &[PauliTerm],
    epsilon: f64,
    max_terms: usize,
) -> Result<SpdObservableResult> {
    run_spd_observable_with(
        circuit,
        observable,
        &SpdTruncation::Threshold { epsilon, max_terms },
    )
}

/// Deterministic SPD on a joint Pauli observable under a fixed term budget.
///
/// Same backward propagation as [`run_spd_observable`], but whenever the sum
/// exceeds `max_terms` the smallest-magnitude surplus terms are dropped,
/// exactly enough to return to the budget. No threshold needs guessing, the
/// run cannot die at the term ceiling on account of growth the budget already
/// caps, and `total_discarded` is the realized 1-norm error bound for the
/// term count held. `max_terms` must be at least 1.
pub fn run_spd_observable_budgeted(
    circuit: &Circuit,
    observable: &[PauliTerm],
    max_terms: usize,
) -> Result<SpdObservableResult> {
    run_spd_observable_with(circuit, observable, &SpdTruncation::Budget { max_terms })
}

pub(crate) fn run_spd_observable_with(
    circuit: &Circuit,
    observable: &[PauliTerm],
    truncation: &SpdTruncation,
) -> Result<SpdObservableResult> {
    run_spd_weighted_observable_with(circuit, &[(1.0, observable)], truncation)
}

/// Seed a sum with `Σ weight · observable`, merging terms that share a Pauli
/// string.
pub(super) fn weighted_sum<K: SpdKey>(
    num_qubits: usize,
    terms: &[(f64, &[PauliTerm])],
) -> Result<WeightedPauliSum<K>> {
    let mut sum = WeightedPauliSum::new();
    for &(weight, observable) in terms {
        let pauli = pauli_vec_hermitian_from_terms(num_qubits, observable)?;
        sum.insert(K::from_words(&pauli.x, &pauli.z), weight);
    }
    if sum.terms.len() > 1 {
        sum.coalesce();
    }
    Ok(sum)
}

/// Deterministic SPD on a joint Pauli observable starting from an arbitrary product state.
pub fn run_spd_observable_from_state(
    circuit: &Circuit,
    observable: &[PauliTerm],
    initial_state: &PauliInitialState,
    truncation: &SpdTruncation,
) -> Result<SpdObservableResult> {
    truncation.validate()?;
    initial_state.validate(circuit.num_qubits)?;
    PreparedSpd::new(circuit, "SPD observable")?.eval_observable_from_state(
        observable,
        initial_state,
        truncation,
    )
}

/// Deterministic SPD on multiple joint Pauli observables, hoisting circuit lowering,
/// rotation trig precomputation, and forward reachability once across the batch.
pub(crate) fn run_spd_observables_with(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    truncation: &SpdTruncation,
) -> Result<Vec<SpdObservableResult>> {
    truncation.validate()?;
    PreparedSpd::new(circuit, "SPD observable")?.eval_observables(observables, truncation)
}

/// `⟨Σ weight · P⟩` by one backward propagation of the whole weighted sum.
///
/// Truncation applies to the merged sum: a term budget caps the whole sum,
/// `epsilon` compares weighted coefficients, and `total_discarded` bounds the
/// error on the weighted value. A merged sum that outgrows the term ceiling
/// falls back to one propagation per term, so an exact run fails only where a
/// single term would.
pub(crate) fn run_spd_weighted_observable_with(
    circuit: &Circuit,
    terms: &[(f64, &[PauliTerm])],
    truncation: &SpdTruncation,
) -> Result<SpdObservableResult> {
    truncation.validate()?;
    let prepared = PreparedSpd::new(circuit, "SPD observable")?;
    let lowered = prepared.circuit.as_ref();
    let n = lowered.num_qubits;
    let t_count = prepared.t_count;

    let merged_res = with_spd_key!(n, K => {
        let sum = weighted_sum::<K>(n, terms)?;
        Ok::<_, PrismError>(propagate_spd(
            lowered,
            &prepared.rotations,
            &prepared.fwd,
            sum,
            truncation,
        ))
    })?;
    if let Some(result) = merged_res {
        return Ok(SpdObservableResult { t_count, ..result });
    }
    if terms.len() < 2 {
        return Err(spd_term_ceiling_error("SPD"));
    }

    #[cfg(feature = "parallel")]
    let per_term: Result<Vec<SpdObservableResult>> = terms
        .par_iter()
        .map(|&(_, observable)| prepared.eval_observable(observable, truncation))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let per_term: Result<Vec<SpdObservableResult>> = terms
        .iter()
        .map(|&(_, observable)| prepared.eval_observable(observable, truncation))
        .collect();
    let per_term = per_term?;

    let mut folded = SpdObservableResult {
        mean: 0.0,
        t_count,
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

/// Backward-propagate `sum` through a lowered circuit, or `None` once it
/// outgrows the term ceiling. The caller fills `t_count`.
fn propagate_spd<K: SpdKey>(
    circuit: &Circuit,
    rotations: &[Option<PrecomputedRot>],
    fwd_cell: &OnceLock<ForwardReachability>,
    mut sum: WeightedPauliSum<K>,
    truncation: &SpdTruncation,
) -> Option<SpdObservableResult> {
    let mut peak_terms = sum.terms.len();
    let mut discard = SpdDiscardStats::default();

    for (t, (inst, rot)) in circuit.instructions.iter().zip(rotations).enumerate().rev() {
        if let Instruction::Gate { gate, targets } = inst {
            apply_precomputed_backward(&mut sum, rot.as_ref(), gate, targets);
        }
        truncation.enforce(&mut sum, &mut discard);
        if sum.terms.len() > SPD_MAX_TERMS_CEILING {
            return None;
        }
        if sum.terms.len() > peak_terms {
            peak_terms = sum.terms.len();
            if peak_terms >= ASTAR_TRIGGER_TERMS && t > 0 {
                if !finish_propagate_spd_with_astar(
                    circuit,
                    rotations,
                    fwd_cell,
                    &mut sum,
                    t,
                    truncation,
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

    Some(SpdObservableResult {
        mean: sum.diagonal_expectation(),
        t_count: 0,
        peak_terms,
        total_discarded: discard.total_discarded,
    })
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finish_propagate_spd_with_astar<K: SpdKey>(
    circuit: &Circuit,
    rotations: &[Option<PrecomputedRot>],
    fwd_cell: &OnceLock<ForwardReachability>,
    sum: &mut WeightedPauliSum<K>,
    limit: usize,
    truncation: &SpdTruncation,
    discard: &mut SpdDiscardStats,
    peak_terms: &mut usize,
) -> bool {
    let reach = fwd_cell
        .get_or_init(|| ForwardReachability::from_circuit(circuit, circuit.instructions.len()));
    let plan = reach.plan_for_circuit(circuit, limit, None, &sum.terms);
    let init_filter = plan.filter(limit);
    if init_filter.is_active() {
        sum.terms
            .retain(|(pauli, _)| init_filter.is_alive(pauli, &reach.basis));
    }
    for (t, inst) in circuit.instructions[..limit].iter().enumerate().rev() {
        if sum.terms.is_empty() {
            break;
        }
        if plan.skip_op[t] {
            continue;
        }
        if let Instruction::Gate { gate, targets } = inst {
            apply_precomputed_backward_filtered(
                sum,
                rotations[t].as_ref(),
                gate,
                targets,
                plan.filter(t),
                &reach.basis,
            );
        }
        truncation.enforce(sum, discard);
        if sum.terms.len() > SPD_MAX_TERMS_CEILING {
            return false;
        }
        if sum.terms.len() > *peak_terms {
            *peak_terms = sum.terms.len();
        }
    }
    true
}

/// Compute `⟨Z_q⟩` for every qubit of a unitary circuit of Clifford gates and
/// Pauli rotations, via deterministic sparse Pauli dynamics.
///
/// Each qubit's `Z_q` propagates backward as a weighted Pauli sum; every
/// rotation with a non-Clifford angle doubles the in-support terms. When the
/// sum exceeds `max_terms`, terms with coefficient magnitude below `epsilon`
/// are dropped. `max_terms == 0` disables truncation: exact, but the sum must
/// stay under a hard term ceiling. See [`run_spd_observable`] for a single
/// joint observable and for the truncation contract.
pub fn run_spd(circuit: &Circuit, epsilon: f64, max_terms: usize) -> Result<SpdResult> {
    run_spd_with(circuit, &SpdTruncation::Threshold { epsilon, max_terms })
}

/// [`run_spd`] under any truncation policy, including the budget one that has
/// no threshold to guess.
pub fn run_spd_with(circuit: &Circuit, truncation: &SpdTruncation) -> Result<SpdResult> {
    truncation.validate()?;
    Ok(run_spd_bounded(circuit, truncation, None)?
        .0
        .expect("an unbounded run always completes"))
}

/// Exact [`run_spd`] that gives up with `Ok(None)` once the term count summed
/// over every instruction of every pass exceeds `work_budget`, or the sum
/// outgrows the term ceiling, so the caller can take another exact route.
///
/// Exact reachability pruning can drop dead branches near the circuit prefix, so
/// the early abort lower bound multiplies the current term count only by the
/// unskipped steps strictly above the highest active pruning filter in the
/// current pass. It returns `None` for exactly the circuits whose total work
/// would overrun the budget if run to the end.
pub(crate) fn run_spd_exact_within(
    circuit: &Circuit,
    work_budget: usize,
) -> Result<Option<SpdResult>> {
    Ok(run_spd_bounded(circuit, &EXACT, Some(work_budget))?.0)
}

pub(super) const EXACT: SpdTruncation = SpdTruncation::Threshold {
    epsilon: 0.0,
    max_terms: 0,
};

/// A `work_budget` requires [`EXACT`] truncation. Also returns the term steps
/// run, counted only under a budget.
pub(super) fn run_spd_bounded(
    circuit: &Circuit,
    truncation: &SpdTruncation,
    work_budget: Option<usize>,
) -> Result<(Option<SpdResult>, usize)> {
    let lowered = validate_and_lower(circuit, "SPD", is_spd_native)?;
    let circuit = lowered.as_ref();
    with_spd_key!(circuit.num_qubits, K => run_spd_lowered::<K>(circuit, truncation, work_budget))
}

pub(super) struct PrecomputedStringRot {
    x: SmallVec<[u64; 2]>,
    z: SmallVec<[u64; 2]>,
    num_y: u32,
    sin: f64,
    cos: f64,
}

pub(super) enum PrecomputedRot {
    Single { sin: f64, cos: f64 },
    Pair { sin: f64, cos: f64 },
    X { sin: f64, cos: f64 },
    Y { sin: f64, cos: f64 },
    String(Box<PrecomputedStringRot>),
}

pub(super) fn precompute_gate_rotation(
    gate: &Gate,
    targets: &[usize],
    num_words: usize,
) -> Option<PrecomputedRot> {
    if let Some(theta) = z_rotation_angle(gate) {
        let (sin, cos) = snapped_sin_cos(theta);
        Some(PrecomputedRot::Single { sin, cos })
    } else if let Some(theta) = zz_rotation_angle(gate) {
        let (sin, cos) = snapped_sin_cos(theta);
        Some(PrecomputedRot::Pair { sin, cos })
    } else {
        match gate {
            Gate::Rx(theta) => {
                let (sin, cos) = snapped_sin_cos(*theta);
                Some(PrecomputedRot::X { sin, cos })
            }
            Gate::Ry(theta) => {
                let (sin, cos) = snapped_sin_cos(*theta);
                Some(PrecomputedRot::Y { sin, cos })
            }
            Gate::PauliRot(data) => {
                let (x, z, num_y) = pauli_rotation_words(num_words, targets, data.axes());
                let (sin, cos) = snapped_sin_cos(data.theta());
                Some(PrecomputedRot::String(Box::new(PrecomputedStringRot {
                    x,
                    z,
                    num_y,
                    sin,
                    cos,
                })))
            }
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => None,
        }
    }
}

fn precompute_rotations(circuit: &Circuit) -> (Vec<Option<PrecomputedRot>>, usize) {
    let num_words = circuit.num_qubits.div_ceil(64).max(1);
    let mut t_count = 0usize;
    let rotations = circuit
        .instructions
        .iter()
        .map(|inst| {
            let Instruction::Gate { gate, targets } = inst else {
                return None;
            };
            let rot = precompute_gate_rotation(gate, targets, num_words);
            if rot.is_some() {
                t_count += 1;
            }
            rot
        })
        .collect();
    (rotations, t_count)
}

#[inline(always)]
fn apply_precomputed_backward_with<K: SpdKey, F: BranchFilter>(
    sum: &mut WeightedPauliSum<K>,
    rot: Option<&PrecomputedRot>,
    gate: &Gate,
    targets: &[usize],
    filter: F,
) {
    match rot {
        Some(PrecomputedRot::Single { sin, cos }) => {
            sum.branch_z_rotation(targets[0], *sin, *cos, filter);
        }
        Some(PrecomputedRot::Pair { sin, cos }) => {
            sum.branch_zz_rotation(targets[0], targets[1], *sin, *cos, filter);
        }
        Some(PrecomputedRot::X { sin, cos }) => {
            sum.branch_x_rotation(targets[0], *sin, *cos, filter);
        }
        Some(PrecomputedRot::Y { sin, cos }) => {
            sum.branch_y_rotation(targets[0], *sin, *cos, filter);
        }
        Some(PrecomputedRot::String(rot)) => {
            sum.branch_pauli_rotation(&rot.x, &rot.z, rot.num_y, rot.sin, rot.cos, filter);
        }
        None => {
            sum.conjugate_all_backward_phased(gate, targets);
            if F::ACTIVE {
                sum.terms.retain(|(p, _)| filter.is_alive(p));
            }
        }
    }
}

#[inline(always)]
pub(super) fn apply_precomputed_backward<K: SpdKey>(
    sum: &mut WeightedPauliSum<K>,
    rot: Option<&PrecomputedRot>,
    gate: &Gate,
    targets: &[usize],
) {
    apply_precomputed_backward_with(sum, rot, gate, targets, NoFilter);
}

pub(super) fn apply_precomputed_backward_filtered<K: SpdKey>(
    sum: &mut WeightedPauliSum<K>,
    rot: Option<&PrecomputedRot>,
    gate: &Gate,
    targets: &[usize],
    filter: StepFilter<'_>,
    basis: &BasisMasks,
) {
    if !filter.is_active() {
        apply_precomputed_backward_with(sum, rot, gate, targets, NoFilter);
    } else {
        apply_precomputed_backward_with(sum, rot, gate, targets, ActiveFilter { filter, basis });
    }
}

/// Circuit lowered once with precomputed rotation trig and shared forward reachability for
/// repeated SPD observable queries.
pub(crate) struct PreparedSpd<'c> {
    circuit: Cow<'c, Circuit>,
    t_count: usize,
    rotations: Vec<Option<PrecomputedRot>>,
    fwd: OnceLock<ForwardReachability>,
}

impl<'c> PreparedSpd<'c> {
    pub(crate) fn new(circuit: &'c Circuit, backend: &'static str) -> Result<Self> {
        let lowered = validate_and_lower(circuit, backend, is_spd_native)?;
        let (rotations, t_count) = precompute_rotations(lowered.as_ref());
        Ok(Self {
            circuit: lowered,
            t_count,
            rotations,
            fwd: OnceLock::new(),
        })
    }

    pub(crate) fn eval_light_cone(
        &self,
        observable: &[PauliTerm],
        epsilon: f64,
        max_terms: usize,
    ) -> Result<SpdObservableResult> {
        self.eval_observable(observable, &SpdTruncation::Threshold { epsilon, max_terms })
    }

    pub(crate) fn eval_observable(
        &self,
        observable: &[PauliTerm],
        truncation: &SpdTruncation,
    ) -> Result<SpdObservableResult> {
        self.eval_observable_from_state(observable, &PauliInitialState::Zero, truncation)
    }

    pub(crate) fn eval_observable_from_state(
        &self,
        observable: &[PauliTerm],
        initial_state: &PauliInitialState,
        truncation: &SpdTruncation,
    ) -> Result<SpdObservableResult> {
        truncation.validate()?;
        let circuit = self.circuit.as_ref();
        let n = circuit.num_qubits;
        initial_state.validate(n)?;
        let obs = pauli_vec_hermitian_from_terms(n, observable)?;
        let keep = inverse_light_cone(circuit, observable);
        let fwd_cell = match initial_state {
            PauliInitialState::Zero | PauliInitialState::ComputationalBasis(_) => Some(&self.fwd),
            PauliInitialState::ProductBloch(_) => None,
        };
        with_spd_key!(n, K => propagate_light_cone(
            &LightConeCtx {
                circuit,
                rotations: &self.rotations,
                fwd_cell,
                keep: &keep,
                truncation,
                initial_state,
                t_count: self.t_count,
            },
            K::from_words(&obs.x, &obs.z),
        ))
    }

    pub(crate) fn eval_observables(
        &self,
        observables: &[Vec<PauliTerm>],
        truncation: &SpdTruncation,
    ) -> Result<Vec<SpdObservableResult>> {
        truncation.validate()?;
        #[cfg(feature = "parallel")]
        if observables.len() > 1 {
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

fn run_spd_lowered<K: SpdKey>(
    circuit: &Circuit,
    truncation: &SpdTruncation,
    work_budget: Option<usize>,
) -> Result<(Option<SpdResult>, usize)> {
    let n = circuit.num_qubits;
    let num_words = n.div_ceil(64);
    let (rotations, t_count) = precompute_rotations(circuit);

    #[cfg(feature = "parallel")]
    if work_budget.is_none() && n > 1 {
        let fwd_cell: OnceLock<ForwardReachability> = OnceLock::new();
        let per_qubit: Result<Vec<(f64, usize, f64)>> = (0..n)
            .into_par_iter()
            .map(|q| {
                let keep = inverse_light_cone(circuit, &[PauliTerm::z(q)]);
                let mut z_q = K::from_words(&vec![0u64; num_words], &vec![0u64; num_words]);
                flip_bit(z_q.words_mut().1, q);
                let res = propagate_light_cone(
                    &LightConeCtx {
                        circuit,
                        rotations: &rotations,
                        fwd_cell: Some(&fwd_cell),
                        keep: &keep,
                        truncation,
                        initial_state: &PauliInitialState::Zero,
                        t_count,
                    },
                    z_q,
                )?;
                Ok((res.mean, res.peak_terms, res.total_discarded))
            })
            .collect();
        let per_qubit = per_qubit?;
        let mut expectations = Vec::with_capacity(n);
        let mut peak_terms = 0usize;
        let mut total_discarded = 0.0;
        for (mean, peak, disc) in per_qubit {
            expectations.push(mean);
            peak_terms = peak_terms.max(peak);
            total_discarded += disc;
        }
        return Ok((
            Some(SpdResult {
                expectations,
                t_count,
                max_terms: peak_terms,
                total_discarded,
            }),
            0,
        ));
    }

    let zeros = vec![0u64; num_words];
    let identity = K::from_words(&zeros, &zeros);
    let mut expectations = Vec::with_capacity(n);
    let mut peak_terms = 0usize;
    let mut discard = SpdDiscardStats::default();
    let mut work = 0usize;
    let mut fwd: Option<Box<ForwardReachability>> = None;

    let mut sum = WeightedPauliSum::new();
    for q in 0..n {
        sum.terms.clear();
        let mut z_q = identity.clone();
        flip_bit(z_q.words_mut().1, q);
        sum.insert(z_q, 1.0);
        let mut pass_peak = 0usize;

        for (idx, (inst, rot)) in circuit
            .instructions
            .iter()
            .zip(&rotations)
            .enumerate()
            .rev()
        {
            if let Instruction::Gate { gate, targets } = inst {
                apply_precomputed_backward(&mut sum, rot.as_ref(), gate, targets);
            }

            truncation.enforce(&mut sum, &mut discard);
            let len = sum.terms.len();
            if let Some(budget) = work_budget {
                work += len;
                if work > budget || len > SPD_MAX_TERMS_CEILING {
                    return Ok((None, work));
                }
            } else {
                check_spd_term_ceiling(len, "SPD")?;
            }

            if len > pass_peak {
                pass_peak = len;
                if len >= ASTAR_TRIGGER_TERMS && idx > 0 {
                    if !finish_spd_pass_with_astar(
                        &SpdAstarCtx {
                            circuit,
                            rotations: &rotations,
                            truncation,
                            work_budget,
                        },
                        &mut fwd,
                        &mut sum,
                        idx,
                        &mut SpdAstarState {
                            discard: &mut discard,
                            work: &mut work,
                            peak_terms: &mut pass_peak,
                        },
                    )? {
                        return Ok((None, work));
                    }
                    break;
                }
            }
        }

        if pass_peak > peak_terms {
            peak_terms = pass_peak;
        }

        truncation.final_sweep(&mut sum, &mut discard);

        expectations.push(sum.diagonal_expectation());
    }

    Ok((
        Some(SpdResult {
            expectations,
            t_count,
            max_terms: peak_terms,
            total_discarded: discard.total_discarded,
        }),
        work,
    ))
}

struct SpdAstarCtx<'a> {
    circuit: &'a Circuit,
    rotations: &'a [Option<PrecomputedRot>],
    truncation: &'a SpdTruncation,
    work_budget: Option<usize>,
}

struct SpdAstarState<'a> {
    discard: &'a mut SpdDiscardStats,
    work: &'a mut usize,
    peak_terms: &'a mut usize,
}

struct LightConeCtx<'a> {
    circuit: &'a Circuit,
    rotations: &'a [Option<PrecomputedRot>],
    fwd_cell: Option<&'a OnceLock<ForwardReachability>>,
    keep: &'a [bool],
    truncation: &'a SpdTruncation,
    initial_state: &'a PauliInitialState,
    t_count: usize,
}

#[cold]
#[inline(never)]
fn finish_spd_pass_with_astar<K: SpdKey>(
    ctx: &SpdAstarCtx<'_>,
    fwd: &mut Option<Box<ForwardReachability>>,
    sum: &mut WeightedPauliSum<K>,
    limit: usize,
    state: &mut SpdAstarState<'_>,
) -> Result<bool> {
    let SpdAstarCtx {
        circuit,
        rotations,
        truncation,
        work_budget,
    } = *ctx;
    let discard = &mut *state.discard;
    let work = &mut *state.work;
    let peak_terms = &mut *state.peak_terms;
    let reach = fwd.get_or_insert_with(|| {
        Box::new(ForwardReachability::from_circuit(
            circuit,
            circuit.instructions.len(),
        ))
    });
    let plan = reach.plan_for_circuit(circuit, limit, None, &sum.terms);
    let init_filter = plan.filter(limit);
    if init_filter.is_active() {
        sum.terms
            .retain(|(pauli, _)| init_filter.is_alive(pauli, &reach.basis));
    }
    for (idx, inst) in circuit.instructions[..limit].iter().enumerate().rev() {
        if sum.terms.is_empty() {
            break;
        }
        if plan.skip_op[idx] {
            continue;
        }
        if let Instruction::Gate { gate, targets } = inst {
            apply_precomputed_backward_filtered(
                sum,
                rotations[idx].as_ref(),
                gate,
                targets,
                plan.filter(idx),
                &reach.basis,
            );
        }
        truncation.enforce(sum, discard);
        if let Some(budget) = work_budget {
            let terms = sum.terms.len();
            *work += terms;
            let floor = work.saturating_add(terms.saturating_mul(plan.guaranteed_ops_below(idx)));
            if floor > budget || terms > SPD_MAX_TERMS_CEILING {
                return Ok(false);
            }
        } else {
            check_spd_term_ceiling(sum.terms.len(), "SPD")?;
        }
        if sum.terms.len() > *peak_terms {
            *peak_terms = sum.terms.len();
        }
    }
    Ok(true)
}

/// Inverse light cone of a Pauli observable under a circuit, computed
/// conservatively by gate-graph reachability.
///
/// One flag per entry of `circuit.instructions`: whether its support meets the
/// cone-qubit set as the circuit is walked in reverse from the observable.
///
/// Dropping the unflagged gates is exact: the support of `P_k` lies inside the
/// cone set at depth `k`, and `U_k` acts as identity outside its targets, so
/// `U_k^dag P_k U_k = P_k`.
pub fn inverse_light_cone(circuit: &Circuit, observable: &[PauliTerm]) -> Vec<bool> {
    let n_inst = circuit.instructions.len();
    let mut keep = vec![false; n_inst];
    if observable.is_empty() {
        return keep;
    }
    let mut cone = vec![0u64; circuit.num_qubits.div_ceil(64)];
    for term in observable {
        if let Some(word) = cone.get_mut(term.qubit / 64) {
            *word |= 1u64 << (term.qubit % 64);
        }
    }

    for (idx, inst) in circuit.instructions.iter().enumerate().rev() {
        let targets: &[usize] = match inst {
            Instruction::Gate { targets, .. } => targets,
            _ => continue,
        };
        let touches = targets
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

/// SPD on a joint Pauli observable, restricted to the inverse light cone.
///
/// Identical in result to `run_spd_observable`, but skips gates whose support
/// is disjoint from the propagated observable's causal cone. For QEC syndrome
/// and detector observables with bounded spatial support, this turns the SPD
/// cliff from a function of the total branching-gate count into a function of
/// the in-cone count.
pub fn run_spd_observable_light_cone(
    circuit: &Circuit,
    observable: &[PauliTerm],
    epsilon: f64,
    max_terms: usize,
) -> Result<SpdObservableResult> {
    PreparedSpd::new(circuit, "light-cone SPD observable")?
        .eval_light_cone(observable, epsilon, max_terms)
}

fn propagate_light_cone<K: SpdKey>(
    ctx: &LightConeCtx<'_>,
    observable: K,
) -> Result<SpdObservableResult> {
    let LightConeCtx {
        circuit,
        rotations,
        keep,
        truncation,
        initial_state,
        t_count,
        ..
    } = *ctx;
    let mut sum = WeightedPauliSum::new();
    sum.insert(observable, 1.0);
    let mut peak_terms = sum.terms.len();
    let mut discard = SpdDiscardStats::default();

    for (idx, inst) in circuit.instructions.iter().enumerate().rev() {
        if !keep[idx] {
            continue;
        }
        if let Instruction::Gate { gate, targets } = inst {
            apply_precomputed_backward(&mut sum, rotations[idx].as_ref(), gate, targets);
        }
        truncation.enforce(&mut sum, &mut discard);
        check_spd_term_ceiling(sum.terms.len(), "SPD")?;
        if sum.terms.len() > peak_terms {
            peak_terms = sum.terms.len();
            if peak_terms >= ASTAR_TRIGGER_TERMS && idx > 0 {
                finish_light_cone_with_astar(ctx, &mut sum, idx, &mut discard, &mut peak_terms)?;
                break;
            }
        }
    }

    truncation.final_sweep(&mut sum, &mut discard);

    Ok(SpdObservableResult {
        mean: sum.eval_initial_state(initial_state),
        t_count,
        peak_terms,
        total_discarded: discard.total_discarded,
    })
}

#[cold]
#[inline(never)]
fn finish_light_cone_with_astar<K: SpdKey>(
    ctx: &LightConeCtx<'_>,
    sum: &mut WeightedPauliSum<K>,
    limit: usize,
    discard: &mut SpdDiscardStats,
    peak_terms: &mut usize,
) -> Result<()> {
    let LightConeCtx {
        circuit,
        rotations,
        fwd_cell,
        keep,
        truncation,
        initial_state,
        ..
    } = *ctx;
    let owned_reach;
    let reach = match fwd_cell {
        Some(cell) => cell
            .get_or_init(|| ForwardReachability::from_circuit(circuit, circuit.instructions.len())),
        None => {
            owned_reach =
                ForwardReachability::from_circuit_with_state(circuit, limit, initial_state);
            &owned_reach
        }
    };
    let plan = reach.plan_for_circuit(circuit, limit, Some(keep), &sum.terms);
    let init_filter = plan.filter(limit);
    if init_filter.is_active() {
        sum.terms
            .retain(|(pauli, _)| init_filter.is_alive(pauli, &reach.basis));
    }
    for (idx, inst) in circuit.instructions[..limit].iter().enumerate().rev() {
        if sum.terms.is_empty() {
            break;
        }
        if !keep[idx] || plan.skip_op[idx] {
            continue;
        }
        if let Instruction::Gate { gate, targets } = inst {
            apply_precomputed_backward_filtered(
                sum,
                rotations[idx].as_ref(),
                gate,
                targets,
                plan.filter(idx),
                &reach.basis,
            );
        }
        truncation.enforce(sum, discard);
        check_spd_term_ceiling(sum.terms.len(), "SPD")?;
        if sum.terms.len() > *peak_terms {
            *peak_terms = sum.terms.len();
        }
    }
    Ok(())
}
