//! T-gate strategy dispatch for native QEC programs: [`run_qec_program_with_strategy`]
//! and the SPD, CAMPS, and tensor-network observable paths behind it.

use super::observable_reroute::{min_cone_z_representative, xor_z_support};
#[cfg(test)]
use super::{QecBasis, QecOptions, QecRecordRef};
use super::{QecObservableEstimate, QecOp, QecProgram, QecSampleResult, run_qec_program_reference};
use crate::backend::Backend;
use crate::backend::mps::MpsBackend;
use crate::circuit::{Circuit, SmallVec};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::{Limit, LimitKnob, LimitSource, ResolvedLimits};
use crate::sim::compiled::PackedShots;
use crate::sim::unified_pauli::{PauliTerm, PreparedSpd};

/// Strategy for running a QEC program that may contain T gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QecTStrategy {
    /// Exact light-cone SPD, then CAMPS, then an exact tensor-network scalar fallback.
    /// The fallback declines a contraction over the peak cap instead of slicing it,
    /// unless the slice budget is set through the environment or the process default.
    Auto,
    /// One state-vector simulation per shot. Correctness oracle.
    Reference,
    /// Clifford-augmented matrix product state Pauli expectation path.
    Camps,
    /// Sparse Pauli decomposition of the joint observable over its inverse light cone.
    Spd,
}

/// Caller-supplied stabilizer set for rerouting one observable on the
/// [`run_qec_program_spd_rerouted`] path.
#[derive(Debug, Clone)]
pub struct QecObservableReroute {
    pub observable: usize,
    /// Z-stabilizer supports (qubit lists carrying a Z factor). Each listed
    /// stabilizer must fix the evaluated state.
    pub stabilizers: Vec<Vec<usize>>,
}

impl QecTStrategy {
    /// Lowercase label used in benchmark group names.
    pub fn label(self) -> &'static str {
        match self {
            QecTStrategy::Auto => "auto",
            QecTStrategy::Reference => "reference",
            QecTStrategy::Camps => "camps",
            QecTStrategy::Spd => "spd",
        }
    }
}

/// Run a QEC program under the chosen T-gate strategy; `Reference` is
/// [`run_qec_program_reference`].
pub fn run_qec_program_with_strategy(
    program: &QecProgram,
    strategy: QecTStrategy,
) -> Result<QecSampleResult> {
    ResolvedLimits::process_default().validate()?;
    match strategy {
        QecTStrategy::Auto => run_qec_program_auto(program, &lower_pauli_observables(program)?),
        QecTStrategy::Reference => run_qec_program_reference(program),
        QecTStrategy::Spd => run_qec_program_spd(program),
        QecTStrategy::Camps => run_qec_program_camps(program),
    }
}

/// Run the Auto ladder, or [`run_qec_program_reference`] when the analytical lowering
/// refuses a program no wider than [`Limits::max_qec_reference_qubits`]. Any other
/// lowering error, and any error after lowering, is returned as is; a refusal past the
/// width, or a failed reference run, carries the refusal in its error.
///
/// [`Limits::max_qec_reference_qubits`]: crate::Limits::max_qec_reference_qubits
pub(super) fn run_qec_program_auto_or_reference(program: &QecProgram) -> Result<QecSampleResult> {
    ResolvedLimits::process_default().validate()?;
    match lower_pauli_observables(program) {
        Ok(lowered) => run_qec_program_auto(program, &lowered),
        Err(refusal) if is_lowering_refusal(&refusal) => {
            let width = ResolvedLimits::process_default().qec_reference_qubits;
            if program.num_qubits() > width.value {
                return Err(past_reference_width(refusal, program.num_qubits(), width));
            }
            run_qec_program_reference(program)
                .map_err(|reference_error| with_lowering_refusal(reference_error, &refusal))
        }
        Err(err) => Err(err),
    }
}

fn past_reference_width(mut refusal: PrismError, num_qubits: usize, width: Limit) -> PrismError {
    let knob = LimitKnob::QecReferenceQubits;
    let raise = match width.source {
        LimitSource::Detected | LimitSource::Env => {
            format!("`set_default_limits` or {}", knob.env_var())
        }
        LimitSource::ProcessDefault | LimitSource::Request => "`set_default_limits`".to_string(),
    };
    if let PrismError::IncompatibleBackend { reason, .. } = &mut refusal {
        reason.push_str(&format!(
            "; the program has {num_qubits} qubits, past {} ({}) for the reference fallback, \
             which {raise} raises",
            knob.name(),
            width.value
        ));
    }
    refusal
}

/// The analytical lowering reports a program shape it cannot express (noise, detectors,
/// `FEEDFORWARD`, reuse without reset, a gate on three or more qubits) as
/// `IncompatibleBackend`. Every other variant is a malformed program or a resource cap.
fn is_lowering_refusal(err: &PrismError) -> bool {
    matches!(err, PrismError::IncompatibleBackend { .. })
}

fn with_lowering_refusal(reference_error: PrismError, refusal: &PrismError) -> PrismError {
    let context = format!("the analytical ladder refused the program ({refusal})");
    match reference_error {
        PrismError::ResourceLimit(mut limit) => {
            limit.operation = format!(
                "{context}, and its reference fallback for {}",
                limit.operation
            );
            PrismError::ResourceLimit(limit)
        }
        other => PrismError::IncompatibleBackend {
            backend: "QEC EXP_VAL routing".to_string(),
            reason: format!("{context}, and its reference fallback failed: {other}"),
        },
    }
}

fn run_qec_program_auto(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
) -> Result<QecSampleResult> {
    run_qec_program_auto_with(program, lowered, spd_on_lowered_checked, camps_on_lowered)
}

fn run_qec_program_auto_with(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
    spd: impl FnOnce(&QecProgram, &LoweredPauliObservables) -> Result<(QecSampleResult, f64)>,
    camps: impl FnOnce(&QecProgram, &LoweredPauliObservables) -> Result<QecSampleResult>,
) -> Result<QecSampleResult> {
    match spd(program, lowered) {
        Ok((result, pi_variance))
            if analytical_result_has_no_truncation(&result)
                && pi_variance <= QEC_SPD_NEGLIGIBLE_VARIANCE =>
        {
            Ok(result)
        }
        Ok(_) => run_qec_program_auto_after_camps(
            program,
            lowered,
            camps,
            "light-cone SPD exceeded its exact truncation budget".to_string(),
        ),
        Err(spd_error) => run_qec_program_auto_after_camps(
            program,
            lowered,
            camps,
            format!("light-cone SPD failed ({spd_error})"),
        ),
    }
}

fn run_qec_program_auto_after_camps(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
    camps: impl FnOnce(&QecProgram, &LoweredPauliObservables) -> Result<QecSampleResult>,
    spd_context: String,
) -> Result<QecSampleResult> {
    match camps(program, lowered) {
        Ok(result) => Ok(result),
        Err(camps_error) => {
            let limits = tensor_network_fallback_limits(ResolvedLimits::process_default());
            tensor_network_on_lowered(program, lowered, &limits).map_err(|tn_error| {
                PrismError::IncompatibleBackend {
                    backend: "QEC auto T-strategy".to_string(),
                    reason: format!(
                        "{spd_context} and CAMPS fallback failed ({camps_error}); \
                         tensor-network scalar fallback failed: {tn_error}"
                    ),
                }
            })
        }
    }
}

/// Discarded-mass variance at or below this is treated as numerically exact.
/// SPD reports `variance = total_discarded²`, and a handful of legitimate
/// sub-`QEC_SPD_EPSILON` terms can leave a tiny nonzero residue that must not
/// force the costlier CAMPS / tensor-network fallback. A discarded amplitude of
/// `1e-6` (variance `1e-12`) is far below the statistical noise of any shot
/// count the QEC paths target.
const QEC_SPD_NEGLIGIBLE_VARIANCE: f64 = 1e-12;

fn analytical_result_has_no_truncation(result: &QecSampleResult) -> bool {
    let exact = |estimates: Option<&Vec<QecObservableEstimate>>| {
        estimates
            .map(|estimates| {
                estimates
                    .iter()
                    .all(|estimate| estimate.variance <= QEC_SPD_NEGLIGIBLE_VARIANCE)
            })
            .unwrap_or(true)
    };
    exact(result.observable_expectations.as_ref()) && exact(result.expectation_values.as_ref())
}

/// Default truncation tolerance for SPD on QEC programs.
const QEC_SPD_EPSILON: f64 = 1e-10;
/// Default term-count cap for SPD on QEC programs. Sub-percent error is
/// expected for `t ≤ 20`; larger T-counts may exceed this and report a
/// non-zero `total_discarded`.
const QEC_SPD_MAX_TERMS: usize = 16_384;

/// Lower a QEC program to a unitary circuit, the per-record qubit map, and the final
/// qubit aliases for the SPD and CAMPS paths.
///
/// Uses the deferred lowering, which handles reset (fresh qubit alias), `MPP` (scratch
/// qubit and CNOT chain), and basis-rotated measurements (`H` / `S†H` prefix), then strips
/// its trailing measurements so strategies evaluate `⟨0^n| U† P U |0^n⟩` on the unitary.
/// Rejects active noise (SPD and CAMPS have no hook to apply it) and detectors.
/// `EXP_VAL` terms must go through the returned aliases, since a reset moves a program
/// qubit to a fresh alias.
fn lower_qec_program_for_pauli_observable(
    program: &QecProgram,
) -> Result<(Circuit, Vec<usize>, Vec<usize>)> {
    super::validate_qec_exp_val_placement(program)?;
    for op in program.ops() {
        match op {
            QecOp::Noise { channel, .. } if channel.probability() > 0.0 => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "QEC SPD / CAMPS".to_string(),
                    reason: format!(
                        "analytical strategies evaluate pure-state expectations and \
                         cannot absorb Pauli noise channels (got `{channel:?}`); \
                         route noisy QEC programs through `run_qec_program_reference` \
                         (statevector per shot with stochastic noise) or extend \
                         CAMPS to an `MPDO` density-matrix path"
                    ),
                });
            }
            QecOp::CorrelatedError { .. }
            | QecOp::HeraldedErase { .. }
            | QecOp::HeraldedPauliChannel1 { .. }
            | QecOp::RecordFlip { .. }
                if op.is_active_noise() =>
            {
                return Err(PrismError::IncompatibleBackend {
                    backend: "QEC SPD / CAMPS".to_string(),
                    reason: "analytical strategies evaluate pure-state expectations and \
                             cannot absorb correlated errors, heralded erasures or record \
                             flips; route noisy QEC programs through \
                             `run_qec_program_reference`"
                        .to_string(),
                });
            }
            QecOp::Detector { .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "QEC SPD / CAMPS".to_string(),
                    reason: "analytical strategies do not emit detector records yet".to_string(),
                });
            }
            QecOp::Gate { gate, targets } if targets.len() > 2 => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "QEC SPD / CAMPS".to_string(),
                    reason: format!(
                        "analytical strategies lower gates on at most two qubits, got `{}` on \
                         {}; route the program through `run_qec_program_reference`",
                        gate.name(),
                        targets.len()
                    ),
                });
            }
            _ => {}
        }
    }

    let deferred =
        super::noise::lower_qec_program_to_deferred_circuit_allowing_non_clifford(program)?;
    let mut circuit = Circuit::new(deferred.num_aliases, deferred.measurement_qubits.len());
    for gate in &deferred.gates {
        let targets: SmallVec<[usize; 4]> = gate.targets().iter().map(|&t| t as usize).collect();
        circuit.add_gate(gate.gate.clone(), &targets);
    }
    Ok((
        circuit,
        deferred.measurement_qubits,
        deferred.final_qubit_aliases,
    ))
}

/// Convert an observable-row record list into a joint Pauli observable.
/// Each record contributes a single Z factor on the measured qubit; an
/// even number of factors on the same qubit cancels (Z² = I).
fn observable_row_to_pauli_terms(
    row: &[usize],
    record_to_qubit: &[usize],
) -> Result<Vec<PauliTerm>> {
    let mut parity: SmallVec<[(usize, bool); 8]> = SmallVec::new();
    for &record in row {
        let qubit = *record_to_qubit
            .get(record)
            .ok_or_else(|| PrismError::InvalidParameter {
                message: format!(
                    "observable references record {record} but only {} records exist",
                    record_to_qubit.len()
                ),
            })?;
        if let Some(entry) = parity.iter_mut().find(|(q, _)| *q == qubit) {
            entry.1 = !entry.1;
        } else {
            parity.push((qubit, true));
        }
    }
    let mut terms: Vec<PauliTerm> = parity
        .into_iter()
        .filter(|(_, odd)| *odd)
        .map(|(qubit, _)| PauliTerm::z(qubit))
        .collect();
    terms.sort_by_key(|t| t.qubit);
    Ok(terms)
}

/// Max number of linearly independent postselection rows allowed for the
/// subset expansion conditional expectation path (SPD and tensor network).
/// CAMPS handles arbitrary row counts in linear time through sequential MPS
/// projection.
const MAX_POSTSEL_FOR_CONDITIONAL_EXPECTATION: usize = 16;

/// Reduced independent row count above which CAMPS switches from subset
/// expansion to sequential MPS projection.
const CAMPS_DIRECT_POSTSEL_THRESHOLD: usize = 8;

enum ReducedPostselection {
    Inconsistent,
    Independent(Vec<(Vec<usize>, f64)>),
}

fn xor_sorted_qubits(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Eliminate linearly dependent postselection parity rows over GF(2).
///
/// Redundant consistent constraints drop out without changing the joint
/// projector; a contradictory constraint returns `Inconsistent`.
fn reduce_postselection_rows(rows: Vec<(Vec<usize>, f64)>) -> ReducedPostselection {
    let mut basis: Vec<(usize, Vec<usize>, bool)> = Vec::with_capacity(rows.len());
    for (mut qubits, sign) in rows {
        qubits.sort_unstable();
        let mut odd = Vec::with_capacity(qubits.len());
        for q in qubits {
            if odd.last() == Some(&q) {
                odd.pop();
            } else {
                odd.push(q);
            }
        }
        let mut parity = sign < 0.0;
        for (pivot, basis_qubits, basis_parity) in &basis {
            if odd.binary_search(pivot).is_ok() {
                odd = xor_sorted_qubits(&odd, basis_qubits);
                parity ^= *basis_parity;
            }
        }
        if odd.is_empty() {
            if parity {
                return ReducedPostselection::Inconsistent;
            }
            continue;
        }
        let pivot = odd[0];
        basis.push((pivot, odd, parity));
    }
    ReducedPostselection::Independent(
        basis
            .into_iter()
            .map(|(_, qubits, parity)| (qubits, if parity { -1.0 } else { 1.0 }))
            .collect(),
    )
}

/// Resolve postselection rows to `(qubits, ε)` pairs without imposing the
/// subset expansion row cap.
fn lower_postselection_rows_unbounded(
    rows: &[(Vec<usize>, bool)],
    record_to_qubit: &[usize],
) -> Result<ReducedPostselection> {
    let mut out = Vec::with_capacity(rows.len());
    for (records, expected) in rows {
        let mut qubits = Vec::with_capacity(records.len());
        for &record in records {
            let qubit =
                *record_to_qubit
                    .get(record)
                    .ok_or_else(|| PrismError::InvalidParameter {
                        message: format!(
                            "postselection references record {record} but only {} records exist",
                            record_to_qubit.len()
                        ),
                    })?;
            qubits.push(qubit);
        }
        let sign = if *expected { -1.0 } else { 1.0 };
        out.push((qubits, sign));
    }
    Ok(reduce_postselection_rows(out))
}

fn zero_measure_postselection_error(accept_rate: f64) -> PrismError {
    PrismError::InvalidParameter {
        message: format!(
            "QEC postselection has acceptance rate {accept_rate:.2e}; cannot \
             condition an expectation on a zero-measure event"
        ),
    }
}

fn check_subset_postselection_cap(count: usize) -> Result<()> {
    if count > MAX_POSTSEL_FOR_CONDITIONAL_EXPECTATION {
        return Err(PrismError::BackendUnsupported {
            backend: "QEC analytical conditional expectation".to_string(),
            operation: format!(
                "{count} independent postselection rows exceeds the subset expansion cap ({}); \
                 use CAMPS or the reference runner for large postselection circuits",
                MAX_POSTSEL_FOR_CONDITIONAL_EXPECTATION
            ),
        });
    }
    Ok(())
}

/// Merge a projector Z-string with an observable's terms; a shared Z cancels (Z·Z = I),
/// preserving the parity semantics of record-based observables.
/// X/Y terms cannot share a projector qubit: projectors sit on measured aliases and
/// `EXP_VAL` terms on live qubits.
fn merge_projector_with_observable(pi: &[PauliTerm], obs: &[PauliTerm]) -> Vec<PauliTerm> {
    use crate::sim::unified_pauli::PauliAxis;
    let mut out: Vec<PauliTerm> = obs.to_vec();
    for pt in pi {
        if let Some(pos) = out.iter().position(|t| t.qubit == pt.qubit) {
            debug_assert!(
                matches!(out[pos].axis, PauliAxis::Z),
                "projector qubit {} overlaps a non-Z observable term",
                pt.qubit
            );
            out.remove(pos);
        } else {
            out.push(*pt);
        }
    }
    out.sort_by_key(|t| t.qubit);
    out
}

/// XOR-merge a sequence of qubit lists into a sorted, deduplicated
/// `Vec<PauliTerm>` of `Z` factors (each qubit appears with parity 1).
fn merge_qubit_groups_into_z_terms<'a, I>(groups: I) -> Vec<PauliTerm>
where
    I: IntoIterator<Item = &'a [usize]>,
{
    let mut all: SmallVec<[usize; 32]> = SmallVec::new();
    for group in groups {
        all.extend_from_slice(group);
    }
    all.sort_unstable();
    let mut out = Vec::with_capacity(all.len());
    let mut idx = 0;
    while idx < all.len() {
        let q = all[idx];
        let mut count = 1usize;
        idx += 1;
        while idx < all.len() && all[idx] == q {
            count += 1;
            idx += 1;
        }
        if count & 1 == 1 {
            out.push(PauliTerm::z(q));
        }
    }
    out
}

fn validate_z_stabilizers(stabilizers: &[Vec<usize>], num_qubits: usize) -> Result<()> {
    for stabilizer in stabilizers {
        for &qubit in stabilizer {
            if qubit >= num_qubits {
                return Err(PrismError::InvalidQubit {
                    index: qubit,
                    register_size: num_qubits,
                });
            }
        }
    }
    Ok(())
}

/// Per-Pauli-string evaluation outcome. `discarded_sq` carries the
/// squared truncation weight (zero for exact strategies like CAMPS and
/// tensor-network); the analytical SPD strategy reports its light-cone
/// truncation error here so it can be attributed to the right observable.
struct ConditionalEval {
    mean: f64,
    discarded_sq: f64,
}

struct SubsetAccum {
    pi_mean: f64,
    pi_err: f64,
    obs_means: SmallVec<[f64; 4]>,
    obs_errs: SmallVec<[f64; 4]>,
}

struct ConditionalExpectations {
    means: Vec<f64>,
    discarded: Vec<f64>,
    accept_rate: f64,
    pi_variance: f64,
}

/// Generic conditional-expectation evaluator for the analytical
/// strategies. Implements `⟨O⟩_post = ⟨O·Π⟩ / ⟨Π⟩` where
/// `Π = ∏_j (I + ε_j Z(S_j))/2`. Expands the product into a sum over
/// `2^J` subsets `T ⊆ {1..J}` and evaluates each Pauli-string
/// expectation via the supplied closure. Returns
/// [`ConditionalExpectations`] with per-observable means and truncation
/// variances alongside `accept_rate` and denominator `pi_variance`.
fn evaluate_conditional_expectations<F>(
    observable_terms_list: &[Vec<PauliTerm>],
    postsel: &[(Vec<usize>, f64)],
    eval: F,
) -> Result<ConditionalExpectations>
where
    F: Fn(&[PauliTerm]) -> Result<ConditionalEval> + Sync,
{
    let j = postsel.len();
    let subset_count = 1usize << j;
    let scale = 1.0 / (1usize << j) as f64;

    let eval_subset = |mask: usize| -> Result<SubsetAccum> {
        let mut sign = 1.0;
        let pi_pauli = if mask == 0 {
            Vec::new()
        } else {
            let mut qubit_groups: SmallVec<[&[usize]; 8]> = SmallVec::new();
            for (j_idx, (qubits, eps)) in postsel.iter().enumerate() {
                if (mask >> j_idx) & 1 == 1 {
                    sign *= *eps;
                    qubit_groups.push(qubits.as_slice());
                }
            }
            merge_qubit_groups_into_z_terms(qubit_groups.iter().copied())
        };

        let pi_value = if pi_pauli.is_empty() {
            ConditionalEval {
                mean: 1.0,
                discarded_sq: 0.0,
            }
        } else {
            eval(&pi_pauli)?
        };

        let mut obs_means = SmallVec::with_capacity(observable_terms_list.len());
        let mut obs_errs = SmallVec::with_capacity(observable_terms_list.len());
        for obs_terms in observable_terms_list {
            let outcome = if pi_pauli.is_empty() {
                if obs_terms.is_empty() {
                    ConditionalEval {
                        mean: 1.0,
                        discarded_sq: 0.0,
                    }
                } else {
                    eval(obs_terms)?
                }
            } else {
                let combined_pauli = merge_projector_with_observable(&pi_pauli, obs_terms);
                if combined_pauli.is_empty() {
                    ConditionalEval {
                        mean: 1.0,
                        discarded_sq: 0.0,
                    }
                } else {
                    eval(&combined_pauli)?
                }
            };
            obs_means.push(sign * outcome.mean);
            obs_errs.push(outcome.discarded_sq.sqrt());
        }

        Ok(SubsetAccum {
            pi_mean: sign * pi_value.mean,
            pi_err: pi_value.discarded_sq.sqrt(),
            obs_means,
            obs_errs,
        })
    };

    let n_obs = observable_terms_list.len();
    let empty_accum = || SubsetAccum {
        pi_mean: 0.0,
        pi_err: 0.0,
        obs_means: SmallVec::from_elem(0.0, n_obs),
        obs_errs: SmallVec::from_elem(0.0, n_obs),
    };
    let merge_accum = |mut a: SubsetAccum, b: SubsetAccum| -> SubsetAccum {
        a.pi_mean += b.pi_mean;
        a.pi_err += b.pi_err;
        for (dst, &src) in a.obs_means.iter_mut().zip(b.obs_means.iter()) {
            *dst += src;
        }
        for (dst, &src) in a.obs_errs.iter_mut().zip(b.obs_errs.iter()) {
            *dst += src;
        }
        a
    };

    #[cfg(feature = "parallel")]
    let total: SubsetAccum = {
        use rayon::prelude::*;
        (0..subset_count)
            .into_par_iter()
            .try_fold(empty_accum, |acc, mask| {
                Ok::<_, PrismError>(merge_accum(acc, eval_subset(mask)?))
            })
            .try_reduce(empty_accum, |a, b| Ok(merge_accum(a, b)))?
    };

    #[cfg(not(feature = "parallel"))]
    let total: SubsetAccum = (0..subset_count).try_fold(empty_accum(), |acc, mask| {
        Ok::<_, PrismError>(merge_accum(acc, eval_subset(mask)?))
    })?;

    let pi_sum = total.pi_mean;
    let pi_err_sum = total.pi_err;
    let obs_pi_sums = total.obs_means;
    let obs_err_sums = total.obs_errs;

    let accept_rate = (pi_sum * scale).clamp(0.0, 1.0);
    if accept_rate <= 1e-12 {
        return Err(zero_measure_postselection_error(accept_rate));
    }
    let post_means: Vec<f64> = obs_pi_sums
        .iter()
        .map(|s| (s * scale) / accept_rate)
        .collect();
    let pi_err = pi_err_sum * scale;
    let denom = (accept_rate - pi_err).max(1e-12);
    let pi_bound = pi_err / denom;
    let pi_variance = pi_bound * pi_bound;
    let obs_discarded: Vec<f64> = post_means
        .iter()
        .zip(obs_err_sums.iter())
        .map(|(&post_mean, &obs_err_sum)| {
            let obs_err = obs_err_sum * scale;
            let bound = (obs_err + post_mean.abs().max(1.0) * pi_err) / denom;
            bound * bound
        })
        .collect();
    Ok(ConditionalExpectations {
        means: post_means,
        discarded: obs_discarded,
        accept_rate,
        pi_variance,
    })
}

fn build_qec_result_from_observable_means(
    program: &QecProgram,
    means: Vec<f64>,
    estimates: Vec<QecObservableEstimate>,
) -> Result<QecSampleResult> {
    build_qec_result_with_acceptance(program, means, estimates, 1.0)
}

fn accepted_shots_for_rate(total_shots: usize, accept_rate: f64) -> usize {
    (((total_shots as f64) * accept_rate).round() as usize).min(total_shots)
}

fn build_qec_result_with_acceptance(
    program: &QecProgram,
    mut means: Vec<f64>,
    mut estimates: Vec<QecObservableEstimate>,
    accept_rate: f64,
) -> Result<QecSampleResult> {
    if program.num_detectors() > 0 {
        return Err(PrismError::IncompatibleBackend {
            backend: "QEC analytical result".to_string(),
            reason: "analytical QEC T strategies do not emit detector records yet".to_string(),
        });
    }
    if let Some(reference) = super::reference::program_reference(program)? {
        for (observable, (mean, estimate)) in means.iter_mut().zip(&mut estimates).enumerate() {
            if reference.observable(observable) {
                *mean = -*mean;
                estimate.mean = -estimate.mean;
            }
        }
    }

    let total_shots = program.options().shots;
    let accepted_shots = accepted_shots_for_rate(total_shots, accept_rate);
    let discarded_shots = total_shots - accepted_shots;
    let num_observables = program.num_observables();
    let num_detectors = program.num_detectors();
    let num_measurements = program.num_measurements();
    let measurements = PackedShots::from_meas_major(Vec::new(), 0, num_measurements);
    // No per-shot accept mask exists here, so observable records are synthesized to
    // match `logical_errors`, one-bits first (see `QecSampleResult::observables`).
    let detector_words = total_shots.div_ceil(64) * num_detectors;
    let detectors =
        PackedShots::from_meas_major(vec![0u64; detector_words], total_shots, num_detectors);

    let mut logical_errors = Vec::with_capacity(num_observables);
    for &mean in &means {
        let rate = ((1.0 - mean) * 0.5).clamp(0.0, 1.0);
        let count = if accepted_shots == 0 {
            0
        } else {
            (rate * accepted_shots as f64).round() as u64
        };
        logical_errors.push(count);
    }
    let observables = packed_observable_records_from_logical_errors(total_shots, &logical_errors);

    let result = QecSampleResult::new_with_total_shots(
        total_shots,
        measurements,
        detectors,
        observables,
        accepted_shots,
        discarded_shots,
        logical_errors,
    )?;
    result.with_observable_expectations(estimates)
}

fn packed_observable_records_from_logical_errors(
    total_shots: usize,
    logical_errors: &[u64],
) -> PackedShots {
    let num_observables = logical_errors.len();
    let s_words = total_shots.div_ceil(64);
    let mut data = vec![0u64; num_observables * s_words];
    for (observable, &count) in logical_errors.iter().enumerate() {
        let mut remaining = (count as usize).min(total_shots);
        for word in 0..s_words {
            let bits = remaining.min(64);
            data[observable * s_words + word] = match bits {
                0 => 0,
                64 => u64::MAX,
                n => (1u64 << n) - 1,
            };
            remaining -= bits;
            if remaining == 0 {
                break;
            }
        }
    }
    PackedShots::from_meas_major(data, total_shots, num_observables)
}

struct QecExpVal {
    terms: Vec<PauliTerm>,
    coefficient: f64,
}

struct LoweredPauliObservables {
    circuit: Circuit,
    observable_terms_list: Vec<Vec<PauliTerm>>,
    reduced_postsel: Vec<(Vec<usize>, f64)>,
    exp_vals: Vec<QecExpVal>,
}

/// Shared lowering prelude for the analytical strategies: the restricted
/// Clifford+T circuit, per-observable Pauli terms, GF(2)-reduced postselection
/// rows, and the `EXP_VAL` ops with their program-qubit terms translated to
/// final lowered-circuit aliases.
fn lower_pauli_observables(program: &QecProgram) -> Result<LoweredPauliObservables> {
    let (circuit, record_to_qubit, final_qubit_aliases) =
        lower_qec_program_for_pauli_observable(program)?;
    let observable_rows = program.observable_rows()?;
    let postsel_rows = program.postselection_rows()?;
    let reduced_postsel = if postsel_rows.is_empty() {
        Vec::new()
    } else {
        match lower_postselection_rows_unbounded(&postsel_rows, &record_to_qubit)? {
            ReducedPostselection::Inconsistent => {
                return Err(zero_measure_postselection_error(0.0));
            }
            ReducedPostselection::Independent(rows) => rows,
        }
    };
    let mut observable_terms_list = Vec::with_capacity(observable_rows.len());
    for row in observable_rows.iter() {
        observable_terms_list.push(observable_row_to_pauli_terms(row, &record_to_qubit)?);
    }
    let exp_vals = program
        .expectation_value_ops()
        .into_iter()
        .map(|(terms, coefficient)| {
            let terms = super::qec_terms_to_pauli(terms)
                .into_iter()
                .map(|mut t| {
                    t.qubit = final_qubit_aliases[t.qubit];
                    t
                })
                .collect();
            QecExpVal { terms, coefficient }
        })
        .collect();
    Ok(LoweredPauliObservables {
        circuit,
        observable_terms_list,
        reduced_postsel,
        exp_vals,
    })
}

/// Shared result assembly for the analytical strategies. Evaluates each
/// observable and `EXP_VAL` op through `eval`, reporting unconditional
/// means directly or routing through the conditional-expectation combiner
/// when postselection rows exist. `discarded_sq` from `eval` lands in
/// `QecObservableEstimate::variance` on both paths; `EXP_VAL` estimates
/// are scaled by the op coefficient (mean by `c`, variance by `c²`). Also
/// returns `pi_variance` so 0-observable postselected programs still report
/// denominator truncation.
fn evaluate_observable_program<F>(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
    eval: F,
) -> Result<(QecSampleResult, f64)>
where
    F: Fn(&[PauliTerm]) -> Result<ConditionalEval> + Sync,
{
    if lowered.reduced_postsel.is_empty() {
        let mut means = Vec::with_capacity(lowered.observable_terms_list.len());
        let mut estimates = Vec::with_capacity(lowered.observable_terms_list.len());
        for terms in &lowered.observable_terms_list {
            let eval_result = eval(terms)?;
            means.push(eval_result.mean);
            estimates.push(QecObservableEstimate {
                mean: eval_result.mean,
                variance: eval_result.discarded_sq,
                num_shots: program.options().shots,
            });
        }
        let mut exp_estimates = Vec::with_capacity(lowered.exp_vals.len());
        for ev in &lowered.exp_vals {
            let eval_result = eval(&ev.terms)?;
            exp_estimates.push(QecObservableEstimate {
                mean: ev.coefficient * eval_result.mean,
                variance: ev.coefficient * ev.coefficient * eval_result.discarded_sq,
                num_shots: program.options().shots,
            });
        }
        let result = build_qec_result_from_observable_means(program, means, estimates)?;
        let result = if exp_estimates.is_empty() {
            result
        } else {
            result.with_expectation_values(exp_estimates)
        };
        return Ok((result, 0.0));
    }

    check_subset_postselection_cap(lowered.reduced_postsel.len())?;
    let num_observables = lowered.observable_terms_list.len();
    let mut all_terms: Vec<Vec<PauliTerm>> = lowered.observable_terms_list.clone();
    all_terms.extend(lowered.exp_vals.iter().map(|ev| ev.terms.clone()));
    let mut cond = evaluate_conditional_expectations(&all_terms, &lowered.reduced_postsel, eval)?;
    let exp_means = cond.means.split_off(num_observables);
    let exp_discarded = cond.discarded.split_off(num_observables);
    let estimate_shots = accepted_shots_for_rate(program.options().shots, cond.accept_rate);
    let estimates: Vec<_> = cond
        .means
        .iter()
        .zip(cond.discarded.iter())
        .map(|(&mean, &discarded_sq)| QecObservableEstimate {
            mean,
            variance: discarded_sq,
            num_shots: estimate_shots,
        })
        .collect();
    let exp_estimates: Vec<_> = lowered
        .exp_vals
        .iter()
        .zip(exp_means.iter().zip(exp_discarded.iter()))
        .map(|(ev, (&mean, &discarded_sq))| QecObservableEstimate {
            mean: ev.coefficient * mean,
            variance: ev.coefficient * ev.coefficient * discarded_sq,
            num_shots: estimate_shots,
        })
        .collect();
    let result =
        build_qec_result_with_acceptance(program, cond.means, estimates, cond.accept_rate)?;
    let result = if exp_estimates.is_empty() {
        result
    } else {
        result.with_expectation_values(exp_estimates)
    };
    Ok((result, cond.pi_variance))
}

/// Default MPS bond-dimension cap for CAMPS. Matches the
/// auto-dispatch ceiling used elsewhere in PRISM-Q (`MPS(256)` in
/// `sim/dispatch.rs`).
const QEC_CAMPS_MAX_BOND_DIM: usize = 256;

/// CAMPS analytical path for QEC observables.
///
/// Tracks the Clifford prefix separately from the MPS, applies T/Tdg through
/// the CAMPS disentangler update, and evaluates Pauli-string observables
/// directly from the MPS plus prefix: record-based observables lower to
/// Z-strings, and `EXP_VAL` terms may carry any X/Y/Z letters. The path
/// shares SPD's restricted lowering.
fn run_qec_program_camps(program: &QecProgram) -> Result<QecSampleResult> {
    camps_on_lowered(program, &lower_pauli_observables(program)?)
}

#[cold]
#[inline(never)]
fn camps_direct_postselection(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
    prefix: &mut crate::backend::camps::prefix::SignedCliffordPrefix,
    backend: &mut MpsBackend,
) -> Result<QecSampleResult> {
    use crate::backend::camps::prefix::{
        apply_z_projector_via_camps, evaluate_pauli_observable_camps,
    };

    let mut accept_rate = 1.0;
    for (qubits, expected_sign) in &lowered.reduced_postsel {
        let p = apply_z_projector_via_camps(prefix, backend, qubits, *expected_sign)?;
        if p <= 1e-12 {
            return Err(zero_measure_postselection_error(accept_rate * p));
        }
        accept_rate *= p;
    }
    let estimate_shots = accepted_shots_for_rate(program.options().shots, accept_rate);
    let mut means = Vec::with_capacity(lowered.observable_terms_list.len());
    let mut estimates = Vec::with_capacity(lowered.observable_terms_list.len());
    for terms in &lowered.observable_terms_list {
        let mean = evaluate_pauli_observable_camps(prefix, backend, terms)?;
        means.push(mean);
        estimates.push(QecObservableEstimate {
            mean,
            variance: 0.0,
            num_shots: estimate_shots,
        });
    }
    let mut exp_estimates = Vec::with_capacity(lowered.exp_vals.len());
    for ev in &lowered.exp_vals {
        let mean = evaluate_pauli_observable_camps(prefix, backend, &ev.terms)?;
        exp_estimates.push(QecObservableEstimate {
            mean: ev.coefficient * mean,
            variance: 0.0,
            num_shots: estimate_shots,
        });
    }
    let result = build_qec_result_with_acceptance(program, means, estimates, accept_rate)?;
    Ok(if exp_estimates.is_empty() {
        result
    } else {
        result.with_expectation_values(exp_estimates)
    })
}

fn camps_on_lowered(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
) -> Result<QecSampleResult> {
    use crate::backend::camps::prefix::{
        SignedCliffordPrefix, apply_t_via_camps, evaluate_pauli_observable_camps,
    };
    use crate::circuit::Instruction;

    let circuit = &lowered.circuit;

    let mut backend = MpsBackend::new(program.options().seed, QEC_CAMPS_MAX_BOND_DIM);
    backend.init(circuit.num_qubits, 0)?;

    let mut prefix = SignedCliffordPrefix::identity(circuit.num_qubits);
    for inst in &circuit.instructions {
        let Instruction::Gate { gate, targets } = inst else {
            continue;
        };
        match gate {
            Gate::T => {
                apply_t_via_camps(&mut prefix, &mut backend, targets[0], false, 1e-10)?;
            }
            Gate::Tdg => {
                apply_t_via_camps(&mut prefix, &mut backend, targets[0], true, 1e-10)?;
            }
            _ => {
                prefix.apply_state_gate(gate, targets).map_err(|_| {
                    PrismError::InvalidParameter {
                        message: format!(
                            "CAMPS dispatcher: gate {gate:?} is neither Clifford nor T/Tdg; \
                             extend `lower_qec_program_for_pauli_observable` or add a CAMPS \
                             fallback to handle this instruction"
                        ),
                    }
                })?;
            }
        }
    }

    if lowered.reduced_postsel.len() > CAMPS_DIRECT_POSTSEL_THRESHOLD {
        return camps_direct_postselection(program, lowered, &mut prefix, &mut backend);
    }

    // Clifford gates are absorbed into a [`SignedCliffordPrefix`]; T/Tdg
    // gates dispatch through [`apply_t_via_camps`] (Liu & Clark
    // Algorithm 1 OFD). The observable `⟨ψ|Π P_k|ψ⟩` is evaluated as
    // `⟨ϕ| C†(Π P_k) C |ϕ⟩` by composing twisted Pauli rows and calling
    // [`crate::backend::mps::MpsBackend::pauli_expectation`].
    evaluate_observable_program(program, lowered, |terms| {
        Ok(ConditionalEval {
            mean: evaluate_pauli_observable_camps(&prefix, &backend, terms)?,
            discarded_sq: 0.0,
        })
    })
    .map(|(result, _)| result)
}

/// Turn slicing off unless the slice budget was set explicitly. The fallback runs after
/// SPD and CAMPS have both failed, and declining there is cheaper than summing up to the
/// default 1024 contractions.
fn tensor_network_fallback_limits(mut limits: ResolvedLimits) -> ResolvedLimits {
    if limits.tn_slices.source == LimitSource::Detected {
        limits.tn_slices.value = 1;
    }
    limits
}

// Private exact fallback for Auto. Contracts each scalar observable directly
// as <0| U^dagger P U |0> and does not materialize a dense statevector.
fn tensor_network_on_lowered(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
    limits: &ResolvedLimits,
) -> Result<QecSampleResult> {
    let circuit = &lowered.circuit;
    evaluate_observable_program(program, lowered, |terms| {
        Ok(ConditionalEval {
            mean: crate::backend::tensornetwork::expectation_zero_state(circuit, terms, limits)?,
            discarded_sq: 0.0,
        })
    })
    .map(|(result, _)| result)
}

/// Tolerance on `⟨ψ|S|ψ⟩ = +1` for a rerouting stabilizer.
const REROUTE_STABILIZER_TOL: f64 = 1e-6;

/// Check that `S = supp(original) ⊕ supp(rerouted)` is a `+1` stabilizer of the state.
///
/// Rerouting evaluates `O · S` in place of `O`, which preserves the expectation only
/// when `S |ψ⟩ = +|ψ⟩`. The reroute module has no state to check that against; SPD on
/// `S` alone is cheap here. An empty `S` means no reroute happened.
fn verify_reroute_is_state_stabilizer(
    prepared: &PreparedSpd<'_>,
    original_support: &[usize],
    rerouted_support: &[usize],
) -> Result<()> {
    let stab_support = xor_z_support(original_support, rerouted_support);
    if stab_support.is_empty() {
        return Ok(());
    }
    let stab_terms: Vec<PauliTerm> = stab_support.iter().copied().map(PauliTerm::z).collect();
    let stab = prepared.eval_light_cone(&stab_terms, QEC_SPD_EPSILON, QEC_SPD_MAX_TERMS)?;
    if (stab.mean - 1.0).abs() > REROUTE_STABILIZER_TOL {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "reroute stabilizer on qubits {stab_support:?} is not a +1 stabilizer of the \
                 state (⟨S⟩ = {:.6}); rerouting would evaluate a different operator",
                stab.mean
            ),
        });
    }
    Ok(())
}

/// SPD analytical path with per-observable stabilizer rerouting.
///
/// Rewrites each rerouted observable to its cheapest-cone representative in
/// the span of the supplied stabilizers
/// ([`crate::qec::observable_reroute::min_cone_z_representative`]), verifies
/// the applied product is a `+1` stabilizer of the state via SPD, then
/// evaluates like [`QecTStrategy::Spd`]. Rejects `EXP_VAL`, postselection,
/// and `RESET` (resets relabel qubits, making stabilizer indices ambiguous).
pub fn run_qec_program_spd_rerouted(
    program: &QecProgram,
    reroutes: &[QecObservableReroute],
) -> Result<QecSampleResult> {
    ResolvedLimits::process_default().validate()?;
    if program.num_expectation_values() > 0 {
        return Err(PrismError::IncompatibleBackend {
            backend: "QEC SPD rerouted".to_string(),
            reason: "stabilizer rerouting applies to record-based Z observables; `EXP_VAL` \
                     is not supported on the rerouted path"
                .to_string(),
        });
    }
    if !program.postselection_rows()?.is_empty() {
        return Err(PrismError::IncompatibleBackend {
            backend: "QEC SPD rerouted".to_string(),
            reason: "rerouted analytical SPD does not yet combine stabilizer rerouting with postselection projectors".to_string(),
        });
    }
    let LoweredPauliObservables {
        circuit,
        observable_terms_list,
        ..
    } = lower_pauli_observables(program)?;

    // Reroute stabilizers and the observable support must live in the same
    // qubit space. Observable support comes from `record_to_qubit`, which
    // resolves to lowered circuit qubits; a `Reset` reassigns a logical
    // qubit to a fresh higher index, so a stabilizer expressed in original
    // logical-qubit indices would silently land on the wrong physical qubit.
    // Reject such programs rather than evaluate a different operator.
    if program
        .ops()
        .iter()
        .any(|op| matches!(op, QecOp::Reset { .. }))
    {
        return Err(PrismError::IncompatibleBackend {
            backend: "QEC SPD rerouted".to_string(),
            reason: "stabilizer rerouting is not supported for programs containing RESET; \
                     resets relabel logical qubits, making stabilizer qubit indices ambiguous"
                .to_string(),
        });
    }

    let mut reroute_by_observable: Vec<Option<&QecObservableReroute>> =
        vec![None; observable_terms_list.len()];
    for reroute in reroutes {
        let slot = reroute_by_observable
            .get_mut(reroute.observable)
            .ok_or_else(|| PrismError::InvalidParameter {
                message: format!(
                    "reroute references observable {} but program has {} observables",
                    reroute.observable,
                    observable_terms_list.len()
                ),
            })?;
        if slot.is_some() {
            return Err(PrismError::InvalidParameter {
                message: format!("duplicate reroute for observable {}", reroute.observable),
            });
        }
        validate_z_stabilizers(&reroute.stabilizers, program.num_qubits())?;
        *slot = Some(reroute);
    }

    let prepared = PreparedSpd::new(&circuit, "light-cone SPD observable")?;
    let mut means = Vec::with_capacity(observable_terms_list.len());
    let mut estimates = Vec::with_capacity(observable_terms_list.len());
    for (observable, terms) in observable_terms_list.iter().enumerate() {
        let mut terms = terms.clone();
        if let Some(reroute) = reroute_by_observable[observable] {
            let support: Vec<usize> = terms.iter().map(|term| term.qubit).collect();
            let route = min_cone_z_representative(&circuit, &support, &reroute.stabilizers)?;
            verify_reroute_is_state_stabilizer(&prepared, &support, &route.rerouted_support)?;
            terms = route
                .rerouted_support
                .iter()
                .copied()
                .map(PauliTerm::z)
                .collect();
        }
        let result = prepared.eval_light_cone(&terms, QEC_SPD_EPSILON, QEC_SPD_MAX_TERMS)?;
        means.push(result.mean);
        estimates.push(QecObservableEstimate {
            mean: result.mean,
            variance: result.total_discarded * result.total_discarded,
            num_shots: program.options().shots,
        });
    }

    build_qec_result_from_observable_means(program, means, estimates)
}

/// SPD analytical path for QEC observables.
///
/// Backward-propagates the observable through its inverse light cone, branching each
/// T into two weighted Pauli terms, truncating terms below
/// `QEC_SPD_EPSILON` when the sum exceeds `QEC_SPD_MAX_TERMS`. Returns
/// the diagonal sum on `|0^n⟩` per observable. Truncation error is
/// reported via `QecObservableEstimate::variance = total_discarded²`.
fn run_qec_program_spd(program: &QecProgram) -> Result<QecSampleResult> {
    spd_on_lowered(program, &lower_pauli_observables(program)?)
}

fn spd_on_lowered(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
) -> Result<QecSampleResult> {
    spd_on_lowered_checked(program, lowered).map(|(result, _)| result)
}

fn spd_on_lowered_checked(
    program: &QecProgram,
    lowered: &LoweredPauliObservables,
) -> Result<(QecSampleResult, f64)> {
    let prepared = PreparedSpd::new(&lowered.circuit, "light-cone SPD observable")?;
    evaluate_observable_program(program, lowered, |terms| {
        let result = prepared.eval_light_cone(terms, QEC_SPD_EPSILON, QEC_SPD_MAX_TERMS)?;
        Ok(ConditionalEval {
            mean: result.mean,
            discarded_sq: result.total_discarded * result.total_discarded,
        })
    })
}

#[cfg(test)]
#[path = "t_sampler_tests.rs"]
mod tests;
