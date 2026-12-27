//! Propagates one observable at fixed angles in flag coordinates.

use super::flag::{FlagStep, Flagged, flips};
use super::frame::Frame;
use super::gf2::{dot, xor_into};
use super::options::{PauliQuotientOptions, over_limit};
use super::plan::{Stop, plan, race};
use crate::circuit::Circuit;
use crate::circuit::parameter::Parameters;
use crate::engines::unified_pauli::snapped_sin_cos;
use crate::engines::unified_pauli::sum::{
    InlinePauli, NoFilter, SpdKey, WeightedPauliSum, hermitian_pauli_rot_sign, with_spd_key,
};
use crate::error::{ResourceKind, Result as PrismResult};
use crate::hash::{FxBuildHasher, FxHashMap};
use crate::observable::{PauliObservable, validate_weighted_observable};
use crate::pauli::PauliTerm;

/// Strings visited by the first round of competing orders.
const FIRST_VISIT_CAP: u64 = 1 << 14;

/// Outcome of [`run_pauli_quotient`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PauliQuotientResult {
    /// Expectation of the weighted observable, exact up to rounding.
    pub value: f64,
    /// Most strings one observable term held.
    pub peak_terms: usize,
    /// `log2` of the bound on strings held at once in the circuit's order, for the
    /// observable term where it is largest.
    pub original_width: u32,
    /// The same bound in the order used.
    pub width: u32,
}

/// `<0^n| U^dag H U |0^n>` at the angles `circuit` holds.
///
/// Reads the ordering, `max_terms`, `search_work`, `beam_width`, `expected_evaluations` and
/// `use_antiunitary` options; the others size a compiled graph.
///
/// # Errors
/// Rejects circuits holding anything but gates and barriers, gates with no Pauli rotation
/// form, invalid observables, and runs that need more than `max_terms` strings.
///
/// # Examples
///
/// ```
/// use prism_q::engines::unified_pauli::quotient::{PauliQuotientOptions, run_pauli_quotient};
/// use prism_q::{CircuitBuilder, PauliObservable, PauliTerm};
///
/// let circuit = CircuitBuilder::new(2).rx(0.4, 0).cx(0, 1).build();
/// let h = PauliObservable::from_terms([(2.0, vec![PauliTerm::z(1)])])?;
/// let result = run_pauli_quotient(&circuit, &h, &PauliQuotientOptions::default())?;
/// assert!((result.value - 2.0 * 0.4_f64.cos()).abs() < 1e-12);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_pauli_quotient(
    circuit: &Circuit,
    observable: &PauliObservable,
    options: &PauliQuotientOptions,
) -> PrismResult<PauliQuotientResult> {
    options.validate()?;
    validate_weighted_observable(observable.terms(), circuit.num_qubits)?;
    let frame = Frame::new(circuit, &Parameters::new(0))?;
    let run =
        |(weight, factors): &(f64, Vec<PauliTerm>)| run_term(&frame, *weight, factors, options);
    #[cfg(feature = "parallel")]
    let terms: Vec<PrismResult<PauliQuotientResult>> = {
        use rayon::prelude::*;
        observable.terms().par_iter().map(run).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let terms: Vec<PrismResult<PauliQuotientResult>> = observable.terms().iter().map(run).collect();
    let mut total = PauliQuotientResult {
        value: 0.0,
        peak_terms: 0,
        original_width: 0,
        width: 0,
    };
    for term in terms {
        let term = term?;
        total.value += term.value;
        total.peak_terms = total.peak_terms.max(term.peak_terms);
        total.original_width = total.original_width.max(term.original_width);
        total.width = total.width.max(term.width);
    }
    Ok(total)
}

fn run_term(
    frame: &Frame,
    weight: f64,
    factors: &[PauliTerm],
    options: &PauliQuotientOptions,
) -> PrismResult<PauliQuotientResult> {
    let Some(planned) = plan(frame, &frame.observable(factors), options, |_, _| false) else {
        return Ok(PauliQuotientResult {
            value: 0.0,
            peak_terms: 0,
            original_width: 0,
            width: 0,
        });
    };
    let (winner, done) = race(
        &planned.candidates,
        FIRST_VISIT_CAP,
        u64::MAX,
        |candidate, max_visits| {
            let bounds = Bounds {
                max_terms: options.max_terms,
                max_visits,
            };
            propagate(&candidate.problem, &bounds, options.use_antiunitary)
        },
    )
    .map_err(|terms| {
        over_limit(
            "propagating one observable term",
            (ResourceKind::Terms, terms, options.max_terms),
        )
    })?;
    Ok(PauliQuotientResult {
        value: weight * done.mean,
        peak_terms: done.peak_terms,
        original_width: planned.original_width,
        width: planned.candidates[winner].peak_width,
    })
}

/// Value and size of a finished propagation.
#[derive(Clone, Copy, Debug)]
pub(super) struct Propagated {
    pub(super) mean: f64,
    pub(super) peak_terms: usize,
}

/// Work and size a propagation stops at.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub(super) max_terms: usize,
    /// Strings summed over the steps.
    pub(super) max_visits: u64,
}

/// `<P>` at the angles the steps carry. A run past `max_terms` stops with the number of
/// strings it held.
pub(super) fn propagate(
    problem: &Flagged,
    bounds: &Bounds,
    drop_odd: bool,
) -> Result<Propagated, Stop<usize>> {
    with_spd_key!(problem.rank, K => propagate_typed::<K>(problem, bounds, drop_odd))
}

fn propagate_typed<K: SpdKey>(
    problem: &Flagged,
    bounds: &Bounds,
    drop_odd: bool,
) -> Result<Propagated, Stop<usize>> {
    let mut sum = WeightedPauliSum::<K>::new();
    let sign = if problem.negate { -1.0 } else { 1.0 };
    sum.insert(K::from_words(&problem.x, &problem.z), sign);
    let mut index = FxHashMap::with_hasher(FxBuildHasher);
    let mut peak_terms = 1;
    let mut visits = 0u64;
    let odd_from = problem.real_after.filter(|_| drop_odd);

    for (t, step) in problem.steps.iter().enumerate() {
        if odd_from == Some(t) {
            sum.terms.retain(|(p, _)| !problem.is_odd(p.x(), p.z()));
        }
        if sum.terms.is_empty() {
            break;
        }
        visits += sum.terms.len() as u64;
        let (sin, cos) = snapped_sin_cos(step.angle.template());
        match step.closes {
            Some(bit) => close(&mut sum, &mut index, step, bit, sin, cos),
            None => {
                sum.branch_pauli_rotation(&step.x, &step.z, step.phase, sin, cos, NoFilter);
            }
        }
        peak_terms = peak_terms.max(sum.terms.len());
        if sum.terms.len() > bounds.max_terms {
            return Err(Stop::Limit(sum.terms.len()));
        }
        if visits > bounds.max_visits {
            return Err(Stop::Cap);
        }
    }
    Ok(Propagated {
        mean: sum.diagonal_expectation(),
        peak_terms,
    })
}

/// Apply the last rotation that flips coordinate `bit` and merge what it leaves alike; the
/// numeric form of the closing step of the arena compiler.
fn close<K: SpdKey>(
    sum: &mut WeightedPauliSum<K>,
    index: &mut FxHashMap<K, u32>,
    step: &FlagStep,
    bit: usize,
    sin: f64,
    cos: f64,
) {
    index.clear();
    let mut terms = std::mem::take(&mut sum.terms);
    let mut out = std::mem::take(&mut sum.scratch_terms);
    out.clear();
    for (mut pauli, mut coeff) in terms.drain(..) {
        let flipped = flips(pauli.x(), bit);
        let anticommutes = dot(pauli.x(), &step.z) ^ dot(pauli.z(), &step.x);
        match (anticommutes, flipped) {
            (false, false) => {}
            (false, true) => continue,
            (true, false) => coeff *= cos,
            (true, true) => coeff *= sin * apply_generator(&mut pauli, step),
        }
        if coeff == 0.0 {
            continue;
        }
        pauli.words_mut().1[bit / 64] &= !(1 << (bit % 64));
        match index.get(&pauli) {
            Some(&at) => out[at as usize].1 += coeff,
            None => {
                index.insert(pauli.clone(), out.len() as u32);
                out.push((pauli, coeff));
            }
        }
    }
    sum.terms = out;
    sum.scratch_terms = terms;
}

/// Multiply `pauli` by the generator of `step`, returning the sign its sine term takes.
fn apply_generator<K: SpdKey>(pauli: &mut K, step: &FlagStep) -> f64 {
    let sign = hermitian_pauli_rot_sign(pauli, &step.x, &step.z, step.phase);
    let (x, z) = pauli.words_mut();
    xor_into(x, &step.x);
    xor_into(z, &step.z);
    sign
}
