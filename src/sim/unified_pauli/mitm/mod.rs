//! Meet-in-the-Middle `Mps x SPD` expectation evaluator with certified composite
//! error bounds and an online ping-pong layer scheduler.

use std::time::Instant;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::spd::{
    InlinePauli, SpdDiscardStats, SpdKey, SpdTruncation, WeightedPauliSum, with_spd_key,
};
use super::{
    PauliTerm, SPD_MAX_TERMS_CEILING, check_spd_term_ceiling, is_spd_native, pauli_vec_from_terms,
    validate_and_lower,
};
use crate::backend::Backend;
#[cfg(any(test, feature = "bench-internal"))]
use crate::backend::mps::MitmContractKernel;
use crate::backend::mps::{MpsBackend, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, SitePauliTerm};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::hash::FxHashMap;
use crate::sim::compiled::{PauliVec, get_bit};
use crate::sim::observable::{PauliObservable, validate_observable};

/// Splitting strategy between forward MPS evolution and backward SPD propagation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MitmScheduleMode {
    /// Adaptive scheduler balancing measured layer cost and error budgets.
    OnlinePingPong,
    /// Split circuit layers at `round(total_layers * fraction)` (`0.0` = SPD, `1.0` = MPS).
    FixedFraction(f64),
    /// Evolve the first `layer` depth layers forward on MPS and the remainder backward on SPD.
    FixedLayer(usize),
}

/// Configuration for [`run_mitm_observable`], [`run_mitm_weighted_observable`], and
/// [`run_mitm_hamiltonian_parallel`].
#[derive(Debug, Clone, Copy)]
pub struct MitmOptions {
    /// Maximum virtual bond dimension kept during forward MPS evolution (default `128`).
    pub mps_max_bond_dim: usize,
    /// Relative SVD cutoff for forward MPS cuts (default `1e-12`).
    pub mps_svd_epsilon: f64,
    /// Truncation policy for backward SPD propagation (default `Budget { max_terms: 16_384 }`).
    pub spd_truncation: SpdTruncation,
    /// Target composite error budget guiding [`MitmScheduleMode::OnlinePingPong`] (default `1e-2`).
    pub target_error: f64,
    /// Splitting strategy (default [`MitmScheduleMode::OnlinePingPong`]).
    pub schedule: MitmScheduleMode,
    /// Deterministic PRNG seed for the forward MPS backend (default `42`).
    pub seed: u64,
    /// Skip backward gates disjoint from the active Pauli support (default `true`).
    pub enable_light_cone: bool,
    /// Support fraction past which rapid expansion in one layer halts backward stepping
    /// (default `0.65`).
    pub staircase_support_fraction: f64,
}

impl Default for MitmOptions {
    fn default() -> Self {
        Self {
            mps_max_bond_dim: 128,
            mps_svd_epsilon: 1e-12,
            spd_truncation: SpdTruncation::Budget { max_terms: 16_384 },
            target_error: 1e-2,
            schedule: MitmScheduleMode::OnlinePingPong,
            seed: 42,
            enable_light_cone: true,
            staircase_support_fraction: 0.65,
        }
    }
}

/// Expectation value, certified composite error bound, and meeting-slice diagnostics.
#[derive(Debug, Clone)]
pub struct MitmResult {
    /// Estimated expectation `<0^n| U^dagger O U |0^n>`.
    pub value: f64,
    /// Global-phase-invariant upper bound on `|value - exact|`:
    /// `Delta_L1 + min(Delta_spec(O), 2 * ||O_tilde(t*) - c_I I||_1) * sin(min(Theta, pi/2))`.
    pub certified_error_bound: f64,
    /// L1 Pauli coefficient magnitude discarded during backward SPD truncation.
    pub spd_discarded_l1: f64,
    /// L2 Frobenius Pauli weight discarded during backward SPD truncation.
    pub spd_discarded_l2: f64,
    /// Cumulative Fubini-Study truncation angle `Theta` in radians on the forward MPS.
    pub mps_truncation_angle: f64,
    /// Forward MPS contribution to [`Self::certified_error_bound`].
    pub mps_error_term: f64,
    pub total_layers: usize,
    pub forward_layers: usize,
    pub backward_layers: usize,
    pub mps_peak_bond_dim: usize,
    pub spd_meeting_terms: usize,
    pub spd_peak_terms: usize,
    pub backward_support_qubits: usize,
}

fn validate_mitm_options(options: &MitmOptions) -> Result<()> {
    options.spd_truncation.validate()?;
    if options.mps_max_bond_dim == 0 {
        return Err(PrismError::InvalidParameter {
            message: "MitM mps_max_bond_dim must be at least 1".to_string(),
        });
    }
    if !(0.0..1.0).contains(&options.mps_svd_epsilon) || !options.mps_svd_epsilon.is_finite() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "MitM mps_svd_epsilon must lie in [0, 1), got {}",
                options.mps_svd_epsilon
            ),
        });
    }
    if !options.target_error.is_finite() || options.target_error < 0.0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "MitM target_error must be finite and non-negative, got {}",
                options.target_error
            ),
        });
    }
    if !options.staircase_support_fraction.is_finite()
        || !(0.0..=1.0).contains(&options.staircase_support_fraction)
    {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "MitM staircase_support_fraction must lie in [0, 1], got {}",
                options.staircase_support_fraction
            ),
        });
    }
    if let MitmScheduleMode::FixedFraction(f) = options.schedule
        && (!f.is_finite() || !(0.0..=1.0).contains(&f))
    {
        return Err(PrismError::InvalidParameter {
            message: format!("MitM FixedFraction must lie in [0, 1], got {f}"),
        });
    }
    Ok(())
}

/// Partition unitary instructions into ASAP commuting depth layers, preserving per-qubit order.
fn partition_into_layers(circuit: &Circuit) -> Vec<Vec<Instruction>> {
    let n = circuit.num_qubits;
    let mut qubit_layer = vec![0usize; n];
    let mut layers: Vec<Vec<Instruction>> = Vec::new();
    for inst in &circuit.instructions {
        let Instruction::Gate { targets, .. } = inst else {
            continue;
        };
        let layer_idx = targets.iter().map(|&q| qubit_layer[q]).max().unwrap_or(0);
        if layer_idx == layers.len() {
            layers.push(Vec::new());
        }
        layers[layer_idx].push(inst.clone());
        for &q in targets {
            qubit_layer[q] = layer_idx + 1;
        }
    }
    layers
}

/// Convert a `WeightedPauliSum` in `X^x Z^z` convention into site-indexed Hermitian Pauli terms
/// (`Y = i X Z => X Z = -i Y`, so `coeff_herm = coeff * (-i)^{num_y}`).
fn to_site_pauli_terms<K: SpdKey>(
    sum: &WeightedPauliSum<K>,
    mps: &MpsBackend,
    num_qubits: usize,
) -> (Vec<SitePauliTerm>, f64) {
    let mut out = Vec::with_capacity(sum.terms.len());
    let mut non_id_l1 = 0.0;
    for (key, coeff) in &sum.terms {
        let x = key.x();
        let z = key.z();
        let mut num_y = 0u32;
        for (&xw, &zw) in x.iter().zip(z.iter()) {
            num_y += (xw & zw).count_ones();
        }
        let herm_re = match num_y & 3 {
            0 => coeff.re,
            1 => coeff.im,
            2 => -coeff.re,
            _ => -coeff.im,
        };
        if herm_re == 0.0 {
            continue;
        }
        let mut letters = vec![PAULI_I; num_qubits];
        let mut first = usize::MAX;
        let mut last = 0usize;
        for q in 0..num_qubits {
            let xb = get_bit(x, q);
            let zb = get_bit(z, q);
            if xb || zb {
                let s = mps.site_of_logical(q);
                let l = match (xb, zb) {
                    (true, false) => PAULI_X,
                    (true, true) => PAULI_Y,
                    (false, true) => PAULI_Z,
                    (false, false) => unreachable!(),
                };
                letters[s] = l;
                first = first.min(s);
                last = last.max(s);
            }
        }
        if first != usize::MAX {
            non_id_l1 += herm_re.abs();
        }
        out.push(SitePauliTerm {
            letters,
            first,
            last,
            weight: herm_re,
        });
    }
    (out, non_id_l1)
}

fn support_mask<K: SpdKey>(sum: &WeightedPauliSum<K>, num_words: usize) -> Vec<u64> {
    let mut mask = vec![0u64; num_words];
    for (key, _) in &sum.terms {
        for ((m, &xw), &zw) in mask.iter_mut().zip(key.x()).zip(key.z()) {
            *m |= xw | zw;
        }
    }
    mask
}

#[inline]
fn mask_touches_any(mask: &[u64], targets: &[usize]) -> bool {
    targets.iter().any(|&q| (mask[q >> 6] >> (q & 63)) & 1 != 0)
}

#[inline]
fn mask_popcount(mask: &[u64]) -> usize {
    mask.iter().map(|w| w.count_ones() as usize).sum()
}

fn truncate_to_budget<K: SpdKey>(
    sum: &mut WeightedPauliSum<K>,
    max_terms: usize,
    discard: &mut SpdDiscardStats,
) {
    let surplus = sum.terms.len().saturating_sub(max_terms);
    if surplus == 0 {
        return;
    }
    sum.terms.select_nth_unstable_by(surplus - 1, |a, b| {
        a.1.norm_sqr().total_cmp(&b.1.norm_sqr())
    });
    for (_, coeff) in sum.terms.drain(..surplus) {
        discard.record_norm_sqr(coeff.norm_sqr());
    }
}

fn apply_layer_backward<K: SpdKey>(
    sum: &mut WeightedPauliSum<K>,
    layer: &[Instruction],
    support: &mut [u64],
    enable_light_cone: bool,
    truncation: SpdTruncation,
    discard: &mut SpdDiscardStats,
    peak_terms: &mut usize,
) -> Result<()> {
    for inst in layer.iter().rev() {
        let Instruction::Gate { gate, targets } = inst else {
            continue;
        };
        if enable_light_cone && !mask_touches_any(support, targets) {
            continue;
        }
        sum.apply_backward(gate, targets);
        *peak_terms = (*peak_terms).max(sum.terms.len());
        match truncation {
            SpdTruncation::Threshold { epsilon, max_terms } => {
                if max_terms > 0 && sum.terms.len() > max_terms {
                    sum.truncate(epsilon, discard);
                }
                check_spd_term_ceiling(sum.terms.len(), "mitm")?;
            }
            SpdTruncation::Budget { max_terms } => {
                if sum.terms.len() > max_terms {
                    sum.truncate(0.0, discard);
                    truncate_to_budget(sum, max_terms, discard);
                }
                check_spd_term_ceiling(sum.terms.len(), "mitm")?;
            }
        }
        if enable_light_cone && targets.len() > 1 {
            for &q in targets {
                support[q >> 6] |= 1u64 << (q & 63);
            }
        }
    }
    if enable_light_cone {
        support.fill(0);
        for (key, _) in &sum.terms {
            for ((m, &xw), &zw) in support.iter_mut().zip(key.x()).zip(key.z()) {
                *m |= xw | zw;
            }
        }
    }
    Ok(())
}

/// Evaluate `<0^n| U^dagger P U |0^n>` for a single Pauli string by meeting forward MPS
/// evolution with backward SPD propagation at an adaptive or fixed layer cut.
pub fn run_mitm_observable(
    circuit: &Circuit,
    observable: &[PauliTerm],
    options: MitmOptions,
) -> Result<MitmResult> {
    validate_mitm_options(&options)?;
    validate_observable(observable, circuit.num_qubits)?;
    let spec_span = if observable.is_empty() { 0.0 } else { 2.0 };
    let terms = [(1.0, observable.to_vec())];
    let (res, _, _, _) = run_mitm_weighted_internal(circuit, &terms, spec_span, options, None)?;
    Ok(res)
}

/// Evaluate `<0^n| U^dagger H U |0^n>` for a weighted [`PauliObservable`] by propagating
/// the combined operator backward against a shared forward MPS.
pub fn run_mitm_weighted_observable(
    circuit: &Circuit,
    observable: &PauliObservable,
    options: MitmOptions,
) -> Result<MitmResult> {
    validate_mitm_options(&options)?;
    for (_, ops) in observable.terms() {
        validate_observable(ops, circuit.num_qubits)?;
    }
    let spec_span: f64 = observable
        .terms()
        .iter()
        .filter(|(_, ops)| !ops.is_empty())
        .map(|(w, _)| 2.0 * w.abs())
        .sum();
    let (res, _, _, _) =
        run_mitm_weighted_internal(circuit, observable.terms(), spec_span, options, None)?;
    Ok(res)
}

/// Evaluate an extensive [`PauliObservable`] by evolving one forward MPS to `split_layer`,
/// running each term's backward light-cone SPD pass in parallel, merging the resulting
/// Pauli strings, and contracting once against the shared MPS.
pub fn run_mitm_hamiltonian_parallel(
    circuit: &Circuit,
    observable: &PauliObservable,
    split_layer: usize,
    per_term_truncation: SpdTruncation,
    options: MitmOptions,
) -> Result<MitmResult> {
    validate_mitm_options(&options)?;
    per_term_truncation.validate()?;
    for (_, ops) in observable.terms() {
        validate_observable(ops, circuit.num_qubits)?;
    }
    let lowered = validate_and_lower(circuit, "mitm", is_spd_native)?;
    let n = lowered.num_qubits;
    let layers = partition_into_layers(&lowered);
    let total_layers = layers.len();
    let split = split_layer.min(total_layers);

    let spec_span: f64 = observable
        .terms()
        .iter()
        .filter(|(_, ops)| !ops.is_empty())
        .map(|(w, _)| 2.0 * w.abs())
        .sum();

    let mut mps = MpsBackend::new(options.seed, options.mps_max_bond_dim);
    mps.set_svd_epsilon(options.mps_svd_epsilon);
    mps.init(n, 0)?;
    for layer in &layers[..split] {
        for inst in layer {
            mps.apply(inst)?;
        }
    }

    let back_layers = &layers[split..];
    with_spd_key!(n, K => {
        run_hamiltonian_parallel_typed::<K>(
            n,
            &mps,
            back_layers,
            total_layers,
            split,
            observable.terms(),
            spec_span,
            per_term_truncation,
            options,
        )
    })
}

type TermSpdOutput<K> = (Vec<(K, Complex64)>, SpdDiscardStats, usize);

#[allow(clippy::too_many_arguments)]
fn run_hamiltonian_parallel_typed<K: SpdKey + Send>(
    n: usize,
    mps: &MpsBackend,
    back_layers: &[Vec<Instruction>],
    total_layers: usize,
    split: usize,
    terms: &[(f64, Vec<PauliTerm>)],
    spec_span: f64,
    per_term_truncation: SpdTruncation,
    options: MitmOptions,
) -> Result<MitmResult> {
    let num_words = n.div_ceil(64);
    let run_one = |(weight, ops): &(f64, Vec<PauliTerm>)| -> Result<TermSpdOutput<K>> {
        if *weight == 0.0 {
            return Ok((Vec::new(), SpdDiscardStats::default(), 0));
        }
        let (pv, phase) = pauli_vec_from_terms(n, ops)?;
        let mut sum = WeightedPauliSum::<K>::new();
        sum.insert(K::from_words(&pv.x, &pv.z), phase * (*weight));
        let mut support = support_mask(&sum, num_words);
        let mut discard = SpdDiscardStats::default();
        let mut peak = sum.terms.len();
        for layer in back_layers.iter().rev() {
            apply_layer_backward(
                &mut sum,
                layer,
                &mut support,
                options.enable_light_cone,
                per_term_truncation,
                &mut discard,
                &mut peak,
            )?;
        }
        Ok((sum.terms, discard, peak))
    };

    #[cfg(feature = "parallel")]
    let per_term_res: Result<Vec<_>> = terms.par_iter().map(run_one).collect();
    #[cfg(not(feature = "parallel"))]
    let per_term_res: Result<Vec<_>> = terms.iter().map(run_one).collect();
    let per_term = per_term_res?;

    let mut merged = WeightedPauliSum::<K>::new();
    let mut total_discard = SpdDiscardStats::default();
    let mut total_peak = 0usize;
    let mut index: FxHashMap<K, usize> = FxHashMap::default();
    for (term_vec, disc, peak) in per_term {
        total_discard.total_discarded += disc.total_discarded;
        total_discard.l2_discarded_sq += disc.l2_discarded_sq;
        total_peak += peak;
        for (k, c) in term_vec {
            if let Some(&pos) = index.get(&k) {
                merged.terms[pos].1 += c;
            } else {
                let pos = merged.terms.len();
                index.insert(k.clone(), pos);
                merged.terms.push((k, c));
            }
        }
    }
    let sup_qubits = mask_popcount(&support_mask(&merged, num_words));
    let meeting_terms = merged.terms.len();

    let (value, non_id_l1) = if split == 0 {
        let mut non_id = 0.0;
        for (k, c) in &merged.terms {
            let is_id = k.x().iter().all(|&w| w == 0) && k.z().iter().all(|&w| w == 0);
            if !is_id {
                non_id += c.norm();
            }
        }
        (merged.diagonal_expectation(), non_id)
    } else {
        let (site_terms, non_id) = to_site_pauli_terms(&merged, mps, n);
        let (val, _) = mps.contract_pauli_sum_default(&site_terms);
        (val, non_id)
    };

    let theta = mps.truncation_angle();
    let sin_theta = theta.min(std::f64::consts::FRAC_PI_2).sin();
    let op_span_bound = spec_span.min(2.0 * non_id_l1);
    let mps_error_term = op_span_bound * sin_theta;
    let certified_error_bound = total_discard.total_discarded + mps_error_term;

    Ok(MitmResult {
        value,
        certified_error_bound,
        spd_discarded_l1: total_discard.total_discarded,
        spd_discarded_l2: total_discard.l2_discarded(),
        mps_truncation_angle: theta,
        mps_error_term,
        total_layers,
        forward_layers: split,
        backward_layers: total_layers - split,
        mps_peak_bond_dim: mps.current_peak_bond_dim(),
        spd_meeting_terms: meeting_terms,
        spd_peak_terms: total_peak,
        backward_support_qubits: sup_qubits,
    })
}

/// Bench-internal entry point returning `(result, forward_secs, backward_secs, contract_secs)`
/// for an explicit contraction kernel variant.
#[cfg(any(test, feature = "bench-internal"))]
#[doc(hidden)]
pub fn run_mitm_observable_profiled(
    circuit: &Circuit,
    observable: &[PauliTerm],
    options: MitmOptions,
    kernel: MitmContractKernel,
) -> Result<(MitmResult, f64, f64, f64)> {
    validate_mitm_options(&options)?;
    validate_observable(observable, circuit.num_qubits)?;
    let spec_span = if observable.is_empty() { 0.0 } else { 2.0 };
    let terms = [(1.0, observable.to_vec())];
    run_mitm_weighted_internal(circuit, &terms, spec_span, options, Some(kernel))
}

#[cfg(any(test, feature = "bench-internal"))]
type KernelOverride = Option<MitmContractKernel>;
#[cfg(not(any(test, feature = "bench-internal")))]
type KernelOverride = Option<()>;

fn run_mitm_weighted_internal(
    circuit: &Circuit,
    terms: &[(f64, Vec<PauliTerm>)],
    spec_span: f64,
    options: MitmOptions,
    kernel_override: KernelOverride,
) -> Result<(MitmResult, f64, f64, f64)> {
    let lowered = validate_and_lower(circuit, "mitm", is_spd_native)?;
    let n = lowered.num_qubits;
    let layers = partition_into_layers(&lowered);

    with_spd_key!(n, K => {
        run_mitm_typed::<K>(n, &layers, terms, spec_span, options, kernel_override)
    })
}

fn run_mitm_typed<K: SpdKey>(
    n: usize,
    layers: &[Vec<Instruction>],
    terms: &[(f64, Vec<PauliTerm>)],
    spec_span: f64,
    options: MitmOptions,
    kernel_override: KernelOverride,
) -> Result<(MitmResult, f64, f64, f64)> {
    let total_layers = layers.len();
    let num_words = n.div_ceil(64);

    let mut sum = WeightedPauliSum::<K>::new();
    {
        let mut idx: FxHashMap<K, usize> = FxHashMap::default();
        for (weight, ops) in terms {
            if *weight == 0.0 {
                continue;
            }
            let (pv, phase) = pauli_vec_from_terms(n, ops)?;
            let key = K::from_words(&pv.x, &pv.z);
            let coeff = phase * (*weight);
            if let Some(&pos) = idx.get(&key) {
                sum.terms[pos].1 += coeff;
            } else {
                let pos = sum.terms.len();
                idx.insert(key.clone(), pos);
                sum.terms.push((key, coeff));
            }
        }
    }

    let mut mps = MpsBackend::new(options.seed, options.mps_max_bond_dim);
    mps.set_svd_epsilon(options.mps_svd_epsilon);
    mps.init(n, 0)?;

    let mut support = support_mask(&sum, num_words);
    let mut discard = SpdDiscardStats::default();
    let mut peak_terms = sum.terms.len();
    let mut fwd = 0usize;
    let mut back = total_layers;
    let mut forward_secs = 0.0;
    let mut backward_secs = 0.0;

    let spd_budget = match options.spd_truncation {
        SpdTruncation::Budget { max_terms } => max_terms,
        SpdTruncation::Threshold { max_terms, .. } => {
            if max_terms == 0 {
                SPD_MAX_TERMS_CEILING
            } else {
                max_terms
            }
        }
    };

    match options.schedule {
        MitmScheduleMode::FixedFraction(frac) => {
            let split = ((total_layers as f64) * frac.clamp(0.0, 1.0)).round() as usize;
            let split = split.min(total_layers);
            let t0 = Instant::now();
            for layer in &layers[..split] {
                for inst in layer {
                    mps.apply(inst)?;
                }
            }
            forward_secs = t0.elapsed().as_secs_f64();
            fwd = split;

            let t1 = Instant::now();
            for layer in layers[split..].iter().rev() {
                apply_layer_backward(
                    &mut sum,
                    layer,
                    &mut support,
                    options.enable_light_cone,
                    options.spd_truncation,
                    &mut discard,
                    &mut peak_terms,
                )?;
            }
            backward_secs = t1.elapsed().as_secs_f64();
        }
        MitmScheduleMode::FixedLayer(split) => {
            let split = split.min(total_layers);
            let t0 = Instant::now();
            for layer in &layers[..split] {
                for inst in layer {
                    mps.apply(inst)?;
                }
            }
            forward_secs = t0.elapsed().as_secs_f64();
            fwd = split;

            let t1 = Instant::now();
            for layer in layers[split..].iter().rev() {
                apply_layer_backward(
                    &mut sum,
                    layer,
                    &mut support,
                    options.enable_light_cone,
                    options.spd_truncation,
                    &mut discard,
                    &mut peak_terms,
                )?;
            }
            backward_secs = t1.elapsed().as_secs_f64();
        }
        MitmScheduleMode::OnlinePingPong => {
            let half_err = 0.5 * options.target_error.max(1e-12);
            let mut last_fwd_ns = 1_000.0_f64;
            let mut last_back_ns = 1_000.0_f64;
            let mut back_frozen = false;
            let mut prev_support = mask_popcount(&support);

            while fwd < back {
                let chi = mps.current_peak_bond_dim();
                let m_terms = sum.terms.len();
                let cur_support = mask_popcount(&support);
                let theta = mps.truncation_angle();
                let e_mps = spec_span * theta.min(std::f64::consts::FRAC_PI_2).sin();
                let e_spd = discard.total_discarded;

                if n >= 12
                    && !back_frozen
                    && (cur_support as f64) > options.staircase_support_fraction * (n as f64)
                    && cur_support.saturating_sub(prev_support) >= (n / 3).max(4)
                    && m_terms >= 64
                {
                    back_frozen = true;
                }

                let step_forward = if back_frozen
                    || (e_spd > 0.8 * half_err && e_mps < 0.5 * half_err)
                {
                    true
                } else if e_mps > 0.8 * half_err && e_spd < 0.5 * half_err {
                    false
                } else if m_terms * 2 >= spd_budget && chi * 2 <= options.mps_max_bond_dim {
                    true
                } else if chi * 2 > options.mps_max_bond_dim && m_terms * 4 < spd_budget {
                    false
                } else {
                    let proj_fwd = last_fwd_ns.max(15.0 * (n as f64) * (chi as f64).powi(3) * 0.05);
                    let proj_back = last_back_ns.max(250.0 * (m_terms as f64));
                    proj_fwd <= proj_back
                };

                if step_forward {
                    let t0 = Instant::now();
                    for inst in &layers[fwd] {
                        mps.apply(inst)?;
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    forward_secs += dt;
                    last_fwd_ns = dt * 1e9;
                    fwd += 1;
                } else {
                    prev_support = cur_support;
                    let may_rollback = m_terms * 8 >= spd_budget
                        && chi < options.mps_max_bond_dim
                        && e_mps < 0.25 * half_err;
                    let snapshot =
                        may_rollback.then(|| (sum.terms.clone(), support.clone(), discard));
                    let t1 = Instant::now();
                    apply_layer_backward(
                        &mut sum,
                        &layers[back - 1],
                        &mut support,
                        options.enable_light_cone,
                        options.spd_truncation,
                        &mut discard,
                        &mut peak_terms,
                    )?;
                    let dt = t1.elapsed().as_secs_f64();
                    backward_secs += dt;
                    if let Some((old_terms, old_support, old_discard)) = snapshot
                        && discard.total_discarded > half_err
                    {
                        sum.terms = old_terms;
                        support = old_support;
                        discard = old_discard;
                        back_frozen = true;
                    } else {
                        last_back_ns = dt * 1e9;
                        back -= 1;
                    }
                }
            }
        }
    }

    let meeting_terms = sum.terms.len();
    let sup_qubits = mask_popcount(&support);

    let t_contract = Instant::now();
    let (value, non_id_l1) = if fwd == 0 {
        let mut non_id = 0.0;
        for (k, c) in &sum.terms {
            let is_id = k.x().iter().all(|&w| w == 0) && k.z().iter().all(|&w| w == 0);
            if !is_id {
                non_id += c.norm();
            }
        }
        (sum.diagonal_expectation(), non_id)
    } else {
        let (site_terms, non_id) = to_site_pauli_terms(&sum, &mps, n);
        let val = {
            #[cfg(any(test, feature = "bench-internal"))]
            {
                match kernel_override {
                    Some(k) => mps.contract_pauli_sum(&site_terms, k).0,
                    None => mps.contract_pauli_sum_default(&site_terms).0,
                }
            }
            #[cfg(not(any(test, feature = "bench-internal")))]
            {
                let _ = kernel_override;
                mps.contract_pauli_sum_default(&site_terms).0
            }
        };
        (val, non_id)
    };
    let contract_secs = t_contract.elapsed().as_secs_f64();

    let theta = mps.truncation_angle();
    let sin_theta = theta.min(std::f64::consts::FRAC_PI_2).sin();
    let op_span_bound = spec_span.min(2.0 * non_id_l1);
    let mps_error_term = op_span_bound * sin_theta;
    let certified_error_bound = discard.total_discarded + mps_error_term;

    Ok((
        MitmResult {
            value,
            certified_error_bound,
            spd_discarded_l1: discard.total_discarded,
            spd_discarded_l2: discard.l2_discarded(),
            mps_truncation_angle: theta,
            mps_error_term,
            total_layers,
            forward_layers: fwd,
            backward_layers: total_layers - fwd,
            mps_peak_bond_dim: mps.current_peak_bond_dim(),
            spd_meeting_terms: meeting_terms,
            spd_peak_terms: peak_terms,
            backward_support_qubits: sup_qubits,
        },
        forward_secs,
        backward_secs,
        contract_secs,
    ))
}

#[cfg(test)]
mod tests;
