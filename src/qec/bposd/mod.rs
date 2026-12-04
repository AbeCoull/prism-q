//! Belief propagation with ordered-statistics (BP+OSD) and localized-statistics
//! (BP+LSD) post-processing over detector error models, hypergraph mechanisms
//! included.
//!
//! References: Panteleev and Kalachev (<https://arxiv.org/abs/1904.02703>),
//! Roffe et al. (<https://arxiv.org/abs/2005.07016>), Hillmann et al.
//! (<https://arxiv.org/abs/2406.18655>), Wu, Kolkowitz, Puri, and Thompson
//! (<https://arxiv.org/abs/2201.03540>), and Delfosse and Zemor
//! (<https://arxiv.org/abs/1703.01517>).

mod herald;

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use self::herald::{BpOsdHeraldTable, NO_HERALD_LLR};
use super::DetectorErrorModel;
use super::decoder::{ShotDecoder, decode_batch, logical_error_rate};
use super::dem::symptom_label;
use super::splitting::{SplittingEstimate, SplittingOptions, estimate_splitting};
use crate::error::{PrismError, Result};
use crate::sim::compiled::{PackedShots, ShotLayout};

/// Largest exhaustive OSD order: `2^order` candidate patterns per shot.
const MAX_EXHAUSTIVE_ORDER: usize = 24;
/// Bound on `|tanh|` products before `atanh`, keeping product-sum messages finite.
const TANH_CLAMP: f64 = 1.0 - 1e-15;
/// Minimum Tanner graph nonzeros before switching min-sum from scalar `f64`
/// flooding to layered `f32` and AVX2 batching.
const MIN_NNZ_FOR_LAYERED_BP: usize = 512;

/// Per-lane CSR slice of `(column, llr)` patches for 8-wide SIMD BP.
#[cfg(target_arch = "x86_64")]
type SimdLanePatches<'a> = (&'a [usize; 9], &'a [(u32, f64)]);

/// Check-node update rule for belief propagation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BpMethod {
    /// Exact sum-product update in the log-likelihood domain.
    ProductSum,
    /// Min-sum update with every check-to-variable message multiplied by
    /// `scaling` in `(0, 1]`.
    MinSum { scaling: f64 },
}

/// Ordered-statistics post-processing applied when belief propagation does not
/// reach a solution of the syndrome.
///
/// Columns are ranked by posterior error likelihood; Gaussian elimination in
/// that order picks the most reliable information set, and the non-pivot
/// ("free") columns are the search space. Every candidate fixes the free bits
/// and solves the pivots, and the candidate of least total weight
/// `sum ln((1-p)/p)` wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsdMethod {
    /// The single candidate with every free bit zero.
    Zero,
    /// OSD-0 plus every single free bit and every pair among the first
    /// `order` free bits.
    CombinationSweep { order: usize },
    /// Every pattern over the first `order` free bits, at most 24. With
    /// `order` at least the free-column count this is exact maximum-likelihood
    /// error decoding.
    Exhaustive { order: usize },
}

/// Configuration for [`BpOsdDecoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BpOsdOptions {
    /// Flooding iterations before falling back to OSD; zero runs OSD on the
    /// priors alone.
    pub max_iterations: usize,
    pub bp_method: BpMethod,
    pub osd_method: OsdMethod,
}

impl Default for BpOsdOptions {
    /// 30 iterations of min-sum at scaling 0.625, then OSD-CS of order 7.
    fn default() -> Self {
        Self {
            max_iterations: 30,
            bp_method: BpMethod::MinSum { scaling: 0.625 },
            osd_method: OsdMethod::CombinationSweep { order: 7 },
        }
    }
}

/// BP+OSD decoder compiled from a detector error model.
///
/// Each mechanism flipping at least one detector becomes a column of the
/// check matrix (detectors are rows) with prior log-likelihood ratio
/// `ln((1-p)/p)`; mechanisms sharing one detector set collapse to the most
/// probable of them, and mechanisms flipping no detector cannot be inferred.
/// No graphlike restriction applies, so color-code and qLDPC models decode
/// directly. Belief propagation runs on the Tanner graph and stops as soon as
/// its hard decision reproduces the syndrome; otherwise ordered-statistics
/// decoding ([`OsdMethod`]) returns the least-weight solution among its
/// candidates. Decoding uses no randomness.
#[derive(Debug, Clone)]
pub struct BpOsdDecoder {
    num_detectors: usize,
    num_observables: usize,
    obs_words: usize,
    num_columns: usize,
    rank: usize,
    check_offsets: Vec<u32>,
    slot_column: Vec<u32>,
    column_offsets: Vec<u32>,
    column_slots: Vec<u32>,
    slot_check: Vec<u32>,
    prior: Vec<f64>,
    prior_f32: Vec<f32>,
    column_obs: Vec<u64>,
    nonnegative_priors: bool,
    max_check_degree: usize,
    options: BpOsdOptions,
    localized_statistics: bool,
    herald: Option<Box<BpOsdHeraldTable>>,
}

impl BpOsdDecoder {
    /// Compile a decoder with [`BpOsdOptions::default`].
    ///
    /// # Errors
    ///
    /// As [`Self::with_options`].
    pub fn from_model(model: &DetectorErrorModel) -> Result<Self> {
        Self::with_options(model, BpOsdOptions::default())
    }

    /// Compile a decoder from any detector error model.
    ///
    /// # Errors
    ///
    /// Mechanism probabilities must lie in `[0, 1)`; a zero-probability
    /// mechanism is skipped. A min-sum scaling outside `(0, 1]` or an
    /// exhaustive order above 24 is rejected.
    pub fn with_options(model: &DetectorErrorModel, options: BpOsdOptions) -> Result<Self> {
        if let BpMethod::MinSum { scaling } = options.bp_method
            && !(scaling > 0.0 && scaling <= 1.0)
        {
            return Err(PrismError::InvalidParameter {
                message: format!("min-sum scaling {scaling} lies outside (0, 1]"),
            });
        }
        if let OsdMethod::Exhaustive { order } = options.osd_method
            && order > MAX_EXHAUSTIVE_ORDER
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "exhaustive OSD order {order} exceeds {MAX_EXHAUSTIVE_ORDER}; use the \
                         combination sweep for larger searches"
                ),
            });
        }

        let mut columns: Vec<(&[usize], f64, &[usize])> = Vec::new();
        let mut slots: HashMap<&[usize], usize> = HashMap::new();
        for mechanism in model.mechanisms() {
            let p = mechanism.probability();
            if !(0.0..1.0).contains(&p) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "mechanism `{}` has probability {p}, outside [0, 1)",
                        symptom_label(mechanism)
                    ),
                });
            }
            if p == 0.0 || mechanism.detectors().is_empty() {
                continue;
            }
            match slots.entry(mechanism.detectors()) {
                Entry::Occupied(slot) => {
                    let column = &mut columns[*slot.get()];
                    if p > column.1 {
                        column.1 = p;
                        column.2 = mechanism.observables();
                    }
                }
                Entry::Vacant(slot) => {
                    slot.insert(columns.len());
                    columns.push((mechanism.detectors(), p, mechanism.observables()));
                }
            }
        }
        Ok(Self::from_columns(
            model.num_detectors(),
            model.num_observables(),
            &columns,
            options,
        ))
    }

    /// Build from `(detectors, probability, observables)` columns with
    /// ascending, in-range detector indices and probabilities in `(0, 1)`.
    fn from_columns(
        num_detectors: usize,
        num_observables: usize,
        columns: &[(&[usize], f64, &[usize])],
        options: BpOsdOptions,
    ) -> Self {
        let obs_words = num_observables.div_ceil(64);
        let num_columns = columns.len();
        let mut check_offsets = vec![0u32; num_detectors + 1];
        for (detectors, ..) in columns {
            for &d in *detectors {
                check_offsets[d + 1] += 1;
            }
        }
        for d in 0..num_detectors {
            check_offsets[d + 1] += check_offsets[d];
        }
        let nnz = check_offsets[num_detectors] as usize;
        let mut cursor = check_offsets.clone();
        let mut slot_column = vec![0u32; nnz];
        let mut slot_check = vec![0u32; nnz];
        let mut column_offsets = vec![0u32; num_columns + 1];
        let mut column_slots = Vec::with_capacity(nnz);
        let mut prior = Vec::with_capacity(num_columns);
        let mut column_obs = vec![0u64; num_columns * obs_words];
        for (column, (detectors, p, observables)) in columns.iter().enumerate() {
            for &d in *detectors {
                let slot = cursor[d];
                cursor[d] += 1;
                slot_column[slot as usize] = column as u32;
                slot_check[slot as usize] = d as u32;
                column_slots.push(slot);
            }
            column_offsets[column + 1] = column_slots.len() as u32;
            prior.push(if *p == 0.0 {
                NO_HERALD_LLR
            } else {
                ((1.0 - p) / p).ln()
            });
            for &o in *observables {
                column_obs[column * obs_words + o / 64] |= 1u64 << (o % 64);
            }
        }
        let max_check_degree = (0..num_detectors)
            .map(|d| (check_offsets[d + 1] - check_offsets[d]) as usize)
            .max()
            .unwrap_or(0);
        let nonnegative_priors = prior.iter().all(|&llr| llr >= 0.0);
        let prior_f32: Vec<f32> = prior.iter().map(|&llr| llr as f32).collect();

        let mut decoder = Self {
            num_detectors,
            num_observables,
            obs_words,
            num_columns,
            rank: 0,
            check_offsets,
            slot_column,
            column_offsets,
            column_slots,
            slot_check,
            prior,
            prior_f32,
            column_obs,
            nonnegative_priors,
            max_check_degree,
            options,
            localized_statistics: false,
            herald: None,
        };
        let mut scratch = decoder.scratch();
        for (position, column) in scratch.order.iter_mut().enumerate() {
            *column = position as u32;
        }
        scratch.use_all_rows();
        decoder.rank = decoder.eliminate(&mut scratch, num_columns, num_detectors);
        decoder
    }

    pub fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    pub fn num_observables(&self) -> usize {
        self.num_observables
    }

    pub fn options(&self) -> BpOsdOptions {
        self.options
    }

    /// Enable or disable localized statistics decoding (BP+LSD, Hillmann et al.,
    /// <https://arxiv.org/abs/2406.18655>) when belief propagation does not converge.
    ///
    /// LSD grows detector clusters that explain the syndrome in ascending
    /// posterior order and runs the configured [`OsdMethod`] independently on
    /// each cluster's interior columns, avoiding global elimination on large
    /// sparse qLDPC models. Disabled by default so dense hypergraph codes keep
    /// global OSD accuracy.
    pub fn with_localized_statistics(mut self, enabled: bool) -> Self {
        self.localized_statistics = enabled;
        self
    }

    /// Whether shots where belief propagation does not converge use localized
    /// statistics decoding (BP+LSD) instead of global OSD.
    pub fn localized_statistics(&self) -> bool {
        self.localized_statistics
    }

    #[inline(always)]
    fn use_layered_min_sum(&self) -> bool {
        matches!(self.options.bp_method, BpMethod::MinSum { .. })
            && self.slot_column.len() >= MIN_NNZ_FOR_LAYERED_BP
    }

    /// Decode packed detector samples into predicted observable flips.
    ///
    /// Layouts and bit order as [`super::UnionFindDecoder::decode_packed`].
    ///
    /// # Errors
    ///
    /// The input measurement count must equal the model's detector count, and
    /// a syndrome outside the column space of the check matrix rejects the
    /// batch, naming the first such shot.
    pub fn decode_packed(&self, detectors: &PackedShots) -> Result<PackedShots> {
        if let BpMethod::MinSum { scaling } = self.options.bp_method
            && self.use_layered_min_sum()
            && self.num_detectors > 0
            && self.num_columns > 0
        {
            return self.decode_packed_layered_min_sum(detectors, scaling as f32);
        }
        decode_batch(self, detectors)
    }

    /// Decode `detectors` and return the fraction of shots whose predicted
    /// flips differ from `observables` in any observable; `0.0` for no shots.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_packed`], and `observables` must hold one bit per
    /// observable for the same shot count.
    pub fn logical_error_rate(
        &self,
        detectors: &PackedShots,
        observables: &PackedShots,
    ) -> Result<f64> {
        logical_error_rate(&self.decode_packed(detectors)?, observables)
    }

    /// Estimate the logical error rate under `model` via Bravyi-Vargo
    /// multilevel splitting.
    ///
    /// # Errors
    ///
    /// As [`super::UnionFindDecoder::estimate_logical_error_rate_splitting`].
    pub fn estimate_logical_error_rate_splitting(
        &self,
        model: &DetectorErrorModel,
        options: &SplittingOptions,
    ) -> Result<SplittingEstimate> {
        estimate_splitting(model, self, options)
    }

    /// Decode one shot into `s.solution` (one byte per column) and XOR its
    /// observable flips into `out_row`. Returns the solution's prior weight.
    fn solve_shot(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        s: &mut BpOsdScratch,
    ) -> std::result::Result<f64, Unexplained> {
        let mut any = false;
        for (d, bit) in s.syndrome.iter_mut().enumerate() {
            *bit = (row[d / 64] >> (d % 64)) as u8 & 1;
            any |= *bit != 0;
        }
        s.solution.fill(0);
        if !any && self.nonnegative_priors {
            return Ok(0.0);
        }

        let converged = self.belief_propagation(&self.prior, &self.prior_f32, s);
        self.finish_after_bp(
            &self.prior,
            converged,
            any,
            self.nonnegative_priors,
            out_row,
            s,
        )
    }

    fn finish_after_bp(
        &self,
        prior: &[f64],
        converged: bool,
        any_defect: bool,
        shot_nonnegative: bool,
        out_row: &mut [u64],
        s: &mut BpOsdScratch,
    ) -> std::result::Result<f64, Unexplained> {
        if converged {
            self.refine_support(prior, s);
        } else {
            for (position, column) in s.order.iter_mut().enumerate() {
                *column = position as u32;
            }
            let posterior = &s.posterior;
            s.order.sort_unstable_by(|&a, &b| {
                posterior[a as usize]
                    .total_cmp(&posterior[b as usize])
                    .then(a.cmp(&b))
            });
            if self.localized_statistics && (any_defect || shot_nonnegative) {
                self.localized_statistics_decode(prior, s)?;
            } else {
                s.use_all_rows();
                self.ordered_statistics(prior, s, self.num_columns, self.rank)?;
            }
        }
        let mut weight = 0.0;
        for (column, &llr) in prior.iter().enumerate().take(self.num_columns) {
            if s.solution[column] != 0 {
                weight += llr;
                let base = column * self.obs_words;
                for (word, mask) in out_row
                    .iter_mut()
                    .zip(&self.column_obs[base..base + self.obs_words])
                {
                    *word ^= mask;
                }
            }
        }
        Ok(weight)
    }

    fn decode_packed_layered_min_sum(
        &self,
        detectors: &PackedShots,
        scaling: f32,
    ) -> Result<PackedShots> {
        if detectors.num_measurements() != self.num_detectors {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "detector shots carry {} measurements, the model has {} detectors",
                    detectors.num_measurements(),
                    self.num_detectors
                ),
            });
        }
        let num_shots = detectors.num_shots();
        let m_words = self.num_detectors.div_ceil(64);
        let transposed;
        let rows: &[u64] = match detectors.layout() {
            ShotLayout::ShotMajor => detectors.raw_data(),
            ShotLayout::MeasMajor => {
                transposed = detectors.clone().into_shot_major_data();
                &transposed
            }
        };
        let out_words = self.obs_words;
        let mut out = vec![0u64; num_shots * out_words];
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        #[cfg(feature = "parallel")]
        if num_shots >= Self::PARALLEL_SHOT_THRESHOLD && out_words > 0 {
            use rayon::prelude::*;
            let chunk_shots = if num_shots <= 512 { 8 } else { 16 };
            let failure = out
                .par_chunks_mut(chunk_shots * out_words)
                .enumerate()
                .map_init(
                    || (self.scratch(), None::<BpOsdSimdScratch>),
                    |(scratch, simd), (chunk, chunk_out)| {
                        let start = chunk * chunk_shots;
                        let count = chunk_out.len() / out_words;
                        self.decode_chunk_layered_min_sum(
                            rows, m_words, start, count, chunk_out, out_words, scaling, use_avx2,
                            scratch, simd,
                        )
                    },
                )
                .reduce(
                    || None,
                    |a, b| match (a, b) {
                        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                        (a, b) => a.or(b),
                    },
                );
            if let Some((shot, failure)) = failure {
                return Err(Self::failure_error(failure, shot));
            }
            return Ok(PackedShots::from_shot_major(
                out,
                num_shots,
                self.num_observables,
            ));
        }

        let mut scratch = self.scratch();
        let mut simd = None;
        if let Some((shot, failure)) = self.decode_chunk_layered_min_sum(
            rows,
            m_words,
            0,
            num_shots,
            &mut out,
            out_words,
            scaling,
            use_avx2,
            &mut scratch,
            &mut simd,
        ) {
            return Err(Self::failure_error(failure, shot));
        }
        Ok(PackedShots::from_shot_major(
            out,
            num_shots,
            self.num_observables,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_chunk_layered_min_sum(
        &self,
        rows: &[u64],
        m_words: usize,
        chunk_start: usize,
        chunk_len: usize,
        chunk_out: &mut [u64],
        out_words: usize,
        scaling: f32,
        use_avx2: bool,
        s: &mut BpOsdScratch,
        simd_slot: &mut Option<BpOsdSimdScratch>,
    ) -> Option<(usize, Unexplained)> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = scaling;
        if !use_avx2 {
            for offset in 0..chunk_len {
                let shot = chunk_start + offset;
                let row = &rows[shot * m_words..(shot + 1) * m_words];
                let shot_out = if out_words > 0 {
                    &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                } else {
                    &mut []
                };
                if let Err(failure) = self.solve_shot(row, shot_out, s) {
                    return Some((shot, failure));
                }
            }
            return None;
        }

        let mut pending_offsets = [0usize; 8];
        let mut pending_any = [false; 8];
        let mut pending = 0usize;

        let flush = |pending: &mut usize,
                     pending_offsets: &[usize; 8],
                     pending_any: &[bool; 8],
                     chunk_out: &mut [u64],
                     s: &mut BpOsdScratch,
                     simd_slot: &mut Option<BpOsdSimdScratch>|
         -> Option<(usize, Unexplained)> {
            let count = *pending;
            *pending = 0;
            if count == 0 {
                return None;
            }
            #[cfg(target_arch = "x86_64")]
            if count >= 2 {
                let simd = simd_slot.get_or_insert_with(|| BpOsdSimdScratch::new(self));
                simd.syndrome_mask.fill(0);
                for (lane, &offset) in pending_offsets.iter().enumerate().take(count) {
                    let shot = chunk_start + offset;
                    let row = &rows[shot * m_words..(shot + 1) * m_words];
                    let bit_mask = 1u8 << lane;
                    for (w, &word) in row.iter().enumerate() {
                        let mut bits = word;
                        let base = w * 64;
                        while bits != 0 {
                            let d = base + bits.trailing_zeros() as usize;
                            if d < self.num_detectors {
                                simd.syndrome_mask[d] |= bit_mask;
                            }
                            bits &= bits - 1;
                        }
                    }
                }
                // SAFETY: AVX2 detected.
                let converged_mask = unsafe {
                    self.belief_propagation_layered_f32_avx2_x8::<false>(scaling, count, simd, None)
                };
                for (lane, &offset) in pending_offsets.iter().enumerate().take(count) {
                    let shot = chunk_start + offset;
                    let bit_mask = 1u8 << lane;
                    for (d, slot) in s.syndrome.iter_mut().enumerate() {
                        *slot = u8::from(simd.syndrome_mask[d] & bit_mask != 0);
                    }
                    let saved = &simd.saved_posterior
                        [lane * self.num_columns..(lane + 1) * self.num_columns];
                    for (col, &llr) in saved.iter().enumerate() {
                        s.posterior[col] = f64::from(llr);
                        s.solution[col] = u8::from(llr < 0.0);
                    }
                    let shot_out = if out_words > 0 {
                        &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                    } else {
                        &mut []
                    };
                    let converged = (converged_mask & bit_mask) != 0;
                    if let Err(failure) = self.finish_after_bp(
                        &self.prior,
                        converged,
                        pending_any[lane],
                        self.nonnegative_priors,
                        shot_out,
                        s,
                    ) {
                        return Some((shot, failure));
                    }
                }
                return None;
            }

            let _ = (simd_slot, pending_any);
            for &offset in pending_offsets.iter().take(count) {
                let shot = chunk_start + offset;
                let row = &rows[shot * m_words..(shot + 1) * m_words];
                let shot_out = if out_words > 0 {
                    &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                } else {
                    &mut []
                };
                if let Err(failure) = self.solve_shot(row, shot_out, s) {
                    return Some((shot, failure));
                }
            }
            None
        };

        for offset in 0..chunk_len {
            let shot = chunk_start + offset;
            let row = &rows[shot * m_words..(shot + 1) * m_words];
            let any = row.iter().any(|&w| w != 0);
            if !any && self.nonnegative_priors {
                continue;
            }
            pending_offsets[pending] = offset;
            pending_any[pending] = any;
            pending += 1;
            if pending == 8
                && let Some(err) = flush(
                    &mut pending,
                    &pending_offsets,
                    &pending_any,
                    chunk_out,
                    s,
                    simd_slot,
                )
            {
                return Some(err);
            }
        }
        flush(
            &mut pending,
            &pending_offsets,
            &pending_any,
            chunk_out,
            s,
            simd_slot,
        )
    }

    /// Belief propagation front end. Runs check-layered `f32` min-sum for
    /// [`BpMethod::MinSum`] and flooding `f64` sum-product for
    /// [`BpMethod::ProductSum`]. Returns whether the hard decision left in
    /// `s.solution` satisfies the syndrome; `s.posterior` holds the final LLRs
    /// either way.
    fn belief_propagation(&self, prior: &[f64], prior_f32: &[f32], s: &mut BpOsdScratch) -> bool {
        if let BpMethod::MinSum { scaling } = self.options.bp_method
            && self.use_layered_min_sum()
        {
            return self.belief_propagation_layered_f32(prior_f32, s, scaling as f32);
        }
        self.belief_propagation_flooding_f64(prior, s)
    }

    fn belief_propagation_layered_f32(
        &self,
        prior_f32: &[f32],
        s: &mut BpOsdScratch,
        scaling: f32,
    ) -> bool {
        s.posterior_f32.copy_from_slice(prior_f32);
        if self.satisfies_syndrome_f32(s) {
            for (col, &llr) in s.posterior_f32.iter().enumerate() {
                s.posterior[col] = f64::from(llr);
                s.solution[col] = u8::from(llr < 0.0);
            }
            return true;
        }
        if self.options.max_iterations == 0 {
            for (col, &llr) in s.posterior_f32.iter().enumerate() {
                s.posterior[col] = f64::from(llr);
                s.solution[col] = u8::from(llr < 0.0);
            }
            return false;
        }
        s.c2v_f32.fill(0.0);
        for _ in 0..self.options.max_iterations {
            for check in 0..self.num_detectors {
                let begin = self.check_offsets[check] as usize;
                let end = self.check_offsets[check + 1] as usize;
                let degree = end - begin;
                if degree == 0 {
                    continue;
                }
                let mut negative = s.syndrome[check] != 0;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut arg = 0usize;
                for k in 0..degree {
                    let slot = begin + k;
                    let col = self.slot_column[slot] as usize;
                    let q = s.posterior_f32[col] - s.c2v_f32[slot];
                    s.q_buf_f32[k] = q;
                    negative ^= q < 0.0;
                    let magnitude = q.abs();
                    if magnitude < min1 {
                        min2 = min1;
                        min1 = magnitude;
                        arg = k;
                    } else if magnitude < min2 {
                        min2 = magnitude;
                    }
                }
                let s_min1 = scaling * min1;
                let s_min2 = scaling * min2;
                for k in 0..degree {
                    let slot = begin + k;
                    let col = self.slot_column[slot] as usize;
                    let q = s.q_buf_f32[k];
                    let magnitude = if k == arg { s_min2 } else { s_min1 };
                    let sign_negative = negative ^ (q < 0.0);
                    let new_c2v = if sign_negative { -magnitude } else { magnitude };
                    s.c2v_f32[slot] = new_c2v;
                    s.posterior_f32[col] = q + new_c2v;
                }
            }
            if self.satisfies_syndrome_f32(s) {
                for (col, &llr) in s.posterior_f32.iter().enumerate() {
                    s.posterior[col] = f64::from(llr);
                    s.solution[col] = u8::from(llr < 0.0);
                }
                return true;
            }
        }
        for (col, &llr) in s.posterior_f32.iter().enumerate() {
            s.posterior[col] = f64::from(llr);
            s.solution[col] = u8::from(llr < 0.0);
        }
        false
    }

    fn satisfies_syndrome_f32(&self, s: &BpOsdScratch) -> bool {
        (0..self.num_detectors).all(|check| {
            let begin = self.check_offsets[check] as usize;
            let end = self.check_offsets[check + 1] as usize;
            let parity = self.slot_column[begin..end].iter().fold(0u8, |acc, &col| {
                acc ^ u8::from(s.posterior_f32[col as usize] < 0.0)
            });
            parity == s.syndrome[check]
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn belief_propagation_layered_f32_avx2_x8<const PATCHED: bool>(
        &self,
        scaling: f32,
        count: usize,
        simd: &mut BpOsdSimdScratch,
        lane_patches: Option<SimdLanePatches<'_>>,
    ) -> u8 {
        use std::arch::x86_64::*;

        debug_assert!((1..=8).contains(&count));
        let num_detectors = self.num_detectors;
        let num_columns = self.num_columns;
        let nnz = self.slot_column.len();
        assert_eq!(simd.posterior.len(), num_columns);
        assert_eq!(simd.c2v.len(), nnz);
        assert_eq!(simd.q_buf.len(), self.max_check_degree);
        assert_eq!(simd.syndrome_mask.len(), num_detectors);
        assert_eq!(simd.saved_posterior.len(), 8 * num_columns);

        for (slot, &prior) in simd.posterior.iter_mut().zip(&self.prior_f32) {
            *slot = [prior; 8];
        }
        if PATCHED && let Some((offsets, patches)) = lane_patches {
            for lane in 0..count {
                for &(col, llr) in &patches[offsets[lane]..offsets[lane + 1]] {
                    simd.posterior[col as usize][lane] = llr as f32;
                }
            }
        }

        let mut active: u8 = ((1u16 << count) - 1) as u8;
        let mut converged: u8 = 0;

        let mut unsat = 0u8;
        if !PATCHED {
            for check in 0..num_detectors {
                let begin = self.check_offsets[check] as usize;
                let end = self.check_offsets[check + 1] as usize;
                let parity_bit = self.slot_column[begin..end].iter().fold(0u8, |acc, &col| {
                    acc ^ u8::from(self.prior_f32[col as usize] < 0.0)
                });
                let parity_mask = if parity_bit != 0 { 0xFF } else { 0x00 };
                unsat |= parity_mask ^ simd.syndrome_mask[check];
                if (active & !unsat) == 0 {
                    break;
                }
            }
        } else {
            // SAFETY: AVX2 is required by the enclosing unsafe fn, and every slice
            // length is asserted above to match the CSR graph bounds.
            unsafe {
                let v_zero = _mm256_setzero_ps();
                for check in 0..num_detectors {
                    let begin = *self.check_offsets.get_unchecked(check) as usize;
                    let end = *self.check_offsets.get_unchecked(check + 1) as usize;
                    let mut parity = 0u8;
                    for slot in begin..end {
                        let col = *self.slot_column.get_unchecked(slot) as usize;
                        let post = _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                        let neg = _mm256_cmp_ps(post, v_zero, _CMP_LT_OQ);
                        parity ^= _mm256_movemask_ps(neg) as u8;
                    }
                    unsat |= parity ^ *simd.syndrome_mask.get_unchecked(check);
                    if (active & !unsat) == 0 {
                        break;
                    }
                }
            }
        }
        let init_conv = active & !unsat;
        if init_conv != 0 {
            let mut bits = init_conv;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let dst = &mut simd.saved_posterior[lane * num_columns..(lane + 1) * num_columns];
                if !PATCHED {
                    dst.copy_from_slice(&self.prior_f32);
                } else {
                    for (col, out_val) in dst.iter_mut().enumerate() {
                        *out_val = simd.posterior[col][lane];
                    }
                }
            }
            converged |= init_conv;
            active &= !init_conv;
        }
        if active == 0 || self.options.max_iterations == 0 {
            let mut bits = active;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let dst = &mut simd.saved_posterior[lane * num_columns..(lane + 1) * num_columns];
                if !PATCHED {
                    dst.copy_from_slice(&self.prior_f32);
                } else {
                    for (col, out_val) in dst.iter_mut().enumerate() {
                        *out_val = simd.posterior[col][lane];
                    }
                }
            }
            return converged;
        }

        simd.c2v.fill([0.0; 8]);

        // SAFETY: AVX2 is required by the enclosing unsafe fn, and every slice
        // length is asserted above to match the CSR graph bounds.
        unsafe {
            let v_zero = _mm256_setzero_ps();
            let v_inf = _mm256_set1_ps(f32::INFINITY);
            let v_sign_bit = _mm256_set1_ps(-0.0f32);
            let v_scale = _mm256_set1_ps(scaling);
            let v_bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);

            for _ in 0..self.options.max_iterations {
                for check in 0..num_detectors {
                    let begin = *self.check_offsets.get_unchecked(check) as usize;
                    let end = *self.check_offsets.get_unchecked(check + 1) as usize;
                    let degree = end - begin;
                    if degree == 0 {
                        continue;
                    }
                    let syn_bits =
                        _mm256_set1_epi32(i32::from(*simd.syndrome_mask.get_unchecked(check)));
                    let syn_eq =
                        _mm256_cmpeq_epi32(_mm256_and_si256(syn_bits, v_bit_masks), v_bit_masks);
                    let mut v_neg = _mm256_and_ps(_mm256_castsi256_ps(syn_eq), v_sign_bit);
                    let mut v_min1 = v_inf;
                    let mut v_min2 = v_inf;
                    let mut v_arg = _mm256_setzero_si256();

                    for k in 0..degree {
                        let slot = begin + k;
                        let col = *self.slot_column.get_unchecked(slot) as usize;
                        let post = _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                        let old_c2v = _mm256_loadu_ps(simd.c2v.get_unchecked(slot).as_ptr());
                        let q = _mm256_sub_ps(post, old_c2v);
                        _mm256_storeu_ps(simd.q_buf.get_unchecked_mut(k).as_mut_ptr(), q);

                        let q_lt_zero = _mm256_cmp_ps(q, v_zero, _CMP_LT_OQ);
                        v_neg = _mm256_xor_ps(v_neg, _mm256_and_ps(q_lt_zero, v_sign_bit));
                        let mag = _mm256_andnot_ps(v_sign_bit, q);
                        let lt1 = _mm256_cmp_ps(mag, v_min1, _CMP_LT_OQ);
                        let lt2 = _mm256_cmp_ps(mag, v_min2, _CMP_LT_OQ);
                        let min2_else = _mm256_blendv_ps(v_min2, mag, lt2);
                        v_min2 = _mm256_blendv_ps(min2_else, v_min1, lt1);
                        v_min1 = _mm256_blendv_ps(v_min1, mag, lt1);
                        let v_k = _mm256_set1_epi32(k as i32);
                        v_arg = _mm256_blendv_epi8(v_arg, v_k, _mm256_castps_si256(lt1));
                    }

                    let s_min1 = _mm256_mul_ps(v_scale, v_min1);
                    let s_min2 = _mm256_mul_ps(v_scale, v_min2);

                    for k in 0..degree {
                        let slot = begin + k;
                        let col = *self.slot_column.get_unchecked(slot) as usize;
                        let q = _mm256_loadu_ps(simd.q_buf.get_unchecked(k).as_ptr());
                        let q_lt_zero = _mm256_cmp_ps(q, v_zero, _CMP_LT_OQ);
                        let sign = _mm256_xor_ps(v_neg, _mm256_and_ps(q_lt_zero, v_sign_bit));
                        let v_k = _mm256_set1_epi32(k as i32);
                        let is_arg = _mm256_castsi256_ps(_mm256_cmpeq_epi32(v_arg, v_k));
                        let mag = _mm256_blendv_ps(s_min1, s_min2, is_arg);
                        let new_c2v = _mm256_or_ps(mag, sign);
                        let new_post = _mm256_add_ps(q, new_c2v);
                        _mm256_storeu_ps(simd.c2v.get_unchecked_mut(slot).as_mut_ptr(), new_c2v);
                        _mm256_storeu_ps(
                            simd.posterior.get_unchecked_mut(col).as_mut_ptr(),
                            new_post,
                        );
                    }
                }

                let mut unsat = 0u8;
                for check in 0..num_detectors {
                    let begin = *self.check_offsets.get_unchecked(check) as usize;
                    let end = *self.check_offsets.get_unchecked(check + 1) as usize;
                    let mut parity = 0u8;
                    for slot in begin..end {
                        let col = *self.slot_column.get_unchecked(slot) as usize;
                        let post = _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                        let neg = _mm256_cmp_ps(post, v_zero, _CMP_LT_OQ);
                        parity ^= _mm256_movemask_ps(neg) as u8;
                    }
                    unsat |= parity ^ *simd.syndrome_mask.get_unchecked(check);
                    if (active & !unsat) == 0 {
                        break;
                    }
                }

                let newly = active & !unsat;
                if newly != 0 {
                    let mut bits = newly;
                    while bits != 0 {
                        let lane = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let dst =
                            &mut simd.saved_posterior[lane * num_columns..(lane + 1) * num_columns];
                        for (col, out_val) in dst.iter_mut().enumerate() {
                            *out_val = simd.posterior.get_unchecked(col)[lane];
                        }
                    }
                    converged |= newly;
                    active &= !newly;
                    if active == 0 {
                        return converged;
                    }
                }
            }

            let mut bits = active;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let dst = &mut simd.saved_posterior[lane * num_columns..(lane + 1) * num_columns];
                for (col, out_val) in dst.iter_mut().enumerate() {
                    *out_val = simd.posterior.get_unchecked(col)[lane];
                }
            }
        }
        converged
    }

    /// Flooding belief propagation in `f64`. Returns whether the hard decision,
    /// left in `s.solution`, satisfies the syndrome; `s.posterior` holds the
    /// final log-likelihood ratios either way.
    fn belief_propagation_flooding_f64(&self, prior: &[f64], s: &mut BpOsdScratch) -> bool {
        let nnz = self.slot_column.len();
        if s.v2c.len() != nnz {
            s.v2c.resize(nnz, 0.0);
            s.c2v.resize(nnz, 0.0);
            s.partial.resize(self.max_check_degree, 0.0);
        }
        s.posterior.copy_from_slice(prior);
        for (column, &llr) in prior.iter().enumerate() {
            s.solution[column] = u8::from(llr < 0.0);
        }
        if self.satisfies_syndrome(s) {
            return true;
        }
        for (slot, &column) in self.slot_column.iter().enumerate() {
            s.v2c[slot] = prior[column as usize];
        }
        for _ in 0..self.options.max_iterations {
            for check in 0..self.num_detectors {
                let begin = self.check_offsets[check] as usize;
                let end = self.check_offsets[check + 1] as usize;
                let flip = s.syndrome[check] != 0;
                match self.options.bp_method {
                    BpMethod::MinSum { scaling } => {
                        let mut negative = flip;
                        let mut min1 = f64::INFINITY;
                        let mut min2 = f64::INFINITY;
                        let mut arg = begin;
                        for slot in begin..end {
                            let q = s.v2c[slot];
                            negative ^= q < 0.0;
                            let magnitude = q.abs();
                            if magnitude < min1 {
                                min2 = min1;
                                min1 = magnitude;
                                arg = slot;
                            } else if magnitude < min2 {
                                min2 = magnitude;
                            }
                        }
                        for slot in begin..end {
                            let magnitude = if slot == arg { min2 } else { min1 };
                            let sign_negative = negative ^ (s.v2c[slot] < 0.0);
                            s.c2v[slot] = if sign_negative {
                                -scaling * magnitude
                            } else {
                                scaling * magnitude
                            };
                        }
                    }
                    BpMethod::ProductSum => {
                        let degree = end - begin;
                        let mut forward = 1.0;
                        for at in 0..degree {
                            s.partial[at] = forward;
                            forward *= (0.5 * s.v2c[begin + at]).tanh();
                        }
                        let mut backward = 1.0;
                        for at in (0..degree).rev() {
                            let product = (s.partial[at] * backward).clamp(-TANH_CLAMP, TANH_CLAMP);
                            let message = 2.0 * product.atanh();
                            s.c2v[begin + at] = if flip { -message } else { message };
                            backward *= (0.5 * s.v2c[begin + at]).tanh();
                        }
                    }
                }
            }
            for (column, &llr) in prior.iter().enumerate().take(self.num_columns) {
                let begin = self.column_offsets[column] as usize;
                let end = self.column_offsets[column + 1] as usize;
                let mut total = llr;
                for &slot in &self.column_slots[begin..end] {
                    total += s.c2v[slot as usize];
                }
                s.posterior[column] = total;
                s.solution[column] = u8::from(total < 0.0);
                for &slot in &self.column_slots[begin..end] {
                    s.v2c[slot as usize] = total - s.c2v[slot as usize];
                }
            }
            if self.satisfies_syndrome(s) {
                return true;
            }
        }
        false
    }

    fn satisfies_syndrome(&self, s: &BpOsdScratch) -> bool {
        (0..self.num_detectors).all(|check| {
            let begin = self.check_offsets[check] as usize;
            let end = self.check_offsets[check + 1] as usize;
            let parity = self.slot_column[begin..end]
                .iter()
                .fold(0u8, |acc, &column| acc ^ s.solution[column as usize]);
            parity == s.syndrome[check]
        })
    }

    /// A converged BP decision satisfies the syndrome but can carry a
    /// zero-syndrome cycle (a stabilizer or a logical) on top of a lighter
    /// solution. Rerun the OSD search restricted to the decision's support and
    /// the checks it touches, which keeps the cost proportional to its size.
    fn refine_support(&self, prior: &[f64], s: &mut BpOsdScratch) {
        let mut count = 0;
        for column in 0..self.num_columns {
            if s.solution[column] != 0 {
                s.order[count] = column as u32;
                count += 1;
            }
        }
        if count < 2 {
            return;
        }
        let posterior = &s.posterior;
        s.order[..count].sort_unstable_by(|&a, &b| {
            posterior[a as usize]
                .total_cmp(&posterior[b as usize])
                .then(a.cmp(&b))
        });
        s.row_stamp += 1;
        s.rows.clear();
        for &column in &s.order[..count] {
            let begin = self.column_offsets[column as usize] as usize;
            let end = self.column_offsets[column as usize + 1] as usize;
            for &slot in &self.column_slots[begin..end] {
                let check = self.slot_check[slot as usize] as usize;
                if s.row_mark[check] != s.row_stamp {
                    s.row_mark[check] = s.row_stamp;
                    s.row_local[check] = s.rows.len() as u32;
                    s.rows.push(check as u32);
                }
            }
        }
        let support_weight = |s: &BpOsdScratch| -> f64 {
            s.order[..count]
                .iter()
                .filter(|&&column| s.solution[column as usize] != 0)
                .map(|&column| prior[column as usize])
                .sum()
        };
        let decision_weight = support_weight(s);
        let max_rank = count.min(s.rows.len());
        let refined = self.ordered_statistics(prior, s, count, max_rank);
        debug_assert!(refined.is_ok(), "the BP decision explains the syndrome");
        if support_weight(s) > decision_weight {
            for &column in &s.order[..count] {
                s.solution[column as usize] = 1;
            }
        }
    }

    /// Reduce the submatrix on rows `s.rows` and columns `s.order[..count]`,
    /// with the syndrome as right-hand side, to reduced row-echelon form over
    /// GF(2), stopping after `max_rank` pivots. Returns the rank; pivot
    /// positions land in `s.pivot_position` and the reduced rows in `s.matrix`
    /// at a stride of `s.stride` words.
    fn eliminate(&self, s: &mut BpOsdScratch, count: usize, max_rank: usize) -> usize {
        let words = count.div_ceil(64).max(1);
        s.stride = words;
        let rows = s.rows.len();
        s.matrix[..rows * words].fill(0);
        for (position, &column) in s.order[..count].iter().enumerate() {
            let begin = self.column_offsets[column as usize] as usize;
            let end = self.column_offsets[column as usize + 1] as usize;
            for &slot in &self.column_slots[begin..end] {
                let local = s.row_local[self.slot_check[slot as usize] as usize] as usize;
                s.matrix[local * words + position / 64] |= 1u64 << (position % 64);
            }
        }
        for (local, &check) in s.rows.iter().enumerate() {
            s.rhs[local] = s.syndrome[check as usize];
        }

        let mut rank = 0;
        for position in 0..count {
            if rank == max_rank || rank == rows {
                break;
            }
            let word = position / 64;
            let bit = 1u64 << (position % 64);
            let Some(pivot) = (rank..rows).find(|&r| s.matrix[r * words + word] & bit != 0) else {
                continue;
            };
            if pivot != rank {
                for w in 0..words {
                    s.matrix.swap(pivot * words + w, rank * words + w);
                }
                s.rhs.swap(pivot, rank);
            }
            let (head, tail) = s.matrix.split_at_mut(rank * words);
            let (pivot_row, tail) = tail.split_at_mut(words);
            for (r, target) in head.chunks_exact_mut(words).enumerate() {
                if target[word] & bit != 0 {
                    for (t, p) in target.iter_mut().zip(pivot_row.iter()) {
                        *t ^= p;
                    }
                    s.rhs[r] ^= s.rhs[rank];
                }
            }
            for (offset, target) in tail[..(rows - rank - 1) * words]
                .chunks_exact_mut(words)
                .enumerate()
            {
                if target[word] & bit != 0 {
                    for (t, p) in target.iter_mut().zip(pivot_row.iter()) {
                        *t ^= p;
                    }
                    s.rhs[rank + 1 + offset] ^= s.rhs[rank];
                }
            }
            s.pivot_position[rank] = position as u32;
            rank += 1;
        }
        rank
    }

    /// Search the OSD candidates over columns `s.order[..count]` (sorted most
    /// likely error first) and rows `s.rows`, and write the least-weight
    /// solution over those columns into `s.solution`.
    fn ordered_statistics(
        &self,
        prior: &[f64],
        s: &mut BpOsdScratch,
        count: usize,
        max_rank: usize,
    ) -> std::result::Result<(), Unexplained> {
        let rank = self.eliminate(s, count, max_rank);
        if s.rhs[rank..s.rows.len()].iter().any(|&bit| bit != 0) {
            return Err(Unexplained);
        }

        let words = s.stride;
        let rank_words = rank.div_ceil(64);
        s.is_pivot[..count].fill(false);
        for &position in &s.pivot_position[..rank] {
            s.is_pivot[position as usize] = true;
        }
        s.free.clear();
        for position in 0..count {
            if !s.is_pivot[position] {
                s.free.push(position as u32);
            }
        }
        let candidates = match self.options.osd_method {
            OsdMethod::Zero => 0,
            OsdMethod::CombinationSweep { .. } => s.free.len(),
            OsdMethod::Exhaustive { order } => order.min(s.free.len()),
        };

        // Reduced pivot-row column of each candidate free position, packed over
        // pivot rows, and the right-hand side packed the same way.
        s.base[..rank_words].fill(0);
        for r in 0..rank {
            s.base[r / 64] |= u64::from(s.rhs[r]) << (r % 64);
        }
        s.columns[..candidates * rank_words].fill(0);
        for (candidate, &position) in s.free[..candidates].iter().enumerate() {
            let word = position as usize / 64;
            let shift = position as usize % 64;
            for r in 0..rank {
                let bit = (s.matrix[r * words + word] >> shift) & 1;
                s.columns[candidate * rank_words + r / 64] |= bit << (r % 64);
            }
        }

        let column_weight =
            |s: &BpOsdScratch, position: u32| prior[s.order[position as usize] as usize];
        let pivot_weight = |s: &BpOsdScratch, x: &[u64]| {
            let mut total = 0.0;
            for (w, &bits) in x.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let r = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    total += prior[s.order[s.pivot_position[r] as usize] as usize];
                }
            }
            total
        };

        s.trial[..rank_words].copy_from_slice(&s.base[..rank_words]);
        let mut best_weight = pivot_weight(s, &s.trial[..rank_words]);
        let mut best = Flips::None;
        match self.options.osd_method {
            OsdMethod::Zero => {}
            OsdMethod::CombinationSweep { order } => {
                for f in 0..candidates {
                    for w in 0..rank_words {
                        s.trial[w] = s.base[w] ^ s.columns[f * rank_words + w];
                    }
                    let weight =
                        column_weight(s, s.free[f]) + pivot_weight(s, &s.trial[..rank_words]);
                    if weight < best_weight {
                        best_weight = weight;
                        best = Flips::One(f);
                    }
                }
                let pairs = order.min(candidates);
                for f1 in 0..pairs {
                    for f2 in f1 + 1..pairs {
                        for w in 0..rank_words {
                            s.trial[w] = s.base[w]
                                ^ s.columns[f1 * rank_words + w]
                                ^ s.columns[f2 * rank_words + w];
                        }
                        let weight = column_weight(s, s.free[f1])
                            + column_weight(s, s.free[f2])
                            + pivot_weight(s, &s.trial[..rank_words]);
                        if weight < best_weight {
                            best_weight = weight;
                            best = Flips::Two(f1, f2);
                        }
                    }
                }
            }
            OsdMethod::Exhaustive { .. } => {
                // Gray-code walk: each step toggles one free column.
                let mut pattern = 0u32;
                for step in 1..1u32 << candidates {
                    let f = step.trailing_zeros() as usize;
                    pattern ^= 1 << f;
                    for w in 0..rank_words {
                        s.trial[w] ^= s.columns[f * rank_words + w];
                    }
                    let mut free_weight = 0.0;
                    let mut bits = pattern;
                    while bits != 0 {
                        free_weight += column_weight(s, s.free[bits.trailing_zeros() as usize]);
                        bits &= bits - 1;
                    }
                    let weight = free_weight + pivot_weight(s, &s.trial[..rank_words]);
                    if weight < best_weight {
                        best_weight = weight;
                        best = Flips::Pattern(pattern);
                    }
                }
            }
        }

        for &column in &s.order[..count] {
            s.solution[column as usize] = 0;
        }
        s.trial[..rank_words].copy_from_slice(&s.base[..rank_words]);
        let flip = |s: &mut BpOsdScratch, f: usize| {
            s.solution[s.order[s.free[f] as usize] as usize] = 1;
            for w in 0..rank_words {
                s.trial[w] ^= s.columns[f * rank_words + w];
            }
        };
        match best {
            Flips::None => {}
            Flips::One(f) => flip(s, f),
            Flips::Two(f1, f2) => {
                flip(s, f1);
                flip(s, f2);
            }
            Flips::Pattern(pattern) => {
                for f in 0..candidates {
                    if pattern >> f & 1 == 1 {
                        flip(s, f);
                    }
                }
            }
        }
        for r in 0..rank {
            let column = s.order[s.pivot_position[r] as usize] as usize;
            s.solution[column] = (s.trial[r / 64] >> (r % 64)) as u8 & 1;
        }
        Ok(())
    }

    /// Localized Statistics Decoding (BP+LSD, Hillmann et al.,
    /// <https://arxiv.org/abs/2406.18655>): grow detector clusters from defect
    /// frontiers in ascending posterior LLR order using an incremental GF(2)
    /// column space basis, then run [`Self::ordered_statistics`] independently
    /// on each cluster's interior columns.
    fn localized_statistics_decode(
        &self,
        prior: &[f64],
        s: &mut BpOsdScratch,
    ) -> std::result::Result<(), Unexplained> {
        let rows = self.num_detectors;
        let cols = self.num_columns;
        s.ensure_lsd(rows, cols);

        for (rank, &col) in s.order[..cols].iter().enumerate() {
            s.lsd_col_rank[col as usize] = rank as u32;
        }
        s.lsd_consumed[..cols].fill(false);
        s.lsd_in_heap[..cols].fill(false);
        s.lsd_heap.clear();
        s.solution.fill(0);

        let mut num_invalid = 0usize;
        for d in 0..rows {
            s.lsd_parent[d] = d as u32;
            s.lsd_checks[d].clear();
            s.lsd_checks[d].push(d as u32);
            s.lsd_rem[d].clear();
            s.lsd_basis[d].clear();
            if s.syndrome[d] != 0 {
                s.lsd_rem[d].push(d as u32);
                s.lsd_has_defect[d] = true;
                num_invalid += 1;
                let begin = self.check_offsets[d] as usize;
                let end = self.check_offsets[d + 1] as usize;
                for &col in &self.slot_column[begin..end] {
                    let c = col as usize;
                    if !s.lsd_in_heap[c] {
                        s.lsd_in_heap[c] = true;
                        s.lsd_heap.push(Reverse((s.lsd_col_rank[c], col)));
                    }
                }
            } else {
                s.lsd_has_defect[d] = false;
            }
        }

        while num_invalid > 0 {
            let Some(Reverse((_, col_u32))) = s.lsd_heap.pop() else {
                return Err(Unexplained);
            };
            let column = col_u32 as usize;
            s.lsd_in_heap[column] = false;
            if s.lsd_consumed[column] {
                continue;
            }

            let begin = self.column_offsets[column] as usize;
            let end = self.column_offsets[column + 1] as usize;
            if begin == end {
                continue;
            }

            let mut touches_invalid = false;
            for &slot in &self.column_slots[begin..end] {
                let d = self.slot_check[slot as usize] as usize;
                let root = uf_find(&mut s.lsd_parent, d);
                if !s.lsd_rem[root].is_empty() {
                    touches_invalid = true;
                    break;
                }
            }
            if !touches_invalid {
                continue;
            }

            s.lsd_consumed[column] = true;
            s.lsd_absorbed_valid.clear();

            let first_d = self.slot_check[self.column_slots[begin] as usize] as usize;
            let mut root = uf_find(&mut s.lsd_parent, first_d);
            for &slot in &self.column_slots[begin + 1..end] {
                let d = self.slot_check[slot as usize] as usize;
                let other = uf_find(&mut s.lsd_parent, d);
                if other == root {
                    continue;
                }
                let root_invalid = !s.lsd_rem[root].is_empty();
                let other_invalid = !s.lsd_rem[other].is_empty();
                if !root_invalid {
                    s.lsd_absorbed_valid.extend_from_slice(&s.lsd_checks[root]);
                }
                if !other_invalid {
                    s.lsd_absorbed_valid.extend_from_slice(&s.lsd_checks[other]);
                }

                let (dst, src) = if s.lsd_checks[root].len() >= s.lsd_checks[other].len() {
                    (root, other)
                } else {
                    (other, root)
                };
                s.lsd_parent[src] = dst as u32;
                s.lsd_has_defect[dst] |= s.lsd_has_defect[src];
                s.lsd_has_defect[src] = false;
                let mut moved_checks = std::mem::take(&mut s.lsd_checks[src]);
                s.lsd_checks[dst].append(&mut moved_checks);
                let moved_rem = std::mem::take(&mut s.lsd_rem[src]);
                xor_sorted_u32(&s.lsd_rem[dst], &moved_rem, &mut s.lsd_tmp);
                std::mem::swap(&mut s.lsd_rem[dst], &mut s.lsd_tmp);
                reduce_with_basis(&mut s.lsd_rem[dst], &s.lsd_basis, &mut s.lsd_tmp);
                let now_invalid = !s.lsd_rem[dst].is_empty();
                num_invalid = num_invalid - usize::from(root_invalid) - usize::from(other_invalid)
                    + usize::from(now_invalid);
                root = dst;
            }

            s.lsd_vec.clear();
            for &slot in &self.column_slots[begin..end] {
                s.lsd_vec.push(self.slot_check[slot as usize]);
            }
            if !s.lsd_vec.is_sorted() {
                s.lsd_vec.sort_unstable();
            }
            reduce_with_basis(&mut s.lsd_vec, &s.lsd_basis, &mut s.lsd_tmp);
            if let Some(&pivot) = s.lsd_vec.first() {
                std::mem::swap(&mut s.lsd_basis[pivot as usize], &mut s.lsd_vec);
                let was_invalid = !s.lsd_rem[root].is_empty();
                if was_invalid {
                    reduce_with_basis(&mut s.lsd_rem[root], &s.lsd_basis, &mut s.lsd_tmp);
                    if s.lsd_rem[root].is_empty() {
                        num_invalid -= 1;
                    }
                }
            }

            if !s.lsd_rem[root].is_empty() {
                for idx in 0..s.lsd_absorbed_valid.len() {
                    let d = s.lsd_absorbed_valid[idx] as usize;
                    let c_begin = self.check_offsets[d] as usize;
                    let c_end = self.check_offsets[d + 1] as usize;
                    for &col in &self.slot_column[c_begin..c_end] {
                        let c = col as usize;
                        if !s.lsd_consumed[c] && !s.lsd_in_heap[c] {
                            s.lsd_in_heap[c] = true;
                            s.lsd_heap.push(Reverse((s.lsd_col_rank[c], col)));
                        }
                    }
                }
            }
        }

        for r in 0..rows {
            if s.lsd_parent[r] as usize != r || !s.lsd_has_defect[r] {
                continue;
            }
            s.row_stamp += 1;
            s.rows.clear();
            for &d in &s.lsd_checks[r] {
                s.row_mark[d as usize] = s.row_stamp;
                s.row_local[d as usize] = s.rows.len() as u32;
                s.rows.push(d);
            }

            s.lsd_col_stamp += 1;
            let mut count = 0usize;
            for idx in 0..s.rows.len() {
                let d = s.rows[idx] as usize;
                let begin = self.check_offsets[d] as usize;
                let end = self.check_offsets[d + 1] as usize;
                for &col in &self.slot_column[begin..end] {
                    let col_usize = col as usize;
                    if s.lsd_col_mark[col_usize] == s.lsd_col_stamp {
                        continue;
                    }
                    s.lsd_col_mark[col_usize] = s.lsd_col_stamp;
                    let c_begin = self.column_offsets[col_usize] as usize;
                    let c_end = self.column_offsets[col_usize + 1] as usize;
                    let interior = self.column_slots[c_begin..c_end].iter().all(|&slot| {
                        s.row_mark[self.slot_check[slot as usize] as usize] == s.row_stamp
                    });
                    if interior {
                        s.order[count] = col;
                        count += 1;
                    }
                }
            }

            let posterior = &s.posterior;
            s.order[..count].sort_unstable_by(|&a, &b| {
                posterior[a as usize]
                    .total_cmp(&posterior[b as usize])
                    .then(a.cmp(&b))
            });
            let max_rank = count.min(s.rows.len());
            self.ordered_statistics(prior, s, count, max_rank)?;
        }
        Ok(())
    }
}

#[inline]
fn uf_find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        let gp = parent[parent[x] as usize];
        parent[x] = gp;
        x = gp as usize;
    }
    x
}

fn xor_sorted_u32(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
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
}

fn reduce_with_basis(vec: &mut Vec<u32>, basis: &[Vec<u32>], tmp: &mut Vec<u32>) {
    while let Some(&pivot) = vec.first() {
        let row = &basis[pivot as usize];
        if row.is_empty() {
            break;
        }
        xor_sorted_u32(vec, row, tmp);
        std::mem::swap(vec, tmp);
    }
}

/// Free-column flips of the best OSD candidate.
#[derive(Debug, Clone, Copy)]
enum Flips {
    None,
    One(usize),
    Two(usize, usize),
    Pattern(u32),
}

/// A syndrome outside the check matrix's column space.
#[derive(Debug)]
pub(super) struct Unexplained;

impl ShotDecoder for BpOsdDecoder {
    type Scratch = BpOsdScratch;
    type Failure = Unexplained;
    #[cfg(feature = "parallel")]
    const PARALLEL_SHOT_THRESHOLD: usize = 64;
    #[cfg(feature = "parallel")]
    const SHOT_CHUNK: usize = 16;

    fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    fn num_observables(&self) -> usize {
        self.num_observables
    }

    fn scratch(&self) -> BpOsdScratch {
        BpOsdScratch::new(self)
    }

    fn decode_shot(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        scratch: &mut BpOsdScratch,
    ) -> std::result::Result<(), Unexplained> {
        self.solve_shot(row, out_row, scratch).map(|_| ())
    }

    fn failure_error(_: Unexplained, shot: usize) -> PrismError {
        PrismError::InvalidParameter {
            message: format!(
                "shot {shot}: the syndrome lies outside the column space of the model's \
                 check matrix, so it is impossible under the model"
            ),
        }
    }
}

/// Reusable per-shot BP and OSD/LSD buffers, sized once from the decoder.
pub(super) struct BpOsdScratch {
    syndrome: Vec<u8>,
    v2c: Vec<f64>,
    c2v: Vec<f64>,
    partial: Vec<f64>,
    posterior_f32: Vec<f32>,
    c2v_f32: Vec<f32>,
    q_buf_f32: Vec<f32>,
    posterior: Vec<f64>,
    solution: Vec<u8>,
    order: Vec<u32>,
    rows: Vec<u32>,
    row_local: Vec<u32>,
    row_mark: Vec<u64>,
    row_stamp: u64,
    stride: usize,
    matrix: Vec<u64>,
    rhs: Vec<u8>,
    pivot_position: Vec<u32>,
    is_pivot: Vec<bool>,
    free: Vec<u32>,
    base: Vec<u64>,
    trial: Vec<u64>,
    columns: Vec<u64>,
    lsd_parent: Vec<u32>,
    lsd_checks: Vec<Vec<u32>>,
    lsd_rem: Vec<Vec<u32>>,
    lsd_has_defect: Vec<bool>,
    lsd_basis: Vec<Vec<u32>>,
    lsd_col_rank: Vec<u32>,
    lsd_consumed: Vec<bool>,
    lsd_in_heap: Vec<bool>,
    lsd_heap: BinaryHeap<Reverse<(u32, u32)>>,
    lsd_absorbed_valid: Vec<u32>,
    lsd_vec: Vec<u32>,
    lsd_tmp: Vec<u32>,
    lsd_col_mark: Vec<u64>,
    lsd_col_stamp: u64,
}

impl BpOsdScratch {
    fn use_all_rows(&mut self) {
        self.rows.clear();
        for (check, local) in self.row_local.iter_mut().enumerate() {
            *local = check as u32;
            self.rows.push(check as u32);
        }
    }

    fn ensure_lsd(&mut self, rows: usize, cols: usize) {
        if self.lsd_parent.len() == rows && self.lsd_col_mark.len() == cols {
            return;
        }
        self.lsd_parent = vec![0; rows];
        self.lsd_checks = (0..rows).map(|_| Vec::with_capacity(4)).collect();
        self.lsd_rem = (0..rows).map(|_| Vec::with_capacity(4)).collect();
        self.lsd_has_defect = vec![false; rows];
        self.lsd_basis = (0..rows).map(|_| Vec::new()).collect();
        self.lsd_col_rank = vec![0; cols];
        self.lsd_consumed = vec![false; cols];
        self.lsd_in_heap = vec![false; cols];
        self.lsd_heap = BinaryHeap::with_capacity(cols.min(256));
        self.lsd_absorbed_valid = Vec::with_capacity(16);
        self.lsd_vec = Vec::with_capacity(16);
        self.lsd_tmp = Vec::with_capacity(16);
        self.lsd_col_mark = vec![0; cols];
        self.lsd_col_stamp = 0;
    }

    fn new(decoder: &BpOsdDecoder) -> Self {
        let rows = decoder.num_detectors;
        let columns = decoder.num_columns;
        let nnz = decoder.slot_column.len();
        let row_words = columns.div_ceil(64);
        let rank_words = rows.min(columns).div_ceil(64);
        let layered_f32 = matches!(decoder.options.bp_method, BpMethod::MinSum { .. })
            && nnz >= MIN_NNZ_FOR_LAYERED_BP;
        Self {
            syndrome: vec![0; rows],
            v2c: if layered_f32 {
                Vec::new()
            } else {
                vec![0.0; nnz]
            },
            c2v: if layered_f32 {
                Vec::new()
            } else {
                vec![0.0; nnz]
            },
            partial: if layered_f32 {
                Vec::new()
            } else {
                vec![0.0; decoder.max_check_degree]
            },
            posterior_f32: if layered_f32 {
                vec![0.0; columns]
            } else {
                Vec::new()
            },
            c2v_f32: if layered_f32 {
                vec![0.0; nnz]
            } else {
                Vec::new()
            },
            q_buf_f32: if layered_f32 {
                vec![0.0; decoder.max_check_degree]
            } else {
                Vec::new()
            },
            posterior: vec![0.0; columns],
            solution: vec![0; columns],
            order: vec![0; columns],
            rows: Vec::with_capacity(rows),
            row_local: vec![0; rows],
            row_mark: vec![0; rows],
            row_stamp: 0,
            stride: row_words,
            matrix: vec![0; rows * row_words.max(1)],
            rhs: vec![0; rows],
            pivot_position: vec![0; rows.min(columns)],
            is_pivot: vec![false; columns],
            free: Vec::with_capacity(columns),
            base: vec![0; rank_words],
            trial: vec![0; rank_words],
            columns: vec![0; columns * rank_words],
            lsd_parent: Vec::new(),
            lsd_checks: Vec::new(),
            lsd_rem: Vec::new(),
            lsd_has_defect: Vec::new(),
            lsd_basis: Vec::new(),
            lsd_col_rank: Vec::new(),
            lsd_consumed: Vec::new(),
            lsd_in_heap: Vec::new(),
            lsd_heap: BinaryHeap::new(),
            lsd_absorbed_valid: Vec::new(),
            lsd_vec: Vec::new(),
            lsd_tmp: Vec::new(),
            lsd_col_mark: Vec::new(),
            lsd_col_stamp: 0,
        }
    }
}

/// Reusable scratch buffers for AVX2 layered `f32` BP.
struct BpOsdSimdScratch {
    #[cfg(target_arch = "x86_64")]
    posterior: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    c2v: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    q_buf: Vec<[f32; 8]>,
    #[cfg(target_arch = "x86_64")]
    syndrome_mask: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    saved_posterior: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
impl BpOsdSimdScratch {
    fn new(decoder: &BpOsdDecoder) -> Self {
        let columns = decoder.num_columns;
        let nnz = decoder.slot_column.len();
        Self {
            posterior: vec![[0.0; 8]; columns],
            c2v: vec![[0.0; 8]; nnz],
            q_buf: vec![[0.0; 8]; decoder.max_check_degree],
            syndrome_mask: vec![0; decoder.num_detectors],
            saved_posterior: vec![0.0; 8 * columns],
        }
    }
}

#[cfg(test)]
mod tests;
