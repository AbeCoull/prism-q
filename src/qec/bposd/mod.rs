//! Belief propagation with ordered-statistics (BP+OSD), localized-statistics
//! (BP+LSD), and disordered memory Relay-BP over detector error models,
//! hypergraph mechanisms included.
//!
//! References: Panteleev and Kalachev (<https://arxiv.org/abs/1904.02703>),
//! Roffe et al. (<https://arxiv.org/abs/2005.07016>), Hillmann et al.
//! (<https://arxiv.org/abs/2406.18655>), Muller et al.
//! (<https://arxiv.org/abs/2507.11449>), Wu, Kolkowitz, Puri, and Thompson
//! (<https://arxiv.org/abs/2201.03540>), and Delfosse and Zemor
//! (<https://arxiv.org/abs/1703.01517>).

mod bp;
#[cfg(feature = "gpu")]
mod gpu;
mod herald;
mod osd;
mod scratch;

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use self::herald::{BpOsdHeraldTable, NO_HERALD_LLR};
pub(crate) use self::scratch::BpOsdScratch;
use super::DetectorErrorModel;
use super::decoder::{ShotDecoder, decode_batch, logical_error_rate};
use super::dem::symptom_label;
use super::splitting::{SplittingEstimate, SplittingOptions, estimate_splitting};
use crate::error::{PrismError, Result};
use crate::sim::compiled::PackedShots;

/// Largest exhaustive OSD order: `2^order` candidate patterns per shot.
const MAX_EXHAUSTIVE_ORDER: usize = 24;
/// Bound on `|tanh|` products before `atanh`, keeping product-sum messages finite.
pub(super) const TANH_CLAMP: f64 = 1.0 - 1e-15;
/// Minimum Tanner graph nonzeros before switching min-sum from scalar `f64`
/// flooding to layered `f32` and AVX2 batching.
const MIN_NNZ_FOR_LAYERED_BP: usize = 512;

/// Per-lane CSR slice of `(column, llr)` patches for 8-wide SIMD BP.
#[cfg(target_arch = "x86_64")]
pub(super) type SimdLanePatches<'a> = (&'a [usize; 9], &'a [(u32, f64)]);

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
    pub(super) num_detectors: usize,
    pub(super) num_observables: usize,
    pub(super) obs_words: usize,
    pub(super) num_columns: usize,
    pub(super) rank: usize,
    pub(super) check_offsets: Vec<u32>,
    pub(super) slot_column: Vec<u32>,
    pub(super) column_offsets: Vec<u32>,
    pub(super) column_slots: Vec<u32>,
    pub(super) slot_check: Vec<u32>,
    pub(super) prior: Vec<f64>,
    pub(super) prior_f32: Vec<f32>,
    pub(super) column_obs: Vec<u64>,
    pub(super) nonnegative_priors: bool,
    pub(super) max_check_degree: usize,
    pub(super) options: BpOsdOptions,
    pub(super) localized_statistics: bool,
    pub(super) relay_legs: usize,
    herald: Option<Box<BpOsdHeraldTable>>,
    #[cfg(feature = "gpu")]
    gpu: Option<std::sync::Arc<gpu::GpuBpContext>>,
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
            relay_legs: 0,
            herald: None,
            #[cfg(feature = "gpu")]
            gpu: None,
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

    /// Set the number of disordered memory Relay-BP legs run after an unconverged
    /// initial BP pass (Muller et al., <https://arxiv.org/abs/2507.11449>).
    ///
    /// Each leg assigns deterministic column memory weights in `[-0.24, 0.66]`
    /// to break symmetric trapping sets on degenerate qLDPC codes before falling
    /// back to OSD or LSD. Zero (the default) disables Relay-BP.
    pub fn with_relay_legs(mut self, legs: usize) -> Self {
        self.relay_legs = legs;
        self
    }

    /// Number of disordered memory Relay-BP legs run after an unconverged BP pass.
    pub fn relay_legs(&self) -> usize {
        self.relay_legs
    }

    /// Opt in to GPU SMEM fp16 Relay-BP decoding on `context`.
    ///
    /// Eligible min-sum batches run one shot per CTA inside dynamic shared memory
    /// (capped at 96 KiB) with CPU OSD/LSD completion for unconverged shots. Graphs
    /// exceeding the shared memory limit, small batches, product-sum, and heralded
    /// decoders fall back automatically to CPU.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, context: std::sync::Arc<crate::gpu::GpuContext>) -> Self {
        self.gpu = Some(std::sync::Arc::new(gpu::GpuBpContext::new(context)));
        self
    }

    #[inline(always)]
    pub(super) fn use_layered_min_sum(&self) -> bool {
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
        #[cfg(feature = "gpu")]
        if let Some(decoded) = self.try_decode_packed_gpu(detectors)? {
            return Ok(decoded);
        }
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
    pub(super) fn solve_shot(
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

    pub(super) fn finish_after_bp(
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

#[cfg(test)]
mod tests;
