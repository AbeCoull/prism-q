//! Herald-aware dynamic erasure decoding for [`BpOsdDecoder`].
//!
//! Each shot with fired heralds patches only the affected column LLRs in
//! `O(|H_fired|)` time, runs the same flooding, layered `f32`, or AVX2 8-wide
//! layered `f32` BP kernel (plus OSD or LSD), and restores the touched columns.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

#[cfg(feature = "parallel")]
use super::scratch::BpOsdSimdScratch;
use super::{
    BpMethod, BpOsdDecoder, BpOsdOptions, BpOsdScratch, MAX_EXHAUSTIVE_ORDER, OsdMethod,
    Unexplained,
};
use crate::error::{PrismError, Result};
use crate::qec::decoder::{
    HeraldPatchScratch, HeraldedShotDecoder, PackedShotsExt, ShotDecoder, decode_heralded_batch,
    decode_heralded_shot, logical_error_rate, patch_heralds_into, validate_heralded_inputs,
};
use crate::qec::dem::symptom_label;
use crate::qec::herald_dem::{HeraldedDem, compose_independent};
use crate::sim::compiled::PackedShots;

/// Finite sentinel LLR for an unheralded erasure-only column (`p_bg == 0.0`).
/// Keeps `f32` and `f64` min-sum messages finite and NaN-free (`exp(-50) ~ 2e-22`).
pub(super) const NO_HERALD_LLR: f64 = 50.0;

#[inline]
pub(super) fn prob_to_llr_clamped(p: f64) -> f64 {
    if p <= 0.0 {
        NO_HERALD_LLR
    } else if p >= 1.0 {
        -NO_HERALD_LLR
    } else if p == 0.5 {
        0.0
    } else {
        ((1.0 - p) / p).ln().clamp(-NO_HERALD_LLR, NO_HERALD_LLR)
    }
}

/// Per-herald sparse column patch table attached to a herald-aware [`BpOsdDecoder`].
#[derive(Debug, Clone)]
pub(super) struct BpOsdHeraldTable {
    pub(super) bg_prob: Vec<f64>,
    pub(super) num_heralds: usize,
    pub(super) herald_col_offsets: Vec<u32>,
    pub(super) herald_col_targets: Vec<(u32, f64)>,
}

/// Reusable per-shot LLR patch buffers, allocated only for heralded decoding.
pub(in crate::qec) struct BpOsdHeraldScratch {
    pub(super) shot_prior: Vec<f64>,
    pub(super) shot_prior_f32: Vec<f32>,
    pub(super) patch: HeraldPatchScratch,
}

impl BpOsdHeraldScratch {
    fn new(decoder: &BpOsdDecoder, table: &BpOsdHeraldTable) -> Self {
        let layered_f32 = decoder.use_layered_min_sum();
        Self {
            shot_prior: decoder.prior.clone(),
            shot_prior_f32: if layered_f32 {
                decoder.prior_f32.clone()
            } else {
                Vec::new()
            },
            patch: HeraldPatchScratch::new(&table.bg_prob),
        }
    }
}

impl BpOsdDecoder {
    /// Compile a herald-aware BP+OSD decoder with [`BpOsdOptions::default`].
    ///
    /// # Errors
    ///
    /// As [`Self::with_heralded_options`].
    pub fn from_heralded_model(dem: &HeraldedDem) -> Result<Self> {
        Self::with_heralded_options(dem, BpOsdOptions::default())
    }

    /// Compile a herald-aware BP+OSD decoder from a [`HeraldedDem`].
    ///
    /// Columns with zero background probability (erasure-only mechanisms) stay in the
    /// check matrix with a finite sentinel prior LLR (`50.0`) when unheralded and are
    /// updated per shot to exact conditional LLRs whenever a targeting herald fires.
    /// Combine with [`Self::with_localized_statistics`] to enable herald-aware BP+LSD.
    ///
    /// # Errors
    ///
    /// Rejects probabilities outside `[0, 1)`, min-sum scaling outside `(0, 1]`, or
    /// exhaustive OSD orders above 24.
    pub fn with_heralded_options(dem: &HeraldedDem, options: BpOsdOptions) -> Result<Self> {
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

        let model = dem.static_model();
        let bg_probs = dem.background_probabilities();
        let mut has_herald = vec![false; model.num_mechanisms()];
        for &(m_idx, q) in dem.herald_targets() {
            if q > 0.0 {
                has_herald[m_idx as usize] = true;
            }
        }

        let mut columns: Vec<(&[usize], f64, f64, &[usize])> = Vec::new();
        let mut slots: HashMap<&[usize], usize> = HashMap::new();
        let mut mech_to_col: Vec<Option<u32>> = vec![None; model.num_mechanisms()];

        for (m_idx, mechanism) in model.mechanisms().iter().enumerate() {
            let p_static = mechanism.probability();
            let p_bg = bg_probs[m_idx];
            if !(0.0..1.0).contains(&p_static) || !(0.0..1.0).contains(&p_bg) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "mechanism `{}` has probability ({p_static}, bg={p_bg}) outside [0, 1)",
                        symptom_label(mechanism)
                    ),
                });
            }
            if (p_static == 0.0 && p_bg == 0.0 && !has_herald[m_idx])
                || mechanism.detectors().is_empty()
            {
                continue;
            }
            match slots.entry(mechanism.detectors()) {
                Entry::Occupied(slot) => {
                    let col_idx = *slot.get();
                    mech_to_col[m_idx] = Some(col_idx as u32);
                    let column = &mut columns[col_idx];
                    if p_static > column.1 {
                        column.1 = p_static;
                        column.2 = p_bg;
                        column.3 = mechanism.observables();
                    }
                }
                Entry::Vacant(slot) => {
                    let col_idx = columns.len();
                    slot.insert(col_idx);
                    mech_to_col[m_idx] = Some(col_idx as u32);
                    columns.push((
                        mechanism.detectors(),
                        p_static,
                        p_bg,
                        mechanism.observables(),
                    ));
                }
            }
        }

        let col_slices: Vec<(&[usize], f64, &[usize])> = columns
            .iter()
            .map(|&(dets, _, p_bg, obs)| (dets, p_bg, obs))
            .collect();
        let bg_prob: Vec<f64> = columns.iter().map(|&(_, _, p_bg, _)| p_bg).collect();
        let mut decoder = Self::from_columns(
            model.num_detectors(),
            model.num_observables(),
            &col_slices,
            options,
        );

        let num_heralds = dem.num_heralds();
        if num_heralds > 0 {
            let mut herald_col_offsets = Vec::with_capacity(num_heralds + 1);
            let mut herald_col_targets: Vec<(u32, f64)> = Vec::new();
            herald_col_offsets.push(0u32);
            let h_off = dem.herald_offsets();
            let h_tgt = dem.herald_targets();
            for h in 0..num_heralds {
                let start = herald_col_targets.len();
                for &(m_idx, q) in &h_tgt[h_off[h] as usize..h_off[h + 1] as usize] {
                    if let Some(col) = mech_to_col[m_idx as usize] {
                        if let Some((_, existing)) = herald_col_targets[start..]
                            .iter_mut()
                            .find(|(c, _)| *c == col)
                        {
                            *existing = compose_independent(*existing, q);
                        } else {
                            herald_col_targets.push((col, q));
                        }
                    }
                }
                herald_col_offsets.push(herald_col_targets.len() as u32);
            }
            decoder.herald = Some(Box::new(BpOsdHeraldTable {
                bg_prob,
                num_heralds,
                herald_col_offsets,
                herald_col_targets,
            }));
        }
        Ok(decoder)
    }

    /// Number of herald columns expected by [`Self::decode_packed_heralded`] and
    /// [`Self::decode_shot_heralded`]; `0` for decoders built from a static model.
    pub fn num_heralds(&self) -> usize {
        self.herald.as_ref().map_or(0, |h| h.num_heralds)
    }

    /// Decode one shot given detector syndrome bits and herald bits.
    ///
    /// # Errors
    ///
    /// Rejects mismatched `syndrome` or `heralds` lengths and syndromes outside the
    /// column space of the check matrix.
    pub fn decode_shot_heralded(&self, syndrome: &[bool], heralds: &[bool]) -> Result<Vec<bool>> {
        decode_heralded_shot(self, syndrome, heralds)
    }

    /// Decode packed detector samples with per-shot herald bits (`heralds` has one
    /// column per herald in the [`HeraldedDem`]).
    ///
    /// # Errors
    ///
    /// Rejects detector width, herald width, or shot-count mismatches, and any syndrome
    /// outside the column space of the check matrix.
    pub fn decode_packed_heralded(
        &self,
        detectors: &PackedShots,
        heralds: &PackedShots,
    ) -> Result<PackedShots> {
        let expected_heralds = self.num_heralds();
        validate_heralded_inputs(self.num_detectors, expected_heralds, detectors, heralds)?;
        let Some(table) = self.herald.as_deref() else {
            return self.decode_packed(detectors);
        };

        if let BpMethod::MinSum { scaling } = self.options.bp_method
            && self.use_layered_min_sum()
            && self.num_detectors > 0
            && self.num_columns > 0
        {
            let num_shots = detectors.num_shots();
            let m_words = self.num_detectors.div_ceil(64);
            let h_words = table.num_heralds.div_ceil(64);
            let det_rows = detectors.as_shot_major();
            let herald_rows = heralds.as_shot_major();
            let out_words = self.obs_words;
            let mut out = vec![0u64; num_shots * out_words];
            let scaling = scaling as f32;
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;

            #[cfg(feature = "parallel")]
            if num_shots >= Self::PARALLEL_SHOT_THRESHOLD
                && out_words > 0
                && rayon::current_num_threads() > 1
            {
                use rayon::prelude::*;
                let det_rows = det_rows.as_ref();
                let herald_rows = herald_rows.as_ref();
                let chunk_shots = if num_shots <= 512 { 8 } else { 16 };
                let failure = out
                    .par_chunks_mut(chunk_shots * out_words)
                    .enumerate()
                    .map_init(
                        || {
                            (
                                self.scratch(),
                                BpOsdHeraldScratch::new(self, table),
                                None::<BpOsdSimdScratch>,
                            )
                        },
                        |(scratch, h_scratch, simd), (chunk, chunk_out)| {
                            let start = chunk * chunk_shots;
                            let count = chunk_out.len() / out_words;
                            self.decode_chunk_layered_min_sum::<true>(
                                det_rows,
                                m_words,
                                start,
                                count,
                                chunk_out,
                                out_words,
                                scaling,
                                use_avx2,
                                scratch,
                                simd,
                                Some((table, herald_rows, h_words, h_scratch)),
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
            let mut h_scratch = BpOsdHeraldScratch::new(self, table);
            let mut simd = None;
            if let Some((shot, failure)) = self.decode_chunk_layered_min_sum::<true>(
                &det_rows,
                m_words,
                0,
                num_shots,
                &mut out,
                out_words,
                scaling,
                use_avx2,
                &mut scratch,
                &mut simd,
                Some((table, &herald_rows, h_words, &mut h_scratch)),
            ) {
                return Err(Self::failure_error(failure, shot));
            }
            return Ok(PackedShots::from_shot_major(
                out,
                num_shots,
                self.num_observables,
            ));
        }

        decode_heralded_batch(self, detectors, heralds)
    }

    /// Decode `detectors` with per-shot `heralds` and return the fraction of shots whose
    /// predicted flips differ from `observables` in any observable; `0.0` for no shots.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_packed_heralded`], and `observables` must hold one bit per
    /// observable for the same shot count.
    pub fn logical_error_rate_heralded(
        &self,
        detectors: &PackedShots,
        heralds: &PackedShots,
        observables: &PackedShots,
    ) -> Result<f64> {
        logical_error_rate(
            &self.decode_packed_heralded(detectors, heralds)?,
            observables,
        )
    }

    #[inline]
    fn apply_heralds(
        &self,
        table: &BpOsdHeraldTable,
        h_row: &[u64],
        hs: &mut BpOsdHeraldScratch,
    ) -> bool {
        if !patch_heralds_into(
            h_row,
            table.num_heralds,
            &table.herald_col_offsets,
            &table.herald_col_targets,
            &table.bg_prob,
            &mut hs.patch,
        ) {
            return false;
        }
        let mut any_neg = false;
        let has_f32 = !hs.shot_prior_f32.is_empty();
        for &col in &hs.patch.touched {
            let c = col as usize;
            let llr = prob_to_llr_clamped(hs.patch.prob[c]);
            any_neg |= llr < 0.0;
            hs.shot_prior[c] = llr;
            if has_f32 {
                hs.shot_prior_f32[c] = llr as f32;
            }
        }
        any_neg
    }

    #[inline]
    fn restore_heralds(&self, hs: &mut BpOsdHeraldScratch) {
        if hs.patch.touched.is_empty() {
            return;
        }
        let has_f32 = !hs.shot_prior_f32.is_empty();
        for &col in &hs.patch.touched {
            let c = col as usize;
            hs.shot_prior[c] = self.prior[c];
            if has_f32 {
                hs.shot_prior_f32[c] = self.prior_f32[c];
            }
        }
        hs.patch.touched.clear();
    }

    pub(super) fn solve_shot_heralded(
        &self,
        table: &BpOsdHeraldTable,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        s: &mut BpOsdScratch,
        hs: &mut BpOsdHeraldScratch,
    ) -> std::result::Result<f64, Unexplained> {
        let has_neg = self.apply_heralds(table, h_row, hs);
        if hs.patch.touched.is_empty() {
            return self.solve_shot(row, out_row, s);
        }
        let mut any = false;
        for (d, bit) in s.syndrome.iter_mut().enumerate() {
            *bit = (row[d / 64] >> (d % 64)) as u8 & 1;
            any |= *bit != 0;
        }
        s.solution.fill(0);
        if !any && self.nonnegative_priors && !has_neg {
            self.restore_heralds(hs);
            return Ok(0.0);
        }
        let converged = self.belief_propagation(&hs.shot_prior, &hs.shot_prior_f32, s);
        let res = self.finish_after_bp(
            &hs.shot_prior,
            converged,
            any,
            self.nonnegative_priors && !has_neg,
            out_row,
            s,
        );
        self.restore_heralds(hs);
        res
    }
}

impl HeraldedShotDecoder for BpOsdDecoder {
    type HeraldScratch = BpOsdHeraldScratch;

    fn num_heralds(&self) -> usize {
        BpOsdDecoder::num_heralds(self)
    }

    fn herald_scratch(&self) -> Option<BpOsdHeraldScratch> {
        self.herald
            .as_deref()
            .map(|table| BpOsdHeraldScratch::new(self, table))
    }

    fn decode_shot_heralded_row(
        &self,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        scratch: &mut BpOsdScratch,
        herald_scratch: &mut BpOsdHeraldScratch,
    ) -> std::result::Result<(), Unexplained> {
        let table = self
            .herald
            .as_deref()
            .expect("herald table present when herald_scratch is Some");
        self.solve_shot_heralded(table, row, h_row, out_row, scratch, herald_scratch)
            .map(|_| ())
    }
}
