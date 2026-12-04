//! Herald-aware dynamic erasure decoding for [`BpOsdDecoder`].
//!
//! Each shot with fired heralds patches only the affected column LLRs in
//! `O(|H_fired|)` time, runs the same flooding, layered `f32`, or AVX2 8-wide
//! layered `f32` BP kernel (plus OSD or LSD), and restores the touched columns.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::{
    BpMethod, BpOsdDecoder, BpOsdOptions, BpOsdScratch, BpOsdSimdScratch, MAX_EXHAUSTIVE_ORDER,
    OsdMethod, Unexplained,
};
use crate::error::{PrismError, Result};
use crate::qec::decoder::{ShotDecoder, logical_error_rate};
use crate::qec::dem::symptom_label;
use crate::qec::herald_dem::{HeraldedDem, compose_independent};
use crate::sim::compiled::{PackedShots, ShotLayout};

/// Finite sentinel LLR for an unheralded erasure-only column (`p_bg == 0.0`).
/// Keeps `f32` and `f64` min-sum messages finite and NaN-free (`exp(-50) ~ 2e-22`).
pub(super) const NO_HERALD_LLR: f64 = 50.0;

#[inline]
fn prob_to_llr_clamped(p: f64) -> f64 {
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
    bg_prob: Vec<f64>,
    num_heralds: usize,
    herald_col_offsets: Vec<u32>,
    herald_col_targets: Vec<(u32, f64)>,
}

/// Reusable per-shot LLR patch buffers, allocated only for heralded decoding.
struct BpOsdHeraldScratch {
    shot_prior: Vec<f64>,
    shot_prior_f32: Vec<f32>,
    shot_prob: Vec<f64>,
    touched_cols: Vec<u32>,
    col_mark: Vec<u64>,
    col_stamp: u64,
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
            shot_prob: table.bg_prob.clone(),
            touched_cols: Vec::with_capacity(32),
            col_mark: vec![0; decoder.num_columns],
            col_stamp: 0,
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
        if syndrome.len() != self.num_detectors {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "syndrome has {} bits, the model has {} detectors",
                    syndrome.len(),
                    self.num_detectors
                ),
            });
        }
        let expected_heralds = self.num_heralds();
        if heralds.len() != expected_heralds {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "heralds has {} bits, the decoder expects {expected_heralds}",
                    heralds.len()
                ),
            });
        }
        let mut det_row = vec![0u64; self.num_detectors.div_ceil(64)];
        for (d, &bit) in syndrome.iter().enumerate() {
            if bit {
                det_row[d / 64] |= 1u64 << (d % 64);
            }
        }
        let mut out_row = vec![0u64; self.obs_words];
        let mut s = self.scratch();
        if let Some(table) = self.herald.as_deref() {
            let mut h_row = vec![0u64; expected_heralds.div_ceil(64)];
            for (h, &bit) in heralds.iter().enumerate() {
                if bit {
                    h_row[h / 64] |= 1u64 << (h % 64);
                }
            }
            let mut hs = BpOsdHeraldScratch::new(self, table);
            self.solve_shot_heralded(table, &det_row, &h_row, &mut out_row, &mut s, &mut hs)
                .map_err(|failure| Self::failure_error(failure, 0))?;
        } else {
            self.solve_shot(&det_row, &mut out_row, &mut s)
                .map_err(|failure| Self::failure_error(failure, 0))?;
        }
        let mut result = vec![false; self.num_observables];
        for (o, bit) in result.iter_mut().enumerate() {
            *bit = (out_row[o / 64] >> (o % 64)) & 1 != 0;
        }
        Ok(result)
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
        if detectors.num_measurements() != self.num_detectors {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "detector shots carry {} measurements, the model has {} detectors",
                    detectors.num_measurements(),
                    self.num_detectors
                ),
            });
        }
        let expected_heralds = self.num_heralds();
        if heralds.num_shots() != detectors.num_shots()
            || heralds.num_measurements() != expected_heralds
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "herald shots carry {} shots of {} heralds, expected {} shots of {}",
                    heralds.num_shots(),
                    heralds.num_measurements(),
                    detectors.num_shots(),
                    expected_heralds
                ),
            });
        }
        let Some(table) = self.herald.as_deref() else {
            return self.decode_packed(detectors);
        };

        let num_shots = detectors.num_shots();
        let m_words = self.num_detectors.div_ceil(64);
        let h_words = table.num_heralds.div_ceil(64);
        let det_transposed;
        let det_rows: &[u64] = match detectors.layout() {
            ShotLayout::ShotMajor => detectors.raw_data(),
            ShotLayout::MeasMajor => {
                det_transposed = detectors.clone().into_shot_major_data();
                &det_transposed
            }
        };
        let herald_transposed;
        let herald_rows: &[u64] = match heralds.layout() {
            ShotLayout::ShotMajor => heralds.raw_data(),
            ShotLayout::MeasMajor => {
                herald_transposed = heralds.clone().into_shot_major_data();
                &herald_transposed
            }
        };
        let out_words = self.obs_words;
        let mut out = vec![0u64; num_shots * out_words];

        if let BpMethod::MinSum { scaling } = self.options.bp_method
            && self.use_layered_min_sum()
            && self.num_detectors > 0
            && self.num_columns > 0
        {
            let scaling = scaling as f32;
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
                            self.decode_chunk_layered_min_sum_heralded(
                                table,
                                det_rows,
                                m_words,
                                herald_rows,
                                h_words,
                                start,
                                count,
                                chunk_out,
                                out_words,
                                scaling,
                                use_avx2,
                                scratch,
                                h_scratch,
                                simd,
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
            if let Some((shot, failure)) = self.decode_chunk_layered_min_sum_heralded(
                table,
                det_rows,
                m_words,
                herald_rows,
                h_words,
                0,
                num_shots,
                &mut out,
                out_words,
                scaling,
                use_avx2,
                &mut scratch,
                &mut h_scratch,
                &mut simd,
            ) {
                return Err(Self::failure_error(failure, shot));
            }
            return Ok(PackedShots::from_shot_major(
                out,
                num_shots,
                self.num_observables,
            ));
        }

        #[cfg(feature = "parallel")]
        if num_shots >= Self::PARALLEL_SHOT_THRESHOLD && out_words > 0 {
            use rayon::prelude::*;
            let failure = out
                .par_chunks_mut(Self::SHOT_CHUNK * out_words)
                .enumerate()
                .map_init(
                    || (self.scratch(), BpOsdHeraldScratch::new(self, table)),
                    |(scratch, h_scratch), (chunk, chunk_out)| {
                        for (offset, shot_out) in chunk_out.chunks_mut(out_words).enumerate() {
                            let shot = chunk * Self::SHOT_CHUNK + offset;
                            let row = &det_rows[shot * m_words..(shot + 1) * m_words];
                            let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
                            if let Err(failure) = self.solve_shot_heralded(
                                table, row, h_row, shot_out, scratch, h_scratch,
                            ) {
                                return Some((shot, failure));
                            }
                        }
                        None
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
        for shot in 0..num_shots {
            let row = &det_rows[shot * m_words..(shot + 1) * m_words];
            let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
            let shot_out = &mut out[shot * out_words..(shot + 1) * out_words];
            self.solve_shot_heralded(table, row, h_row, shot_out, &mut scratch, &mut h_scratch)
                .map_err(|failure| Self::failure_error(failure, shot))?;
        }
        Ok(PackedShots::from_shot_major(
            out,
            num_shots,
            self.num_observables,
        ))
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
        hs.touched_cols.clear();
        if h_row.iter().all(|&word| word == 0) {
            return false;
        }
        hs.col_stamp += 1;
        let stamp = hs.col_stamp;
        for (w, &word) in h_row.iter().enumerate() {
            let mut bits = word;
            let base = w * 64;
            while bits != 0 {
                let h = base + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if h >= table.num_heralds {
                    break;
                }
                let begin = table.herald_col_offsets[h] as usize;
                let end = table.herald_col_offsets[h + 1] as usize;
                for &(col, q) in &table.herald_col_targets[begin..end] {
                    let c = col as usize;
                    if hs.col_mark[c] != stamp {
                        hs.col_mark[c] = stamp;
                        hs.touched_cols.push(col);
                        hs.shot_prob[c] = table.bg_prob[c];
                    }
                    let p = hs.shot_prob[c];
                    hs.shot_prob[c] = compose_independent(p, q);
                }
            }
        }
        let mut any_neg = false;
        let has_f32 = !hs.shot_prior_f32.is_empty();
        for &col in &hs.touched_cols {
            let c = col as usize;
            let llr = prob_to_llr_clamped(hs.shot_prob[c]);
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
        if hs.touched_cols.is_empty() {
            return;
        }
        let has_f32 = !hs.shot_prior_f32.is_empty();
        for &col in &hs.touched_cols {
            let c = col as usize;
            hs.shot_prior[c] = self.prior[c];
            if has_f32 {
                hs.shot_prior_f32[c] = self.prior_f32[c];
            }
        }
        hs.touched_cols.clear();
    }

    fn solve_shot_heralded(
        &self,
        table: &BpOsdHeraldTable,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        s: &mut BpOsdScratch,
        hs: &mut BpOsdHeraldScratch,
    ) -> std::result::Result<f64, Unexplained> {
        let has_neg = self.apply_heralds(table, h_row, hs);
        if hs.touched_cols.is_empty() {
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

    #[allow(clippy::too_many_arguments)]
    fn decode_chunk_layered_min_sum_heralded(
        &self,
        table: &BpOsdHeraldTable,
        det_rows: &[u64],
        m_words: usize,
        herald_rows: &[u64],
        h_words: usize,
        chunk_start: usize,
        chunk_len: usize,
        chunk_out: &mut [u64],
        out_words: usize,
        scaling: f32,
        use_avx2: bool,
        s: &mut BpOsdScratch,
        hs: &mut BpOsdHeraldScratch,
        simd_slot: &mut Option<BpOsdSimdScratch>,
    ) -> Option<(usize, Unexplained)> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = scaling;
        if !use_avx2 {
            for offset in 0..chunk_len {
                let shot = chunk_start + offset;
                let row = &det_rows[shot * m_words..(shot + 1) * m_words];
                let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
                let shot_out = if out_words > 0 {
                    &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                } else {
                    &mut []
                };
                if let Err(failure) = self.solve_shot_heralded(table, row, h_row, shot_out, s, hs) {
                    return Some((shot, failure));
                }
            }
            return None;
        }

        let mut pending_offsets = [0usize; 8];
        let mut pending_any = [false; 8];
        let mut pending_neg = [false; 8];
        let mut patch_offsets = [0usize; 9];
        let mut patches: Vec<(u32, f64)> = Vec::with_capacity(64);
        let mut pending = 0usize;

        let flush = |pending: &mut usize,
                     pending_offsets: &[usize; 8],
                     pending_any: &[bool; 8],
                     pending_neg: &[bool; 8],
                     patch_offsets: &mut [usize; 9],
                     patches: &mut Vec<(u32, f64)>,
                     chunk_out: &mut [u64],
                     s: &mut BpOsdScratch,
                     hs: &mut BpOsdHeraldScratch,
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
                    let row = &det_rows[shot * m_words..(shot + 1) * m_words];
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
                let converged_mask = if patches.is_empty() {
                    // SAFETY: AVX2 detected.
                    unsafe {
                        self.belief_propagation_layered_f32_avx2_x8::<false>(
                            scaling, count, simd, None,
                        )
                    }
                } else {
                    // SAFETY: AVX2 detected.
                    unsafe {
                        self.belief_propagation_layered_f32_avx2_x8::<true>(
                            scaling,
                            count,
                            simd,
                            Some((&*patch_offsets, patches.as_slice())),
                        )
                    }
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
                    let lane_slice = &patches[patch_offsets[lane]..patch_offsets[lane + 1]];
                    let shot_out = if out_words > 0 {
                        &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                    } else {
                        &mut []
                    };
                    let converged = (converged_mask & bit_mask) != 0;
                    let res = if lane_slice.is_empty() {
                        self.finish_after_bp(
                            &self.prior,
                            converged,
                            pending_any[lane],
                            self.nonnegative_priors,
                            shot_out,
                            s,
                        )
                    } else {
                        for &(col, llr) in lane_slice {
                            hs.shot_prior[col as usize] = llr;
                        }
                        let r = self.finish_after_bp(
                            &hs.shot_prior,
                            converged,
                            pending_any[lane],
                            self.nonnegative_priors && !pending_neg[lane],
                            shot_out,
                            s,
                        );
                        for &(col, _) in lane_slice {
                            hs.shot_prior[col as usize] = self.prior[col as usize];
                        }
                        r
                    };
                    if let Err(failure) = res {
                        patches.clear();
                        return Some((shot, failure));
                    }
                }
                patches.clear();
                return None;
            }

            let _ = (simd_slot, pending_any, pending_neg, patch_offsets);
            patches.clear();
            for &offset in pending_offsets.iter().take(count) {
                let shot = chunk_start + offset;
                let row = &det_rows[shot * m_words..(shot + 1) * m_words];
                let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
                let shot_out = if out_words > 0 {
                    &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                } else {
                    &mut []
                };
                if let Err(failure) = self.solve_shot_heralded(table, row, h_row, shot_out, s, hs) {
                    return Some((shot, failure));
                }
            }
            None
        };

        for offset in 0..chunk_len {
            let shot = chunk_start + offset;
            let row = &det_rows[shot * m_words..(shot + 1) * m_words];
            let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
            let any = row.iter().any(|&w| w != 0);
            let patch_start = patches.len();
            let mut has_neg = false;
            if h_row.iter().any(|&w| w != 0) {
                hs.col_stamp += 1;
                let stamp = hs.col_stamp;
                hs.touched_cols.clear();
                for (w, &word) in h_row.iter().enumerate() {
                    let mut bits = word;
                    let base = w * 64;
                    while bits != 0 {
                        let h = base + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if h >= table.num_heralds {
                            break;
                        }
                        let begin = table.herald_col_offsets[h] as usize;
                        let end = table.herald_col_offsets[h + 1] as usize;
                        for &(col, q) in &table.herald_col_targets[begin..end] {
                            let c = col as usize;
                            if hs.col_mark[c] != stamp {
                                hs.col_mark[c] = stamp;
                                hs.touched_cols.push(col);
                                hs.shot_prob[c] = table.bg_prob[c];
                            }
                            let p = hs.shot_prob[c];
                            hs.shot_prob[c] = compose_independent(p, q);
                        }
                    }
                }
                for &col in &hs.touched_cols {
                    let llr = prob_to_llr_clamped(hs.shot_prob[col as usize]);
                    has_neg |= llr < 0.0;
                    patches.push((col, llr));
                }
                hs.touched_cols.clear();
            }
            if !any && self.nonnegative_priors && !has_neg {
                patches.truncate(patch_start);
                continue;
            }
            patch_offsets[pending] = patch_start;
            patch_offsets[pending + 1] = patches.len();
            pending_offsets[pending] = offset;
            pending_any[pending] = any;
            pending_neg[pending] = has_neg;
            pending += 1;
            if pending == 8
                && let Some(err) = flush(
                    &mut pending,
                    &pending_offsets,
                    &pending_any,
                    &pending_neg,
                    &mut patch_offsets,
                    &mut patches,
                    chunk_out,
                    s,
                    hs,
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
            &pending_neg,
            &mut patch_offsets,
            &mut patches,
            chunk_out,
            s,
            hs,
            simd_slot,
        )
    }
}
