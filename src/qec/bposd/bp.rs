//! Belief propagation decoders: flooding f64, check-layered f32, and 8-wide AVX2 min-sum.

#[cfg(target_arch = "x86_64")]
use super::SimdLanePatches;
use super::herald::{BpOsdHeraldScratch, BpOsdHeraldTable, prob_to_llr_clamped};
use super::scratch::{BpOsdScratch, BpOsdSimdScratch};
use super::{BpMethod, BpOsdDecoder, TANH_CLAMP, Unexplained};
use crate::error::{PrismError, Result};
use crate::qec::decoder::{PackedShotsExt, ShotDecoder, patch_heralds_into};
use crate::sim::compiled::PackedShots;

/// Finite check-to-variable LLR magnitude emitted by degree-1 parity checks in
/// min-sum BP. Strongly enforces the pinned parity constraint while staying
/// exact under `posterior - c2v` in both `f32` and `f64`.
const MIN_SUM_DEG1_LLR: f64 = 4096.0;

/// Clamp bound for disordered memory Relay-BP posterior feedback.
const RELAY_POST_CLAMP: f32 = 64.0;

/// Deterministic column memory weight in `[-0.24, 0.66]` for Relay-BP leg `leg >= 1`.
#[inline(always)]
fn relay_gamma(leg: usize, col: usize) -> f32 {
    const GAMMA_MIN: f32 = -0.24;
    const GAMMA_SPAN: f32 = 0.90;
    let mut x = ((leg as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((col as u64)
            .wrapping_add(1)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = ((x >> 40) as f32) * (1.0 / 16_777_216.0);
    GAMMA_MIN + GAMMA_SPAN * u
}

pub(super) type HeraldChunkCtx<'a> = (
    &'a BpOsdHeraldTable,
    &'a [u64],
    usize,
    &'a mut BpOsdHeraldScratch,
);

impl BpOsdDecoder {
    pub(super) fn decode_packed_layered_min_sum(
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
        let rows = detectors.as_shot_major();
        let out_words = self.obs_words;
        let mut out = vec![0u64; num_shots * out_words];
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
            let rows = rows.as_ref();
            let chunk_shots = if num_shots <= 512 { 8 } else { 16 };
            let failure = out
                .par_chunks_mut(chunk_shots * out_words)
                .enumerate()
                .map_init(
                    || (self.scratch(), None::<BpOsdSimdScratch>),
                    |(scratch, simd), (chunk, chunk_out)| {
                        let start = chunk * chunk_shots;
                        let count = chunk_out.len() / out_words;
                        self.decode_chunk_layered_min_sum::<false>(
                            rows, m_words, start, count, chunk_out, out_words, scaling, use_avx2,
                            scratch, simd, None,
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
        if let Some((shot, failure)) = self.decode_chunk_layered_min_sum::<false>(
            &rows,
            m_words,
            0,
            num_shots,
            &mut out,
            out_words,
            scaling,
            use_avx2,
            &mut scratch,
            &mut simd,
            None,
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
    pub(super) fn decode_chunk_layered_min_sum<const HERALDED: bool>(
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
        mut herald: Option<HeraldChunkCtx<'_>>,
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
                let res = if HERALDED {
                    let (table, herald_rows, h_words, hs) = herald.as_mut().unwrap();
                    let h_row = &herald_rows[shot * *h_words..(shot + 1) * *h_words];
                    self.solve_shot_heralded(table, row, h_row, shot_out, s, hs)
                } else {
                    self.solve_shot(row, shot_out, s)
                };
                if let Err(failure) = res {
                    return Some((shot, failure));
                }
            }
            return None;
        }

        let mut pending_offsets = [0usize; 8];
        let mut pending_any = [false; 8];
        let mut pending_neg = [false; 8];
        let mut patch_offsets = [0usize; 9];
        let mut patches: Vec<(u32, f64)> = if HERALDED {
            Vec::with_capacity(64)
        } else {
            Vec::new()
        };
        let mut pending = 0usize;

        let flush = |pending: &mut usize,
                     pending_offsets: &[usize; 8],
                     pending_any: &[bool; 8],
                     pending_neg: &[bool; 8],
                     patch_offsets: &[usize; 9],
                     patches: &mut Vec<(u32, f64)>,
                     chunk_out: &mut [u64],
                     s: &mut BpOsdScratch,
                     simd_slot: &mut Option<BpOsdSimdScratch>,
                     herald: &mut Option<HeraldChunkCtx<'_>>|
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
                let (converged_mask, next_relay_leg) = if HERALDED && !patches.is_empty() {
                    // SAFETY: AVX2 detected.
                    unsafe {
                        self.belief_propagation_layered_f32_avx2_x8_with_handoff::<true>(
                            scaling,
                            count,
                            simd,
                            Some((patch_offsets, patches.as_slice())),
                        )
                    }
                } else {
                    // SAFETY: AVX2 detected.
                    unsafe {
                        self.belief_propagation_layered_f32_avx2_x8_with_handoff::<false>(
                            scaling, count, simd, None,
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
                    let mut converged = (converged_mask & bit_mask) != 0;
                    if !converged && next_relay_leg <= self.relay_legs {
                        s.posterior_f32.copy_from_slice(saved);
                        if HERALDED && !patches.is_empty() {
                            let lane_slice = &patches[patch_offsets[lane]..patch_offsets[lane + 1]];
                            if lane_slice.is_empty() {
                                converged = self.belief_propagation_layered_f32_relay_legs(
                                    &self.prior_f32,
                                    s,
                                    scaling,
                                    next_relay_leg,
                                );
                            } else {
                                let (_, _, _, hs) = herald.as_mut().unwrap();
                                for &(col, llr) in lane_slice {
                                    hs.shot_prior_f32[col as usize] = llr as f32;
                                }
                                converged = self.belief_propagation_layered_f32_relay_legs(
                                    &hs.shot_prior_f32,
                                    s,
                                    scaling,
                                    next_relay_leg,
                                );
                                for &(col, _) in lane_slice {
                                    hs.shot_prior_f32[col as usize] = self.prior_f32[col as usize];
                                }
                            }
                        } else {
                            converged = self.belief_propagation_layered_f32_relay_legs(
                                &self.prior_f32,
                                s,
                                scaling,
                                next_relay_leg,
                            );
                        }
                    } else {
                        for (col, &llr) in saved.iter().enumerate() {
                            s.posterior[col] = f64::from(llr);
                            s.solution[col] = u8::from(llr < 0.0);
                        }
                    }
                    let shot_out = if out_words > 0 {
                        &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                    } else {
                        &mut []
                    };
                    let res = if HERALDED {
                        let lane_slice = &patches[patch_offsets[lane]..patch_offsets[lane + 1]];
                        if lane_slice.is_empty() {
                            self.finish_after_bp(
                                &self.prior,
                                converged,
                                pending_any[lane],
                                self.nonnegative_priors,
                                shot_out,
                                s,
                            )
                        } else {
                            let (_, _, _, hs) = herald.as_mut().unwrap();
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
                        }
                    } else {
                        self.finish_after_bp(
                            &self.prior,
                            converged,
                            pending_any[lane],
                            self.nonnegative_priors,
                            shot_out,
                            s,
                        )
                    };
                    if let Err(failure) = res {
                        if HERALDED {
                            patches.clear();
                        }
                        return Some((shot, failure));
                    }
                }
                if HERALDED {
                    patches.clear();
                }
                return None;
            }

            let _ = (simd_slot, pending_any, pending_neg, patch_offsets);
            if HERALDED {
                patches.clear();
            }
            for &offset in pending_offsets.iter().take(count) {
                let shot = chunk_start + offset;
                let row = &rows[shot * m_words..(shot + 1) * m_words];
                let shot_out = if out_words > 0 {
                    &mut chunk_out[offset * out_words..(offset + 1) * out_words]
                } else {
                    &mut []
                };
                let res = if HERALDED {
                    let (table, herald_rows, h_words, hs) = herald.as_mut().unwrap();
                    let h_row = &herald_rows[shot * *h_words..(shot + 1) * *h_words];
                    self.solve_shot_heralded(table, row, h_row, shot_out, s, hs)
                } else {
                    self.solve_shot(row, shot_out, s)
                };
                if let Err(failure) = res {
                    return Some((shot, failure));
                }
            }
            None
        };

        for offset in 0..chunk_len {
            let shot = chunk_start + offset;
            let row = &rows[shot * m_words..(shot + 1) * m_words];
            let any = row.iter().any(|&w| w != 0);
            if HERALDED {
                let patch_start = patches.len();
                let mut has_neg = false;
                let (table, herald_rows, h_words, hs) = herald.as_mut().unwrap();
                let h_row = &herald_rows[shot * *h_words..(shot + 1) * *h_words];
                if patch_heralds_into(
                    h_row,
                    table.num_heralds,
                    &table.herald_col_offsets,
                    &table.herald_col_targets,
                    &table.bg_prob,
                    &mut hs.patch,
                ) {
                    for &col in &hs.patch.touched {
                        let llr = prob_to_llr_clamped(hs.patch.prob[col as usize]);
                        has_neg |= llr < 0.0;
                        patches.push((col, llr));
                    }
                    hs.patch.touched.clear();
                }
                if !any && self.nonnegative_priors && !has_neg {
                    patches.truncate(patch_start);
                    continue;
                }
                patch_offsets[pending] = patch_start;
                patch_offsets[pending + 1] = patches.len();
                pending_neg[pending] = has_neg;
            } else if !any && self.nonnegative_priors {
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
                    &pending_neg,
                    &patch_offsets,
                    &mut patches,
                    chunk_out,
                    s,
                    simd_slot,
                    &mut herald,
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
            &patch_offsets,
            &mut patches,
            chunk_out,
            s,
            simd_slot,
            &mut herald,
        )
    }

    /// Belief propagation front end. Runs check-layered `f32` min-sum for
    /// [`BpMethod::MinSum`] and flooding `f64` sum-product for
    /// [`BpMethod::ProductSum`]. Returns whether the hard decision left in
    /// `s.solution` satisfies the syndrome; `s.posterior` holds the final LLRs
    /// either way.
    pub(super) fn belief_propagation(
        &self,
        prior: &[f64],
        prior_f32: &[f32],
        s: &mut BpOsdScratch,
    ) -> bool {
        if let BpMethod::MinSum { scaling } = self.options.bp_method
            && self.use_layered_min_sum()
        {
            return self.belief_propagation_layered_f32(prior_f32, s, scaling as f32);
        }
        self.belief_propagation_flooding_f64(prior, s)
    }

    pub(super) fn belief_propagation_layered_f32(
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
            self.layered_min_sum_sweep_f32(s, scaling);
            if self.satisfies_syndrome_f32(s) {
                for (col, &llr) in s.posterior_f32.iter().enumerate() {
                    s.posterior[col] = f64::from(llr);
                    s.solution[col] = u8::from(llr < 0.0);
                }
                return true;
            }
        }
        if self.relay_legs > 0 {
            return self.belief_propagation_layered_f32_relay_legs(prior_f32, s, scaling, 1);
        }
        for (col, &llr) in s.posterior_f32.iter().enumerate() {
            s.posterior[col] = f64::from(llr);
            s.solution[col] = u8::from(llr < 0.0);
        }
        false
    }

    /// Run scalar disordered memory Relay-BP legs `start_leg..=self.relay_legs`
    /// starting from the unconverged posteriors already in `s.posterior_f32`.
    fn belief_propagation_layered_f32_relay_legs(
        &self,
        prior_f32: &[f32],
        s: &mut BpOsdScratch,
        scaling: f32,
        start_leg: usize,
    ) -> bool {
        if s.relay_mem_f32.len() != self.num_columns {
            s.relay_mem_f32.resize(self.num_columns, 0.0);
        }
        for leg in start_leg..=self.relay_legs {
            for (col, &p) in prior_f32.iter().enumerate().take(self.num_columns) {
                let g = relay_gamma(leg, col);
                let clamped = s.posterior_f32[col].clamp(-RELAY_POST_CLAMP, RELAY_POST_CLAMP);
                let mem = (1.0 - g) * p + g * clamped;
                s.relay_mem_f32[col] = mem;
                s.posterior_f32[col] = mem;
            }
            s.c2v_f32.fill(0.0);
            for iter in 0..self.options.max_iterations {
                self.layered_min_sum_sweep_f32(s, scaling);
                if self.satisfies_syndrome_f32(s) {
                    for (col, &llr) in s.posterior_f32.iter().enumerate() {
                        s.posterior[col] = f64::from(llr);
                        s.solution[col] = u8::from(llr < 0.0);
                    }
                    return true;
                }
                if iter + 1 < self.options.max_iterations {
                    for (col, &p) in prior_f32.iter().enumerate().take(self.num_columns) {
                        let g = relay_gamma(leg, col);
                        let old_mem = s.relay_mem_f32[col];
                        let clamped =
                            s.posterior_f32[col].clamp(-RELAY_POST_CLAMP, RELAY_POST_CLAMP);
                        let new_mem = (1.0 - g) * p + g * clamped;
                        s.relay_mem_f32[col] = new_mem;
                        s.posterior_f32[col] += new_mem - old_mem;
                    }
                }
            }
        }
        for (col, &llr) in s.posterior_f32.iter().enumerate() {
            s.posterior[col] = f64::from(llr);
            s.solution[col] = u8::from(llr < 0.0);
        }
        false
    }

    #[inline(always)]
    fn layered_min_sum_sweep_f32(&self, s: &mut BpOsdScratch, scaling: f32) {
        for check in 0..self.num_detectors {
            let begin = self.check_offsets[check] as usize;
            let end = self.check_offsets[check + 1] as usize;
            let degree = end - begin;
            if degree == 0 {
                continue;
            }
            if degree == 1 {
                let slot = begin;
                let col = self.slot_column[slot] as usize;
                let q = s.posterior_f32[col] - s.c2v_f32[slot];
                let new_c2v = if s.syndrome[check] != 0 {
                    -(MIN_SUM_DEG1_LLR as f32)
                } else {
                    MIN_SUM_DEG1_LLR as f32
                };
                s.c2v_f32[slot] = new_c2v;
                s.posterior_f32[col] = q + new_c2v;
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
    }

    pub(super) fn satisfies_syndrome_f32(&self, s: &BpOsdScratch) -> bool {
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
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn belief_propagation_layered_f32_avx2_x8<const PATCHED: bool>(
        &self,
        scaling: f32,
        count: usize,
        simd: &mut BpOsdSimdScratch,
        lane_patches: Option<SimdLanePatches<'_>>,
    ) -> u8 {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            self.belief_propagation_layered_f32_avx2_x8_core::<PATCHED, false>(
                scaling,
                count,
                simd,
                lane_patches,
            )
            .0
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn belief_propagation_layered_f32_avx2_x8_with_handoff<const PATCHED: bool>(
        &self,
        scaling: f32,
        count: usize,
        simd: &mut BpOsdSimdScratch,
        lane_patches: Option<SimdLanePatches<'_>>,
    ) -> (u8, usize) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            self.belief_propagation_layered_f32_avx2_x8_core::<PATCHED, true>(
                scaling,
                count,
                simd,
                lane_patches,
            )
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn belief_propagation_layered_f32_avx2_x8_core<
        const PATCHED: bool,
        const HANDOFF_STRAGGLERS: bool,
    >(
        &self,
        scaling: f32,
        count: usize,
        simd: &mut BpOsdSimdScratch,
        lane_patches: Option<SimdLanePatches<'_>>,
    ) -> (u8, usize) {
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
        if self.relay_legs > 0 {
            assert_eq!(simd.relay_mem.len(), num_columns);
            assert_eq!(simd.relay_base_prior.len(), num_columns);
            if PATCHED {
                simd.relay_base_prior.copy_from_slice(&simd.posterior);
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
            return (converged, self.relay_legs + 1);
        }

        simd.c2v.fill([0.0; 8]);

        // SAFETY: AVX2 is required by the enclosing unsafe fn, and every slice
        // length is asserted above to match the CSR graph bounds.
        unsafe {
            let v_zero = _mm256_setzero_ps();
            let v_inf = _mm256_set1_ps(f32::INFINITY);
            let v_deg1 = _mm256_set1_ps(MIN_SUM_DEG1_LLR as f32);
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
                    if degree == 1 {
                        let slot = begin;
                        let col = *self.slot_column.get_unchecked(slot) as usize;
                        let post = _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                        let old_c2v = _mm256_loadu_ps(simd.c2v.get_unchecked(slot).as_ptr());
                        let q = _mm256_sub_ps(post, old_c2v);
                        let new_c2v = _mm256_or_ps(v_deg1, v_neg);
                        let new_post = _mm256_add_ps(q, new_c2v);
                        _mm256_storeu_ps(simd.c2v.get_unchecked_mut(slot).as_mut_ptr(), new_c2v);
                        _mm256_storeu_ps(
                            simd.posterior.get_unchecked_mut(col).as_mut_ptr(),
                            new_post,
                        );
                        continue;
                    }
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
                        return (converged, self.relay_legs + 1);
                    }
                }
            }

            let mut next_relay_leg = self.relay_legs + 1;
            if self.relay_legs > 0 && active != 0 {
                next_relay_leg = 1;
                let v_clamp_hi = _mm256_set1_ps(RELAY_POST_CLAMP);
                let v_clamp_lo = _mm256_set1_ps(-RELAY_POST_CLAMP);
                let v_one = _mm256_set1_ps(1.0);
                for leg in 1..=self.relay_legs {
                    // Hand off a single remaining straggler to L1/L2-resident scalar Relay.
                    if HANDOFF_STRAGGLERS && active.count_ones() == 1 {
                        next_relay_leg = leg;
                        break;
                    }
                    next_relay_leg = leg + 1;
                    for col in 0..num_columns {
                        let g = _mm256_set1_ps(relay_gamma(leg, col));
                        let one_m_g = _mm256_sub_ps(v_one, g);
                        let base = if PATCHED {
                            _mm256_loadu_ps(simd.relay_base_prior.get_unchecked(col).as_ptr())
                        } else {
                            _mm256_set1_ps(*self.prior_f32.get_unchecked(col))
                        };
                        let post = _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                        let clamped = _mm256_max_ps(v_clamp_lo, _mm256_min_ps(v_clamp_hi, post));
                        let mem =
                            _mm256_add_ps(_mm256_mul_ps(one_m_g, base), _mm256_mul_ps(g, clamped));
                        _mm256_storeu_ps(simd.relay_mem.get_unchecked_mut(col).as_mut_ptr(), mem);
                        _mm256_storeu_ps(simd.posterior.get_unchecked_mut(col).as_mut_ptr(), mem);
                    }
                    simd.c2v.fill([0.0; 8]);
                    for iter in 0..self.options.max_iterations {
                        for check in 0..num_detectors {
                            let begin = *self.check_offsets.get_unchecked(check) as usize;
                            let end = *self.check_offsets.get_unchecked(check + 1) as usize;
                            let degree = end - begin;
                            if degree == 0 {
                                continue;
                            }
                            let syn_bits = _mm256_set1_epi32(i32::from(
                                *simd.syndrome_mask.get_unchecked(check),
                            ));
                            let syn_eq = _mm256_cmpeq_epi32(
                                _mm256_and_si256(syn_bits, v_bit_masks),
                                v_bit_masks,
                            );
                            let mut v_neg = _mm256_and_ps(_mm256_castsi256_ps(syn_eq), v_sign_bit);
                            if degree == 1 {
                                let slot = begin;
                                let col = *self.slot_column.get_unchecked(slot) as usize;
                                let post =
                                    _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                                let old_c2v =
                                    _mm256_loadu_ps(simd.c2v.get_unchecked(slot).as_ptr());
                                let q = _mm256_sub_ps(post, old_c2v);
                                let new_c2v = _mm256_or_ps(v_deg1, v_neg);
                                let new_post = _mm256_add_ps(q, new_c2v);
                                _mm256_storeu_ps(
                                    simd.c2v.get_unchecked_mut(slot).as_mut_ptr(),
                                    new_c2v,
                                );
                                _mm256_storeu_ps(
                                    simd.posterior.get_unchecked_mut(col).as_mut_ptr(),
                                    new_post,
                                );
                                continue;
                            }
                            let mut v_min1 = v_inf;
                            let mut v_min2 = v_inf;
                            let mut v_arg = _mm256_setzero_si256();

                            for k in 0..degree {
                                let slot = begin + k;
                                let col = *self.slot_column.get_unchecked(slot) as usize;
                                let post =
                                    _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                                let old_c2v =
                                    _mm256_loadu_ps(simd.c2v.get_unchecked(slot).as_ptr());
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
                                let sign =
                                    _mm256_xor_ps(v_neg, _mm256_and_ps(q_lt_zero, v_sign_bit));
                                let v_k = _mm256_set1_epi32(k as i32);
                                let is_arg = _mm256_castsi256_ps(_mm256_cmpeq_epi32(v_arg, v_k));
                                let mag = _mm256_blendv_ps(s_min1, s_min2, is_arg);
                                let new_c2v = _mm256_or_ps(mag, sign);
                                let new_post = _mm256_add_ps(q, new_c2v);
                                _mm256_storeu_ps(
                                    simd.c2v.get_unchecked_mut(slot).as_mut_ptr(),
                                    new_c2v,
                                );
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
                                let post =
                                    _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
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
                                let dst = &mut simd.saved_posterior
                                    [lane * num_columns..(lane + 1) * num_columns];
                                for (col, out_val) in dst.iter_mut().enumerate() {
                                    *out_val = simd.posterior.get_unchecked(col)[lane];
                                }
                            }
                            converged |= newly;
                            active &= !newly;
                            if active == 0 {
                                return (converged, self.relay_legs + 1);
                            }
                        }

                        if iter + 1 < self.options.max_iterations {
                            for col in 0..num_columns {
                                let g = _mm256_set1_ps(relay_gamma(leg, col));
                                let one_m_g = _mm256_sub_ps(v_one, g);
                                let base = if PATCHED {
                                    _mm256_loadu_ps(
                                        simd.relay_base_prior.get_unchecked(col).as_ptr(),
                                    )
                                } else {
                                    _mm256_set1_ps(*self.prior_f32.get_unchecked(col))
                                };
                                let post =
                                    _mm256_loadu_ps(simd.posterior.get_unchecked(col).as_ptr());
                                let old_mem =
                                    _mm256_loadu_ps(simd.relay_mem.get_unchecked(col).as_ptr());
                                let clamped =
                                    _mm256_max_ps(v_clamp_lo, _mm256_min_ps(v_clamp_hi, post));
                                let new_mem = _mm256_add_ps(
                                    _mm256_mul_ps(one_m_g, base),
                                    _mm256_mul_ps(g, clamped),
                                );
                                let delta = _mm256_sub_ps(new_mem, old_mem);
                                _mm256_storeu_ps(
                                    simd.relay_mem.get_unchecked_mut(col).as_mut_ptr(),
                                    new_mem,
                                );
                                _mm256_storeu_ps(
                                    simd.posterior.get_unchecked_mut(col).as_mut_ptr(),
                                    _mm256_add_ps(post, delta),
                                );
                            }
                        }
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
            (converged, next_relay_leg)
        }
    }

    /// Flooding belief propagation in `f64`. Returns whether the hard decision,
    /// left in `s.solution`, satisfies the syndrome; `s.posterior` holds the
    /// final log-likelihood ratios either way.
    pub(super) fn belief_propagation_flooding_f64(
        &self,
        prior: &[f64],
        s: &mut BpOsdScratch,
    ) -> bool {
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
                        let degree = end - begin;
                        if degree == 0 {
                            continue;
                        }
                        if degree == 1 {
                            s.c2v[begin] = if flip {
                                -MIN_SUM_DEG1_LLR
                            } else {
                                MIN_SUM_DEG1_LLR
                            };
                            continue;
                        }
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
        if self.relay_legs > 0 {
            if s.relay_mem.len() != self.num_columns {
                s.relay_mem.resize(self.num_columns, 0.0);
            }
            let clamp = f64::from(RELAY_POST_CLAMP);
            for leg in 1..=self.relay_legs {
                for (col, &p) in prior.iter().enumerate().take(self.num_columns) {
                    let g = f64::from(relay_gamma(leg, col));
                    let clamped = s.posterior[col].clamp(-clamp, clamp);
                    s.relay_mem[col] = (1.0 - g) * p + g * clamped;
                }
                for (slot, &column) in self.slot_column.iter().enumerate() {
                    s.v2c[slot] = s.relay_mem[column as usize];
                }
                for iter in 0..self.options.max_iterations {
                    for check in 0..self.num_detectors {
                        let begin = self.check_offsets[check] as usize;
                        let end = self.check_offsets[check + 1] as usize;
                        let flip = s.syndrome[check] != 0;
                        match self.options.bp_method {
                            BpMethod::MinSum { scaling } => {
                                let degree = end - begin;
                                if degree == 0 {
                                    continue;
                                }
                                if degree == 1 {
                                    s.c2v[begin] = if flip {
                                        -MIN_SUM_DEG1_LLR
                                    } else {
                                        MIN_SUM_DEG1_LLR
                                    };
                                    continue;
                                }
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
                                    let product =
                                        (s.partial[at] * backward).clamp(-TANH_CLAMP, TANH_CLAMP);
                                    let message = 2.0 * product.atanh();
                                    s.c2v[begin + at] = if flip { -message } else { message };
                                    backward *= (0.5 * s.v2c[begin + at]).tanh();
                                }
                            }
                        }
                    }
                    for column in 0..self.num_columns {
                        let begin = self.column_offsets[column] as usize;
                        let end = self.column_offsets[column + 1] as usize;
                        let mut total = s.relay_mem[column];
                        for &slot in &self.column_slots[begin..end] {
                            total += s.c2v[slot as usize];
                        }
                        s.posterior[column] = total;
                        s.solution[column] = u8::from(total < 0.0);
                    }
                    if self.satisfies_syndrome(s) {
                        return true;
                    }
                    if iter + 1 < self.options.max_iterations {
                        for (column, &p) in prior.iter().enumerate().take(self.num_columns) {
                            let g = f64::from(relay_gamma(leg, column));
                            let old_mem = s.relay_mem[column];
                            let clamped = s.posterior[column].clamp(-clamp, clamp);
                            let new_mem = (1.0 - g) * p + g * clamped;
                            s.relay_mem[column] = new_mem;
                            let total = s.posterior[column] + (new_mem - old_mem);
                            let begin = self.column_offsets[column] as usize;
                            let end = self.column_offsets[column + 1] as usize;
                            for &slot in &self.column_slots[begin..end] {
                                s.v2c[slot as usize] = total - s.c2v[slot as usize];
                            }
                        }
                    }
                }
            }
        }
        false
    }

    pub(super) fn satisfies_syndrome(&self, s: &BpOsdScratch) -> bool {
        (0..self.num_detectors).all(|check| {
            let begin = self.check_offsets[check] as usize;
            let end = self.check_offsets[check + 1] as usize;
            let parity = self.slot_column[begin..end]
                .iter()
                .fold(0u8, |acc, &column| acc ^ s.solution[column as usize]);
            parity == s.syndrome[check]
        })
    }
}
