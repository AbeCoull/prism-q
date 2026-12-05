//! Herald-aware dynamic erasure decoding for [`MatchingDecoder`].
//!
//! Each shot with fired heralds patches only the affected edge weights in
//! `O(|H_fired|)` time, runs exact blossom matching with lazy boundary discovery
//! inside `settle`, and restores the touched edges. Zero-herald shots take the
//! static precomputed-boundary fast path directly.

use super::{INF, MatchScratch, MatchingDecoder, NONE, WEIGHT_LEVELS};
use crate::error::{PrismError, Result};
use crate::qec::decoder::{
    HeraldedGraphEdges, ShotDecoder, Stuck, graphlike_heralded_edges, logical_error_rate,
};
use crate::qec::herald_dem::{HeraldedDem, compose_independent};
use crate::sim::compiled::{PackedShots, ShotLayout};

/// Even finite weight for unheralded erasure-only edges (`p_bg == 0.0`).
const NO_HERALD_WEIGHT: i64 = 2 * 1000 * (1i64 << 23);

/// Quantize a probability `p` to an even integer weight proportional to `ln((1-p)/p)`.
/// Fast paths `p <= 0.0` (sentinel) and `p >= 0.5` (`0`, avoiding `ln()` on erasures).
#[inline]
fn quantize_prob(p: f64, scale: f64) -> i64 {
    if p <= 0.0 {
        NO_HERALD_WEIGHT
    } else if p >= 0.5 {
        0
    } else {
        let w = ((1.0 - p) / p).ln();
        let q = 2 * (w * scale).round() as i64;
        q.min(NO_HERALD_WEIGHT)
    }
}

/// Per-herald sparse edge-weight patch table attached to a herald-aware [`MatchingDecoder`].
#[derive(Debug, Clone)]
pub(super) struct MatchingHeraldTable {
    pub(super) vertex_boundary_edge: Vec<u32>,
    edge_bg_weight: Vec<i64>,
    edge_bg_prob: Vec<f64>,
    weight_scale: f64,
    num_heralds: usize,
    herald_edge_offsets: Vec<u32>,
    herald_edge_targets: Vec<(u32, f64)>,
}

/// Reusable per-shot dynamic edge-weight and lazy-boundary buffers, allocated only
/// for heralded decoding.
pub(super) struct MatchHeraldScratch {
    pub(super) edge_weight: Vec<i64>,
    edge_prob: Vec<f64>,
    touched_edges: Vec<u32>,
    edge_mark: Vec<u64>,
    edge_stamp: u64,
    pub(super) boundary_best_dist: Vec<i64>,
    pub(super) boundary_best_entry: Vec<u32>,
    pub(super) boundary_best_edge: Vec<u32>,
}

impl MatchHeraldScratch {
    fn new(table: &MatchingHeraldTable) -> Self {
        let num_edges = table.edge_bg_weight.len();
        Self {
            edge_weight: table.edge_bg_weight.clone(),
            edge_prob: table.edge_bg_prob.clone(),
            touched_edges: Vec::with_capacity(32),
            edge_mark: vec![0; num_edges],
            edge_stamp: 0,
            boundary_best_dist: Vec::new(),
            boundary_best_entry: Vec::new(),
            boundary_best_edge: Vec::new(),
        }
    }

    pub(super) fn prepare_boundaries(&mut self, k: usize) {
        self.boundary_best_dist.clear();
        self.boundary_best_entry.clear();
        self.boundary_best_edge.clear();
        self.boundary_best_dist.resize(k, INF);
        self.boundary_best_entry.resize(k, NONE);
        self.boundary_best_edge.resize(k, NONE);
    }
}

impl MatchingDecoder {
    /// Compile a herald-aware MWPM decoder from a graphlike [`HeraldedDem`].
    ///
    /// Edges with zero background probability (erasure-only mechanisms) stay in the
    /// matching graph with a finite even sentinel weight when unheralded and update
    /// per shot whenever a targeting herald fires.
    ///
    /// # Errors
    ///
    /// Rejects non-graphlike models (apply [`HeraldedDem::decompose_graphlike`] first),
    /// probabilities outside `[0, 1)`, or detector counts exceeding the index range.
    pub fn from_heralded_model(dem: &HeraldedDem) -> Result<Self> {
        let HeraldedGraphEdges {
            num_detectors,
            num_observables,
            edge_u,
            edge_v,
            edge_static_p,
            edge_bg_prob,
            edge_obs,
            num_heralds,
            herald_edge_offsets,
            herald_edge_targets,
        } = graphlike_heralded_edges(dem, "matching")?;

        let largest_bg = edge_bg_prob
            .iter()
            .filter(|&&p| p > 0.0 && p < 1.0)
            .map(|&p| ((1.0 - p) / p).ln().max(0.0))
            .fold(0.0f64, f64::max);
        let largest_static = edge_static_p
            .iter()
            .filter(|&&p| p > 0.0 && p < 1.0)
            .map(|&p| ((1.0 - p) / p).ln().max(0.0))
            .fold(0.0f64, f64::max);
        let largest = if largest_bg > 0.0 {
            largest_bg
        } else if largest_static > 0.0 {
            largest_static
        } else {
            1.0
        };
        let weight_scale = WEIGHT_LEVELS / largest;
        let edge_bg_weight: Vec<i64> = edge_bg_prob
            .iter()
            .map(|&p| quantize_prob(p, weight_scale))
            .collect();

        let (mut decoder, vertex_boundary_edge) = Self::build_from_weights(
            num_detectors,
            num_observables,
            edge_u,
            edge_v,
            &edge_bg_weight,
            edge_obs,
        );
        if num_heralds > 0 {
            decoder.herald = Some(Box::new(MatchingHeraldTable {
                vertex_boundary_edge,
                edge_bg_weight,
                edge_bg_prob,
                weight_scale,
                num_heralds,
                herald_edge_offsets,
                herald_edge_targets,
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
    /// Rejects mismatched `syndrome` or `heralds` lengths and unexplainable syndromes.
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
            let mut hs = MatchHeraldScratch::new(table);
            self.match_shot_heralded(table, &det_row, &h_row, &mut out_row, &mut s, &mut hs)
                .map_err(|failure| Self::failure_error(failure, 0))?;
        } else {
            self.match_shot(&det_row, &mut out_row, &mut s)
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
    /// Rejects detector width, herald width, or shot-count mismatches, and any shot
    /// with odd defect parity in a boundary-free component.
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

        #[cfg(feature = "parallel")]
        if num_shots >= Self::PARALLEL_SHOT_THRESHOLD && out_words > 0 {
            use rayon::prelude::*;
            let failure = out
                .par_chunks_mut(Self::SHOT_CHUNK * out_words)
                .enumerate()
                .map_init(
                    || (self.scratch(), MatchHeraldScratch::new(table)),
                    |(scratch, h_scratch), (chunk, chunk_out)| {
                        for (offset, shot_out) in chunk_out.chunks_mut(out_words).enumerate() {
                            let shot = chunk * Self::SHOT_CHUNK + offset;
                            let row = &det_rows[shot * m_words..(shot + 1) * m_words];
                            let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
                            if let Err(failure) = self.match_shot_heralded(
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
        let mut h_scratch = MatchHeraldScratch::new(table);
        for shot in 0..num_shots {
            let row = &det_rows[shot * m_words..(shot + 1) * m_words];
            let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
            let shot_out = &mut out[shot * out_words..(shot + 1) * out_words];
            self.match_shot_heralded(table, row, h_row, shot_out, &mut scratch, &mut h_scratch)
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

    fn match_shot_heralded(
        &self,
        table: &MatchingHeraldTable,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        s: &mut MatchScratch,
        hs: &mut MatchHeraldScratch,
    ) -> std::result::Result<i64, Stuck> {
        if row.iter().all(|&w| w == 0) {
            return Ok(0);
        }
        if h_row.iter().all(|&w| w == 0) {
            return self.match_shot_mode::<false>(row, out_row, s, None);
        }

        hs.touched_edges.clear();
        hs.edge_stamp += 1;
        let stamp = hs.edge_stamp;
        for (w, &word) in h_row.iter().enumerate() {
            let mut bits = word;
            let base = w * 64;
            while bits != 0 {
                let h = base + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if h >= table.num_heralds {
                    break;
                }
                let begin = table.herald_edge_offsets[h] as usize;
                let end = table.herald_edge_offsets[h + 1] as usize;
                for &(edge, q) in &table.herald_edge_targets[begin..end] {
                    let e = edge as usize;
                    if hs.edge_mark[e] != stamp {
                        hs.edge_mark[e] = stamp;
                        hs.touched_edges.push(edge);
                        hs.edge_prob[e] = table.edge_bg_prob[e];
                    }
                    let p = hs.edge_prob[e];
                    hs.edge_prob[e] = compose_independent(p, q);
                }
            }
        }
        if hs.touched_edges.is_empty() {
            return self.match_shot_mode::<false>(row, out_row, s, None);
        }
        for &edge in &hs.touched_edges {
            let e = edge as usize;
            hs.edge_weight[e] = quantize_prob(hs.edge_prob[e], table.weight_scale);
        }
        let res = self.match_shot_mode::<true>(row, out_row, s, Some(hs));
        for &edge in &hs.touched_edges {
            let e = edge as usize;
            hs.edge_weight[e] = table.edge_bg_weight[e];
        }
        hs.touched_edges.clear();
        res
    }
}
