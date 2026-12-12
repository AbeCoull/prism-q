//! Herald-aware dynamic erasure decoding for [`MatchingDecoder`].
//!
//! Each shot with fired heralds patches only the affected edge weights in
//! `O(|H_fired|)` time, runs exact blossom matching with lazy boundary discovery
//! inside `settle`, and restores the touched edges. Zero-herald shots take the
//! static precomputed-boundary fast path directly.

use super::{INF, MatchScratch, MatchingDecoder, NONE, WEIGHT_LEVELS};
use crate::error::Result;
use crate::qec::decoder::{
    HeraldPatchScratch, HeraldedGraphEdges, HeraldedShotDecoder, Stuck, decode_heralded_batch,
    decode_heralded_shot, graphlike_heralded_edges, logical_error_rate_heralded,
    patch_heralds_into,
};
use crate::qec::herald_dem::HeraldedDem;
use crate::sim::compiled::PackedShots;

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
        let half_max = (NO_HERALD_WEIGHT / 2) as f64;
        let scaled = (w * scale).round().clamp(0.0, half_max) as i64;
        2 * scaled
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
pub(in crate::qec) struct MatchHeraldScratch {
    pub(super) edge_weight: Vec<i64>,
    patch: HeraldPatchScratch,
    pub(super) boundary_best_dist: Vec<i64>,
    pub(super) boundary_best_entry: Vec<u32>,
    pub(super) boundary_best_edge: Vec<u32>,
}

impl MatchHeraldScratch {
    fn new(table: &MatchingHeraldTable) -> Self {
        Self {
            edge_weight: table.edge_bg_weight.clone(),
            patch: HeraldPatchScratch::new(&table.edge_bg_prob),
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
        decode_heralded_shot(self, syndrome, heralds)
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
        logical_error_rate_heralded(self, detectors, heralds, observables)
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
        if !patch_heralds_into(
            h_row,
            table.num_heralds,
            &table.herald_edge_offsets,
            &table.herald_edge_targets,
            &table.edge_bg_prob,
            &mut hs.patch,
        ) {
            return self.match_shot_mode::<false>(row, out_row, s, None);
        }
        for &edge in &hs.patch.touched {
            let e = edge as usize;
            hs.edge_weight[e] = quantize_prob(hs.patch.prob[e], table.weight_scale);
        }
        let res = self.match_shot_mode::<true>(row, out_row, s, Some(hs));
        for &edge in &hs.patch.touched {
            let e = edge as usize;
            hs.edge_weight[e] = table.edge_bg_weight[e];
        }
        hs.patch.touched.clear();
        res
    }
}

impl HeraldedShotDecoder for MatchingDecoder {
    type HeraldScratch = MatchHeraldScratch;

    fn num_heralds(&self) -> usize {
        MatchingDecoder::num_heralds(self)
    }

    fn herald_scratch(&self) -> Option<MatchHeraldScratch> {
        self.herald.as_deref().map(MatchHeraldScratch::new)
    }

    fn decode_shot_heralded_row(
        &self,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        scratch: &mut MatchScratch,
        herald_scratch: &mut MatchHeraldScratch,
    ) -> std::result::Result<(), Stuck> {
        let table = self
            .herald
            .as_deref()
            .expect("herald table present when herald_scratch is Some");
        self.match_shot_heralded(table, row, h_row, out_row, scratch, herald_scratch)
            .map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qec::DetectorErrorModel;

    #[test]
    fn quantize_prob_handles_near_half_background_and_smaller_heralded_prob() {
        // Near-0.5 background yields tiny `largest` and huge `scale` so `w * scale`
        // exceeds `i64::MAX` for smaller heralded edge probabilities.
        let p_bg: f64 = 0.499_999_999_999;
        let largest = ((1.0 - p_bg) / p_bg).ln();
        let scale = WEIGHT_LEVELS / largest;
        let q = quantize_prob(0.01, scale);
        assert_eq!(q, NO_HERALD_WEIGHT);
        assert_eq!(q % 2, 0);
        assert!(q > 0);

        let static_dem = DetectorErrorModel::from_text(&format!(
            "error({p_bg}) D0 L0\nerror({p_bg}) D0 D1\nerror({p_bg}) D1\n"
        ))
        .unwrap();
        let herald_dem = HeraldedDem::from_parts(
            static_dem,
            vec![p_bg, p_bg, p_bg],
            vec![0],
            vec![0, 1],
            vec![(0, 0.01)],
        )
        .unwrap();
        let decoder = MatchingDecoder::from_heralded_model(&herald_dem).unwrap();
        let pred = decoder
            .decode_shot_heralded(&[true, false], &[true])
            .unwrap();
        assert_eq!(pred.len(), 1);
    }
}
