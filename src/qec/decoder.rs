//! Union-find decoder over graphlike detector error models, and the batch driver
//! every in-crate decoder runs through.
//!
//! Weighted cluster growth in the `ln((1-p)/p)` metric followed by peeling on
//! the grown erasure, per Delfosse and Nickerson (arXiv:1709.06218).

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::DetectorErrorModel;
use super::dem::symptom_label;
use super::herald_dem::{HeraldedDem, compose_independent};
use super::splitting::{SplittingEstimate, SplittingOptions, estimate_splitting};
use crate::error::{PrismError, Result};
use crate::sim::compiled::{PackedShots, ShotLayout};

pub(super) const BOUNDARY: u32 = u32::MAX;
const EDGE_NONE: u32 = u32::MAX;
const VERTEX_NONE: u32 = u32::MAX;
const GROWTH_EPS: f64 = 1e-9;
/// Finite sentinel weight for unheralded erasure-only edges (`p_bg == 0.0`).
const NO_HERALD_UF_WEIGHT: f64 = 50.0;

#[inline]
fn uf_edge_weight(p: f64) -> f64 {
    if p <= 0.0 {
        NO_HERALD_UF_WEIGHT
    } else if p >= 0.5 {
        0.0
    } else {
        ((1.0 - p) / p).ln().min(NO_HERALD_UF_WEIGHT)
    }
}

#[derive(Debug, Clone)]
struct UfHeraldTable {
    edge_bg_prob: Vec<f64>,
    num_heralds: usize,
    herald_edge_offsets: Vec<u32>,
    herald_edge_targets: Vec<(u32, f64)>,
}

pub(super) struct UfHeraldScratch {
    edge_weight: Vec<f64>,
    patch: HeraldPatchScratch,
}

impl UfHeraldScratch {
    fn new(decoder: &UnionFindDecoder, table: &UfHeraldTable) -> Self {
        Self {
            edge_weight: decoder.edge_weight.clone(),
            patch: HeraldPatchScratch::new(&table.edge_bg_prob),
        }
    }
}

/// Union-find decoder compiled from a graphlike detector error model.
///
/// Detectors are vertices. A two-detector mechanism becomes an internal edge
/// and a one-detector mechanism a boundary edge, each weighted `ln((1-p)/p)`
/// clamped at zero. Mechanisms flipping no detector cannot enter the graph;
/// their probability mass bounds the logical error rate any decoder over the
/// model can reach. Mechanisms sharing one detector set collapse to the most
/// probable of them. Decoding uses no randomness: growth, fusion, and peeling
/// break every tie by ascending edge index in mechanism order, so equal
/// inputs give equal outputs on any thread count.
#[derive(Debug, Clone)]
pub struct UnionFindDecoder {
    num_detectors: usize,
    num_observables: usize,
    obs_words: usize,
    edge_u: Vec<u32>,
    edge_v: Vec<u32>,
    edge_weight: Vec<f64>,
    edge_obs: Vec<u64>,
    adj_offsets: Vec<u32>,
    adj_edge: Vec<u32>,
    herald: Option<Box<UfHeraldTable>>,
}

impl UnionFindDecoder {
    /// Compile a decoder from a graphlike detector error model.
    ///
    /// # Errors
    ///
    /// A mechanism flipping more than two detectors is rejected with a
    /// pointer to [`DetectorErrorModel::decompose_graphlike`]. Mechanism
    /// probabilities must lie in `[0, 1)`; a zero-probability mechanism is
    /// skipped rather than rejected.
    pub fn from_model(model: &DetectorErrorModel) -> Result<Self> {
        let GraphEdges {
            num_detectors,
            num_observables,
            edge_u,
            edge_v,
            edge_p,
            edge_obs,
        } = graphlike_edges(model, "union-find")?;
        let edge_weight: Vec<f64> = edge_p
            .iter()
            .map(|&p| ((1.0 - p) / p).ln().max(0.0))
            .collect();
        Ok(Self::from_edge_weights(
            num_detectors,
            num_observables,
            edge_u,
            edge_v,
            edge_weight,
            edge_obs,
            None,
        ))
    }

    /// Compile a herald-aware union-find decoder from a graphlike [`HeraldedDem`].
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
            edge_bg_prob,
            edge_obs,
            num_heralds,
            herald_edge_offsets,
            herald_edge_targets,
            ..
        } = graphlike_heralded_edges(dem, "union-find")?;
        let edge_weight: Vec<f64> = edge_bg_prob.iter().map(|&p| uf_edge_weight(p)).collect();
        let herald = (num_heralds > 0).then(|| {
            Box::new(UfHeraldTable {
                edge_bg_prob,
                num_heralds,
                herald_edge_offsets,
                herald_edge_targets,
            })
        });
        Ok(Self::from_edge_weights(
            num_detectors,
            num_observables,
            edge_u,
            edge_v,
            edge_weight,
            edge_obs,
            herald,
        ))
    }

    fn from_edge_weights(
        num_detectors: usize,
        num_observables: usize,
        edge_u: Vec<u32>,
        edge_v: Vec<u32>,
        edge_weight: Vec<f64>,
        edge_obs: Vec<u64>,
        herald: Option<Box<UfHeraldTable>>,
    ) -> Self {
        let obs_words = num_observables.div_ceil(64);
        let mut adj_offsets = vec![0u32; num_detectors + 1];
        for edge in 0..edge_u.len() {
            adj_offsets[edge_u[edge] as usize + 1] += 1;
            if edge_v[edge] != BOUNDARY {
                adj_offsets[edge_v[edge] as usize + 1] += 1;
            }
        }
        for v in 0..num_detectors {
            adj_offsets[v + 1] += adj_offsets[v];
        }
        let mut cursor = adj_offsets.clone();
        let mut adj_edge = vec![0u32; *adj_offsets.last().unwrap() as usize];
        for edge in 0..edge_u.len() {
            let u = edge_u[edge] as usize;
            adj_edge[cursor[u] as usize] = edge as u32;
            cursor[u] += 1;
            if edge_v[edge] != BOUNDARY {
                let v = edge_v[edge] as usize;
                adj_edge[cursor[v] as usize] = edge as u32;
                cursor[v] += 1;
            }
        }

        Self {
            num_detectors,
            num_observables,
            obs_words,
            edge_u,
            edge_v,
            edge_weight,
            edge_obs,
            adj_offsets,
            adj_edge,
            herald,
        }
    }

    pub fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    pub fn num_observables(&self) -> usize {
        self.num_observables
    }

    /// Number of herald columns expected by [`Self::decode_packed_heralded`] and
    /// [`Self::decode_shot_heralded`]; `0` for decoders built from a static model.
    pub fn num_heralds(&self) -> usize {
        self.herald.as_ref().map_or(0, |h| h.num_heralds)
    }

    /// Decode packed detector samples into predicted observable flips.
    ///
    /// Accepts either layout with one bit per detector per shot, detector `d`
    /// at bit index `d`. Returns shot-major records with one bit per
    /// observable per shot, observable `o` at bit index `o`.
    ///
    /// # Errors
    ///
    /// The input measurement count must equal the model's detector count, and
    /// every shot must be explainable: a detector component with odd defect
    /// parity and no boundary edge rejects the batch, naming the first such
    /// shot.
    pub fn decode_packed(&self, detectors: &PackedShots) -> Result<PackedShots> {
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
    /// Rejects detector or observable count mismatches, zero observables,
    /// mechanism probabilities outside `[0, 0.5)`, invalid `options`, or
    /// unexplainable syndromes.
    pub fn estimate_logical_error_rate_splitting(
        &self,
        model: &DetectorErrorModel,
        options: &SplittingOptions,
    ) -> Result<SplittingEstimate> {
        estimate_splitting(model, self, options)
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

    /// Decode `detectors` with per-shot `heralds` and return the logical error rate.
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

    fn decode_shot_heralded_row(
        &self,
        table: &UfHeraldTable,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        s: &mut DecodeScratch,
        hs: &mut UfHeraldScratch,
    ) -> std::result::Result<(), Stuck> {
        if row.iter().all(|&w| w == 0) {
            return Ok(());
        }
        if !patch_heralds_into(
            h_row,
            table.num_heralds,
            &table.herald_edge_offsets,
            &table.herald_edge_targets,
            &table.edge_bg_prob,
            &mut hs.patch,
        ) {
            return self.decode_shot(row, out_row, s);
        }
        for &edge in &hs.patch.touched {
            let e = edge as usize;
            hs.edge_weight[e] = uf_edge_weight(hs.patch.prob[e]);
        }
        let res = self.decode_shot_with_weights(&hs.edge_weight, row, out_row, s);
        for &edge in &hs.patch.touched {
            let e = edge as usize;
            hs.edge_weight[e] = self.edge_weight[e];
        }
        hs.patch.touched.clear();
        res
    }

    fn decode_shot(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        s: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        self.decode_shot_with_weights(&self.edge_weight, row, out_row, s)
    }

    fn decode_shot_with_weights(
        &self,
        edge_weight: &[f64],
        row: &[u64],
        out_row: &mut [u64],
        s: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        s.stamp += 1;
        s.shot_stamp = s.stamp;

        s.defects.clear();
        for (word_index, &bits) in row.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                s.defects
                    .push((word_index * 64) as u32 + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
        if s.defects.is_empty() {
            return Ok(());
        }

        s.active.clear();
        let mut i = 0;
        while i < s.defects.len() {
            let defect = s.defects[i];
            i += 1;
            s.activate(defect);
            s.parity[defect as usize] = true;
            s.defect_stamp[defect as usize] = s.shot_stamp;
            s.active.push(defect);
        }

        self.grow_clusters(edge_weight, s)?;

        let mut i = 0;
        while i < s.defects.len() {
            let root = s.find(s.defects[i]);
            i += 1;
            if s.peeled_stamp[root as usize] == s.shot_stamp {
                continue;
            }
            s.peeled_stamp[root as usize] = s.shot_stamp;
            self.peel_cluster(root, out_row, s);
        }
        Ok(())
    }

    // Each round grows every active cluster's non-saturated incident edges by
    // one shared increment: the minimum slack over those edges, divided by how
    // many active clusters touch the edge, so at least one edge saturates per
    // round and the loop is bounded by the edge count.
    fn grow_clusters(
        &self,
        edge_weight: &[f64],
        s: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        loop {
            s.stamp += 1;
            let round = s.stamp;

            let mut live = 0usize;
            let mut i = 0;
            while i < s.active.len() {
                let root = s.find(s.active[i]);
                i += 1;
                if s.seen_stamp[root as usize] == round {
                    continue;
                }
                s.seen_stamp[root as usize] = round;
                if s.parity[root as usize] && !s.boundary[root as usize] {
                    s.active[live] = root;
                    live += 1;
                }
            }
            s.active.truncate(live);
            if s.active.is_empty() {
                return Ok(());
            }

            s.touched.clear();
            for &root in &s.active {
                let mut grew = false;
                let mut lowest = root;
                let mut v = root;
                while v != VERTEX_NONE {
                    lowest = lowest.min(v);
                    let begin = self.adj_offsets[v as usize] as usize;
                    let end = self.adj_offsets[v as usize + 1] as usize;
                    for &edge in &self.adj_edge[begin..end] {
                        let e = edge as usize;
                        if s.edge_stamp[e] == s.shot_stamp && s.edge_saturated[e] {
                            continue;
                        }
                        grew = true;
                        if s.touch_stamp[e] == round {
                            s.touch_count[e] += 1;
                        } else {
                            s.touch_stamp[e] = round;
                            s.touch_count[e] = 1;
                            s.touched.push(edge);
                        }
                    }
                    v = s.list_next[v as usize];
                }
                if !grew {
                    return Err(Stuck { detector: lowest });
                }
            }

            let mut delta = f64::INFINITY;
            for &edge in &s.touched {
                let e = edge as usize;
                let growth = if s.edge_stamp[e] == s.shot_stamp {
                    s.edge_growth[e]
                } else {
                    0.0
                };
                let step = (edge_weight[e] - growth) / f64::from(s.touch_count[e]);
                if step < delta {
                    delta = step;
                }
            }

            s.fused.clear();
            for &edge in &s.touched {
                let e = edge as usize;
                if s.edge_stamp[e] != s.shot_stamp {
                    s.edge_stamp[e] = s.shot_stamp;
                    s.edge_growth[e] = 0.0;
                    s.edge_saturated[e] = false;
                }
                s.edge_growth[e] += f64::from(s.touch_count[e]) * delta;
                if s.edge_growth[e] + GROWTH_EPS >= edge_weight[e] {
                    s.fused.push(e as u32);
                }
            }
            s.fused.sort_unstable();
            let mut i = 0;
            while i < s.fused.len() {
                let edge = s.fused[i];
                i += 1;
                s.edge_saturated[edge as usize] = true;
                let u = self.edge_u[edge as usize];
                let v = self.edge_v[edge as usize];
                s.activate(u);
                if v == BOUNDARY {
                    let root = s.find(u);
                    s.boundary[root as usize] = true;
                    s.boundary_edge[root as usize] = s.boundary_edge[root as usize].min(edge);
                } else {
                    s.activate(v);
                    let ru = s.find(u);
                    let rv = s.find(v);
                    if ru != rv {
                        s.union(ru, rv);
                    }
                }
            }
        }
    }

    // Spanning-forest peel: leaves flush their defect through the tree edge
    // toward the root, which is the interior endpoint of the designated
    // boundary edge when the cluster touches the boundary.
    fn peel_cluster(&self, root: u32, out_row: &mut [u64], s: &mut DecodeScratch) {
        let start = if s.boundary[root as usize] {
            self.edge_u[s.boundary_edge[root as usize] as usize]
        } else {
            let mut lowest = root;
            let mut v = root;
            while v != VERTEX_NONE {
                lowest = lowest.min(v);
                v = s.list_next[v as usize];
            }
            lowest
        };

        s.order.clear();
        s.stack.clear();
        s.dfs_stamp[start as usize] = s.shot_stamp;
        s.stack.push(start);
        while let Some(v) = s.stack.pop() {
            let begin = self.adj_offsets[v as usize] as usize;
            let end = self.adj_offsets[v as usize + 1] as usize;
            for &edge in &self.adj_edge[begin..end] {
                let e = edge as usize;
                if s.edge_stamp[e] != s.shot_stamp || !s.edge_saturated[e] {
                    continue;
                }
                if self.edge_v[e] == BOUNDARY {
                    continue;
                }
                let other = if self.edge_u[e] == v {
                    self.edge_v[e]
                } else {
                    self.edge_u[e]
                };
                if s.dfs_stamp[other as usize] == s.shot_stamp {
                    continue;
                }
                s.dfs_stamp[other as usize] = s.shot_stamp;
                s.order.push((other, edge, v));
                s.stack.push(other);
            }
        }

        for &(vertex, edge, parent) in s.order.iter().rev() {
            if s.defect_stamp[vertex as usize] != s.shot_stamp {
                continue;
            }
            s.defect_stamp[vertex as usize] = 0;
            if s.defect_stamp[parent as usize] == s.shot_stamp {
                s.defect_stamp[parent as usize] = 0;
            } else {
                s.defect_stamp[parent as usize] = s.shot_stamp;
            }
            self.xor_edge_observables(edge, out_row);
        }

        if s.defect_stamp[start as usize] == s.shot_stamp {
            s.defect_stamp[start as usize] = 0;
            debug_assert!(s.boundary[root as usize]);
            self.xor_edge_observables(s.boundary_edge[root as usize], out_row);
        }
    }

    #[inline]
    fn xor_edge_observables(&self, edge: u32, out_row: &mut [u64]) {
        let base = edge as usize * self.obs_words;
        for (word, mask) in out_row
            .iter_mut()
            .zip(&self.edge_obs[base..base + self.obs_words])
        {
            *word ^= mask;
        }
    }
}

/// Deduplicated edges of a graphlike model. `edge_v` is [`BOUNDARY`] for a
/// one-detector mechanism; `edge_obs` packs `ceil(num_observables / 64)` words
/// per edge.
pub(super) struct GraphEdges {
    pub(super) num_detectors: usize,
    pub(super) num_observables: usize,
    pub(super) edge_u: Vec<u32>,
    pub(super) edge_v: Vec<u32>,
    pub(super) edge_p: Vec<f64>,
    pub(super) edge_obs: Vec<u64>,
}

/// Collect a graphlike model's edges, collapsing mechanisms that share one
/// detector set to the most probable of them. `decoding` names the decoder in
/// the hypergraph rejection message.
pub(super) fn graphlike_edges(model: &DetectorErrorModel, decoding: &str) -> Result<GraphEdges> {
    if model.num_detectors() >= BOUNDARY as usize {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "{} detectors exceed the decoder's index range",
                model.num_detectors()
            ),
        });
    }
    let obs_words = model.num_observables().div_ceil(64);
    let mut edge_u: Vec<u32> = Vec::new();
    let mut edge_v: Vec<u32> = Vec::new();
    let mut edge_p: Vec<f64> = Vec::new();
    let mut edge_obs_rows: Vec<&[usize]> = Vec::new();
    let mut slots: HashMap<(u32, u32), u32> = HashMap::new();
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
        if p == 0.0 {
            continue;
        }
        let endpoints = match *mechanism.detectors() {
            [] => continue,
            [d] => (d as u32, BOUNDARY),
            [d0, d1] => (d0 as u32, d1 as u32),
            _ => {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "mechanism `{}` flips {} detectors; {decoding} decoding needs a \
                         graphlike model, apply `decompose_graphlike` first",
                        symptom_label(mechanism),
                        mechanism.detectors().len()
                    ),
                });
            }
        };
        match slots.entry(endpoints) {
            Entry::Occupied(slot) => {
                let at = *slot.get() as usize;
                if p > edge_p[at] {
                    edge_p[at] = p;
                    edge_obs_rows[at] = mechanism.observables();
                }
            }
            Entry::Vacant(slot) => {
                slot.insert(edge_u.len() as u32);
                edge_u.push(endpoints.0);
                edge_v.push(endpoints.1);
                edge_p.push(p);
                edge_obs_rows.push(mechanism.observables());
            }
        }
    }

    let mut edge_obs = vec![0u64; edge_u.len() * obs_words];
    for (edge, row) in edge_obs_rows.iter().enumerate() {
        for &observable in *row {
            edge_obs[edge * obs_words + observable / 64] |= 1u64 << (observable % 64);
        }
    }
    Ok(GraphEdges {
        num_detectors: model.num_detectors(),
        num_observables: model.num_observables(),
        edge_u,
        edge_v,
        edge_p,
        edge_obs,
    })
}

/// Graphlike decoding graph augmented with background probabilities and sparse
/// per-herald conditional edge targets, shared by herald-aware graph decoders.
pub(super) struct HeraldedGraphEdges {
    pub(super) num_detectors: usize,
    pub(super) num_observables: usize,
    pub(super) edge_u: Vec<u32>,
    pub(super) edge_v: Vec<u32>,
    pub(super) edge_static_p: Vec<f64>,
    pub(super) edge_bg_prob: Vec<f64>,
    pub(super) edge_obs: Vec<u64>,
    pub(super) num_heralds: usize,
    pub(super) herald_edge_offsets: Vec<u32>,
    pub(super) herald_edge_targets: Vec<(u32, f64)>,
}

pub(super) fn graphlike_heralded_edges(
    dem: &HeraldedDem,
    decoding: &str,
) -> Result<HeraldedGraphEdges> {
    let model = dem.static_model();
    if model.num_detectors() >= BOUNDARY as usize {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "{} detectors exceed the decoder's index range",
                model.num_detectors()
            ),
        });
    }
    let obs_words = model.num_observables().div_ceil(64);
    let bg_probs = dem.background_probabilities();
    let mut has_herald = vec![false; model.num_mechanisms()];
    for &(m_idx, q) in dem.herald_targets() {
        if q > 0.0 {
            has_herald[m_idx as usize] = true;
        }
    }

    let mut edge_u: Vec<u32> = Vec::new();
    let mut edge_v: Vec<u32> = Vec::new();
    let mut edge_static_p: Vec<f64> = Vec::new();
    let mut edge_bg_prob: Vec<f64> = Vec::new();
    let mut edge_obs_rows: Vec<&[usize]> = Vec::new();
    let mut slots: HashMap<(u32, u32), u32> = HashMap::new();
    let mut mech_to_edge: Vec<Option<u32>> = vec![None; model.num_mechanisms()];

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
        if p_static == 0.0 && p_bg == 0.0 && !has_herald[m_idx] {
            continue;
        }
        let endpoints = match *mechanism.detectors() {
            [] => continue,
            [d] => (d as u32, BOUNDARY),
            [d0, d1] => (d0 as u32, d1 as u32),
            _ => {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "mechanism `{}` flips {} detectors; {decoding} decoding needs a \
                         graphlike model, apply `decompose_graphlike` first",
                        symptom_label(mechanism),
                        mechanism.detectors().len()
                    ),
                });
            }
        };
        match slots.entry(endpoints) {
            Entry::Occupied(slot) => {
                let at = *slot.get() as usize;
                mech_to_edge[m_idx] = Some(at as u32);
                if p_static > edge_static_p[at] {
                    edge_static_p[at] = p_static;
                    edge_bg_prob[at] = p_bg;
                    edge_obs_rows[at] = mechanism.observables();
                }
            }
            Entry::Vacant(slot) => {
                let at = edge_u.len();
                slot.insert(at as u32);
                mech_to_edge[m_idx] = Some(at as u32);
                edge_u.push(endpoints.0);
                edge_v.push(endpoints.1);
                edge_static_p.push(p_static);
                edge_bg_prob.push(p_bg);
                edge_obs_rows.push(mechanism.observables());
            }
        }
    }

    let mut edge_obs = vec![0u64; edge_u.len() * obs_words];
    for (edge, row) in edge_obs_rows.iter().enumerate() {
        for &observable in *row {
            edge_obs[edge * obs_words + observable / 64] |= 1u64 << (observable % 64);
        }
    }

    let num_heralds = dem.num_heralds();
    let mut herald_edge_offsets = Vec::with_capacity(num_heralds + 1);
    let mut herald_edge_targets: Vec<(u32, f64)> = Vec::new();
    herald_edge_offsets.push(0u32);
    let h_off = dem.herald_offsets();
    let h_tgt = dem.herald_targets();
    for h in 0..num_heralds {
        let start = herald_edge_targets.len();
        for &(m_idx, q) in &h_tgt[h_off[h] as usize..h_off[h + 1] as usize] {
            if let Some(edge) = mech_to_edge[m_idx as usize] {
                if let Some((_, existing)) = herald_edge_targets[start..]
                    .iter_mut()
                    .find(|(e, _)| *e == edge)
                {
                    *existing = compose_independent(*existing, q);
                } else {
                    herald_edge_targets.push((edge, q));
                }
            }
        }
        herald_edge_offsets.push(herald_edge_targets.len() as u32);
    }

    Ok(HeraldedGraphEdges {
        num_detectors: model.num_detectors(),
        num_observables: model.num_observables(),
        edge_u,
        edge_v,
        edge_static_p,
        edge_bg_prob,
        edge_obs,
        num_heralds,
        herald_edge_offsets,
        herald_edge_targets,
    })
}

impl ShotDecoder for UnionFindDecoder {
    type Scratch = DecodeScratch;
    type Failure = Stuck;

    fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    fn num_observables(&self) -> usize {
        self.num_observables
    }

    fn scratch(&self) -> DecodeScratch {
        DecodeScratch::new(self)
    }

    fn decode_shot(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        scratch: &mut DecodeScratch,
    ) -> std::result::Result<(), Stuck> {
        UnionFindDecoder::decode_shot(self, row, out_row, scratch)
    }

    fn failure_error(failure: Stuck, shot: usize) -> PrismError {
        failure.into_error(shot)
    }
}

impl HeraldedShotDecoder for UnionFindDecoder {
    type HeraldScratch = UfHeraldScratch;

    fn num_heralds(&self) -> usize {
        UnionFindDecoder::num_heralds(self)
    }

    fn herald_scratch(&self) -> Option<UfHeraldScratch> {
        self.herald
            .as_deref()
            .map(|table| UfHeraldScratch::new(self, table))
    }

    fn decode_shot_heralded_row(
        &self,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        scratch: &mut DecodeScratch,
        herald_scratch: &mut UfHeraldScratch,
    ) -> std::result::Result<(), Stuck> {
        let table = self
            .herald
            .as_deref()
            .expect("herald table present when herald_scratch is Some");
        UnionFindDecoder::decode_shot_heralded_row(
            self,
            table,
            row,
            h_row,
            out_row,
            scratch,
            herald_scratch,
        )
    }
}

/// Extension methods on [`PackedShots`] shared by QEC decoders.
pub(super) trait PackedShotsExt {
    /// Borrow shot-major words directly or transpose measurement-major data once.
    fn as_shot_major(&self) -> Cow<'_, [u64]>;
}

impl PackedShotsExt for PackedShots {
    #[inline]
    fn as_shot_major(&self) -> Cow<'_, [u64]> {
        match self.layout() {
            ShotLayout::ShotMajor => Cow::Borrowed(self.raw_data()),
            ShotLayout::MeasMajor => Cow::Owned(self.clone().into_shot_major_data()),
        }
    }
}

/// Path-halving union-find root lookup shared across QEC decoders.
#[inline]
pub(super) fn uf_find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        let gp = parent[parent[x] as usize];
        parent[x] = gp;
        x = gp as usize;
    }
    x
}

/// Symmetric difference of two strictly ascending `u32` slices written into `out`.
#[inline]
pub(super) fn xor_sorted_u32(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    let (mut i, mut j) = (0usize, 0usize);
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

/// Reusable per-shot stamp-marked probability scratch for herald patching.
pub(super) struct HeraldPatchScratch {
    pub(super) prob: Vec<f64>,
    pub(super) touched: Vec<u32>,
    mark: Vec<u64>,
    stamp: u64,
}

impl HeraldPatchScratch {
    pub(super) fn new(bg_prob: &[f64]) -> Self {
        Self {
            prob: bg_prob.to_vec(),
            touched: Vec::with_capacity(32),
            mark: vec![0; bg_prob.len()],
            stamp: 0,
        }
    }
}

/// Compose conditional probabilities for all fired heralds in `h_row` into
/// `patch`, recording every touched edge/column index once in `patch.touched`.
/// Returns whether any item was touched.
#[inline]
pub(super) fn patch_heralds_into(
    h_row: &[u64],
    num_heralds: usize,
    herald_offsets: &[u32],
    herald_targets: &[(u32, f64)],
    bg_prob: &[f64],
    patch: &mut HeraldPatchScratch,
) -> bool {
    patch.touched.clear();
    if h_row.iter().all(|&word| word == 0) {
        return false;
    }
    patch.stamp += 1;
    let stamp = patch.stamp;
    for (w, &word) in h_row.iter().enumerate() {
        let mut bits = word;
        let base = w * 64;
        while bits != 0 {
            let h = base + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if h >= num_heralds {
                break;
            }
            let begin = herald_offsets[h] as usize;
            let end = herald_offsets[h + 1] as usize;
            for &(item, q) in &herald_targets[begin..end] {
                let idx = item as usize;
                if patch.mark[idx] != stamp {
                    patch.mark[idx] = stamp;
                    patch.touched.push(item);
                    patch.prob[idx] = bg_prob[idx];
                }
                let p = patch.prob[idx];
                patch.prob[idx] = compose_independent(p, q);
            }
        }
    }
    !patch.touched.is_empty()
}

/// Per-shot contract the batch driver runs a decoder through. A shot reads
/// one shot-major detector row and XORs its prediction into a zeroed
/// observable row.
pub(super) trait ShotDecoder: Sync {
    type Scratch: Send;
    type Failure: Send;
    /// Batches at least this large decode on Rayon.
    #[cfg(feature = "parallel")]
    const PARALLEL_SHOT_THRESHOLD: usize = 1024;
    /// Shots per Rayon task; each task builds one scratch.
    #[cfg(feature = "parallel")]
    const SHOT_CHUNK: usize = 256;

    fn num_detectors(&self) -> usize;
    fn num_observables(&self) -> usize;
    fn scratch(&self) -> Self::Scratch;
    fn decode_shot(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> std::result::Result<(), Self::Failure>;
    fn failure_error(failure: Self::Failure, shot: usize) -> PrismError;
}

/// Per-shot contract for herald-aware decoders.
pub(super) trait HeraldedShotDecoder: ShotDecoder {
    type HeraldScratch: Send;

    fn num_heralds(&self) -> usize;
    fn herald_scratch(&self) -> Option<Self::HeraldScratch>;
    fn decode_shot_heralded_row(
        &self,
        row: &[u64],
        h_row: &[u64],
        out_row: &mut [u64],
        scratch: &mut Self::Scratch,
        herald_scratch: &mut Self::HeraldScratch,
    ) -> std::result::Result<(), Self::Failure>;
}

pub(super) fn validate_heralded_inputs(
    num_detectors: usize,
    expected_heralds: usize,
    detectors: &PackedShots,
    heralds: &PackedShots,
) -> Result<()> {
    if detectors.num_measurements() != num_detectors {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "detector shots carry {} measurements, the model has {} detectors",
                detectors.num_measurements(),
                num_detectors
            ),
        });
    }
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
    Ok(())
}

pub(super) fn decode_heralded_shot<D: HeraldedShotDecoder>(
    decoder: &D,
    syndrome: &[bool],
    heralds: &[bool],
) -> Result<Vec<bool>> {
    let num_detectors = decoder.num_detectors();
    let num_observables = decoder.num_observables();
    if syndrome.len() != num_detectors {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "syndrome has {} bits, the model has {} detectors",
                syndrome.len(),
                num_detectors
            ),
        });
    }
    let expected_heralds = decoder.num_heralds();
    if heralds.len() != expected_heralds {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "heralds has {} bits, the decoder expects {expected_heralds}",
                heralds.len()
            ),
        });
    }
    let mut det_row = vec![0u64; num_detectors.div_ceil(64)];
    for (d, &bit) in syndrome.iter().enumerate() {
        if bit {
            det_row[d / 64] |= 1u64 << (d % 64);
        }
    }
    let mut out_row = vec![0u64; num_observables.div_ceil(64)];
    let mut scratch = decoder.scratch();
    if let Some(mut hs) = decoder.herald_scratch() {
        let mut h_row = vec![0u64; expected_heralds.div_ceil(64)];
        for (h, &bit) in heralds.iter().enumerate() {
            if bit {
                h_row[h / 64] |= 1u64 << (h % 64);
            }
        }
        decoder
            .decode_shot_heralded_row(&det_row, &h_row, &mut out_row, &mut scratch, &mut hs)
            .map_err(|failure| D::failure_error(failure, 0))?;
    } else {
        decoder
            .decode_shot(&det_row, &mut out_row, &mut scratch)
            .map_err(|failure| D::failure_error(failure, 0))?;
    }
    let mut result = vec![false; num_observables];
    for (o, bit) in result.iter_mut().enumerate() {
        *bit = (out_row[o / 64] >> (o % 64)) & 1 != 0;
    }
    Ok(result)
}

pub(super) fn decode_heralded_batch<D: HeraldedShotDecoder>(
    decoder: &D,
    detectors: &PackedShots,
    heralds: &PackedShots,
) -> Result<PackedShots> {
    let num_detectors = decoder.num_detectors();
    let num_observables = decoder.num_observables();
    let expected_heralds = decoder.num_heralds();
    validate_heralded_inputs(num_detectors, expected_heralds, detectors, heralds)?;
    let Some(mut h_scratch) = decoder.herald_scratch() else {
        return decode_batch(decoder, detectors);
    };

    let num_shots = detectors.num_shots();
    let m_words = num_detectors.div_ceil(64);
    let h_words = expected_heralds.div_ceil(64);
    let det_rows = detectors.as_shot_major();
    let herald_rows = heralds.as_shot_major();
    let out_words = num_observables.div_ceil(64);
    let mut out = vec![0u64; num_shots * out_words];

    #[cfg(feature = "parallel")]
    if num_shots >= D::PARALLEL_SHOT_THRESHOLD && out_words > 0 && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        let det_rows = det_rows.as_ref();
        let herald_rows = herald_rows.as_ref();
        let failure = out
            .par_chunks_mut(D::SHOT_CHUNK * out_words)
            .enumerate()
            .map_init(
                || {
                    (
                        decoder.scratch(),
                        decoder
                            .herald_scratch()
                            .expect("herald_scratch checked above"),
                    )
                },
                |(scratch, h_scratch), (chunk, chunk_out)| {
                    for (offset, shot_out) in chunk_out.chunks_mut(out_words).enumerate() {
                        let shot = chunk * D::SHOT_CHUNK + offset;
                        let row = &det_rows[shot * m_words..(shot + 1) * m_words];
                        let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
                        if let Err(failure) = decoder
                            .decode_shot_heralded_row(row, h_row, shot_out, scratch, h_scratch)
                        {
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
            return Err(D::failure_error(failure, shot));
        }
        return Ok(PackedShots::from_shot_major(
            out,
            num_shots,
            num_observables,
        ));
    }

    let mut scratch = decoder.scratch();
    for shot in 0..num_shots {
        let row = &det_rows[shot * m_words..(shot + 1) * m_words];
        let h_row = &herald_rows[shot * h_words..(shot + 1) * h_words];
        let shot_out = &mut out[shot * out_words..(shot + 1) * out_words];
        decoder
            .decode_shot_heralded_row(row, h_row, shot_out, &mut scratch, &mut h_scratch)
            .map_err(|failure| D::failure_error(failure, shot))?;
    }
    Ok(PackedShots::from_shot_major(
        out,
        num_shots,
        num_observables,
    ))
}

pub(super) fn logical_error_rate_heralded<D: HeraldedShotDecoder>(
    decoder: &D,
    detectors: &PackedShots,
    heralds: &PackedShots,
    observables: &PackedShots,
) -> Result<f64> {
    logical_error_rate(
        &decode_heralded_batch(decoder, detectors, heralds)?,
        observables,
    )
}

pub(super) fn decode_batch<D: ShotDecoder>(
    decoder: &D,
    detectors: &PackedShots,
) -> Result<PackedShots> {
    let num_detectors = decoder.num_detectors();
    let num_observables = decoder.num_observables();
    if detectors.num_measurements() != num_detectors {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "detector shots carry {} measurements, the model has {} detectors",
                detectors.num_measurements(),
                num_detectors
            ),
        });
    }
    let num_shots = detectors.num_shots();
    let m_words = num_detectors.div_ceil(64);
    let rows = detectors.as_shot_major();
    let out_words = num_observables.div_ceil(64);
    let mut out = vec![0u64; num_shots * out_words];

    #[cfg(feature = "parallel")]
    if num_shots >= D::PARALLEL_SHOT_THRESHOLD && out_words > 0 && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        let rows = rows.as_ref();
        let failure = out
            .par_chunks_mut(D::SHOT_CHUNK * out_words)
            .enumerate()
            .map_init(
                || decoder.scratch(),
                |scratch, (chunk, chunk_out)| {
                    for (offset, shot_out) in chunk_out.chunks_mut(out_words).enumerate() {
                        let shot = chunk * D::SHOT_CHUNK + offset;
                        let row = &rows[shot * m_words..(shot + 1) * m_words];
                        if let Err(failure) = decoder.decode_shot(row, shot_out, scratch) {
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
            return Err(D::failure_error(failure, shot));
        }
        return Ok(PackedShots::from_shot_major(
            out,
            num_shots,
            num_observables,
        ));
    }

    let mut scratch = decoder.scratch();
    for shot in 0..num_shots {
        let row = &rows[shot * m_words..(shot + 1) * m_words];
        let shot_out = &mut out[shot * out_words..(shot + 1) * out_words];
        decoder
            .decode_shot(row, shot_out, &mut scratch)
            .map_err(|failure| D::failure_error(failure, shot))?;
    }
    Ok(PackedShots::from_shot_major(
        out,
        num_shots,
        num_observables,
    ))
}

pub(super) fn logical_error_rate(
    predicted: &PackedShots,
    observables: &PackedShots,
) -> Result<f64> {
    if observables.num_shots() != predicted.num_shots()
        || observables.num_measurements() != predicted.num_measurements()
    {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "observable records hold {} shots of {} observables, the prediction {} shots of {}",
                observables.num_shots(),
                observables.num_measurements(),
                predicted.num_shots(),
                predicted.num_measurements()
            ),
        });
    }
    let num_shots = predicted.num_shots();
    if num_shots == 0 {
        return Ok(0.0);
    }
    let words = predicted.num_measurements().div_ceil(64);
    if words == 0 {
        return Ok(0.0);
    }
    let actual = observables.as_shot_major();
    let tail = match predicted.num_measurements() % 64 {
        0 => u64::MAX,
        bits => (1u64 << bits) - 1,
    };
    let failures = predicted
        .raw_data()
        .chunks_exact(words)
        .zip(actual.chunks_exact(words))
        .filter(|(p, a)| {
            let last = words - 1;
            p[..last] != a[..last] || (p[last] ^ a[last]) & tail != 0
        })
        .count();
    Ok(failures as f64 / num_shots as f64)
}

pub(super) struct Stuck {
    pub(super) detector: u32,
}

impl Stuck {
    pub(super) fn into_error(self, shot: usize) -> PrismError {
        PrismError::InvalidParameter {
            message: format!(
                "shot {shot}: the detector component containing D{} has odd syndrome parity \
                 but no boundary edge, so the syndrome is impossible under the model",
                self.detector
            ),
        }
    }
}

/// Reusable per-shot decode state. Vertex and edge slots are validated by
/// stamp comparison against the current shot or round, so nothing is cleared
/// between shots and untouched slots cost nothing.
pub(super) struct DecodeScratch {
    stamp: u64,
    shot_stamp: u64,
    parent: Vec<u32>,
    size: Vec<u32>,
    parity: Vec<bool>,
    boundary: Vec<bool>,
    boundary_edge: Vec<u32>,
    list_tail: Vec<u32>,
    list_next: Vec<u32>,
    vertex_stamp: Vec<u64>,
    seen_stamp: Vec<u64>,
    defect_stamp: Vec<u64>,
    dfs_stamp: Vec<u64>,
    peeled_stamp: Vec<u64>,
    edge_stamp: Vec<u64>,
    edge_growth: Vec<f64>,
    edge_saturated: Vec<bool>,
    touch_stamp: Vec<u64>,
    touch_count: Vec<u8>,
    defects: Vec<u32>,
    active: Vec<u32>,
    touched: Vec<u32>,
    fused: Vec<u32>,
    stack: Vec<u32>,
    order: Vec<(u32, u32, u32)>,
}

impl DecodeScratch {
    fn new(decoder: &UnionFindDecoder) -> Self {
        let vertices = decoder.num_detectors;
        let edges = decoder.edge_u.len();
        Self {
            stamp: 0,
            shot_stamp: 0,
            parent: vec![0; vertices],
            size: vec![0; vertices],
            parity: vec![false; vertices],
            boundary: vec![false; vertices],
            boundary_edge: vec![0; vertices],
            list_tail: vec![0; vertices],
            list_next: vec![0; vertices],
            vertex_stamp: vec![0; vertices],
            seen_stamp: vec![0; vertices],
            defect_stamp: vec![0; vertices],
            dfs_stamp: vec![0; vertices],
            peeled_stamp: vec![0; vertices],
            edge_stamp: vec![0; edges],
            edge_growth: vec![0.0; edges],
            edge_saturated: vec![false; edges],
            touch_stamp: vec![0; edges],
            touch_count: vec![0; edges],
            defects: Vec::new(),
            active: Vec::new(),
            touched: Vec::new(),
            fused: Vec::new(),
            stack: Vec::new(),
            order: Vec::new(),
        }
    }

    fn activate(&mut self, v: u32) {
        let at = v as usize;
        if self.vertex_stamp[at] == self.shot_stamp {
            return;
        }
        self.vertex_stamp[at] = self.shot_stamp;
        self.parent[at] = v;
        self.size[at] = 1;
        self.parity[at] = false;
        self.boundary[at] = false;
        self.boundary_edge[at] = EDGE_NONE;
        self.list_tail[at] = v;
        self.list_next[at] = VERTEX_NONE;
    }

    fn find(&mut self, v: u32) -> u32 {
        uf_find(&mut self.parent, v as usize) as u32
    }

    fn union(&mut self, a: u32, b: u32) {
        let (big, small) = if self.size[a as usize] > self.size[b as usize]
            || (self.size[a as usize] == self.size[b as usize] && a < b)
        {
            (a, b)
        } else {
            (b, a)
        };
        let (big_at, small_at) = (big as usize, small as usize);
        self.parent[small_at] = big;
        self.size[big_at] += self.size[small_at];
        self.parity[big_at] ^= self.parity[small_at];
        self.boundary[big_at] |= self.boundary[small_at];
        self.boundary_edge[big_at] = self.boundary_edge[big_at].min(self.boundary_edge[small_at]);
        self.list_next[self.list_tail[big_at] as usize] = small;
        self.list_tail[big_at] = self.list_tail[small_at];
    }
}
