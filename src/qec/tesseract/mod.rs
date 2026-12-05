//! A* shortest-path maximum-likelihood hypergraph decoder (Tesseract) over
//! arbitrary detector error models.
//!
//! Searches over error subsets using an admissible lazy dual-ascent heuristic
//! with canonical lowest-degree branching and prefix blocking, per Beni,
//! Higgott, and Shutty (<https://arxiv.org/abs/2503.10988>). Supports an
//! optional BP+OSD or BP+LSD (Hillmann et al., <https://arxiv.org/abs/2406.18655>)
//! fallback when search budgets expire.

mod search;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::DetectorErrorModel;
use super::bposd::{BpOsdDecoder, BpOsdOptions};
use super::decoder::{ShotDecoder, decode_batch, logical_error_rate};
use super::dem::symptom_label;
use super::splitting::{SplittingEstimate, SplittingOptions, estimate_splitting};
use crate::error::{PrismError, Result};
use crate::sim::compiled::{PackedShots, ShotLayout};
use search::{ImpossibleSyndrome, TesseractScratch};

pub(super) const NONE: u32 = u32::MAX;
/// Maximum component detector count for allocating the dense `O(n^2 / 64)`
/// neighbor bitset table.
const MAX_DENSE_NBR_DETECTORS: usize = 4096;
/// Maximum total detector-pair incidence entries before falling back from the
/// pair hash table to direct incident-error scanning in dual ascent.
const MAX_PAIR_ENTRIES: usize = 2_000_000;

/// Fallback policy invoked when a shot exhausts `pqlimit` or empties the beam.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum TesseractFallback {
    /// Leave unresolved components as zero observable flip and flag the shot
    /// as low-confidence.
    #[default]
    None,
    /// Fall back to [`BpOsdDecoder`] with the given [`BpOsdOptions`].
    BpOsd(BpOsdOptions),
    /// Fall back to [`BpOsdDecoder`] with localized statistics decoding
    /// (BP+LSD, Hillmann et al., <https://arxiv.org/abs/2406.18655>) enabled.
    BpLsd(BpOsdOptions),
}

/// Configuration for [`TesseractDecoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TesseractOptions {
    /// Maximum allowed lit-detector excess above the best seen so far; `None`
    /// disables beam pruning.
    pub det_beam: Option<usize>,
    /// Maximum search nodes allocated per component before marking the shot
    /// low-confidence or invoking `fallback`; `None` sets no cap.
    pub pqlimit: Option<usize>,
    /// Skip expanding any residual detector syndrome already expanded during
    /// the current component search.
    pub no_revisit_dets: bool,
    /// Number of deterministic detector orderings tried when pruning occurs or
    /// a shot reaches low confidence.
    pub num_det_orders: usize,
    /// Optional fallback decoder invoked when Tesseract cannot resolve a shot
    /// within `pqlimit` and `det_beam`.
    pub fallback: TesseractFallback,
}

impl Default for TesseractOptions {
    /// Beam 10, node limit 50,000, visited-syndrome pruning enabled, single
    /// detector ordering, no fallback.
    fn default() -> Self {
        Self {
            det_beam: Some(10),
            pqlimit: Some(50_000),
            no_revisit_dets: true,
            num_det_orders: 1,
            fallback: TesseractFallback::None,
        }
    }
}

impl TesseractOptions {
    /// Unpruned exact maximum-likelihood configuration (`det_beam = None`,
    /// `pqlimit = None`, `no_revisit_dets = false`).
    pub fn exact() -> Self {
        Self {
            det_beam: None,
            pqlimit: None,
            no_revisit_dets: false,
            num_det_orders: 1,
            fallback: TesseractFallback::None,
        }
    }

    pub fn with_det_beam(mut self, det_beam: Option<usize>) -> Self {
        self.det_beam = det_beam;
        self
    }

    pub fn with_pqlimit(mut self, pqlimit: Option<usize>) -> Self {
        self.pqlimit = pqlimit;
        self
    }

    pub fn with_no_revisit_dets(mut self, no_revisit_dets: bool) -> Self {
        self.no_revisit_dets = no_revisit_dets;
        self
    }

    pub fn with_num_det_orders(mut self, num_det_orders: usize) -> Self {
        self.num_det_orders = num_det_orders;
        self
    }

    pub fn with_fallback(mut self, fallback: TesseractFallback) -> Self {
        self.fallback = fallback;
        self
    }
}

/// Batch decode output and search diagnostics from
/// [`TesseractDecoder::decode_batch_detailed`].
#[derive(Debug, Clone)]
pub struct TesseractDecodeReport {
    /// Shot-major predicted observable flips, one bit per observable per shot.
    pub predictions: PackedShots,
    /// Shots left unresolved after search (nonzero only when
    /// [`TesseractFallback::None`] is active).
    pub low_confidence_count: usize,
    /// Shots decoded by the configured fallback decoder.
    pub fallback_count: usize,
    /// Total A* search nodes expanded across all shots and components.
    pub total_node_expansions: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PairEntry {
    key: u64,
    start: u32,
    len: u32,
}

#[derive(Debug, Clone)]
pub(super) struct Component {
    pub(super) num_detectors: usize,
    pub(super) det_words: usize,
    pub(super) local_to_global: Vec<u32>,
    pub(super) err_weight: Vec<f64>,
    pub(super) err_unit_weight: Vec<f64>,
    pub(super) err_det_offsets: Vec<u32>,
    pub(super) err_det_list: Vec<u32>,
    pub(super) err_obs: Vec<u64>,
    pub(super) det_err_offsets: Vec<u32>,
    pub(super) det_err_list: Vec<u32>,
    pub(super) det_err_unit_list: Vec<u32>,
    pub(super) det_nbr_bits: Vec<u64>,
    pub(super) has_pair_table: bool,
    pair_table: Vec<PairEntry>,
    pair_mask: usize,
    pair_err_list: Vec<u32>,
    pub(super) det_orders: Vec<Vec<u32>>,
}

impl Component {
    #[inline(always)]
    pub(super) fn pair_errors(&self, a: u32, b: u32) -> &[u32] {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let key = (u64::from(lo) << 32) | u64::from(hi);
        let mut idx = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & self.pair_mask;
        loop {
            let entry = self.pair_table[idx];
            if entry.key == key {
                let start = entry.start as usize;
                return &self.pair_err_list[start..start + entry.len as usize];
            }
            if entry.key == u64::MAX {
                return &[];
            }
            idx = (idx + 1) & self.pair_mask;
        }
    }
}

/// A* shortest-path hypergraph decoder compiled from a detector error model.
///
/// Accepts arbitrary hypergraph models (color codes, bivariate bicycle qLDPC
/// codes, and raw correlated surface codes) without graphlike decomposition.
/// Mechanisms flipping at least one detector are weighted `ln((1-p)/p)`
/// clamped at zero, deduplicated by detector set keeping the highest
/// probability, and partitioned into disconnected detector components at
/// compile time. Decoding is deterministic across thread counts.
#[derive(Debug, Clone)]
pub struct TesseractDecoder {
    num_detectors: usize,
    num_observables: usize,
    pub(super) obs_words: usize,
    pub(super) det_to_comp: Vec<(u32, u32)>,
    pub(super) components: Vec<Component>,
    pub(super) options: TesseractOptions,
    pub(super) fallback: Option<BpOsdDecoder>,
}

impl TesseractDecoder {
    /// Compile a decoder with [`TesseractOptions::default`].
    ///
    /// # Errors
    ///
    /// As [`Self::with_options`].
    pub fn from_model(model: &DetectorErrorModel) -> Result<Self> {
        Self::with_options(model, TesseractOptions::default())
    }

    /// Compile a decoder from any detector error model.
    ///
    /// # Errors
    ///
    /// Rejects mechanism probabilities outside `[0, 1)`, `num_det_orders == 0`,
    /// `pqlimit == Some(0)`, and invalid fallback [`BpOsdOptions`].
    pub fn with_options(model: &DetectorErrorModel, options: TesseractOptions) -> Result<Self> {
        if options.num_det_orders == 0 {
            return Err(PrismError::InvalidParameter {
                message: "num_det_orders must be at least 1".to_string(),
            });
        }
        if options.pqlimit == Some(0) {
            return Err(PrismError::InvalidParameter {
                message: "pqlimit must be at least 1".to_string(),
            });
        }
        if model.num_detectors() >= NONE as usize {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "{} detectors exceed the decoder's index range",
                    model.num_detectors()
                ),
            });
        }

        let num_detectors = model.num_detectors();
        let num_observables = model.num_observables();
        let obs_words = num_observables.div_ceil(64);

        let mut dedup: Vec<(&[usize], f64, &[usize])> = Vec::new();
        let mut slots: HashMap<&[usize], usize> = HashMap::new();
        for mechanism in model.mechanisms() {
            let p = mechanism.probability();
            if !p.is_finite() || !(0.0..1.0).contains(&p) {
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
                    let entry = &mut dedup[*slot.get()];
                    if p > entry.1 {
                        entry.1 = p;
                        entry.2 = mechanism.observables();
                    }
                }
                Entry::Vacant(slot) => {
                    slot.insert(dedup.len());
                    dedup.push((mechanism.detectors(), p, mechanism.observables()));
                }
            }
        }

        let fallback = match options.fallback {
            TesseractFallback::None => None,
            TesseractFallback::BpOsd(bp_opts) => Some(BpOsdDecoder::with_options(model, bp_opts)?),
            TesseractFallback::BpLsd(bp_opts) => {
                Some(BpOsdDecoder::with_options(model, bp_opts)?.with_localized_statistics(true))
            }
        };

        let (det_to_comp, components) =
            compile_components(num_detectors, obs_words, &dedup, options.num_det_orders);

        Ok(Self {
            num_detectors,
            num_observables,
            obs_words,
            det_to_comp,
            components,
            options,
            fallback,
        })
    }

    pub fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    pub fn num_observables(&self) -> usize {
        self.num_observables
    }

    pub fn options(&self) -> TesseractOptions {
        self.options
    }

    /// Decode a single detector shot given as one boolean per detector into
    /// predicted observable flips.
    ///
    /// For batch decoding, prefer [`Self::decode_packed`] or
    /// [`Self::decode_batch_detailed`], which reuse scratch buffers across shots.
    ///
    /// # Errors
    ///
    /// Rejects a slice whose length differs from `num_detectors`, or an
    /// unexplainable syndrome.
    pub fn decode_shot(&self, detectors: &[bool]) -> Result<Vec<bool>> {
        if detectors.len() != self.num_detectors {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "detector shot carries {} measurements, the model has {} detectors",
                    detectors.len(),
                    self.num_detectors
                ),
            });
        }
        let m_words = self.num_detectors.div_ceil(64);
        let mut row = vec![0u64; m_words];
        for (d, &bit) in detectors.iter().enumerate() {
            if bit {
                row[d / 64] |= 1u64 << (d % 64);
            }
        }
        let mut out_row = vec![0u64; self.obs_words];
        let mut scratch = TesseractScratch::new(self);
        self.solve_shot_internal(&row, &mut out_row, &mut scratch)
            .map_err(|failure| failure.into_error(0))?;
        let mut predicted = vec![false; self.num_observables];
        for (o, slot) in predicted.iter_mut().enumerate() {
            *slot = (out_row[o / 64] >> (o % 64)) & 1 != 0;
        }
        Ok(predicted)
    }

    /// Decode packed detector samples into predicted observable flips.
    ///
    /// Layouts and bit order as [`super::UnionFindDecoder::decode_packed`].
    ///
    /// # Errors
    ///
    /// Rejects a detector count mismatch or a shot whose syndrome is
    /// impossible under the model.
    pub fn decode_packed(&self, detectors: &PackedShots) -> Result<PackedShots> {
        decode_batch(self, detectors)
    }

    /// Decode a batch of packed detector samples; alias for [`Self::decode_packed`].
    pub fn decode_batch(&self, detectors: &PackedShots) -> Result<PackedShots> {
        self.decode_packed(detectors)
    }

    /// Decode packed detector samples and return predicted observable flips
    /// together with low-confidence, fallback, and node-expansion counts.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_packed`].
    pub fn decode_batch_detailed(&self, detectors: &PackedShots) -> Result<TesseractDecodeReport> {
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

        #[cfg(feature = "parallel")]
        if num_shots >= Self::PARALLEL_SHOT_THRESHOLD && out_words > 0 {
            use rayon::prelude::*;
            let summary: std::result::Result<(usize, usize, usize), (usize, ImpossibleSyndrome)> =
                out.par_chunks_mut(Self::SHOT_CHUNK * out_words)
                    .enumerate()
                    .map_init(
                        || self.scratch(),
                        |scratch, (chunk, chunk_out)| {
                            let mut low_conf = 0usize;
                            let mut fb = 0usize;
                            let mut expansions = 0usize;
                            for (offset, shot_out) in chunk_out.chunks_mut(out_words).enumerate() {
                                let shot = chunk * Self::SHOT_CHUNK + offset;
                                let row = &rows[shot * m_words..(shot + 1) * m_words];
                                match self.solve_shot_internal(row, shot_out, scratch) {
                                    Ok(stats) => {
                                        low_conf += usize::from(stats.low_confidence);
                                        fb += usize::from(stats.used_fallback);
                                        expansions += stats.node_expansions;
                                    }
                                    Err(failure) => return Err((shot, failure)),
                                }
                            }
                            Ok((low_conf, fb, expansions))
                        },
                    )
                    .reduce(
                        || Ok((0, 0, 0)),
                        |a, b| match (a, b) {
                            (Ok((lc1, fb1, e1)), Ok((lc2, fb2, e2))) => {
                                Ok((lc1 + lc2, fb1 + fb2, e1 + e2))
                            }
                            (Err(e1), Err(e2)) => Err(if e1.0 <= e2.0 { e1 } else { e2 }),
                            (Err(e), Ok(_)) | (Ok(_), Err(e)) => Err(e),
                        },
                    );
            let (low_confidence_count, fallback_count, total_node_expansions) =
                summary.map_err(|(shot, failure)| failure.into_error(shot))?;
            return Ok(TesseractDecodeReport {
                predictions: PackedShots::from_shot_major(out, num_shots, self.num_observables),
                low_confidence_count,
                fallback_count,
                total_node_expansions,
            });
        }

        let mut scratch = self.scratch();
        let mut low_confidence_count = 0usize;
        let mut fallback_count = 0usize;
        let mut total_node_expansions = 0usize;
        for shot in 0..num_shots {
            let row = &rows[shot * m_words..(shot + 1) * m_words];
            let shot_out = if out_words > 0 {
                &mut out[shot * out_words..(shot + 1) * out_words]
            } else {
                &mut []
            };
            let stats = self
                .solve_shot_internal(row, shot_out, &mut scratch)
                .map_err(|failure| failure.into_error(shot))?;
            low_confidence_count += usize::from(stats.low_confidence);
            fallback_count += usize::from(stats.used_fallback);
            total_node_expansions += stats.node_expansions;
        }
        Ok(TesseractDecodeReport {
            predictions: PackedShots::from_shot_major(out, num_shots, self.num_observables),
            low_confidence_count,
            fallback_count,
            total_node_expansions,
        })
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
}

impl ShotDecoder for TesseractDecoder {
    type Scratch = TesseractScratch;
    type Failure = ImpossibleSyndrome;
    #[cfg(feature = "parallel")]
    const PARALLEL_SHOT_THRESHOLD: usize = 64;
    #[cfg(feature = "parallel")]
    const SHOT_CHUNK: usize = 4;

    fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    fn num_observables(&self) -> usize {
        self.num_observables
    }

    fn scratch(&self) -> TesseractScratch {
        TesseractScratch::new(self)
    }

    fn decode_shot(
        &self,
        row: &[u64],
        out_row: &mut [u64],
        scratch: &mut TesseractScratch,
    ) -> std::result::Result<(), ImpossibleSyndrome> {
        self.solve_shot_internal(row, out_row, scratch).map(|_| ())
    }

    fn failure_error(failure: ImpossibleSyndrome, shot: usize) -> PrismError {
        failure.into_error(shot)
    }
}

fn uf_find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        let gp = parent[parent[x] as usize];
        parent[x] = gp;
        x = gp as usize;
    }
    x
}

struct CompMech<'a> {
    weight: f64,
    local_dets: Vec<u32>,
    obs: &'a [usize],
    orig_idx: usize,
}

fn compile_components(
    num_detectors: usize,
    obs_words: usize,
    mechanisms: &[(&[usize], f64, &[usize])],
    num_det_orders: usize,
) -> (Vec<(u32, u32)>, Vec<Component>) {
    let mut parent: Vec<u32> = (0..num_detectors as u32).collect();
    let mut has_incident = vec![false; num_detectors];

    for (dets, _, _) in mechanisms {
        let first = dets[0];
        has_incident[first] = true;
        let r0 = uf_find(&mut parent, first);
        for &d in &dets[1..] {
            has_incident[d] = true;
            let rd = uf_find(&mut parent, d);
            if rd != r0 {
                if r0 < rd {
                    parent[rd] = r0 as u32;
                } else {
                    parent[r0] = rd as u32;
                }
            }
        }
    }

    let mut root_to_comp = vec![NONE; num_detectors];
    let mut comp_globals: Vec<Vec<u32>> = Vec::new();
    let mut det_to_comp = vec![(NONE, NONE); num_detectors];

    // Assign local detector IDs in ascending global order within each component
    // so extracting lit bits in global order yields pre-sorted local slices.
    for d in 0..num_detectors {
        if !has_incident[d] {
            continue;
        }
        let root = uf_find(&mut parent, d);
        let comp_id = if root_to_comp[root] == NONE {
            let id = comp_globals.len() as u32;
            root_to_comp[root] = id;
            comp_globals.push(Vec::new());
            id
        } else {
            root_to_comp[root]
        };
        let local_d = comp_globals[comp_id as usize].len() as u32;
        comp_globals[comp_id as usize].push(d as u32);
        det_to_comp[d] = (comp_id, local_d);
    }

    let num_comps = comp_globals.len();
    let mut comp_mechs: Vec<Vec<CompMech<'_>>> = (0..num_comps).map(|_| Vec::new()).collect();
    for (orig_idx, &(dets, p, obs)) in mechanisms.iter().enumerate() {
        let (comp_id, _) = det_to_comp[dets[0]];
        let weight = ((1.0 - p) / p).ln().max(0.0);
        let local_dets: Vec<u32> = dets.iter().map(|&d| det_to_comp[d].1).collect();
        debug_assert!(local_dets.windows(2).all(|w| w[0] < w[1]));
        comp_mechs[comp_id as usize].push(CompMech {
            weight,
            local_dets,
            obs,
            orig_idx,
        });
    }

    let mut components = Vec::with_capacity(num_comps);
    for (cid, (local_to_global, mut mechs)) in comp_globals.into_iter().zip(comp_mechs).enumerate()
    {
        // Sort errors by ascending weight so every detector's adjacency list is
        // automatically sorted by ascending weight.
        mechs.sort_by(|a, b| {
            a.weight
                .total_cmp(&b.weight)
                .then_with(|| a.local_dets.cmp(&b.local_dets))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });

        let n_c = local_to_global.len();
        let m_c = mechs.len();
        let det_words = n_c.div_ceil(64);

        let mut err_weight = Vec::with_capacity(m_c);
        let mut err_unit_weight = Vec::with_capacity(m_c);
        let mut err_det_offsets = Vec::with_capacity(m_c + 1);
        err_det_offsets.push(0u32);
        let mut err_det_list = Vec::new();
        let mut err_obs = vec![0u64; m_c * obs_words];
        let mut det_err_offsets = vec![0u32; n_c + 1];

        let mut total_pair_entries = 0usize;
        for (e_idx, mech) in mechs.iter().enumerate() {
            err_weight.push(mech.weight);
            err_unit_weight.push(mech.weight / mech.local_dets.len() as f64);
            for &d in &mech.local_dets {
                err_det_list.push(d);
                det_err_offsets[d as usize + 1] += 1;
            }
            err_det_offsets.push(err_det_list.len() as u32);
            for &o in mech.obs {
                err_obs[e_idx * obs_words + o / 64] |= 1u64 << (o % 64);
            }
            let deg = mech.local_dets.len();
            total_pair_entries = total_pair_entries.saturating_add(deg * deg.saturating_sub(1) / 2);
        }

        for d in 0..n_c {
            det_err_offsets[d + 1] += det_err_offsets[d];
        }
        let nnz = det_err_offsets[n_c] as usize;
        let mut cursor = det_err_offsets.clone();
        let mut det_err_list = vec![0u32; nnz];
        for (e_idx, mech) in mechs.iter().enumerate() {
            for &d in &mech.local_dets {
                let slot = cursor[d as usize] as usize;
                det_err_list[slot] = e_idx as u32;
                cursor[d as usize] += 1;
            }
        }

        // Pre-sort a parallel adjacency list by ascending unit weight `w_e / |e|`
        // for O(1)-amortized fractional heuristic evaluation.
        let mut det_err_unit_list = det_err_list.clone();
        for d in 0..n_c {
            let start = det_err_offsets[d] as usize;
            let end = det_err_offsets[d + 1] as usize;
            det_err_unit_list[start..end].sort_by(|&a, &b| {
                err_unit_weight[a as usize]
                    .total_cmp(&err_unit_weight[b as usize])
                    .then_with(|| a.cmp(&b))
            });
        }

        let build_pairs = total_pair_entries <= MAX_PAIR_ENTRIES;
        let det_nbr_bits = if build_pairs && n_c <= MAX_DENSE_NBR_DETECTORS {
            let mut bits = vec![0u64; n_c * det_words];
            for mech in &mechs {
                for i in 0..mech.local_dets.len() {
                    let a = mech.local_dets[i] as usize;
                    for &b_u32 in &mech.local_dets[i + 1..] {
                        let b = b_u32 as usize;
                        bits[a * det_words + b / 64] |= 1u64 << (b % 64);
                        bits[b * det_words + a / 64] |= 1u64 << (a % 64);
                    }
                }
            }
            bits
        } else {
            Vec::new()
        };

        let (pair_table, pair_mask, pair_err_list) = if build_pairs {
            build_pair_table(&mechs)
        } else {
            (Vec::new(), 0, Vec::new())
        };

        let mut det_orders = Vec::with_capacity(num_det_orders.saturating_sub(1));
        for ord in 1..num_det_orders {
            let seed = 0x5445_5353_4552_4143u64
                .wrapping_add((cid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((ord as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut perm: Vec<u32> = (0..n_c as u32).collect();
            for i in (1..n_c).rev() {
                let j = rng.random_range(0..=i);
                perm.swap(i, j);
            }
            det_orders.push(perm);
        }

        components.push(Component {
            num_detectors: n_c,
            det_words,
            local_to_global,
            err_weight,
            err_unit_weight,
            err_det_offsets,
            err_det_list,
            err_obs,
            det_err_offsets,
            det_err_list,
            det_err_unit_list,
            det_nbr_bits,
            has_pair_table: build_pairs,
            pair_table,
            pair_mask,
            pair_err_list,
            det_orders,
        });
    }

    (det_to_comp, components)
}

fn build_pair_table(mechs: &[CompMech<'_>]) -> (Vec<PairEntry>, usize, Vec<u32>) {
    let mut pairs: Vec<(u64, u32)> = Vec::new();
    for (e_idx, mech) in mechs.iter().enumerate() {
        for i in 0..mech.local_dets.len() {
            let a = u64::from(mech.local_dets[i]) << 32;
            for &b in &mech.local_dets[i + 1..] {
                pairs.push((a | u64::from(b), e_idx as u32));
            }
        }
    }
    if pairs.is_empty() {
        let empty = PairEntry {
            key: u64::MAX,
            start: 0,
            len: 0,
        };
        return (vec![empty; 16], 15, Vec::new());
    }
    pairs.sort_unstable_by_key(|&(k, e)| (k, e));

    let mut unique_pairs = 0usize;
    let mut prev_key = u64::MAX;
    for &(k, _) in &pairs {
        if k != prev_key {
            unique_pairs += 1;
            prev_key = k;
        }
    }

    let cap = (unique_pairs * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut table = vec![
        PairEntry {
            key: u64::MAX,
            start: 0,
            len: 0,
        };
        cap
    ];
    let mut pair_err_list = Vec::with_capacity(pairs.len());

    let mut i = 0usize;
    while i < pairs.len() {
        let key = pairs[i].0;
        let start = pair_err_list.len() as u32;
        while i < pairs.len() && pairs[i].0 == key {
            pair_err_list.push(pairs[i].1);
            i += 1;
        }
        let len = pair_err_list.len() as u32 - start;
        let mut slot = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & mask;
        while table[slot].key != u64::MAX {
            slot = (slot + 1) & mask;
        }
        table[slot] = PairEntry { key, start, len };
    }

    (table, mask, pair_err_list)
}
