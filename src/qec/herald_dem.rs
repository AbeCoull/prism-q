//! Herald-aware detector error model linking heralded erasure and Pauli channels
//! to their per-shot herald bits and conditional fault probabilities.
//!
//! References: Wu, Kolkowitz, Puri, and Thompson (<https://arxiv.org/abs/2201.03540>),
//! Delfosse and Zemor (<https://arxiv.org/abs/1703.01517>).

use std::collections::HashMap;

use super::dem::{CoverIndex, Symptom, detector_coordinates, partition_cover, symptom_label};
use super::noise::lower_qec_program_to_deferred_circuit;
use super::parity_walk::compile_fault_sites;
use super::runner::QecParityProjection;
use super::{DetectorErrorModel, ErrorMechanism, QecProgram};
use crate::error::{PrismError, Result};
use crate::sim::compiled::parity::sorted_symmetric_difference;
use crate::sim::compiled::{PackedShots, ShotLayout};

/// Independent XOR composition of two fault probabilities: `p1(1 - p2) + p2(1 - p1)`.
#[inline]
pub(super) fn compose_independent(p1: f64, p2: f64) -> f64 {
    p1 * (1.0 - p2) + p2 * (1.0 - p1)
}

/// Detector error model augmented with per-herald conditional fault tables.
///
/// [`Self::static_model`] holds the marginal [`DetectorErrorModel`] so static and
/// herald-aware decoders can be built from one derivation.
/// [`Self::background_probabilities`] gives each mechanism's exact conditional
/// probability when every herald targeting it is 0 (`0.0` for erasure-only mechanisms).
/// When herald `h` fires (`1`), each `(mechanism, cond_prob)` in
/// `&herald_targets()[herald_offsets()[h]..herald_offsets()[h + 1]]` composes
/// independently into that mechanism's shot probability via
/// `p_shot = p_bg XOR q_1 XOR ...`.
///
/// Herald columns are ordered 1-to-1 with `HERALDED_ERASE` and
/// `HERALDED_PAULI_CHANNEL_1` operations in program order, matching
/// [`super::QecSampleResult::heralds`].
#[derive(Debug, Clone, PartialEq)]
pub struct HeraldedDem {
    model: DetectorErrorModel,
    background_probabilities: Vec<f64>,
    herald_records: Vec<usize>,
    herald_offsets: Vec<u32>,
    herald_targets: Vec<(u32, f64)>,
}

impl HeraldedDem {
    /// Construct a herald-aware detector error model from validated components.
    ///
    /// # Errors
    ///
    /// Rejects length mismatches, non-monotone CSR offsets, out-of-range mechanism
    /// indices, background probabilities outside `[0, 1)`, or conditional probabilities
    /// outside `[0, 1]`.
    pub fn from_parts(
        model: DetectorErrorModel,
        background_probabilities: Vec<f64>,
        herald_records: Vec<usize>,
        herald_offsets: Vec<u32>,
        herald_targets: Vec<(u32, f64)>,
    ) -> Result<Self> {
        let num_mechanisms = model.num_mechanisms();
        if background_probabilities.len() != num_mechanisms {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "background_probabilities length {} does not match {} mechanisms",
                    background_probabilities.len(),
                    num_mechanisms
                ),
            });
        }
        for (m, &p) in background_probabilities.iter().enumerate() {
            if !(0.0..1.0).contains(&p) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "background probability {p} for mechanism {m} lies outside [0, 1)"
                    ),
                });
            }
        }
        if herald_offsets.len() != herald_records.len() + 1 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "herald_offsets length {} does not match {} heralds + 1",
                    herald_offsets.len(),
                    herald_records.len()
                ),
            });
        }
        if herald_offsets[0] != 0
            || *herald_offsets.last().unwrap() as usize != herald_targets.len()
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "herald_offsets must start at 0 and end at {} targets, got {}..{}",
                    herald_targets.len(),
                    herald_offsets[0],
                    herald_offsets.last().unwrap()
                ),
            });
        }
        for pair in herald_offsets.windows(2) {
            if pair[0] > pair[1] {
                return Err(PrismError::InvalidParameter {
                    message: "herald_offsets must be non-decreasing".to_string(),
                });
            }
        }
        for &(m, q) in &herald_targets {
            if (m as usize) >= num_mechanisms {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "herald target mechanism index {m} out of range for {num_mechanisms} mechanisms"
                    ),
                });
            }
            if !(0.0..=1.0).contains(&q) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "herald conditional probability {q} for mechanism {m} lies outside [0, 1]"
                    ),
                });
            }
        }
        Ok(Self {
            model,
            background_probabilities,
            herald_records,
            herald_offsets,
            herald_targets,
        })
    }

    /// Underlying marginal detector error model.
    pub fn static_model(&self) -> &DetectorErrorModel {
        &self.model
    }

    pub fn num_detectors(&self) -> usize {
        self.model.num_detectors()
    }

    pub fn num_observables(&self) -> usize {
        self.model.num_observables()
    }

    pub fn num_mechanisms(&self) -> usize {
        self.model.num_mechanisms()
    }

    pub fn num_heralds(&self) -> usize {
        self.herald_records.len()
    }

    /// Per-mechanism probability when all heralds targeting it are 0.
    pub fn background_probabilities(&self) -> &[f64] {
        &self.background_probabilities
    }

    /// Measurement record index in [`super::QecSampleResult::measurements`] for each herald.
    pub fn herald_records(&self) -> &[usize] {
        &self.herald_records
    }

    /// CSR offsets into [`Self::herald_targets`], length `num_heralds() + 1`.
    pub fn herald_offsets(&self) -> &[u32] {
        &self.herald_offsets
    }

    /// `(mechanism_index, conditional_probability)` pairs affected when a herald fires.
    pub fn herald_targets(&self) -> &[(u32, f64)] {
        &self.herald_targets
    }

    /// Extract the dense shot-major herald bit matrix (one column per herald) from raw
    /// [`super::QecSampleResult::measurements`].
    pub fn extract_heralds(&self, measurements: &PackedShots) -> Result<PackedShots> {
        extract_record_columns(&self.herald_records, measurements)
    }

    /// Decompose hypergraph mechanisms into graphlike components (at most two detectors
    /// each) while preserving background probabilities and per-herald conditional targets.
    ///
    /// When the same herald reaches one graphlike component through multiple mutually
    /// exclusive branches, their conditional probabilities sum (clamped to `1.0`).
    ///
    /// # Errors
    ///
    /// Fails if any mechanism flipping more than two detectors has no graphlike cover.
    pub fn decompose_graphlike(&self) -> Result<Self> {
        let mut graphlike: Vec<ErrorMechanism> = Vec::new();
        let mut bg_probs: Vec<f64> = Vec::new();
        let mut old_to_new: Vec<Option<usize>> = vec![None; self.model.num_mechanisms()];

        for (old_idx, mechanism) in self.model.mechanisms().iter().enumerate() {
            if mechanism.detectors().len() <= 2 {
                old_to_new[old_idx] = Some(graphlike.len());
                graphlike.push(mechanism.clone());
                bg_probs.push(self.background_probabilities[old_idx]);
            }
        }

        let mut mech_heralds: Vec<Vec<(usize, f64)>> =
            vec![Vec::new(); self.model.num_mechanisms()];
        for h in 0..self.num_heralds() {
            let begin = self.herald_offsets[h] as usize;
            let end = self.herald_offsets[h + 1] as usize;
            for &(m, q) in &self.herald_targets[begin..end] {
                mech_heralds[m as usize].push((h, q));
            }
        }

        let mut new_herald_lists: Vec<Vec<(u32, f64)>> = vec![Vec::new(); self.num_heralds()];
        for (old_idx, maybe_new) in old_to_new.iter().enumerate() {
            if let Some(new_idx) = *maybe_new {
                for &(h, q) in &mech_heralds[old_idx] {
                    new_herald_lists[h].push((new_idx as u32, q));
                }
            }
        }

        let index = CoverIndex::new(&graphlike, self.model.num_detectors());
        let mut by_symptom: Option<HashMap<Symptom, usize>> = None;

        for (old_idx, mechanism) in self.model.mechanisms().iter().enumerate() {
            if mechanism.detectors().len() <= 2 {
                continue;
            }
            let p_static = mechanism.probability();
            let p_bg = self.background_probabilities[old_idx];

            let components: Vec<usize> = if !mechanism.suggested_decomposition().is_empty()
                && mechanism
                    .suggested_decomposition()
                    .iter()
                    .all(|(detectors, _)| matches!(detectors.len(), 1 | 2))
            {
                let by_symptom = by_symptom.get_or_insert_with(|| {
                    graphlike
                        .iter()
                        .enumerate()
                        .map(|(at, m)| ((m.detectors().to_vec(), m.observables().to_vec()), at))
                        .collect()
                });
                let mut ids = Vec::with_capacity(mechanism.suggested_decomposition().len());
                for component in mechanism.suggested_decomposition() {
                    let at = *by_symptom.entry(component.clone()).or_insert_with(|| {
                        graphlike.push(ErrorMechanism::new(
                            0.0,
                            component.0.clone(),
                            component.1.clone(),
                            Vec::new(),
                        ));
                        bg_probs.push(0.0);
                        graphlike.len() - 1
                    });
                    ids.push(at);
                }
                ids
            } else {
                let Some(ids) = partition_cover(mechanism, &graphlike, &index) else {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "graphlike decomposition failed: mechanism `{}` has no \
                             cover by graphlike mechanisms",
                            symptom_label(mechanism)
                        ),
                    });
                };
                ids
            };

            for &at in &components {
                let prior_static = graphlike[at].probability();
                let new_static = compose_independent(prior_static, p_static);
                let dets = graphlike[at].detectors().to_vec();
                let obs = graphlike[at].observables().to_vec();
                graphlike[at] = ErrorMechanism::new(new_static, dets, obs, Vec::new());
                bg_probs[at] = compose_independent(bg_probs[at], p_bg);

                for &(h, q) in &mech_heralds[old_idx] {
                    if let Some((_, existing)) = new_herald_lists[h]
                        .iter_mut()
                        .find(|(m, _)| *m == at as u32)
                    {
                        *existing = (*existing + q).min(1.0);
                    } else {
                        new_herald_lists[h].push((at as u32, q));
                    }
                }
            }
        }

        let mut herald_offsets = Vec::with_capacity(self.num_heralds() + 1);
        let mut herald_targets = Vec::new();
        herald_offsets.push(0u32);
        for list in &new_herald_lists {
            herald_targets.extend_from_slice(list);
            herald_offsets.push(herald_targets.len() as u32);
        }

        let model = DetectorErrorModel::from_parts(
            graphlike,
            self.model.detector_coords().to_vec(),
            self.model.num_detectors(),
            self.model.num_observables(),
        );
        Ok(Self {
            model,
            background_probabilities: bg_probs,
            herald_records: self.herald_records.clone(),
            herald_offsets,
            herald_targets,
        })
    }
}

/// Extract the selected measurement record indices as a dense shot-major [`PackedShots`].
pub(super) fn extract_record_columns(
    records: &[usize],
    measurements: &PackedShots,
) -> Result<PackedShots> {
    let num_shots = measurements.num_shots();
    let num_meas = measurements.num_measurements();
    let num_cols = records.len();
    for &rec in records {
        if rec >= num_meas {
            return Err(PrismError::InvalidParameter {
                message: format!("herald record index {rec} exceeds measurement count {num_meas}"),
            });
        }
    }
    let h_words = num_cols.div_ceil(64);
    let mut out = vec![0u64; num_shots * h_words];
    if num_shots == 0 || num_cols == 0 {
        return Ok(PackedShots::from_shot_major(out, num_shots, num_cols));
    }
    match measurements.layout() {
        ShotLayout::ShotMajor => {
            let m_words = num_meas.div_ceil(64);
            let data = measurements.raw_data();
            for shot in 0..num_shots {
                let src = &data[shot * m_words..(shot + 1) * m_words];
                let dst = &mut out[shot * h_words..(shot + 1) * h_words];
                for (h, &rec) in records.iter().enumerate() {
                    let bit = (src[rec / 64] >> (rec % 64)) & 1;
                    if bit != 0 {
                        dst[h / 64] |= 1u64 << (h % 64);
                    }
                }
            }
        }
        ShotLayout::MeasMajor => {
            let s_words = num_shots.div_ceil(64);
            let data = measurements.raw_data();
            for (h, &rec) in records.iter().enumerate() {
                let h_word = h / 64;
                let h_mask = 1u64 << (h % 64);
                let row = &data[rec * s_words..(rec + 1) * s_words];
                for (sw, &word) in row.iter().enumerate() {
                    let mut bits = word;
                    let base = sw * 64;
                    while bits != 0 {
                        let shot = base + bits.trailing_zeros() as usize;
                        if shot < num_shots {
                            out[shot * h_words + h_word] |= h_mask;
                        }
                        bits &= bits - 1;
                    }
                }
            }
        }
    }
    Ok(PackedShots::from_shot_major(out, num_shots, num_cols))
}

impl QecProgram {
    /// Derive a herald-aware detector error model linking `HERALDED_ERASE` and
    /// `HERALDED_PAULI_CHANNEL_1` sites to their per-shot herald columns.
    ///
    /// Product-factorizable heralded channels (including `HERALDED_ERASE` and biased
    /// X/Z erasures satisfying `|q_I * q_Y - q_X * q_Z| <= 1e-12`) factorize into
    /// exact independent conditional X and Z mechanisms when the herald fires, avoiding
    /// spurious Y hyperedges (Wu, Kolkowitz, Puri, and Thompson,
    /// <https://arxiv.org/abs/2201.03540>; Delfosse and Zemor,
    /// <https://arxiv.org/abs/1703.01517>).
    ///
    /// # Examples
    ///
    /// ```
    /// use prism_q::{BpOsdDecoder, QecOptions, QecProgram, run_qec_program};
    ///
    /// let mut program = QecProgram::from_text(
    ///     "R 0 1 2
    ///      HERALDED_ERASE(0.1) 0 1 2
    ///      CX 0 1 2 1
    ///      M 1
    ///      DETECTOR rec[-1]
    ///      M 0 2
    ///      OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]",
    /// )?;
    /// program.set_options(QecOptions {
    ///     shots: 64,
    ///     seed: 42,
    ///     keep_measurements: false,
    ///     ..QecOptions::default()
    /// });
    /// let dem = program.heralded_detector_error_model()?;
    /// let result = run_qec_program(&program)?;
    /// let heralds = result.heralds.as_ref().expect("heralded program emits heralds");
    /// let decoder = BpOsdDecoder::from_heralded_model(&dem)?;
    /// let predicted = decoder.decode_packed_heralded(&result.detectors, heralds)?;
    /// assert_eq!(predicted.num_shots(), 64);
    /// # Ok::<(), prism_q::PrismError>(())
    /// ```
    pub fn heralded_detector_error_model(&self) -> Result<HeraldedDem> {
        derive_heralded_detector_error_model(self, true)
    }
}

fn symptom_from_outputs(outputs: &[u32], num_detectors: usize) -> Symptom {
    let split = outputs.partition_point(|&output| (output as usize) < num_detectors);
    (
        outputs[..split]
            .iter()
            .map(|&output| output as usize)
            .collect(),
        outputs[split..]
            .iter()
            .map(|&output| output as usize - num_detectors)
            .collect(),
    )
}

fn xor_symptoms(a: &Symptom, b: &Symptom) -> Symptom {
    (
        sorted_symmetric_difference(&a.0, &b.0),
        sorted_symmetric_difference(&a.1, &b.1),
    )
}

fn is_empty_symptom(s: &Symptom) -> bool {
    s.0.is_empty() && s.1.is_empty()
}

fn get_or_insert_symptom(
    symptom: Symptom,
    index: &mut HashMap<Symptom, usize>,
    symptoms: &mut Vec<Symptom>,
    static_probs: &mut Vec<f64>,
    bg_probs: &mut Vec<f64>,
) -> usize {
    if let Some(&at) = index.get(&symptom) {
        at
    } else {
        let at = symptoms.len();
        index.insert(symptom.clone(), at);
        symptoms.push(symptom);
        static_probs.push(0.0);
        bg_probs.push(0.0);
        at
    }
}

pub(super) fn derive_heralded_detector_error_model(
    program: &QecProgram,
    factorize_products: bool,
) -> Result<HeraldedDem> {
    if program.has_leakage() {
        return Err(super::leakage::leakage_rejection("detector error model"));
    }
    let detector_rows = program.detector_rows()?;
    let observable_rows = program.observable_rows()?;
    let num_detectors = detector_rows.len();
    let num_observables = observable_rows.len();
    let projection =
        QecParityProjection::new(program.num_measurements(), &detector_rows, &observable_rows);
    let deferred = lower_qec_program_to_deferred_circuit(program)?;
    let sites = compile_fault_sites(&deferred, &projection)?;

    let herald_records = program.herald_records();
    let mut herald_lists: Vec<Vec<(u32, f64)>> = vec![Vec::new(); herald_records.len()];

    let mut index: HashMap<Symptom, usize> = HashMap::new();
    let mut static_probs: Vec<f64> = Vec::new();
    let mut bg_probs: Vec<f64> = Vec::new();
    let mut symptoms: Vec<Symptom> = Vec::new();

    let mut local: Vec<(Symptom, f64)> = Vec::new();
    for (maybe_herald, branches) in sites.sites_with_heralds() {
        local.clear();
        let mut by_letter: [Option<Symptom>; 4] = [None, None, None, None];

        for (branch_idx, probability, outputs) in branches {
            if let Some(meta) = maybe_herald {
                let letter = meta.branch_letters[branch_idx] as usize;
                let sym = symptom_from_outputs(outputs, num_detectors);
                by_letter[letter] = Some(sym.clone());
                if !is_empty_symptom(&sym) {
                    match local.iter_mut().find(|(existing, _)| *existing == sym) {
                        Some((_, total)) => *total += probability,
                        None => local.push((sym, probability)),
                    }
                }
            } else {
                if outputs.is_empty() {
                    continue;
                }
                let sym = symptom_from_outputs(outputs, num_detectors);
                match local.iter_mut().find(|(existing, _)| *existing == sym) {
                    Some((_, total)) => *total += probability,
                    None => local.push((sym, probability)),
                }
            }
        }

        for (symptom, probability) in &local {
            let at = get_or_insert_symptom(
                symptom.clone(),
                &mut index,
                &mut symptoms,
                &mut static_probs,
                &mut bg_probs,
            );
            static_probs[at] = compose_independent(static_probs[at], *probability);
            if maybe_herald.is_none() {
                bg_probs[at] = compose_independent(bg_probs[at], *probability);
            }
        }

        let Some(meta) = maybe_herald else {
            continue;
        };

        let [qi, qx, qy, qz] = meta.cond_probs;
        let is_product = (qi * qy - qx * qz).abs() <= 1e-12;
        let a = qx + qy;
        let b = qz + qy;

        let sx = by_letter[1]
            .clone()
            .or_else(|| match (&by_letter[2], &by_letter[3]) {
                (Some(sy), Some(sz)) => Some(xor_symptoms(sy, sz)),
                _ => None,
            });
        let sz = by_letter[3]
            .clone()
            .or_else(|| match (&by_letter[2], &by_letter[1]) {
                (Some(sy), Some(sx)) => Some(xor_symptoms(sy, sx)),
                _ => None,
            });

        let can_factorize = factorize_products
            && is_product
            && (a == 0.0 || sx.is_some())
            && (b == 0.0 || sz.is_some());

        let mut cond_entries: Vec<(u32, f64)> = Vec::new();
        if can_factorize {
            let sx = sx.filter(|s| a > 0.0 && !is_empty_symptom(s));
            let sz = sz.filter(|s| b > 0.0 && !is_empty_symptom(s));
            match (sx, sz) {
                (Some(sym_x), Some(sym_z)) if sym_x == sym_z => {
                    let at = get_or_insert_symptom(
                        sym_x,
                        &mut index,
                        &mut symptoms,
                        &mut static_probs,
                        &mut bg_probs,
                    );
                    cond_entries.push((at as u32, compose_independent(a, b)));
                }
                (sx_opt, sz_opt) => {
                    if let Some(sym_x) = sx_opt {
                        let at = get_or_insert_symptom(
                            sym_x,
                            &mut index,
                            &mut symptoms,
                            &mut static_probs,
                            &mut bg_probs,
                        );
                        cond_entries.push((at as u32, a));
                    }
                    if let Some(sym_z) = sz_opt {
                        let at = get_or_insert_symptom(
                            sym_z,
                            &mut index,
                            &mut symptoms,
                            &mut static_probs,
                            &mut bg_probs,
                        );
                        cond_entries.push((at as u32, b));
                    }
                }
            }
        } else {
            let mut merged: Vec<(Symptom, f64)> = Vec::new();
            for (letter, q) in [(1usize, qx), (2usize, qy), (3usize, qz)] {
                if q <= 0.0 {
                    continue;
                }
                if let Some(sym) = &by_letter[letter] {
                    if is_empty_symptom(sym) {
                        continue;
                    }
                    match merged.iter_mut().find(|(existing, _)| existing == sym) {
                        Some((_, total)) => *total += q,
                        None => merged.push((sym.clone(), q)),
                    }
                }
            }
            for (sym, q) in merged {
                let at = get_or_insert_symptom(
                    sym,
                    &mut index,
                    &mut symptoms,
                    &mut static_probs,
                    &mut bg_probs,
                );
                cond_entries.push((at as u32, q.min(1.0)));
            }
        }

        if !cond_entries.is_empty() {
            let h_idx = herald_records
                .binary_search(&meta.record)
                .expect("herald record belongs to program.herald_records()");
            herald_lists[h_idx] = cond_entries;
        }
    }

    let mechanisms: Vec<ErrorMechanism> = symptoms
        .into_iter()
        .zip(static_probs)
        .map(|((detectors, observables), p)| {
            ErrorMechanism::new(p, detectors, observables, Vec::new())
        })
        .collect();

    let mut herald_offsets = Vec::with_capacity(herald_records.len() + 1);
    let mut herald_targets = Vec::new();
    herald_offsets.push(0u32);
    for list in &herald_lists {
        herald_targets.extend_from_slice(list);
        herald_offsets.push(herald_targets.len() as u32);
    }

    let model = DetectorErrorModel::from_parts(
        mechanisms,
        detector_coordinates(program),
        num_detectors,
        num_observables,
    );
    Ok(HeraldedDem {
        model,
        background_probabilities: bg_probs,
        herald_records,
        herald_offsets,
        herald_targets,
    })
}
