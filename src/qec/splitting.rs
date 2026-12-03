//! Bravyi-Vargo Metropolis-Hastings multilevel splitting over detector error
//! models and in-crate decoders.
//!
//! Scales mechanism odds `o_i(s) = s * p_i / (1 - p_i)` from an elevated noise
//! level down to `s = 1` and combines adjacent level ratios via Bennett's
//! acceptance ratio estimator (PRA 88, 062308, 2013).

use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::DetectorErrorModel;
use super::decoder::ShotDecoder;
use super::dem::symptom_label;
use crate::error::{PrismError, Result};

const MC_CHUNK_SIZE: usize = 256;
const CALIBRATION_PROBE_SHOTS: usize = 500;
const CALIBRATION_MIN_RATE: f64 = 0.04;
const CALIBRATION_MAX_RATE: f64 = 0.25;
const CALIBRATION_MAX_SCALE: f64 = 1.0e6;
const CALIBRATION_BISECT_STEPS: usize = 4;
const BENNETT_MAX_ITERS: usize = 60;
const BENNETT_TOL: f64 = 1e-12;
const SCALE_53: f64 = (1u64 << 53) as f64;

const DOMAIN_CALIBRATION: u64 = 1;
const DOMAIN_TOP_MC: u64 = 2;
const DOMAIN_WALKER: u64 = 3;

/// Configuration for Bravyi-Vargo Metropolis-Hastings multilevel splitting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplittingOptions {
    pub seed: u64,
    /// Direct Monte Carlo shots drawn at the highest noise scale.
    pub top_level_shots: usize,
    /// Independent Markov chains per level; at least 2 for MCMC uncertainty.
    pub num_walkers: usize,
    /// Unrecorded equilibration steps per walker at each level transition.
    pub burn_steps: usize,
    /// Metropolis-Hastings steps per walker at each level.
    pub sample_steps: usize,
    /// Stride in steps between recorded weights.
    pub thin: usize,
    /// Starting odds scale (`>= 1.0`), or `None` for geometric auto-calibration
    /// targeting a top-level failure rate in `[0.04, 0.25]`.
    pub initial_scale: Option<f64>,
}

impl Default for SplittingOptions {
    fn default() -> Self {
        Self {
            seed: 42,
            top_level_shots: 8_000,
            num_walkers: 8,
            burn_steps: 1_500,
            sample_steps: 4_000,
            thin: 10,
            initial_scale: None,
        }
    }
}

impl SplittingOptions {
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_top_level_shots(mut self, top_level_shots: usize) -> Self {
        self.top_level_shots = top_level_shots;
        self
    }

    pub fn with_num_walkers(mut self, num_walkers: usize) -> Self {
        self.num_walkers = num_walkers;
        self
    }

    pub fn with_burn_steps(mut self, burn_steps: usize) -> Self {
        self.burn_steps = burn_steps;
        self
    }

    pub fn with_sample_steps(mut self, sample_steps: usize) -> Self {
        self.sample_steps = sample_steps;
        self
    }

    pub fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Fix the starting odds scale (`>= 1.0`), bypassing automatic calibration.
    pub fn with_initial_scale(mut self, initial_scale: f64) -> Self {
        self.initial_scale = Some(initial_scale);
        self
    }
}

/// Summary of one noise-scale level in a multilevel splitting ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplittingLevel {
    /// Odds multiplier `s >= 1.0` for this level.
    pub scale: f64,
    /// Top-level failure probability at level 0, or Bennett ratio `P(s_k) / P(s_{k-1})`
    /// for subsequent levels.
    pub ratio: f64,
    /// Estimated logical failure rate `P(s_k)` at this level.
    pub cumulative_rate: f64,
    /// Mean Hamming weight of sampled failing error configurations at this level.
    pub mean_weight: f64,
    /// Fraction of sampling-phase Metropolis-Hastings proposals accepted (`1.0` for
    /// direct Monte Carlo at scale 1).
    pub acceptance_rate: f64,
}

/// Logical error rate estimate produced by multilevel splitting.
#[derive(Debug, Clone, PartialEq)]
pub struct SplittingEstimate {
    pub logical_error_rate: f64,
    /// Base-10 logarithm of `logical_error_rate`, accurate even below `f64` subnormals.
    pub log10_error_rate: f64,
    /// Combined standard error (`logical_error_rate * relative_error`).
    pub standard_error: f64,
    /// Combined relative standard error from top-level binomial and across-walker
    /// jackknife variance.
    pub relative_error: f64,
    /// Total single-shot decoder invocations across calibration, top-level sampling,
    /// burn-in, and sampling.
    pub total_decoder_calls: usize,
    /// Splitting ladder ordered from the top scale down to `scale == 1.0`.
    pub levels: Vec<SplittingLevel>,
}

/// Estimate the logical error rate of `decoder` on `model` by multilevel splitting.
pub(super) fn estimate_splitting<D: ShotDecoder>(
    model: &DetectorErrorModel,
    decoder: &D,
    options: &SplittingOptions,
) -> Result<SplittingEstimate> {
    validate_inputs(model, decoder, options)?;
    let dem = CompiledDem::from_model(model)?;
    if dem.odds.is_empty() || !dem.has_observable {
        return Ok(SplittingEstimate {
            logical_error_rate: 0.0,
            log10_error_rate: f64::NEG_INFINITY,
            standard_error: 0.0,
            relative_error: 0.0,
            total_decoder_calls: 0,
            levels: vec![SplittingLevel {
                scale: 1.0,
                ratio: 0.0,
                cumulative_rate: 0.0,
                mean_weight: 0.0,
                acceptance_rate: 1.0,
            }],
        });
    }

    let mut total_decoder_calls = 0usize;
    let initial_scale = match options.initial_scale {
        Some(scale) => scale,
        None => {
            let (scale, probe_calls) = calibrate_initial_scale(&dem, decoder, options.seed)?;
            total_decoder_calls += probe_calls;
            scale
        }
    };

    let keep_failures = if initial_scale > 1.0 {
        options.num_walkers
    } else {
        0
    };
    let top_mc = sample_mc(
        &dem,
        decoder,
        initial_scale,
        options.top_level_shots,
        keep_failures,
        options.seed,
        DOMAIN_TOP_MC,
        0,
    )?;
    total_decoder_calls += top_mc.decoder_calls;

    let p0 = top_mc.failures as f64 / options.top_level_shots as f64;
    if initial_scale == 1.0 {
        let mean_weight = if top_mc.failures > 0 {
            top_mc.weight_sum as f64 / top_mc.failures as f64
        } else {
            0.0
        };
        let relative_error = if p0 > 0.0 {
            ((1.0 - p0) / (options.top_level_shots as f64 * p0)).sqrt()
        } else {
            0.0
        };
        let log10_error_rate = if p0 > 0.0 {
            p0.log10()
        } else {
            f64::NEG_INFINITY
        };
        return Ok(SplittingEstimate {
            logical_error_rate: p0,
            log10_error_rate,
            standard_error: p0 * relative_error,
            relative_error,
            total_decoder_calls,
            levels: vec![SplittingLevel {
                scale: 1.0,
                ratio: p0,
                cumulative_rate: p0,
                mean_weight,
                acceptance_rate: 1.0,
            }],
        });
    }

    if top_mc.failures == 0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "top-level sampling at scale {initial_scale} found zero logical failures in {} \
                 shots; increase initial_scale or top_level_shots",
                options.top_level_shots
            ),
        });
    }

    let distinct_init = top_mc.sample_failures.len() >= options.num_walkers;
    let mut walkers: Vec<Walker<D::Scratch>> = (0..options.num_walkers)
        .map(|w| {
            let init = &top_mc.sample_failures[w % top_mc.sample_failures.len()];
            Walker::new(&dem, decoder, init)
        })
        .collect();

    let mut levels = Vec::new();
    let mut level_scales: Vec<f64> = Vec::new();
    let mut level_ln_z: Vec<f64> = Vec::new();
    let mut level_total_hists: Vec<Vec<u32>> = Vec::new();
    let mut level_walker_hists: Vec<Vec<Vec<u32>>> = Vec::new();

    let mut scale = initial_scale;
    let mut ln_cum = p0.ln();
    let mut level_idx = 0usize;

    loop {
        let burn = if level_idx == 0 && distinct_init {
            0
        } else {
            options.burn_steps
        };
        let outputs =
            run_level_walkers(&dem, decoder, &mut walkers, scale, burn, options, level_idx)?;

        let mut total_accepted = 0usize;
        let mut max_len = 0usize;
        for out in &outputs {
            total_decoder_calls += out.decoder_calls;
            total_accepted += out.accepted;
            max_len = max_len.max(out.weight_counts.len());
        }
        let mut total_hist = vec![0u32; max_len];
        let mut walker_hists = Vec::with_capacity(options.num_walkers);
        for out in outputs {
            for (w, &c) in out.weight_counts.iter().enumerate() {
                total_hist[w] += c;
            }
            walker_hists.push(out.weight_counts);
        }

        let (mean_weight, std_weight) = histogram_mean_std(&total_hist);
        let acceptance_rate =
            total_accepted as f64 / (options.num_walkers * options.sample_steps) as f64;
        let cur_ln_z = dem.log_partition(scale);

        if level_idx == 0 {
            levels.push(SplittingLevel {
                scale,
                ratio: p0,
                cumulative_rate: p0,
                mean_weight,
                acceptance_rate,
            });
        } else {
            let prev_idx = level_idx - 1;
            let ln_scale_ratio = (scale / level_scales[prev_idx]).ln();
            let ln_z_diff = level_ln_z[prev_idx] - cur_ln_z;
            let ln_ratio = bennett_log_ratio(
                &level_total_hists[prev_idx],
                &total_hist,
                ln_scale_ratio,
                ln_z_diff,
            );
            ln_cum += ln_ratio;
            levels.push(SplittingLevel {
                scale,
                ratio: ln_ratio.exp(),
                cumulative_rate: ln_cum.exp(),
                mean_weight,
                acceptance_rate,
            });
        }

        level_scales.push(scale);
        level_ln_z.push(cur_ln_z);
        level_total_hists.push(total_hist);
        level_walker_hists.push(walker_hists);

        if scale == 1.0 {
            break;
        }
        let sigma = std_weight.max(1.5);
        let step_factor = (-1.0 / sigma).exp().clamp(0.55, 0.90);
        let candidate = scale * step_factor;
        scale = if candidate <= 1.0 || scale.ln() * sigma <= 1.25 {
            1.0
        } else {
            candidate
        };
        level_idx += 1;
    }

    let logical_error_rate = ln_cum.exp();
    let log10_error_rate = ln_cum / std::f64::consts::LN_10;
    let top_var_ln = (1.0 - p0) / (options.top_level_shots as f64 * p0);
    let mcmc_var_ln = jackknife_log_variance(
        &level_scales,
        &level_ln_z,
        &level_total_hists,
        &level_walker_hists,
        options.num_walkers,
    );
    let relative_error = (top_var_ln + mcmc_var_ln).sqrt();
    let standard_error = logical_error_rate * relative_error;

    Ok(SplittingEstimate {
        logical_error_rate,
        log10_error_rate,
        standard_error,
        relative_error,
        total_decoder_calls,
        levels,
    })
}

fn validate_inputs<D: ShotDecoder>(
    model: &DetectorErrorModel,
    decoder: &D,
    options: &SplittingOptions,
) -> Result<()> {
    if model.num_detectors() != decoder.num_detectors() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "model has {} detectors, decoder expects {}",
                model.num_detectors(),
                decoder.num_detectors()
            ),
        });
    }
    if model.num_observables() != decoder.num_observables() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "model has {} observables, decoder expects {}",
                model.num_observables(),
                decoder.num_observables()
            ),
        });
    }
    if model.num_observables() == 0 {
        return Err(PrismError::InvalidParameter {
            message: "multilevel splitting requires at least one logical observable".to_string(),
        });
    }
    if options.top_level_shots == 0 {
        return Err(PrismError::InvalidParameter {
            message: "top_level_shots must be at least 1".to_string(),
        });
    }
    if options.num_walkers == 0 {
        return Err(PrismError::InvalidParameter {
            message: "num_walkers must be at least 1".to_string(),
        });
    }
    if options.thin == 0 {
        return Err(PrismError::InvalidParameter {
            message: "thin must be at least 1".to_string(),
        });
    }
    if options.sample_steps < options.thin {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "sample_steps ({}) must be at least thin ({})",
                options.sample_steps, options.thin
            ),
        });
    }
    if let Some(scale) = options.initial_scale
        && (!scale.is_finite() || scale < 1.0)
    {
        return Err(PrismError::InvalidParameter {
            message: format!("initial_scale must be finite and >= 1.0, got {scale}"),
        });
    }
    Ok(())
}

struct AliasTable {
    prob: Vec<f64>,
    alias: Vec<u32>,
}

impl AliasTable {
    fn new(weights: &[f64], total: f64) -> Self {
        let n = weights.len();
        if n == 0 {
            return Self {
                prob: Vec::new(),
                alias: Vec::new(),
            };
        }
        let mut prob = vec![0.0; n];
        let mut alias = vec![0u32; n];
        let mut scaled: Vec<f64> = weights.iter().map(|&w| w * (n as f64) / total).collect();
        let mut small = Vec::with_capacity(n);
        let mut large = Vec::with_capacity(n);
        for (i, &s) in scaled.iter().enumerate() {
            if s < 1.0 {
                small.push(i);
            } else {
                large.push(i);
            }
        }
        while let Some(s) = small.pop() {
            let Some(l) = large.pop() else {
                prob[s] = 1.0;
                alias[s] = s as u32;
                break;
            };
            prob[s] = scaled[s];
            alias[s] = l as u32;
            scaled[l] = (scaled[l] + scaled[s]) - 1.0;
            if scaled[l] < 1.0 {
                small.push(l);
            } else {
                large.push(l);
            }
        }
        for i in large.into_iter().chain(small) {
            prob[i] = 1.0;
            alias[i] = i as u32;
        }
        Self { prob, alias }
    }

    #[inline(always)]
    fn sample(&self, rng: &mut ChaCha8Rng) -> u32 {
        let idx = rng.random_range(0..self.prob.len());
        if rng.random::<f64>() < self.prob[idx] {
            idx as u32
        } else {
            self.alias[idx]
        }
    }
}

struct CompiledDem {
    det_words: usize,
    obs_words: usize,
    odds: Vec<f64>,
    total_odds: f64,
    det_offsets: Vec<u32>,
    det_indices: Vec<u32>,
    obs_offsets: Vec<u32>,
    obs_indices: Vec<u32>,
    has_observable: bool,
    alias: AliasTable,
}

impl CompiledDem {
    fn from_model(model: &DetectorErrorModel) -> Result<Self> {
        let num_detectors = model.num_detectors();
        let num_observables = model.num_observables();
        let mut odds = Vec::new();
        let mut det_offsets = vec![0u32];
        let mut det_indices = Vec::new();
        let mut obs_offsets = vec![0u32];
        let mut obs_indices = Vec::new();
        let mut has_observable = false;

        for mechanism in model.mechanisms() {
            let p = mechanism.probability();
            if !p.is_finite() || !(0.0..0.5).contains(&p) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "mechanism `{}` has probability {p}, outside [0, 0.5)",
                        symptom_label(mechanism)
                    ),
                });
            }
            if p == 0.0 || (mechanism.detectors().is_empty() && mechanism.observables().is_empty())
            {
                continue;
            }
            odds.push(p / (1.0 - p));
            for &d in mechanism.detectors() {
                det_indices.push(d as u32);
            }
            det_offsets.push(det_indices.len() as u32);
            if !mechanism.observables().is_empty() {
                has_observable = true;
                for &o in mechanism.observables() {
                    obs_indices.push(o as u32);
                }
            }
            obs_offsets.push(obs_indices.len() as u32);
        }

        let total_odds: f64 = odds.iter().sum();
        let alias = AliasTable::new(&odds, total_odds);
        Ok(Self {
            det_words: num_detectors.div_ceil(64),
            obs_words: num_observables.div_ceil(64),
            odds,
            total_odds,
            det_offsets,
            det_indices,
            obs_offsets,
            obs_indices,
            has_observable,
            alias,
        })
    }

    fn log_partition(&self, scale: f64) -> f64 {
        self.odds.iter().map(|&o| (scale * o).ln_1p()).sum()
    }

    #[inline(always)]
    fn toggle_mechanism(&self, mech: usize, det_row: &mut [u64], obs_row: &mut [u64]) {
        let d0 = self.det_offsets[mech] as usize;
        let d1 = self.det_offsets[mech + 1] as usize;
        for &d in &self.det_indices[d0..d1] {
            let d = d as usize;
            det_row[d / 64] ^= 1u64 << (d % 64);
        }
        let o0 = self.obs_offsets[mech] as usize;
        let o1 = self.obs_offsets[mech + 1] as usize;
        for &o in &self.obs_indices[o0..o1] {
            let o = o as usize;
            obs_row[o / 64] ^= 1u64 << (o % 64);
        }
    }
}

struct McOutcome {
    failures: usize,
    decoder_calls: usize,
    weight_sum: usize,
    sample_failures: Vec<Vec<u32>>,
}

#[allow(clippy::too_many_arguments)]
fn sample_mc<D: ShotDecoder>(
    dem: &CompiledDem,
    decoder: &D,
    scale: f64,
    num_shots: usize,
    keep_failures: usize,
    seed: u64,
    domain: u64,
    tag: u64,
) -> Result<McOutcome> {
    let thresh53: Vec<u64> = dem
        .odds
        .iter()
        .map(|&o| {
            let so = scale * o;
            let p = so / (1.0 + so);
            (p * SCALE_53).ceil() as u64
        })
        .collect();

    let num_chunks = num_shots.div_ceil(MC_CHUNK_SIZE);
    let run_chunk = |chunk_idx: usize| -> Result<McOutcome> {
        let start = chunk_idx * MC_CHUNK_SIZE;
        let shots = (num_shots - start).min(MC_CHUNK_SIZE);
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(seed, domain, tag, chunk_idx as u64));
        let mut scratch = decoder.scratch();
        let mut det_row = vec![0u64; dem.det_words];
        let mut obs_row = vec![0u64; dem.obs_words];
        let mut out_row = vec![0u64; dem.obs_words];
        let mut active = Vec::new();
        let mut failures = 0usize;
        let mut weight_sum = 0usize;
        let mut sample_failures = Vec::new();

        for local in 0..shots {
            det_row.fill(0);
            obs_row.fill(0);
            out_row.fill(0);
            active.clear();
            for (m, &th) in thresh53.iter().enumerate() {
                if (rng.next_u64() >> 11) < th {
                    active.push(m as u32);
                    dem.toggle_mechanism(m, &mut det_row, &mut obs_row);
                }
            }
            decoder
                .decode_shot(&det_row, &mut out_row, &mut scratch)
                .map_err(|f| D::failure_error(f, start + local))?;
            if out_row != obs_row {
                failures += 1;
                weight_sum += active.len();
                if sample_failures.len() < keep_failures {
                    sample_failures.push(active.clone());
                }
            }
        }
        Ok(McOutcome {
            failures,
            decoder_calls: shots,
            weight_sum,
            sample_failures,
        })
    };

    #[cfg(feature = "parallel")]
    let chunk_results: Vec<Result<McOutcome>> = if num_chunks > 1 {
        (0..num_chunks).into_par_iter().map(run_chunk).collect()
    } else {
        (0..num_chunks).map(run_chunk).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let chunk_results: Vec<Result<McOutcome>> = (0..num_chunks).map(run_chunk).collect();

    let mut total = McOutcome {
        failures: 0,
        decoder_calls: 0,
        weight_sum: 0,
        sample_failures: Vec::with_capacity(keep_failures),
    };
    for res in chunk_results {
        let part = res?;
        total.failures += part.failures;
        total.decoder_calls += part.decoder_calls;
        total.weight_sum += part.weight_sum;
        if total.sample_failures.len() < keep_failures {
            let need = keep_failures - total.sample_failures.len();
            total
                .sample_failures
                .extend(part.sample_failures.into_iter().take(need));
        }
    }
    Ok(total)
}

fn calibrate_initial_scale<D: ShotDecoder>(
    dem: &CompiledDem,
    decoder: &D,
    seed: u64,
) -> Result<(f64, usize)> {
    let mut probe_calls = 0usize;
    let mut probe_idx = 0u64;
    let mut probe = |scale: f64| -> Result<f64> {
        let mc = sample_mc(
            dem,
            decoder,
            scale,
            CALIBRATION_PROBE_SHOTS,
            0,
            seed,
            DOMAIN_CALIBRATION,
            probe_idx,
        )?;
        probe_idx += 1;
        probe_calls += mc.decoder_calls;
        Ok(mc.failures as f64 / CALIBRATION_PROBE_SHOTS as f64)
    };

    if probe(1.0)? >= CALIBRATION_MIN_RATE {
        return Ok((1.0, probe_calls));
    }

    let mut s_lo = 1.0;
    let mut s = 2.0;
    while s <= CALIBRATION_MAX_SCALE {
        let rate = probe(s)?;
        if rate >= CALIBRATION_MIN_RATE {
            if rate <= CALIBRATION_MAX_RATE {
                return Ok((s, probe_calls));
            }
            let mut s_hi = s;
            for _ in 0..CALIBRATION_BISECT_STEPS {
                let s_mid = (s_lo * s_hi).sqrt();
                let mid_rate = probe(s_mid)?;
                if (CALIBRATION_MIN_RATE..=CALIBRATION_MAX_RATE).contains(&mid_rate) {
                    return Ok((s_mid, probe_calls));
                }
                if mid_rate < CALIBRATION_MIN_RATE {
                    s_lo = s_mid;
                } else {
                    s_hi = s_mid;
                }
            }
            return Ok((s_hi, probe_calls));
        }
        s_lo = s;
        s *= 2.0;
    }

    let max_rate = probe(CALIBRATION_MAX_SCALE)?;
    if max_rate > 0.0 {
        return Ok((CALIBRATION_MAX_SCALE, probe_calls));
    }
    Err(PrismError::InvalidParameter {
        message: format!(
            "automatic scale calibration reached {CALIBRATION_MAX_SCALE} without observing a \
             logical failure; specify initial_scale explicitly"
        ),
    })
}

struct Walker<S> {
    active: Vec<u32>,
    pos_in_active: Vec<u32>,
    det_row: Vec<u64>,
    obs_row: Vec<u64>,
    out_row: Vec<u64>,
    scratch: S,
}

struct WalkerLevelOutput {
    weight_counts: Vec<u32>,
    accepted: usize,
    decoder_calls: usize,
}

impl<S> Walker<S> {
    fn new<D: ShotDecoder<Scratch = S>>(dem: &CompiledDem, decoder: &D, initial: &[u32]) -> Self {
        let mut active = Vec::with_capacity(initial.len().max(16));
        let mut pos_in_active = vec![u32::MAX; dem.odds.len()];
        let mut det_row = vec![0u64; dem.det_words];
        let mut obs_row = vec![0u64; dem.obs_words];
        for &m in initial {
            pos_in_active[m as usize] = active.len() as u32;
            active.push(m);
            dem.toggle_mechanism(m as usize, &mut det_row, &mut obs_row);
        }
        Self {
            active,
            pos_in_active,
            det_row,
            obs_row,
            out_row: vec![0u64; dem.obs_words],
            scratch: decoder.scratch(),
        }
    }

    #[inline(always)]
    fn step<D: ShotDecoder<Scratch = S>>(
        &mut self,
        dem: &CompiledDem,
        decoder: &D,
        scale_sum: f64,
        rng: &mut ChaCha8Rng,
        decoder_calls: &mut usize,
    ) -> std::result::Result<bool, D::Failure> {
        let u_move: f64 = rng.random();
        if u_move < 0.4 {
            let j = dem.alias.sample(rng);
            if self.pos_in_active[j as usize] != u32::MAX {
                return Ok(false);
            }
            let next_w = (self.active.len() + 1) as f64;
            if scale_sum < next_w && rng.random::<f64>() >= scale_sum / next_w {
                return Ok(false);
            }
            dem.toggle_mechanism(j as usize, &mut self.det_row, &mut self.obs_row);
            self.out_row.fill(0);
            *decoder_calls += 1;
            decoder.decode_shot(&self.det_row, &mut self.out_row, &mut self.scratch)?;
            if self.out_row != self.obs_row {
                self.pos_in_active[j as usize] = self.active.len() as u32;
                self.active.push(j);
                Ok(true)
            } else {
                dem.toggle_mechanism(j as usize, &mut self.det_row, &mut self.obs_row);
                Ok(false)
            }
        } else if u_move < 0.8 {
            let w = self.active.len();
            if w == 0 {
                return Ok(false);
            }
            let idx = rng.random_range(0..w);
            let i = self.active[idx];
            let wf = w as f64;
            if wf < scale_sum && rng.random::<f64>() >= wf / scale_sum {
                return Ok(false);
            }
            dem.toggle_mechanism(i as usize, &mut self.det_row, &mut self.obs_row);
            self.out_row.fill(0);
            *decoder_calls += 1;
            decoder.decode_shot(&self.det_row, &mut self.out_row, &mut self.scratch)?;
            if self.out_row != self.obs_row {
                let last = self.active.pop().expect("active is non-empty");
                if idx < self.active.len() {
                    self.active[idx] = last;
                    self.pos_in_active[last as usize] = idx as u32;
                }
                self.pos_in_active[i as usize] = u32::MAX;
                Ok(true)
            } else {
                dem.toggle_mechanism(i as usize, &mut self.det_row, &mut self.obs_row);
                Ok(false)
            }
        } else {
            let w = self.active.len();
            if w == 0 {
                return Ok(false);
            }
            let idx = rng.random_range(0..w);
            let i = self.active[idx];
            let j = dem.alias.sample(rng);
            if self.pos_in_active[j as usize] != u32::MAX {
                return Ok(false);
            }
            dem.toggle_mechanism(i as usize, &mut self.det_row, &mut self.obs_row);
            dem.toggle_mechanism(j as usize, &mut self.det_row, &mut self.obs_row);
            self.out_row.fill(0);
            *decoder_calls += 1;
            decoder.decode_shot(&self.det_row, &mut self.out_row, &mut self.scratch)?;
            if self.out_row != self.obs_row {
                self.active[idx] = j;
                self.pos_in_active[i as usize] = u32::MAX;
                self.pos_in_active[j as usize] = idx as u32;
                Ok(true)
            } else {
                dem.toggle_mechanism(j as usize, &mut self.det_row, &mut self.obs_row);
                dem.toggle_mechanism(i as usize, &mut self.det_row, &mut self.obs_row);
                Ok(false)
            }
        }
    }

    fn run_level<D: ShotDecoder<Scratch = S>>(
        &mut self,
        dem: &CompiledDem,
        decoder: &D,
        scale_sum: f64,
        burn_steps: usize,
        options: &SplittingOptions,
        rng: &mut ChaCha8Rng,
    ) -> std::result::Result<WalkerLevelOutput, D::Failure> {
        let mut decoder_calls = 0usize;
        for _ in 0..burn_steps {
            self.step(dem, decoder, scale_sum, rng, &mut decoder_calls)?;
        }
        let mut weight_counts = Vec::with_capacity(self.active.len() + 16);
        let mut accepted = 0usize;
        for step in 0..options.sample_steps {
            if self.step(dem, decoder, scale_sum, rng, &mut decoder_calls)? {
                accepted += 1;
            }
            if (step + 1) % options.thin == 0 {
                let w = self.active.len();
                if w >= weight_counts.len() {
                    weight_counts.resize(w + 1, 0);
                }
                weight_counts[w] += 1;
            }
        }
        Ok(WalkerLevelOutput {
            weight_counts,
            accepted,
            decoder_calls,
        })
    }
}

fn run_level_walkers<D: ShotDecoder>(
    dem: &CompiledDem,
    decoder: &D,
    walkers: &mut [Walker<D::Scratch>],
    scale: f64,
    burn_steps: usize,
    options: &SplittingOptions,
    level_idx: usize,
) -> Result<Vec<WalkerLevelOutput>> {
    let scale_sum = scale * dem.total_odds;
    let run_one = |(walker_idx, walker): (usize, &mut Walker<D::Scratch>)| {
        let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(
            options.seed,
            DOMAIN_WALKER,
            level_idx as u64,
            walker_idx as u64,
        ));
        walker
            .run_level(dem, decoder, scale_sum, burn_steps, options, &mut rng)
            .map_err(|f| D::failure_error(f, walker_idx))
    };

    #[cfg(feature = "parallel")]
    let results: Vec<Result<WalkerLevelOutput>> = if walkers.len() > 1 {
        walkers.par_iter_mut().enumerate().map(run_one).collect()
    } else {
        walkers.iter_mut().enumerate().map(run_one).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<Result<WalkerLevelOutput>> =
        walkers.iter_mut().enumerate().map(run_one).collect();

    results.into_iter().collect()
}

fn histogram_mean_std(hist: &[u32]) -> (f64, f64) {
    let mut count = 0u64;
    let mut sum = 0.0;
    for (w, &c) in hist.iter().enumerate() {
        count += u64::from(c);
        sum += (w as f64) * f64::from(c);
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let n = count as f64;
    let mean = sum / n;
    let mut var = 0.0;
    for (w, &c) in hist.iter().enumerate() {
        if c > 0 {
            let d = (w as f64) - mean;
            var += f64::from(c) * d * d;
        }
    }
    (mean, (var / n).sqrt())
}

#[inline]
fn log_fermi(x: f64) -> f64 {
    if x <= 0.0 {
        -(x.exp().ln_1p())
    } else {
        -x - ((-x).exp().ln_1p())
    }
}

fn log_mean_fermi(hist: &[u32], total_count: f64, arg: impl Fn(usize) -> f64) -> f64 {
    let mut max_term = f64::NEG_INFINITY;
    for (w, &c) in hist.iter().enumerate() {
        if c > 0 {
            let term = f64::from(c).ln() + log_fermi(arg(w));
            if term > max_term {
                max_term = term;
            }
        }
    }
    let mut sum = 0.0;
    for (w, &c) in hist.iter().enumerate() {
        if c > 0 {
            let term = f64::from(c).ln() + log_fermi(arg(w));
            sum += (term - max_term).exp();
        }
    }
    max_term + sum.ln() - total_count.ln()
}

/// Bennett's optimal two-sided acceptance ratio fixed point in log space.
fn bennett_log_ratio(hist_a: &[u32], hist_b: &[u32], ln_scale_ratio: f64, ln_z_diff: f64) -> f64 {
    let count_a: f64 = hist_a.iter().map(|&c| f64::from(c)).sum();
    let count_b: f64 = hist_b.iter().map(|&c| f64::from(c)).sum();
    let (mean_a, _) = histogram_mean_std(hist_a);
    let (mean_b, _) = histogram_mean_std(hist_b);
    let mut c = 0.5 * ((mean_a + mean_b) * ln_scale_ratio + 2.0 * ln_z_diff);
    for _ in 0..BENNETT_MAX_ITERS {
        let log_fwd = log_mean_fermi(hist_a, count_a, |w| {
            c - (w as f64 * ln_scale_ratio + ln_z_diff)
        });
        let log_bwd = log_mean_fermi(hist_b, count_b, |w| {
            (w as f64 * ln_scale_ratio + ln_z_diff) - c
        });
        let next_c = c + log_fwd - log_bwd;
        if (next_c - c).abs() < BENNETT_TOL {
            return next_c;
        }
        c = next_c;
    }
    c
}

fn jackknife_log_variance(
    scales: &[f64],
    ln_z: &[f64],
    total_hists: &[Vec<u32>],
    walker_hists: &[Vec<Vec<u32>>],
    num_walkers: usize,
) -> f64 {
    if num_walkers < 2 || scales.len() < 2 {
        return 0.0;
    }
    let mut sub_a = Vec::new();
    let mut sub_b = Vec::new();
    let mut thetas = vec![0.0; num_walkers];
    for k in 0..scales.len() - 1 {
        let ln_scale_ratio = (scales[k + 1] / scales[k]).ln();
        let ln_z_diff = ln_z[k] - ln_z[k + 1];
        for (omit, theta) in thetas.iter_mut().enumerate() {
            subtract_hist(&total_hists[k], &walker_hists[k][omit], &mut sub_a);
            subtract_hist(&total_hists[k + 1], &walker_hists[k + 1][omit], &mut sub_b);
            *theta += bennett_log_ratio(&sub_a, &sub_b, ln_scale_ratio, ln_z_diff);
        }
    }
    let w = num_walkers as f64;
    let mean = thetas.iter().sum::<f64>() / w;
    let sq_sum: f64 = thetas.iter().map(|&t| (t - mean) * (t - mean)).sum();
    ((w - 1.0) / w) * sq_sum
}

fn subtract_hist(total: &[u32], omit: &[u32], out: &mut Vec<u32>) {
    out.clear();
    out.extend_from_slice(total);
    for (slot, &c) in out.iter_mut().zip(omit.iter()) {
        *slot -= c;
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn derive_seed(base: u64, domain: u64, a: u64, b: u64) -> u64 {
    let x = splitmix64(base ^ domain.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let y = splitmix64(x ^ a.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    splitmix64(y ^ b.wrapping_mul(0x94D0_49BB_1331_11EB))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_table_matches_target_distribution() {
        for weights in [
            &[1.0][..],
            &[0.25, 0.25, 0.25, 0.25],
            &[0.05, 0.15, 0.30, 0.50],
            &[0.001, 0.002, 0.003, 0.5, 0.01],
        ] {
            let total: f64 = weights.iter().sum();
            let table = AliasTable::new(weights, total);
            let n = weights.len();
            let mut exact_mass = vec![0.0; n];
            for i in 0..n {
                exact_mass[i] += table.prob[i] / n as f64;
                exact_mass[table.alias[i] as usize] += (1.0 - table.prob[i]) / n as f64;
            }
            for (i, &w) in weights.iter().enumerate() {
                assert!(
                    (exact_mass[i] - w / total).abs() < 1e-12,
                    "bin {i}: exact mass {} vs target {}",
                    exact_mass[i],
                    w / total
                );
            }
        }
        let weights = [0.05, 0.15, 0.30, 0.50];
        let total: f64 = weights.iter().sum();
        let table = AliasTable::new(&weights, total);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut counts = [0usize; 4];
        let draws = 100_000;
        for _ in 0..draws {
            counts[table.sample(&mut rng) as usize] += 1;
        }
        for (i, &w) in weights.iter().enumerate() {
            let empirical = counts[i] as f64 / draws as f64;
            assert!(
                (empirical - w / total).abs() < 0.01,
                "bin {i}: empirical {empirical} vs target {}",
                w / total
            );
        }
    }

    #[test]
    fn bennett_recovers_exact_two_state_ratio() {
        // Exact two-state distribution: w=1 has P_a=0.5, P_b=0.25; w=2 has P_a=0.5, P_b=0.125.
        // True ratio P_b(F) / P_a(F) = 0.375.
        let hist_a = [0, 300, 300];
        let hist_b = [0, 400, 200];
        let ln_ratio = bennett_log_ratio(&hist_a, &hist_b, -(2.0f64.ln()), 0.0);
        assert!((ln_ratio.exp() - 0.375).abs() < 1e-10);
    }

    #[test]
    fn bennett_handles_large_shift_without_underflow() {
        let hist_a = [0, 0, 0, 0, 500];
        let hist_b = [0, 0, 0, 0, 500];
        let ln_ratio = bennett_log_ratio(&hist_a, &hist_b, -25.0, 0.0);
        assert!((ln_ratio - (-100.0)).abs() < 1e-10);
    }
}
