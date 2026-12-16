//! Noise-mitigated (robust) classical shadow calibration and estimators.
//!
//! Implements Chen, Yu, Zeng, and Flammia (PRX Quantum 2, 030348, 2021):
//! - For local Pauli shadows, estimates per-weight attenuation factors `f_k`
//!   (`k = 0..=max_weight`, `f_0 = 1`) from `|0>^n` calibration snapshots using
//!   an `O(n * max_weight)` elementary symmetric polynomial DP per snapshot that
//!   averages over all `C(n, k)` subsets simultaneously.
//! - For global Clifford shadows, estimates the single global attenuation factor
//!   `f_global` from `|<0^n | U_i^dagger | b_i>|^2` on `|0>^n` calibration runs.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::estimators::validate_batches;
use super::{ClassicalShadow, PauliSchedule, ShadowData, ShadowEstimate};
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::stabilizer::overlap::{
    StabilizerOverlapScratch, stabilizer_overlap_sq_rows_with_scratch,
};
use crate::error::{PrismError, Result};
use crate::observable::PauliObservable;
use crate::pauli::{PauliAxis, PauliTerm};

/// Minimum absolute attenuation factor allowed when inverting noisy shadow channels.
const MIN_ATTENUATION_FLOOR: f64 = 1e-4;

/// Estimated noise attenuation factors for robust classical shadow mitigation.
#[derive(Debug, Clone, PartialEq)]
pub struct RobustShadowCalibration {
    num_qubits: usize,
    /// Per-weight attenuation factors `f_k` (`f_0 = 1.0`, `k = 0..=max_weight`) for local Pauli.
    pub weight_factors: Vec<f64>,
    /// Standard error for each `weight_factors[k]`.
    pub weight_std_errors: Vec<f64>,
    /// Global attenuation factor `f_global` (`Some` for GlobalClifford calibration).
    pub global_factor: Option<f64>,
    /// Standard error of `global_factor`.
    pub global_std_error: Option<f64>,
    /// Number of calibration snapshots used.
    pub num_snapshots: usize,
}

impl RobustShadowCalibration {
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Attenuation factor for a local Pauli observable of weight `k`.
    pub fn factor_for_weight(&self, k: usize) -> Result<f64> {
        if k == 0 {
            return Ok(1.0);
        }
        let &f = self
            .weight_factors
            .get(k)
            .ok_or_else(|| PrismError::InvalidParameter {
                message: format!(
                    "calibration covers weight up to {}, requested weight {k}",
                    self.weight_factors.len().saturating_sub(1)
                ),
            })?;
        if f.abs() < MIN_ATTENUATION_FLOOR {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "robust shadow attenuation factor f_{k} = {f:.3e} is below safety floor {MIN_ATTENUATION_FLOOR:.1e}"
                ),
            });
        }
        Ok(f)
    }

    /// Global attenuation factor for global Clifford shadows.
    pub fn global_factor_checked(&self) -> Result<f64> {
        let f = self
            .global_factor
            .ok_or_else(|| PrismError::InvalidParameter {
                message: "calibration was built for LocalPauli, not GlobalClifford".to_string(),
            })?;
        if f.abs() < MIN_ATTENUATION_FLOOR {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "robust shadow global attenuation factor f = {f:.3e} is below safety floor {MIN_ATTENUATION_FLOOR:.1e}"
                ),
            });
        }
        Ok(f)
    }

    /// Estimate noise attenuation factors directly from a calibration shadow
    /// acquired on the `|0>^n` state under the target measurement noise.
    pub fn from_calibration_shadow(shadow: &ClassicalShadow, max_weight: usize) -> Result<Self> {
        let n = shadow.num_qubits;
        let m = shadow.num_snapshots;
        if m == 0 {
            return Err(PrismError::InvalidParameter {
                message: "calibration shadow must contain at least 1 snapshot".to_string(),
            });
        }

        match &shadow.data {
            ShadowData::LocalPauli(data) => {
                if data.schedule != PauliSchedule::Uniform {
                    return Err(PrismError::InvalidParameter {
                        message:
                            "robust local Pauli calibration requires uniform LocalPauli snapshots"
                                .to_string(),
                    });
                }
                let k_max = max_weight.min(n);
                // Precompute binomial coefficients C(n, k) as f64 for k = 0..=k_max.
                let mut binom = vec![1.0f64; k_max + 1];
                for k in 1..=k_max {
                    binom[k] = binom[k - 1] * (n - k + 1) as f64 / k as f64;
                }

                // Elementary symmetric polynomial DP per snapshot:
                // x_q = 3 * 1[B_q == Z] * (-1)^{b_q}.
                let eval_snap = |s: usize, e: &mut [f64]| {
                    e.fill(0.0);
                    e[0] = 1.0;
                    for q in 0..n {
                        if data.basis_at(s, q) != PauliAxis::Z {
                            continue;
                        }
                        let x = if data.outcome_at(s, q) { -3.0 } else { 3.0 };
                        for k in (1..=k_max).rev() {
                            e[k] += x * e[k - 1];
                        }
                    }
                    for k in 1..=k_max {
                        e[k] /= binom[k];
                    }
                };

                let mut sums = vec![0.0f64; k_max + 1];
                let mut sq_sums = vec![0.0f64; k_max + 1];

                #[cfg(feature = "parallel")]
                if m >= 256 {
                    let (p_sum, p_sq) = (0..m)
                        .into_par_iter()
                        .fold(
                            || {
                                (
                                    vec![0.0f64; k_max + 1],
                                    vec![0.0f64; k_max + 1],
                                    vec![0.0f64; k_max + 1],
                                )
                            },
                            |(mut s_acc, mut q_acc, mut e), snap| {
                                eval_snap(snap, &mut e);
                                for k in 0..=k_max {
                                    s_acc[k] += e[k];
                                    q_acc[k] += e[k] * e[k];
                                }
                                (s_acc, q_acc, e)
                            },
                        )
                        .map(|(s_acc, q_acc, _)| (s_acc, q_acc))
                        .reduce(
                            || (vec![0.0f64; k_max + 1], vec![0.0f64; k_max + 1]),
                            |(mut s1, mut q1), (s2, q2)| {
                                for k in 0..=k_max {
                                    s1[k] += s2[k];
                                    q1[k] += q2[k];
                                }
                                (s1, q1)
                            },
                        );
                    sums = p_sum;
                    sq_sums = p_sq;
                } else {
                    let mut e = vec![0.0f64; k_max + 1];
                    for snap in 0..m {
                        eval_snap(snap, &mut e);
                        for k in 0..=k_max {
                            sums[k] += e[k];
                            sq_sums[k] += e[k] * e[k];
                        }
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    let mut e = vec![0.0f64; k_max + 1];
                    for snap in 0..m {
                        eval_snap(snap, &mut e);
                        for k in 0..=k_max {
                            sums[k] += e[k];
                            sq_sums[k] += e[k] * e[k];
                        }
                    }
                }

                let m_f = m as f64;
                let mut weight_factors = vec![1.0f64; k_max + 1];
                let mut weight_std_errors = vec![0.0f64; k_max + 1];
                for k in 1..=k_max {
                    let mean = sums[k] / m_f;
                    weight_factors[k] = mean;
                    if m > 1 {
                        let var = ((sq_sums[k] - m_f * mean * mean) / (m_f - 1.0)).max(0.0);
                        weight_std_errors[k] = (var / m_f).sqrt();
                    }
                }

                Ok(Self {
                    num_qubits: n,
                    weight_factors,
                    weight_std_errors,
                    global_factor: None,
                    global_std_error: None,
                    num_snapshots: m,
                })
            }
            ShadowData::GlobalClifford(gc) => {
                let tableaux = gc.cached_tableaux(n, m);
                let mut zero_stab = StabilizerBackend::new(0);
                crate::backend::Backend::init(&mut zero_stab, n, 0)?;
                let (z_xz, z_ph) = zero_stab.raw_tableau();
                let two_n = 2.0_f64.powi(n as i32);
                let pref = (two_n + 1.0) / (two_n - 1.0);

                #[cfg(feature = "parallel")]
                let vals: Vec<f64> = tableaux
                    .par_iter()
                    .map_init(StabilizerOverlapScratch::default, |scratch, tab| {
                        let ov = stabilizer_overlap_sq_rows_with_scratch(
                            scratch, &tab.xz, &tab.phase, z_xz, z_ph, n,
                        );
                        pref * (two_n * ov - 1.0)
                    })
                    .collect();
                #[cfg(not(feature = "parallel"))]
                let vals: Vec<f64> = {
                    let mut scratch = StabilizerOverlapScratch::default();
                    tableaux
                        .iter()
                        .map(|tab| {
                            let ov = stabilizer_overlap_sq_rows_with_scratch(
                                &mut scratch,
                                &tab.xz,
                                &tab.phase,
                                z_xz,
                                z_ph,
                                n,
                            );
                            pref * (two_n * ov - 1.0)
                        })
                        .collect()
                };

                let m_f = m as f64;
                let mean = vals.iter().sum::<f64>() / m_f;
                let se = if m > 1 {
                    let var = vals
                        .iter()
                        .map(|&v| {
                            let d = v - mean;
                            d * d
                        })
                        .sum::<f64>()
                        / (m_f - 1.0);
                    (var / m_f).sqrt()
                } else {
                    0.0
                };

                Ok(Self {
                    num_qubits: n,
                    weight_factors: vec![1.0],
                    weight_std_errors: vec![0.0],
                    global_factor: Some(mean),
                    global_std_error: Some(se),
                    num_snapshots: m,
                })
            }
        }
    }
}

fn scale_estimate(mut est: ShadowEstimate, inv_factor: f64) -> ShadowEstimate {
    est.mean *= inv_factor;
    est.median_of_means *= inv_factor;
    let abs_inv = inv_factor.abs();
    est.std_error *= abs_inv;
    est.batch_spread *= abs_inv;
    est.shadow_norm_bound *= abs_inv;
    est
}

impl ClassicalShadow {
    /// Noise-mitigated expectation value of a single Pauli string using `calibration`.
    pub fn estimate_pauli_mitigated(
        &self,
        observable: &[PauliTerm],
        num_batches: usize,
        calibration: &RobustShadowCalibration,
    ) -> Result<ShadowEstimate> {
        let raw = self.estimate_pauli(observable, num_batches)?;
        if observable.is_empty() {
            return Ok(raw);
        }
        let factor = match &self.data {
            ShadowData::LocalPauli(_) => calibration.factor_for_weight(observable.len())?,
            ShadowData::GlobalClifford(_) => calibration.global_factor_checked()?,
        };
        Ok(scale_estimate(raw, 1.0 / factor))
    }

    /// Noise-mitigated expectation values for a batch of Pauli strings.
    pub fn estimate_paulis_mitigated(
        &self,
        observables: &[Vec<PauliTerm>],
        num_batches: usize,
        calibration: &RobustShadowCalibration,
    ) -> Result<Vec<ShadowEstimate>> {
        let raw = self.estimate_paulis(observables, num_batches)?;
        raw.into_iter()
            .zip(observables)
            .map(|(est, obs)| {
                if obs.is_empty() {
                    return Ok(est);
                }
                let factor = match &self.data {
                    ShadowData::LocalPauli(_) => calibration.factor_for_weight(obs.len())?,
                    ShadowData::GlobalClifford(_) => calibration.global_factor_checked()?,
                };
                Ok(scale_estimate(est, 1.0 / factor))
            })
            .collect()
    }

    /// Noise-mitigated expectation value of a weighted `PauliObservable` sum.
    pub fn estimate_observable_mitigated(
        &self,
        observable: &PauliObservable,
        num_batches: usize,
        calibration: &RobustShadowCalibration,
    ) -> Result<ShadowEstimate> {
        validate_batches(self.num_snapshots, num_batches)?;
        // Scale each non-identity term's coefficient by 1 / f_k (or 1 / f_global),
        // preserving exact cross-term covariance within each MoM batch.
        let mut rescaled = PauliObservable::new();
        for (coeff, factors) in observable.terms() {
            if factors.is_empty() {
                rescaled.add_term(*coeff, Vec::new())?;
            } else {
                let factor = match &self.data {
                    ShadowData::LocalPauli(_) => calibration.factor_for_weight(factors.len())?,
                    ShadowData::GlobalClifford(_) => calibration.global_factor_checked()?,
                };
                rescaled.add_term(*coeff / factor, factors.clone())?;
            }
        }
        self.estimate_observable(&rescaled, num_batches)
    }

    /// Noise-mitigated fidelity against a stabilizer target state.
    pub fn estimate_fidelity_stabilizer_mitigated(
        &self,
        target: &StabilizerBackend,
        num_batches: usize,
        calibration: &RobustShadowCalibration,
    ) -> Result<ShadowEstimate> {
        let f = calibration.global_factor_checked()?;
        let raw = self.estimate_fidelity_stabilizer(target, num_batches)?;
        Ok(mitigate_fidelity_estimate(raw, self.num_qubits, f))
    }

    /// Noise-mitigated fidelity against a dense statevector target.
    pub fn estimate_fidelity_statevector_mitigated(
        &self,
        target: &[Complex64],
        num_batches: usize,
        calibration: &RobustShadowCalibration,
    ) -> Result<ShadowEstimate> {
        let f = calibration.global_factor_checked()?;
        let raw = self.estimate_fidelity_statevector(target, num_batches)?;
        Ok(mitigate_fidelity_estimate(raw, self.num_qubits, f))
    }
}

/// For global Clifford fidelity `F = Tr(|phi><phi| rho) = 2^{-n} + Tr((|phi><phi| - I/2^n) rho)`:
/// the traceless part attenuates by `f`, so `F_mit = 2^{-n} + (F_raw - 2^{-n}) / f`.
fn mitigate_fidelity_estimate(raw: ShadowEstimate, n: usize, f: f64) -> ShadowEstimate {
    let base = 2.0_f64.powi(-(n as i32));
    let inv = 1.0 / f;
    let abs_inv = inv.abs();
    ShadowEstimate {
        mean: base + (raw.mean - base) * inv,
        median_of_means: base + (raw.median_of_means - base) * inv,
        std_error: raw.std_error * abs_inv,
        batch_spread: raw.batch_spread * abs_inv,
        shadow_norm_bound: raw.shadow_norm_bound * abs_inv,
        num_batches: raw.num_batches,
    }
}
