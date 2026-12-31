//! Linear median-of-means estimators for classical shadows.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    ClassicalShadow, CompactTableau, GlobalCliffordData, LocalPauliData, PauliSchedule, ShadowData,
    ShadowEstimate,
};
use crate::backend::Backend;
use crate::backend::mps::MpsBackend;
use crate::backend::schmidt::validate_qubit_set;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::stabilizer::dense::stabilizer_statevector_overlap_sq;
use crate::backend::stabilizer::kernels::rowops::{pack_pauli_string, pauli_expectation};
use crate::backend::stabilizer::overlap::{
    StabilizerOverlapScratch, stabilizer_overlap_sq_rows_with_scratch,
};
use crate::error::{PrismError, Result};
use crate::metadata::{Exactness, RunMetadata};
use crate::observable::{PauliObservable, validate_observable};
use crate::pauli::{PauliAxis, PauliTerm};

/// Compute the median of a non-empty slice of finite floats (mutates order in place).
pub(crate) fn median_in_place(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// Validate `num_batches` against `sample_count`.
pub(crate) fn validate_batches(sample_count: usize, num_batches: usize) -> Result<()> {
    if num_batches == 0 {
        return Err(PrismError::InvalidParameter {
            message: "num_batches must be at least 1".to_string(),
        });
    }
    if sample_count == 0 {
        return Err(PrismError::InvalidParameter {
            message: "cannot estimate from an empty sample set".to_string(),
        });
    }
    if num_batches > sample_count {
        return Err(PrismError::InvalidParameter {
            message: format!("num_batches ({num_batches}) exceeds sample count ({sample_count})"),
        });
    }
    Ok(())
}

/// Partition `values` into `num_batches` contiguous deterministic batches and
/// compute the mean, median-of-means, standard error, batch spread, and
/// theoretical shadow-norm bound.
pub(crate) fn mom_aggregate(
    values: &[f64],
    num_batches: usize,
    shadow_norm_sq: f64,
) -> Result<ShadowEstimate> {
    let m = values.len();
    validate_batches(m, num_batches)?;

    let mut sum = 0.0;
    for &v in values {
        sum += v;
    }
    let mean = sum / m as f64;

    let std_error = if m > 1 {
        let var: f64 = values
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (m - 1) as f64;
        (var / m as f64).sqrt()
    } else {
        0.0
    };

    let mut batch_means = Vec::with_capacity(num_batches);
    let base = m / num_batches;
    let rem = m % num_batches;
    let mut start = 0usize;
    for b in 0..num_batches {
        let len = base + usize::from(b < rem);
        let b_sum: f64 = values[start..start + len].iter().sum();
        batch_means.push(b_sum / len as f64);
        start += len;
    }

    let batch_spread = if num_batches > 1 {
        let b_mean = batch_means.iter().sum::<f64>() / num_batches as f64;
        let b_var = batch_means
            .iter()
            .map(|&bm| {
                let d = bm - b_mean;
                d * d
            })
            .sum::<f64>()
            / (num_batches - 1) as f64;
        b_var.sqrt()
    } else {
        0.0
    };

    let median_of_means = median_in_place(&mut batch_means);
    let shadow_norm_bound = (shadow_norm_sq.max(0.0) / m as f64).sqrt();

    Ok(ShadowEstimate {
        mean,
        median_of_means,
        std_error,
        batch_spread,
        shadow_norm_bound,
        num_batches,
    })
}

/// Evaluate a single snapshot's local Pauli estimator for a Pauli string `terms`
/// in `O(k)` bit lookups with zero heap allocation.
#[inline(always)]
pub(crate) fn eval_local_pauli_snapshot(
    data: &LocalPauliData,
    snapshot: usize,
    terms: &[PauliTerm],
    scale: f64,
) -> f64 {
    let mut parity = false;
    for term in terms {
        if data.basis_at(snapshot, term.qubit) != term.axis {
            return 0.0;
        }
        parity ^= data.outcome_at(snapshot, term.qubit);
    }
    if parity { -scale } else { scale }
}

/// Stream a single Pauli string over all `M` local Pauli snapshots into
/// `num_batches` batch sums and Welford variance with O(K) scratch only.
fn estimate_local_pauli_uniform(
    data: &LocalPauliData,
    num_snapshots: usize,
    terms: &[PauliTerm],
    num_batches: usize,
) -> Result<ShadowEstimate> {
    validate_batches(num_snapshots, num_batches)?;
    if terms.is_empty() {
        return Ok(ShadowEstimate {
            mean: 1.0,
            median_of_means: 1.0,
            std_error: 0.0,
            batch_spread: 0.0,
            shadow_norm_bound: 0.0,
            num_batches,
        });
    }

    let k = terms.len() as i32;
    let scale = 3.0_f64.powi(k);
    let shadow_norm_sq = scale;

    let mut batch_means = Vec::with_capacity(num_batches);
    let base = num_snapshots / num_batches;
    let rem = num_snapshots % num_batches;

    let mut total_sum = 0.0;
    let mut total_sq = 0.0;
    let mut start = 0usize;
    for b in 0..num_batches {
        let len = base + usize::from(b < rem);
        let mut b_sum = 0.0;
        for s in start..start + len {
            let v = eval_local_pauli_snapshot(data, s, terms, scale);
            b_sum += v;
            total_sq += v * v;
        }
        total_sum += b_sum;
        batch_means.push(b_sum / len as f64);
        start += len;
    }

    let m_f = num_snapshots as f64;
    let mean = total_sum / m_f;
    let std_error = if num_snapshots > 1 {
        let var = ((total_sq - m_f * mean * mean) / (m_f - 1.0)).max(0.0);
        (var / m_f).sqrt()
    } else {
        0.0
    };
    let batch_spread = if num_batches > 1 {
        let b_mean = batch_means.iter().sum::<f64>() / num_batches as f64;
        let b_var = batch_means
            .iter()
            .map(|&bm| {
                let d = bm - b_mean;
                d * d
            })
            .sum::<f64>()
            / (num_batches - 1) as f64;
        b_var.sqrt()
    } else {
        0.0
    };
    let median_of_means = median_in_place(&mut batch_means);

    Ok(ShadowEstimate {
        mean,
        median_of_means,
        std_error,
        batch_spread,
        shadow_norm_bound: (shadow_norm_sq / m_f).sqrt(),
        num_batches,
    })
}

/// Unbiased estimator over a deterministic derandomized local Pauli schedule:
/// averages `prod_{q in supp(P)} (-1)^{b_{i,q}}` over the matching snapshots
/// `S_P = {i : B_i covers P}` rather than rescaling by `3^k / M`.
fn estimate_local_pauli_derandomized(
    data: &LocalPauliData,
    num_snapshots: usize,
    terms: &[PauliTerm],
    num_batches: usize,
) -> Result<ShadowEstimate> {
    if terms.is_empty() {
        validate_batches(num_snapshots, num_batches)?;
        return Ok(ShadowEstimate {
            mean: 1.0,
            median_of_means: 1.0,
            std_error: 0.0,
            batch_spread: 0.0,
            shadow_norm_bound: 0.0,
            num_batches,
        });
    }
    let mut matched = Vec::new();
    for s in 0..num_snapshots {
        let mut ok = true;
        let mut parity = false;
        for term in terms {
            if data.basis_at(s, term.qubit) != term.axis {
                ok = false;
                break;
            }
            parity ^= data.outcome_at(s, term.qubit);
        }
        if ok {
            matched.push(if parity { -1.0 } else { 1.0 });
        }
    }
    if matched.is_empty() {
        return Err(PrismError::InvalidParameter {
            message: "derandomized shadow has zero snapshots covering the requested Pauli term"
                .to_string(),
        });
    }
    let eff_batches = num_batches.min(matched.len());
    // Each matched shot is a +-1 draw (bounded variance <= 1.0).
    mom_aggregate(&matched, eff_batches, 1.0)
}

/// Single-qubit inverted local Pauli snapshot matrix `3 |psi><psi| - I`.
#[inline(always)]
fn local_pauli_1q_inverted(axis: PauliAxis, outcome: bool) -> [[Complex64; 2]; 2] {
    let s = if outcome { -1.0 } else { 1.0 };
    match axis {
        PauliAxis::Z => {
            if !outcome {
                // 3 |0><0| - I = diag(2, -1)
                [
                    [Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0)],
                    [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
                ]
            } else {
                // 3 |1><1| - I = diag(-1, 2)
                [
                    [Complex64::new(-1.0, 0.0), Complex64::new(0.0, 0.0)],
                    [Complex64::new(0.0, 0.0), Complex64::new(2.0, 0.0)],
                ]
            }
        }
        PauliAxis::X => {
            // 3 |+-><+-| - I = [[0.5, 1.5*s], [1.5*s, 0.5]]
            [
                [Complex64::new(0.5, 0.0), Complex64::new(1.5 * s, 0.0)],
                [Complex64::new(1.5 * s, 0.0), Complex64::new(0.5, 0.0)],
            ]
        }
        PauliAxis::Y => {
            // 3 |+-y><+-y| - I = [[0.5, -1.5*s*i], [1.5*s*i, 0.5]]
            [
                [Complex64::new(0.5, 0.0), Complex64::new(0.0, -1.5 * s)],
                [Complex64::new(0.0, 1.5 * s), Complex64::new(0.5, 0.0)],
            ]
        }
    }
}

/// Global Clifford linear estimator for a single Pauli string over prebuilt
/// inverted stabilizer tableaux `U_i^dagger |b_i>` using reusable word scratch.
fn estimate_global_clifford_pauli_with_scratch(
    tableaux: &[CompactTableau],
    n: usize,
    nw: usize,
    terms: &[PauliTerm],
    num_batches: usize,
    term_buf: &mut [u64],
    acc_buf: &mut [u64],
) -> Result<ShadowEstimate> {
    let m = tableaux.len();
    validate_batches(m, num_batches)?;
    if terms.is_empty() {
        return Ok(ShadowEstimate {
            mean: 1.0,
            median_of_means: 1.0,
            std_error: 0.0,
            batch_spread: 0.0,
            shadow_norm_bound: 0.0,
            num_batches,
        });
    }
    pack_pauli_string(terms, n, nw, term_buf)?;
    let scale = 2.0_f64.powi(n as i32) + 1.0;
    // Shadow norm squared of a traceless Pauli string under global Clifford is <= 3 * 2^n.
    let shadow_norm_sq = 3.0 * 2.0_f64.powi(n as i32);

    let mut batch_means = Vec::with_capacity(num_batches);
    let base = m / num_batches;
    let rem = m % num_batches;
    let mut total_sum = 0.0;
    let mut total_sq = 0.0;
    let mut start = 0usize;
    for b in 0..num_batches {
        let len = base + usize::from(b < rem);
        let mut b_sum = 0.0;
        for tab in &tableaux[start..start + len] {
            let exp = pauli_expectation(&tab.xz, &tab.phase, n, nw, term_buf, acc_buf);
            let v = scale * exp;
            b_sum += v;
            total_sq += v * v;
        }
        total_sum += b_sum;
        batch_means.push(b_sum / len as f64);
        start += len;
    }

    let m_f = m as f64;
    let mean = total_sum / m_f;
    let std_error = if m > 1 {
        let var = ((total_sq - m_f * mean * mean) / (m_f - 1.0)).max(0.0);
        (var / m_f).sqrt()
    } else {
        0.0
    };
    let batch_spread = if num_batches > 1 {
        let b_mean = batch_means.iter().sum::<f64>() / num_batches as f64;
        let b_var = batch_means
            .iter()
            .map(|&bm| {
                let d = bm - b_mean;
                d * d
            })
            .sum::<f64>()
            / (num_batches - 1) as f64;
        b_var.sqrt()
    } else {
        0.0
    };
    let median_of_means = median_in_place(&mut batch_means);

    Ok(ShadowEstimate {
        mean,
        median_of_means,
        std_error,
        batch_spread,
        shadow_norm_bound: (shadow_norm_sq / m_f).sqrt(),
        num_batches,
    })
}

fn require_global_clifford<'a>(
    shadow: &'a ClassicalShadow,
    op: &str,
) -> Result<&'a GlobalCliffordData> {
    match &shadow.data {
        ShadowData::GlobalClifford(gc) => Ok(gc),
        ShadowData::LocalPauli(_) => Err(PrismError::InvalidParameter {
            message: format!("{op} requires a GlobalClifford classical shadow"),
        }),
    }
}

impl ClassicalShadow {
    /// Estimate the expectation value of a single Pauli string using median-of-means.
    pub fn estimate_pauli(
        &self,
        observable: &[PauliTerm],
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        validate_observable(observable, self.num_qubits)?;
        match &self.data {
            ShadowData::LocalPauli(data) => match data.schedule {
                PauliSchedule::Uniform => {
                    estimate_local_pauli_uniform(data, self.num_snapshots, observable, num_batches)
                }
                PauliSchedule::Derandomized => estimate_local_pauli_derandomized(
                    data,
                    self.num_snapshots,
                    observable,
                    num_batches,
                ),
            },
            ShadowData::GlobalClifford(gc) => {
                let tableaux = gc.cached_tableaux(self.num_qubits, self.num_snapshots);
                let nw = self.num_qubits.div_ceil(64);
                let mut term_buf = vec![0u64; 2 * nw];
                let mut acc_buf = vec![0u64; 2 * nw];
                estimate_global_clifford_pauli_with_scratch(
                    tableaux,
                    self.num_qubits,
                    nw,
                    observable,
                    num_batches,
                    &mut term_buf,
                    &mut acc_buf,
                )
            }
        }
    }

    /// Estimate expectation values for a batch of Pauli strings in parallel.
    pub fn estimate_paulis(
        &self,
        observables: &[Vec<PauliTerm>],
        num_batches: usize,
    ) -> Result<Vec<ShadowEstimate>> {
        for obs in observables {
            validate_observable(obs, self.num_qubits)?;
        }
        validate_batches(self.num_snapshots, num_batches)?;

        match &self.data {
            ShadowData::LocalPauli(data) => match data.schedule {
                PauliSchedule::Uniform => {
                    #[cfg(feature = "parallel")]
                    if observables.len() >= 8 {
                        return observables
                            .par_iter()
                            .map(|obs| {
                                estimate_local_pauli_uniform(
                                    data,
                                    self.num_snapshots,
                                    obs,
                                    num_batches,
                                )
                            })
                            .collect();
                    }
                    observables
                        .iter()
                        .map(|obs| {
                            estimate_local_pauli_uniform(data, self.num_snapshots, obs, num_batches)
                        })
                        .collect()
                }
                PauliSchedule::Derandomized => observables
                    .iter()
                    .map(|obs| {
                        estimate_local_pauli_derandomized(
                            data,
                            self.num_snapshots,
                            obs,
                            num_batches,
                        )
                    })
                    .collect(),
            },
            ShadowData::GlobalClifford(gc) => {
                let tableaux = gc.cached_tableaux(self.num_qubits, self.num_snapshots);
                let n = self.num_qubits;
                let nw = n.div_ceil(64);
                #[cfg(feature = "parallel")]
                if observables.len() >= 4 {
                    return observables
                        .par_iter()
                        .map_init(
                            || (vec![0u64; 2 * nw], vec![0u64; 2 * nw]),
                            |(term_buf, acc_buf), obs| {
                                estimate_global_clifford_pauli_with_scratch(
                                    tableaux,
                                    n,
                                    nw,
                                    obs,
                                    num_batches,
                                    term_buf,
                                    acc_buf,
                                )
                            },
                        )
                        .collect();
                }
                let mut term_buf = vec![0u64; 2 * nw];
                let mut acc_buf = vec![0u64; 2 * nw];
                observables
                    .iter()
                    .map(|obs| {
                        estimate_global_clifford_pauli_with_scratch(
                            tableaux,
                            n,
                            nw,
                            obs,
                            num_batches,
                            &mut term_buf,
                            &mut acc_buf,
                        )
                    })
                    .collect()
            }
        }
    }

    /// Estimate a weighted `PauliObservable` sum, preserving cross-term
    /// covariance within each median-of-means batch.
    pub fn estimate_observable(
        &self,
        observable: &PauliObservable,
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        validate_batches(self.num_snapshots, num_batches)?;
        for (_, factors) in observable.terms() {
            validate_observable(factors, self.num_qubits)?;
        }

        let (offset, non_id) = observable.split_identity();
        if non_id.num_terms() == 0 {
            return Ok(ShadowEstimate {
                mean: offset,
                median_of_means: offset,
                std_error: 0.0,
                batch_spread: 0.0,
                shadow_norm_bound: 0.0,
                num_batches,
            });
        }

        match &self.data {
            ShadowData::LocalPauli(data) => match data.schedule {
                PauliSchedule::Uniform => {
                    let scaled_terms: Vec<(f64, &[PauliTerm])> = non_id
                        .terms()
                        .iter()
                        .map(|(c, factors)| {
                            let scale = 3.0_f64.powi(factors.len() as i32);
                            (*c * scale, factors.as_slice())
                        })
                        .collect();
                    let norm_root: f64 = non_id
                        .terms()
                        .iter()
                        .map(|(c, factors)| c.abs() * 3.0_f64.powf(0.5 * factors.len() as f64))
                        .sum();
                    let shadow_norm_sq = norm_root * norm_root;

                    let eval_snap = |s: usize| -> f64 {
                        let mut acc = offset;
                        for &(coeff_scale, factors) in &scaled_terms {
                            acc += eval_local_pauli_snapshot(data, s, factors, coeff_scale);
                        }
                        acc
                    };

                    #[cfg(feature = "parallel")]
                    let values: Vec<f64> = if self.num_snapshots >= 256 && scaled_terms.len() >= 4 {
                        (0..self.num_snapshots)
                            .into_par_iter()
                            .map(eval_snap)
                            .collect()
                    } else {
                        (0..self.num_snapshots).map(eval_snap).collect()
                    };
                    #[cfg(not(feature = "parallel"))]
                    let values: Vec<f64> = (0..self.num_snapshots).map(eval_snap).collect();

                    mom_aggregate(&values, num_batches, shadow_norm_sq)
                }
                PauliSchedule::Derandomized => {
                    // Combine unbiased matched-shot term means weighted by their coefficients.
                    let mut mean = offset;
                    let mut mom = offset;
                    let mut var_sum = 0.0;
                    let mut spread_sq = 0.0;
                    let mut bound_sq = 0.0;
                    for (coeff, factors) in non_id.terms() {
                        let t = estimate_local_pauli_derandomized(
                            data,
                            self.num_snapshots,
                            factors,
                            num_batches,
                        )?;
                        mean += coeff * t.mean;
                        mom += coeff * t.median_of_means;
                        var_sum += (coeff * t.std_error).powi(2);
                        spread_sq += (coeff * t.batch_spread).powi(2);
                        bound_sq += (coeff * t.shadow_norm_bound).powi(2);
                    }
                    Ok(ShadowEstimate {
                        mean,
                        median_of_means: mom,
                        std_error: var_sum.sqrt(),
                        batch_spread: spread_sq.sqrt(),
                        shadow_norm_bound: bound_sq.sqrt(),
                        num_batches,
                    })
                }
            },
            ShadowData::GlobalClifford(gc) => {
                let tableaux = gc.cached_tableaux(self.num_qubits, self.num_snapshots);
                let n = self.num_qubits;
                let nw = n.div_ceil(64);
                let scale = 2.0_f64.powi(n as i32) + 1.0;

                // Pre-pack all Pauli terms once (zero inner-loop allocations).
                let mut packed: Vec<(f64, Vec<u64>)> = Vec::with_capacity(non_id.num_terms());
                let mut tr_o2 = 0.0;
                for (c, factors) in non_id.terms() {
                    let mut buf = vec![0u64; 2 * nw];
                    pack_pauli_string(factors, n, nw, &mut buf)?;
                    packed.push((*c * scale, buf));
                    tr_o2 += c * c;
                }
                let shadow_norm_sq = 3.0 * tr_o2 * 2.0_f64.powi(n as i32);

                #[cfg(feature = "parallel")]
                let values: Vec<f64> = if self.num_snapshots >= 64 {
                    tableaux
                        .par_iter()
                        .map_init(
                            || vec![0u64; 2 * nw],
                            |acc_buf, tab| {
                                let mut acc = offset;
                                for (coeff_scale, term_buf) in &packed {
                                    acc += coeff_scale
                                        * pauli_expectation(
                                            &tab.xz, &tab.phase, n, nw, term_buf, acc_buf,
                                        );
                                }
                                acc
                            },
                        )
                        .collect()
                } else {
                    let mut acc_buf = vec![0u64; 2 * nw];
                    tableaux
                        .iter()
                        .map(|tab| {
                            let mut acc = offset;
                            for (coeff_scale, term_buf) in &packed {
                                acc += coeff_scale
                                    * pauli_expectation(
                                        &tab.xz,
                                        &tab.phase,
                                        n,
                                        nw,
                                        term_buf,
                                        &mut acc_buf,
                                    );
                            }
                            acc
                        })
                        .collect()
                };
                #[cfg(not(feature = "parallel"))]
                let values: Vec<f64> = {
                    let mut acc_buf = vec![0u64; 2 * nw];
                    tableaux
                        .iter()
                        .map(|tab| {
                            let mut acc = offset;
                            for (coeff_scale, term_buf) in &packed {
                                acc += coeff_scale
                                    * pauli_expectation(
                                        &tab.xz,
                                        &tab.phase,
                                        n,
                                        nw,
                                        term_buf,
                                        &mut acc_buf,
                                    );
                            }
                            acc
                        })
                        .collect()
                };

                mom_aggregate(&values, num_batches, shadow_norm_sq)
            }
        }
    }

    /// Estimate target state fidelity `Tr(|phi><phi| rho)` for a stabilizer
    /// target state `|phi>` using `(2^n + 1) |<phi | U_i^dagger | b_i>|^2 - 1`.
    pub fn estimate_fidelity_stabilizer(
        &self,
        target: &StabilizerBackend,
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        let mut res = self.estimate_fidelity_stabilizers(&[target], num_batches)?;
        Ok(res.pop().expect("single target"))
    }

    /// Estimate target state fidelities for a batch of `L` stabilizer targets
    /// in parallel with reusable `StabilizerOverlapScratch` workspaces (zero
    /// inner-loop allocations; copies any GPU-resident target to host once).
    pub fn estimate_fidelity_stabilizers(
        &self,
        targets: &[&StabilizerBackend],
        num_batches: usize,
    ) -> Result<Vec<ShadowEstimate>> {
        let gc = require_global_clifford(self, "estimate_fidelity_stabilizers")?;
        validate_batches(self.num_snapshots, num_batches)?;
        let n = self.num_qubits;
        for target in targets {
            if target.num_qubits() != n {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "target width ({}) does not match shadow width ({n})",
                        target.num_qubits()
                    ),
                });
            }
        }

        let tableaux = gc.cached_tableaux(n, self.num_snapshots);
        // Copy any GPU-resident target tableaux to host once up front.
        let host_targets: Vec<(Vec<u64>, Vec<bool>)> = targets
            .iter()
            .map(|t| {
                let (xz, phase) = t.stabilizer_rows()?;
                Ok((xz.into_owned(), phase.into_owned()))
            })
            .collect::<Result<Vec<_>>>()?;

        let scale = 2.0_f64.powi(n as i32) + 1.0;
        // Global Clifford fidelity shadow norm squared is <= 3 (independent of n!).
        let shadow_norm_sq = 3.0_f64;

        let eval_target = |xz_t: &[u64],
                           ph_t: &[bool],
                           scratch: &mut StabilizerOverlapScratch|
         -> Result<ShadowEstimate> {
            let m = tableaux.len();
            let mut batch_means = Vec::with_capacity(num_batches);
            let base = m / num_batches;
            let rem = m % num_batches;
            let mut total_sum = 0.0;
            let mut total_sq = 0.0;
            let mut start = 0usize;
            for b in 0..num_batches {
                let len = base + usize::from(b < rem);
                let mut b_sum = 0.0;
                for tab in &tableaux[start..start + len] {
                    let ov = stabilizer_overlap_sq_rows_with_scratch(
                        scratch, &tab.xz, &tab.phase, xz_t, ph_t, n,
                    );
                    let v = scale * ov - 1.0;
                    b_sum += v;
                    total_sq += v * v;
                }
                total_sum += b_sum;
                batch_means.push(b_sum / len as f64);
                start += len;
            }
            let m_f = m as f64;
            let mean = total_sum / m_f;
            let std_error = if m > 1 {
                let var = ((total_sq - m_f * mean * mean) / (m_f - 1.0)).max(0.0);
                (var / m_f).sqrt()
            } else {
                0.0
            };
            let batch_spread = if num_batches > 1 {
                let b_mean = batch_means.iter().sum::<f64>() / num_batches as f64;
                let b_var = batch_means
                    .iter()
                    .map(|&bm| {
                        let d = bm - b_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (num_batches - 1) as f64;
                b_var.sqrt()
            } else {
                0.0
            };
            let median_of_means = median_in_place(&mut batch_means);
            Ok(ShadowEstimate {
                mean,
                median_of_means,
                std_error,
                batch_spread,
                shadow_norm_bound: (shadow_norm_sq / m_f).sqrt(),
                num_batches,
            })
        };

        #[cfg(feature = "parallel")]
        if host_targets.len() >= 4 {
            return host_targets
                .par_iter()
                .map_init(
                    StabilizerOverlapScratch::default,
                    |scratch, (xz_t, ph_t)| eval_target(xz_t, ph_t, scratch),
                )
                .collect();
        }

        // Single or few targets: parallelize across snapshots when M is large.
        #[cfg(feature = "parallel")]
        if host_targets.len() == 1 && self.num_snapshots >= 64 {
            let (xz_t, ph_t) = &host_targets[0];
            let values: Vec<f64> = tableaux
                .par_iter()
                .map_init(StabilizerOverlapScratch::default, |scratch, tab| {
                    let ov = stabilizer_overlap_sq_rows_with_scratch(
                        scratch, &tab.xz, &tab.phase, xz_t, ph_t, n,
                    );
                    scale * ov - 1.0
                })
                .collect();
            return Ok(vec![mom_aggregate(&values, num_batches, shadow_norm_sq)?]);
        }

        let mut scratch = StabilizerOverlapScratch::default();
        host_targets
            .iter()
            .map(|(xz_t, ph_t)| eval_target(xz_t, ph_t, &mut scratch))
            .collect()
    }

    /// Estimate target state fidelity `Tr(|phi><phi| rho)` against a normalized
    /// dense statevector `target` (length `2^n`), using a zero-`2^n`-scratch
    /// Gray-code coset evaluation per snapshot.
    pub fn estimate_fidelity_statevector(
        &self,
        target: &[Complex64],
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        let gc = require_global_clifford(self, "estimate_fidelity_statevector")?;
        validate_batches(self.num_snapshots, num_batches)?;
        let n = self.num_qubits;
        let expected_len =
            crate::limits::checked_pow2(n).ok_or_else(|| PrismError::InvalidParameter {
                message: format!("statevector target width {n} overflows addressable length"),
            })?;
        if target.len() != expected_len {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "target statevector length {} does not match 2^{n} = {expected_len}",
                    target.len()
                ),
            });
        }
        let tableaux = gc.cached_tableaux(n, self.num_snapshots);
        let scale = 2.0_f64.powi(n as i32) + 1.0;

        #[cfg(feature = "parallel")]
        let values: Vec<f64> = if self.num_snapshots >= 32 {
            tableaux
                .par_iter()
                .map(|tab| {
                    let ov = stabilizer_statevector_overlap_sq(target, &tab.xz, &tab.phase, n);
                    scale * ov - 1.0
                })
                .collect()
        } else {
            tableaux
                .iter()
                .map(|tab| {
                    let ov = stabilizer_statevector_overlap_sq(target, &tab.xz, &tab.phase, n);
                    scale * ov - 1.0
                })
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let values: Vec<f64> = tableaux
            .iter()
            .map(|tab| {
                let ov = stabilizer_statevector_overlap_sq(target, &tab.xz, &tab.phase, n);
                scale * ov - 1.0
            })
            .collect();

        mom_aggregate(&values, num_batches, 3.0)
    }

    /// Estimate target state fidelity `Tr(|phi_MPS><phi_MPS| rho)` against an
    /// [`MpsBackend`] target. Exports `target` once when within the dense export
    /// cap, or contracts natively via `mps_stabilizer_overlap_sq` past the cap.
    pub fn estimate_fidelity_mps(
        &self,
        target: &MpsBackend,
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        let gc = require_global_clifford(self, "estimate_fidelity_mps")?;
        validate_batches(self.num_snapshots, num_batches)?;
        let n = self.num_qubits;
        if target.num_qubits() != n {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "target MPS width ({}) does not match shadow width ({n})",
                    target.num_qubits()
                ),
            });
        }
        // When `n` fits comfortably in dense statevector export, export the MPS
        // once and evaluate all M snapshots via Gray-code coset summation.
        if n <= 20
            && let Ok(dense) = target.export_statevector()
        {
            return self.estimate_fidelity_statevector(&dense, num_batches);
        }

        let tableaux = gc.cached_tableaux(n, self.num_snapshots);
        let scale = 2.0_f64.powi(n as i32) + 1.0;
        let max_bond_dim = target.max_bond_dim();

        #[cfg(feature = "parallel")]
        let values: Result<Vec<f64>> = if self.num_snapshots >= 16 {
            tableaux
                .par_iter()
                .map(|tab| {
                    let (ov, _) = crate::backend::mps::stab_overlap::mps_stabilizer_overlap_sq(
                        target,
                        &tab.xz,
                        &tab.phase,
                        n,
                        max_bond_dim,
                    )?;
                    Ok(scale * ov - 1.0)
                })
                .collect()
        } else {
            tableaux
                .iter()
                .map(|tab| {
                    let (ov, _) = crate::backend::mps::stab_overlap::mps_stabilizer_overlap_sq(
                        target,
                        &tab.xz,
                        &tab.phase,
                        n,
                        max_bond_dim,
                    )?;
                    Ok(scale * ov - 1.0)
                })
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let values: Result<Vec<f64>> = tableaux
            .iter()
            .map(|tab| {
                let (ov, _) = crate::backend::mps::stab_overlap::mps_stabilizer_overlap_sq(
                    target,
                    &tab.xz,
                    &tab.phase,
                    n,
                    max_bond_dim,
                )?;
                Ok(scale * ov - 1.0)
            })
            .collect();

        mom_aggregate(&values?, num_batches, 3.0)
    }

    /// Reconstruct the raw `2^k x 2^k` reduced density matrix entries on `qubits`
    /// (`qubits[0]` is LSB).
    pub(crate) fn estimate_reduced_density_matrix_raw(
        &self,
        qubits: &[usize],
    ) -> Result<(Vec<Complex64>, RunMetadata)> {
        validate_qubit_set(qubits, self.num_qubits)?;
        let k = qubits.len();
        if k == 0 {
            return Err(PrismError::InvalidParameter {
                message: "qubits must not be empty".to_string(),
            });
        }
        // 4^k Complex64 entries; cap at 12 qubits (256 MiB) to prevent OOM.
        if k > 12 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "shadow reduced_density_matrix supports at most 12 qubits (got {k})"
                ),
            });
        }
        if self.num_snapshots == 0 {
            return Err(PrismError::InvalidParameter {
                message: "cannot reconstruct reduced density matrix from 0 snapshots".to_string(),
            });
        }

        let dim = 1usize << k;
        let len = dim * dim;

        match &self.data {
            ShadowData::LocalPauli(data) => {
                if data.schedule != PauliSchedule::Uniform {
                    return Err(PrismError::InvalidParameter {
                        message: "reduced density matrix reconstruction requires a uniform random shadow ensemble"
                            .to_string(),
                    });
                }
                let accum_chunk = |range: std::ops::Range<usize>| -> Vec<Complex64> {
                    let mut sum = vec![Complex64::new(0.0, 0.0); len];
                    let mut mats = Vec::with_capacity(k);
                    let mut work_a = vec![Complex64::new(0.0, 0.0); len];
                    let mut work_b = vec![Complex64::new(0.0, 0.0); len];

                    for s in range {
                        mats.clear();
                        for &q in qubits {
                            mats.push(local_pauli_1q_inverted(
                                data.basis_at(s, q),
                                data.outcome_at(s, q),
                            ));
                        }
                        // Build Kronecker product with qubits[0] as LSB:
                        // start with 1x1 identity in work_a, grow dim by 2x per qubit.
                        work_a[0] = Complex64::new(1.0, 0.0);
                        let mut cur_d = 1usize;
                        for mat in &mats {
                            let next_d = cur_d * 2;
                            for (r_hi, row_mat) in mat.iter().enumerate() {
                                for (c_hi, &factor) in row_mat.iter().enumerate() {
                                    for r_lo in 0..cur_d {
                                        let r = (r_hi * cur_d) + r_lo;
                                        let dst_row = r * next_d + c_hi * cur_d;
                                        let src_row = r_lo * cur_d;
                                        for c_lo in 0..cur_d {
                                            work_b[dst_row + c_lo] =
                                                work_a[src_row + c_lo] * factor;
                                        }
                                    }
                                }
                            }
                            std::mem::swap(&mut work_a, &mut work_b);
                            cur_d = next_d;
                        }
                        for (dst, &src) in sum.iter_mut().zip(&work_a[..len]) {
                            *dst += src;
                        }
                    }
                    sum
                };

                #[cfg(feature = "parallel")]
                let mut total = if self.num_snapshots >= 256 && k >= 3 {
                    let chunk_size = 256usize;
                    let num_chunks = self.num_snapshots.div_ceil(chunk_size);
                    let partials: Vec<Vec<Complex64>> = (0..num_chunks)
                        .into_par_iter()
                        .map(|c| {
                            let start = c * chunk_size;
                            let end = (start + chunk_size).min(self.num_snapshots);
                            accum_chunk(start..end)
                        })
                        .collect();
                    let mut acc = vec![Complex64::new(0.0, 0.0); len];
                    for part in partials {
                        for (dst, src) in acc.iter_mut().zip(part) {
                            *dst += src;
                        }
                    }
                    acc
                } else {
                    accum_chunk(0..self.num_snapshots)
                };

                #[cfg(not(feature = "parallel"))]
                let mut total = accum_chunk(0..self.num_snapshots);

                let inv_m = 1.0 / self.num_snapshots as f64;
                for v in &mut total {
                    *v *= inv_m;
                }

                let mut metadata: RunMetadata = self.metadata.clone();
                metadata.exactness = Exactness::Approximate {
                    fidelity_lower_bound: None,
                };
                Ok((total, metadata))
            }
            ShadowData::GlobalClifford(gc) => {
                // Reconstruct `rho_A = (1/M) sum_i ((2^n + 1) Tr_{A^c}(|psi_i><psi_i|) - 2^{n-k} I_A)`.
                let tableaux = gc.cached_tableaux(self.num_qubits, self.num_snapshots);
                let n = self.num_qubits;
                let nw = n.div_ceil(64);
                let scale = 2.0_f64.powi(n as i32) + 1.0;
                let id_shift = 2.0_f64.powi((n - k) as i32);

                let accum_chunk = |range: std::ops::Range<usize>| -> Vec<Complex64> {
                    let mut sum = vec![Complex64::new(0.0, 0.0); len];
                    for tab in &tableaux[range] {
                        let rdm = crate::backend::stabilizer::diagnostics::subsystem_density(
                            &tab.xz, &tab.phase, n, nw, qubits, dim,
                        );
                        for (dst, src) in sum.iter_mut().zip(rdm) {
                            *dst += src * scale;
                        }
                        for d in 0..dim {
                            sum[d * dim + d] -= Complex64::new(id_shift, 0.0);
                        }
                    }
                    sum
                };

                #[cfg(feature = "parallel")]
                let mut total = if self.num_snapshots >= 64 {
                    let chunk_size = 64usize;
                    let num_chunks = self.num_snapshots.div_ceil(chunk_size);
                    let partials: Vec<Vec<Complex64>> = (0..num_chunks)
                        .into_par_iter()
                        .map(|c| {
                            let start = c * chunk_size;
                            let end = (start + chunk_size).min(self.num_snapshots);
                            accum_chunk(start..end)
                        })
                        .collect();
                    let mut acc = vec![Complex64::new(0.0, 0.0); len];
                    for part in partials {
                        for (dst, src) in acc.iter_mut().zip(part) {
                            *dst += src;
                        }
                    }
                    acc
                } else {
                    accum_chunk(0..self.num_snapshots)
                };
                #[cfg(not(feature = "parallel"))]
                let mut total = accum_chunk(0..self.num_snapshots);

                let inv_m = 1.0 / self.num_snapshots as f64;
                for v in &mut total {
                    *v *= inv_m;
                }
                let mut metadata: RunMetadata = self.metadata.clone();
                metadata.exactness = Exactness::Approximate {
                    fidelity_lower_bound: None,
                };
                Ok((total, metadata))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Circuit;
    use crate::engines::shadow::ShadowEnsemble;
    use crate::sim::simulate;

    #[test]
    fn reduced_density_matrix_rejects_derandomized_pauli_shadow() {
        let circuit = Circuit::new(1, 0);
        let mut obs = PauliObservable::new();
        obs.add_term(1.0, vec![PauliTerm::z(0)]).unwrap();

        let shadow = simulate(&circuit)
            .seed(42)
            .classical_shadows(ShadowEnsemble::derandomized_pauli(obs), 64)
            .unwrap();

        let err = shadow.estimate_reduced_density_matrix(&[0]).unwrap_err();
        assert!(
            matches!(err, PrismError::InvalidParameter { .. }),
            "expected InvalidParameter for derandomized shadow RDM, got {err:?}"
        );
    }

    #[test]
    fn reduced_density_matrix_accepts_uniform_local_pauli_shadow() {
        let circuit = Circuit::new(1, 0);
        let shadow = simulate(&circuit)
            .seed(42)
            .classical_shadows(ShadowEnsemble::LocalPauli, 512)
            .unwrap();

        let rdm = shadow.estimate_reduced_density_matrix(&[0]).unwrap();
        assert_eq!(rdm.data.len(), 4);
        assert!(
            (rdm.data[0].re - 1.0).abs() < 0.2 && rdm.data[3].re.abs() < 0.2,
            "uniform shadow RDM on |0> out of tolerance: {:?}",
            rdm.data
        );
    }
}
