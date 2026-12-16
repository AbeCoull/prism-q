//! Nonlinear U-statistic estimators (purity, Renyi-2 entropy, cross-shadow overlap).

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::estimators::{median_in_place, validate_batches};
use super::{
    ClassicalShadow, CompactTableau, LocalPauliData, PauliSchedule, ShadowData, ShadowEstimate,
};
use crate::backend::schmidt::validate_qubit_set;
use crate::backend::stabilizer::overlap::{
    StabilizerOverlapScratch, stabilizer_overlap_sq_rows_with_scratch,
    stabilizer_subsystem_overlap_with_scratch,
};
use crate::error::{PrismError, Result};

/// Minimum positive purity floor when mapping purity to `-ln(purity)`.
const PURITY_LOG_FLOOR: f64 = 1e-12;

/// Compute `Tr(rho_i_A * rho_j_A)` for two local Pauli snapshots over the
/// subsystem selected by `mask` (of popcount `k`) using word-parallel bit ops.
///
/// Per qubit `q in A`, `Tr((3|psi_i><psi_i| - I)(3|psi_j><psi_j| - I))` is:
/// - `5.0` if same basis and same outcome,
/// - `-4.0` if same basis and different outcome,
/// - `0.5` if different basis.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn local_pauli_pair_trace(
    bx_i: &[u64],
    bz_i: &[u64],
    out_i: &[u64],
    bx_j: &[u64],
    bz_j: &[u64],
    out_j: &[u64],
    mask: &[u64],
    k: u32,
) -> f64 {
    let mut c_eq = 0u32;
    let mut c_neq = 0u32;
    for w in 0..mask.len() {
        let m = mask[w];
        if m == 0 {
            continue;
        }
        let mismatch = (bx_i[w] ^ bx_j[w]) | (bz_i[w] ^ bz_j[w]);
        let same = (!mismatch) & m;
        let diff_out = out_i[w] ^ out_j[w];
        c_eq += (same & !diff_out).count_ones();
        c_neq += (same & diff_out).count_ones();
    }
    let c_diff = k - c_eq - c_neq;
    let sign = if c_neq & 1 == 1 { -1.0 } else { 1.0 };
    // Avoid overflow/underflow for larger subsystems via powi or log-domain.
    if k <= 20 {
        sign * 5.0_f64.powi(c_eq as i32) * 4.0_f64.powi(c_neq as i32) * 0.5_f64.powi(c_diff as i32)
    } else {
        let ln_mag = (c_eq as f64) * 5.0_f64.ln() + (c_neq as f64) * 4.0_f64.ln()
            - (c_diff as f64) * std::f64::consts::LN_2;
        sign * ln_mag.exp()
    }
}

fn subsystem_mask(qubits: &[usize], n_words: usize) -> Vec<u64> {
    let mut mask = vec![0u64; n_words];
    for &q in qubits {
        mask[q >> 6] |= 1u64 << (q & 63);
    }
    mask
}

/// Unbiased U-statistic `(2 / (m(m-1))) * sum_{i < j} Tr(rho_i_A rho_j_A)` on
/// `range` of local Pauli snapshots.
fn local_pauli_purity_block(
    data: &LocalPauliData,
    range: std::ops::Range<usize>,
    mask: &[u64],
    k: u32,
) -> f64 {
    let start = range.start;
    let end = range.end;
    let m = end - start;
    if m < 2 {
        return 0.0;
    }

    let row_sum = |i: usize| -> f64 {
        let (bx_i, bz_i, out_i) = data.snapshot_words(i);
        let mut acc = 0.0;
        for j in (i + 1)..end {
            let (bx_j, bz_j, out_j) = data.snapshot_words(j);
            acc += local_pauli_pair_trace(bx_i, bz_i, out_i, bx_j, bz_j, out_j, mask, k);
        }
        acc
    };

    #[cfg(feature = "parallel")]
    let total: f64 = if m >= 128 {
        (start..end).into_par_iter().map(row_sum).sum()
    } else {
        (start..end).map(row_sum).sum()
    };
    #[cfg(not(feature = "parallel"))]
    let total: f64 = (start..end).map(row_sum).sum();

    let pairs = (m as f64) * ((m - 1) as f64) * 0.5;
    total / pairs
}

/// Cross-shadow U-statistic `(1 / (m1 * m2)) * sum_{i, j} Tr(rho_i_A sigma_j_A)`.
fn local_pauli_overlap_block(
    left: &LocalPauliData,
    left_range: std::ops::Range<usize>,
    right: &LocalPauliData,
    right_range: std::ops::Range<usize>,
    mask: &[u64],
    k: u32,
) -> f64 {
    let m1 = left_range.len();
    let m2 = right_range.len();
    if m1 == 0 || m2 == 0 {
        return 0.0;
    }

    let row_sum = |i: usize| -> f64 {
        let (bx_i, bz_i, out_i) = left.snapshot_words(i);
        let mut acc = 0.0;
        for j in right_range.clone() {
            let (bx_j, bz_j, out_j) = right.snapshot_words(j);
            acc += local_pauli_pair_trace(bx_i, bz_i, out_i, bx_j, bz_j, out_j, mask, k);
        }
        acc
    };

    #[cfg(feature = "parallel")]
    let total: f64 = if m1 * m2 >= 16_384 {
        left_range.into_par_iter().map(row_sum).sum()
    } else {
        left_range.map(row_sum).sum()
    };
    #[cfg(not(feature = "parallel"))]
    let total: f64 = left_range.map(row_sum).sum();

    total / ((m1 as f64) * (m2 as f64))
}

fn finish_block_estimates(mut block_estimates: Vec<f64>, shadow_norm_bound: f64) -> ShadowEstimate {
    let num_batches = block_estimates.len();
    let mean = block_estimates.iter().sum::<f64>() / num_batches as f64;
    let batch_spread = if num_batches > 1 {
        let var = block_estimates
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (num_batches - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let std_error = if num_batches > 1 {
        batch_spread / (num_batches as f64).sqrt()
    } else {
        0.0
    };
    let median_of_means = median_in_place(&mut block_estimates);
    ShadowEstimate {
        mean,
        median_of_means,
        std_error,
        batch_spread,
        shadow_norm_bound,
        num_batches,
    }
}

impl ClassicalShadow {
    /// Estimate subsystem purity `Tr(rho_A^2)` via the unbiased U-statistic over
    /// independent snapshot pairs within each of `num_batches` blocks.
    pub fn estimate_purity(
        &self,
        subsystem: &[usize],
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        validate_qubit_set(subsystem, self.num_qubits)?;
        if subsystem.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "subsystem must not be empty".to_string(),
            });
        }
        validate_batches(self.num_snapshots, num_batches)?;
        if self.num_snapshots / num_batches < 2 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "each batch needs at least 2 snapshots for purity estimation \
                     (got {} snapshots across {num_batches} batches)",
                    self.num_snapshots
                ),
            });
        }

        match &self.data {
            ShadowData::LocalPauli(data) => {
                if data.schedule != PauliSchedule::Uniform {
                    return Err(PrismError::InvalidParameter {
                        message: "subsystem purity requires a uniform random shadow ensemble"
                            .to_string(),
                    });
                }
                let mask = subsystem_mask(subsystem, data.n_words);
                let k = subsystem.len() as u32;
                let base = self.num_snapshots / num_batches;
                let rem = self.num_snapshots % num_batches;
                let mut blocks = Vec::with_capacity(num_batches);
                let mut start = 0usize;
                for b in 0..num_batches {
                    let len = base + usize::from(b < rem);
                    blocks.push(local_pauli_purity_block(data, start..start + len, &mask, k));
                    start += len;
                }
                // Local Pauli purity variance scales as O(4^|A| / M + 2^|A| / M^2).
                let bound = (4.0_f64.powi(k as i32) / self.num_snapshots as f64).sqrt();
                Ok(finish_block_estimates(blocks, bound))
            }
            ShadowData::GlobalClifford(gc) => {
                let tableaux = gc.cached_tableaux(self.num_qubits, self.num_snapshots);
                let n = self.num_qubits;
                let k_sub = subsystem.len();
                let full_reg = k_sub == n;
                let base = self.num_snapshots / num_batches;
                let rem = self.num_snapshots % num_batches;
                let mut blocks = Vec::with_capacity(num_batches);
                let mut start = 0usize;
                for b in 0..num_batches {
                    let len = base + usize::from(b < rem);
                    blocks.push(global_clifford_purity_block(
                        tableaux,
                        start..start + len,
                        n,
                        subsystem,
                        full_reg,
                    ));
                    start += len;
                }
                let bound = (9.0 / self.num_snapshots as f64).sqrt();
                Ok(finish_block_estimates(blocks, bound))
            }
        }
    }

    /// Estimate subsystem Renyi-2 entropy `-ln Tr(rho_A^2)`.
    pub fn estimate_renyi2_entropy(
        &self,
        subsystem: &[usize],
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        let purity = self.estimate_purity(subsystem, num_batches)?;
        let mean = -(purity.mean.max(PURITY_LOG_FLOOR)).ln();
        let median_of_means = -(purity.median_of_means.max(PURITY_LOG_FLOOR)).ln();
        let denom = purity.mean.max(PURITY_LOG_FLOOR);
        Ok(ShadowEstimate {
            mean,
            median_of_means,
            std_error: purity.std_error / denom,
            batch_spread: purity.batch_spread / denom,
            shadow_norm_bound: purity.shadow_norm_bound / denom,
            num_batches: purity.num_batches,
        })
    }

    /// Estimate cross-shadow overlap `Tr(rho_A sigma_A)` between two independent
    /// shadows over `subsystem` (or all qubits when `None`).
    pub fn estimate_overlap(
        &self,
        other: &ClassicalShadow,
        subsystem: Option<&[usize]>,
        num_batches: usize,
    ) -> Result<ShadowEstimate> {
        if self.num_qubits != other.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "shadow width mismatch: left has {} qubits, right has {}",
                    self.num_qubits, other.num_qubits
                ),
            });
        }
        let all_qubits: Vec<usize>;
        let qubits = match subsystem {
            Some(q) => {
                validate_qubit_set(q, self.num_qubits)?;
                q
            }
            None => {
                all_qubits = (0..self.num_qubits).collect();
                &all_qubits
            }
        };
        let min_snaps = self.num_snapshots.min(other.num_snapshots);
        validate_batches(min_snaps, num_batches)?;

        match (&self.data, &other.data) {
            (ShadowData::LocalPauli(left), ShadowData::LocalPauli(right)) => {
                if left.schedule != PauliSchedule::Uniform
                    || right.schedule != PauliSchedule::Uniform
                {
                    return Err(PrismError::InvalidParameter {
                        message: "cross-shadow overlap requires uniform random shadow ensembles"
                            .to_string(),
                    });
                }
                let mask = subsystem_mask(qubits, left.n_words);
                let k = qubits.len() as u32;
                let base_l = self.num_snapshots / num_batches;
                let rem_l = self.num_snapshots % num_batches;
                let base_r = other.num_snapshots / num_batches;
                let rem_r = other.num_snapshots % num_batches;
                let mut blocks = Vec::with_capacity(num_batches);
                let mut start_l = 0usize;
                let mut start_r = 0usize;
                for b in 0..num_batches {
                    let len_l = base_l + usize::from(b < rem_l);
                    let len_r = base_r + usize::from(b < rem_r);
                    blocks.push(local_pauli_overlap_block(
                        left,
                        start_l..start_l + len_l,
                        right,
                        start_r..start_r + len_r,
                        &mask,
                        k,
                    ));
                    start_l += len_l;
                    start_r += len_r;
                }
                let bound = (4.0_f64.powi(k as i32) / min_snaps as f64).sqrt();
                Ok(finish_block_estimates(blocks, bound))
            }
            (ShadowData::GlobalClifford(left), ShadowData::GlobalClifford(right)) => {
                let left_tabs = left.cached_tableaux(self.num_qubits, self.num_snapshots);
                let right_tabs = right.cached_tableaux(other.num_qubits, other.num_snapshots);
                let n = self.num_qubits;
                let full_reg = qubits.len() == n;
                let base_l = self.num_snapshots / num_batches;
                let rem_l = self.num_snapshots % num_batches;
                let base_r = other.num_snapshots / num_batches;
                let rem_r = other.num_snapshots % num_batches;
                let mut blocks = Vec::with_capacity(num_batches);
                let mut start_l = 0usize;
                let mut start_r = 0usize;
                for b in 0..num_batches {
                    let len_l = base_l + usize::from(b < rem_l);
                    let len_r = base_r + usize::from(b < rem_r);
                    blocks.push(global_clifford_overlap_block(
                        left_tabs,
                        start_l..start_l + len_l,
                        right_tabs,
                        start_r..start_r + len_r,
                        n,
                        qubits,
                        full_reg,
                    ));
                    start_l += len_l;
                    start_r += len_r;
                }
                let bound = (9.0 / min_snaps as f64).sqrt();
                Ok(finish_block_estimates(blocks, bound))
            }
            _ => Err(PrismError::InvalidParameter {
                message:
                    "cross-shadow overlap requires both shadows to use the same ensemble family"
                        .to_string(),
            }),
        }
    }
}

#[inline(always)]
fn global_clifford_pair_trace(
    scratch: &mut StabilizerOverlapScratch,
    t1: &CompactTableau,
    t2: &CompactTableau,
    n: usize,
    subsystem: &[usize],
    full_reg: bool,
) -> f64 {
    let scale = 2.0_f64.powi(n as i32) + 1.0;
    let two_n = 2.0_f64.powi(n as i32);
    if full_reg {
        let ov = stabilizer_overlap_sq_rows_with_scratch(
            scratch, &t1.xz, &t1.phase, &t2.xz, &t2.phase, n,
        );
        scale * scale * ov - (two_n + 2.0)
    } else {
        let tr_sub = stabilizer_subsystem_overlap_with_scratch(
            scratch, &t1.xz, &t1.phase, &t2.xz, &t2.phase, n, subsystem,
        );
        let comp = 2.0_f64.powi((n - subsystem.len()) as i32);
        scale * scale * tr_sub - comp * (two_n + 2.0)
    }
}

fn global_clifford_purity_block(
    tableaux: &[CompactTableau],
    range: std::ops::Range<usize>,
    n: usize,
    subsystem: &[usize],
    full_reg: bool,
) -> f64 {
    let start = range.start;
    let end = range.end;
    let m = end - start;
    if m < 2 {
        return 0.0;
    }

    #[cfg(feature = "parallel")]
    let total: f64 = if m >= 32 {
        (start..end)
            .into_par_iter()
            .map_init(StabilizerOverlapScratch::default, |scratch, i| {
                let mut acc = 0.0;
                for j in (i + 1)..end {
                    acc += global_clifford_pair_trace(
                        scratch,
                        &tableaux[i],
                        &tableaux[j],
                        n,
                        subsystem,
                        full_reg,
                    );
                }
                acc
            })
            .sum()
    } else {
        let mut scratch = StabilizerOverlapScratch::default();
        let mut acc = 0.0;
        for i in start..end {
            for j in (i + 1)..end {
                acc += global_clifford_pair_trace(
                    &mut scratch,
                    &tableaux[i],
                    &tableaux[j],
                    n,
                    subsystem,
                    full_reg,
                );
            }
        }
        acc
    };
    #[cfg(not(feature = "parallel"))]
    let total: f64 = {
        let mut scratch = StabilizerOverlapScratch::default();
        let mut acc = 0.0;
        for i in start..end {
            for j in (i + 1)..end {
                acc += global_clifford_pair_trace(
                    &mut scratch,
                    &tableaux[i],
                    &tableaux[j],
                    n,
                    subsystem,
                    full_reg,
                );
            }
        }
        acc
    };

    total / ((m as f64) * ((m - 1) as f64) * 0.5)
}

fn global_clifford_overlap_block(
    left: &[CompactTableau],
    left_range: std::ops::Range<usize>,
    right: &[CompactTableau],
    right_range: std::ops::Range<usize>,
    n: usize,
    subsystem: &[usize],
    full_reg: bool,
) -> f64 {
    let m1 = left_range.len();
    let m2 = right_range.len();
    if m1 == 0 || m2 == 0 {
        return 0.0;
    }

    #[cfg(feature = "parallel")]
    let total: f64 = if m1 * m2 >= 1024 {
        left_range
            .into_par_iter()
            .map_init(StabilizerOverlapScratch::default, |scratch, i| {
                let mut acc = 0.0;
                for j in right_range.clone() {
                    acc += global_clifford_pair_trace(
                        scratch, &left[i], &right[j], n, subsystem, full_reg,
                    );
                }
                acc
            })
            .sum()
    } else {
        let mut scratch = StabilizerOverlapScratch::default();
        let mut acc = 0.0;
        for i in left_range {
            for j in right_range.clone() {
                acc += global_clifford_pair_trace(
                    &mut scratch,
                    &left[i],
                    &right[j],
                    n,
                    subsystem,
                    full_reg,
                );
            }
        }
        acc
    };
    #[cfg(not(feature = "parallel"))]
    let total: f64 = {
        let mut scratch = StabilizerOverlapScratch::default();
        let mut acc = 0.0;
        for i in left_range {
            for j in right_range.clone() {
                acc += global_clifford_pair_trace(
                    &mut scratch,
                    &left[i],
                    &right[j],
                    n,
                    subsystem,
                    full_reg,
                );
            }
        }
        acc
    };

    total / ((m1 as f64) * (m2 as f64))
}
