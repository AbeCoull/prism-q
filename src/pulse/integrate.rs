//! Propagation of a schedule through the rotating-frame Hamiltonian by a fourth-order
//! commutator-free Magnus method.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use num_complex::Complex64;

use super::schedule::{Timeline, Update};
use super::{Device, MAX_DIMENSION, PulseError, Schedule};
use crate::gates::spectral::{hermitian_eigen, spectral_map};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

const SQRT3_OVER_6: f64 = 0.288_675_134_594_812_9;

/// Gauss-Legendre nodes of a segment, as fractions of its length.
const NODES: [f64; 2] = [0.5 - SQRT3_OVER_6, 0.5 + SQRT3_OVER_6];

/// Weights of the drive at the two nodes in a segment's first exponential; the second
/// exponential swaps them. The two-exponential fourth-order method of Blanes and Moan,
/// Appl. Numer. Math. 56 (2006) 1519.
const WEIGHTS: [f64; 2] = [0.25 + SQRT3_OVER_6, 0.25 - SQRT3_OVER_6];

/// Dimensions at or below this threshold use the dense `StepCache` propagator directly;
/// larger devices use matrix-free sparse Chebyshev propagation and parallel Lindblad
/// evolution.
pub(super) const SPARSE_DIM_THRESHOLD: usize = 16;

const CHEB_TOL: f64 = 1e-16;

/// A device and schedule checked against each other, ready to step.
///
/// Matrices here are column major, the layout `hermitian_eigen` takes, and every exponent
/// is stored already multiplied by the segment length, so its entries are dimensionless
/// phases. `static_phase` holds half the static Hamiltonian for small dense plans.
pub(super) struct Plan<'a> {
    levels: Vec<usize>,
    strides: Vec<usize>,
    comp_indices: Vec<usize>,
    dim: usize,
    timeline: Timeline<'a>,
    substeps: usize,
    period: f64,
    segment: f64,
    site_hz: Vec<f64>,
    frame_hz: f64,
    static_phase: Vec<Complex64>,
    static_diag: Vec<f64>,
    coupling_edges: Vec<(u32, u32, f64)>,
    drive_edges: Vec<Vec<(u32, u32, f64)>>,
    static_min: f64,
    static_max: f64,
    drive_max_sqrt: Vec<f64>,
    dissipators: Vec<SiteDissipator>,
    #[cfg(test)]
    reuse: bool,
}

/// Result of closed computational-subspace propagation for `dim > SPARSE_DIM_THRESHOLD`.
pub(super) struct ClosedSubspace {
    pub(super) subspace: Vec<Complex64>,
    pub(super) leakage: Vec<[f64; 2]>,
    pub(super) comp_leakage: Vec<f64>,
}

/// Result of Lindblad propagation over a schedule.
pub(super) struct OpenEvolution {
    pub(super) propagator: Vec<Complex64>,
    pub(super) choi: Vec<Complex64>,
    pub(super) leakage: Vec<[f64; 2]>,
    pub(super) basis_leakage: Option<Vec<f64>>,
    pub(super) comp_leakage: Vec<f64>,
}

#[derive(Clone, Copy)]
struct HalfStep {
    drives: [Complex64; 3],
    sample_end: bool,
}

struct ChebStep {
    drives: [Complex64; 3],
    center: f64,
    inv_half_width: f64,
    phase_center: Complex64,
    coeffs: Vec<Complex64>,
}

/// Exact half segment exponential of amplitude damping (`L_1 = sqrt(1/T1) a`) and pure
/// dephasing (`L_phi = sqrt(2 gamma_phi) n`) on one transmon site.
///
/// The two dissipators commute because lowering preserves `k - l`, and `a` never steps
/// above `levels - 1`, so truncation is exact.
struct SiteDissipator {
    levels: usize,
    stride: usize,
    /// Flat lookup table indexed by `(k * levels + l) * levels + m`, combining the
    /// binomial ladder factor and the diagonal/dephasing exponential decay.
    lut: Vec<f64>,
}

impl SiteDissipator {
    fn new(levels: usize, stride: usize, t1: f64, t2: f64, half_segment: f64) -> Self {
        let gamma1 = 1.0 / t1;
        let gamma_phi = (1.0 / t2 - 0.5 / t1).max(0.0);
        let p_decay = -(-gamma1 * half_segment).exp_m1();
        let exp_half_k: Vec<f64> = (0..levels)
            .map(|k| (-0.5 * gamma1 * half_segment * k as f64).exp())
            .collect();
        let dephase: Vec<f64> = (0..levels)
            .map(|diff| (-gamma_phi * half_segment * (diff * diff) as f64).exp())
            .collect();
        let mut lut = vec![0.0; levels * levels * levels];
        for k in 0..levels {
            for l in 0..levels {
                let decay = exp_half_k[k] * exp_half_k[l] * dephase[k.abs_diff(l)];
                let max_m = (levels - 1 - k).min(levels - 1 - l);
                let base = (k * levels + l) * levels;
                lut[base] = decay;
                let mut factor = 1.0;
                for m in 1..=max_m {
                    factor *= (((k + m) * (l + m)) as f64).sqrt() / (m as f64) * p_decay;
                    lut[base + m] = factor * decay;
                }
            }
        }
        SiteDissipator {
            levels,
            stride,
            lut,
        }
    }

    /// Apply `exp(half_segment * L_site)` in place to a column-major `dim x dim` matrix.
    fn apply(&self, rho: &mut [Complex64], dim: usize) {
        let d = self.levels;
        let stride = self.stride;
        let block = stride * d;
        let outer_count = dim / block;
        let lut = &self.lut;

        for c_outer in 0..outer_count {
            let c_outer_base = c_outer * block;
            for c_inner in 0..stride {
                let c_base = c_outer_base + c_inner;
                for l in 0..d {
                    let col_l = c_base + l * stride;
                    for r_outer in 0..outer_count {
                        let r_outer_base = r_outer * block;
                        for r_inner in 0..stride {
                            let r_base = r_outer_base + r_inner;
                            for k in 0..d {
                                let row_k = r_base + k * stride;
                                let max_m = (d - 1 - k).min(d - 1 - l);
                                let lut_base = (k * d + l) * d;
                                let mut sum = rho[col_l * dim + row_k] * lut[lut_base];
                                for m in 1..=max_m {
                                    let src_col = col_l + m * stride;
                                    let src_row = row_k + m * stride;
                                    sum += rho[src_col * dim + src_row] * lut[lut_base + m];
                                }
                                rho[col_l * dim + row_k] = sum;
                            }
                        }
                    }
                }
            }
        }
    }
}

impl<'a> Plan<'a> {
    pub(super) fn new(
        device: &Device,
        schedule: &'a Schedule,
        substeps: usize,
    ) -> Result<Self, PulseError> {
        let sites = device.sites();
        if sites.is_empty() || sites.len() > 3 {
            return Err(PulseError::SiteCount(sites.len()));
        }
        for (site, transmon) in sites.iter().enumerate() {
            if transmon.levels < 2 {
                return Err(PulseError::TooFewLevels {
                    site,
                    levels: transmon.levels,
                });
            }
            if !transmon.frequency.is_finite() {
                return Err(PulseError::NonFinite {
                    what: "transmon frequency",
                    value: transmon.frequency,
                });
            }
            if !transmon.anharmonicity.is_finite() {
                return Err(PulseError::NonFinite {
                    what: "anharmonicity",
                    value: transmon.anharmonicity,
                });
            }
        }
        if let Some(&(_, _, g)) = device.couplings().iter().find(|c| !c.2.is_finite()) {
            return Err(PulseError::NonFinite {
                what: "coupling",
                value: g,
            });
        }
        for (site, relaxation) in device.relaxations().iter().enumerate() {
            if let Some((t1, t2)) = *relaxation
                && !(t1.is_finite()
                    && t1 > 0.0
                    && t2.is_finite()
                    && t2 > 0.0
                    && t2 <= 2.0 * t1 * (1.0 + 1e-12))
            {
                return Err(PulseError::InvalidRelaxation { site, t1, t2 });
            }
        }
        let dim = device.dimension();
        if dim > MAX_DIMENSION {
            return Err(PulseError::DimensionTooLarge(dim));
        }
        if substeps == 0 {
            return Err(PulseError::ZeroSubsteps);
        }
        let timeline = schedule.resolve(sites.len())?;

        let levels: Vec<usize> = sites.iter().map(|site| site.levels).collect();
        let strides = device.strides();
        let comp_indices = device.computational_indices();
        let site_hz: Vec<f64> = sites.iter().map(|site| site.frequency).collect();
        let period = schedule.sample_period();
        let segment = period / substeps as f64;
        let frame_hz = reference_frequency(&timeline, &site_hz);

        let dissipators = device
            .relaxations()
            .iter()
            .enumerate()
            .filter_map(|(site, relaxation)| {
                let (t1, t2) = (*relaxation)?;
                Some(SiteDissipator::new(
                    levels[site],
                    strides[site],
                    t1,
                    t2,
                    0.5 * segment,
                ))
            })
            .collect();

        let mut static_diag = vec![0.0; dim];
        for (index, slot) in static_diag.iter_mut().enumerate() {
            let mut energy = 0.0;
            for (site, transmon) in sites.iter().enumerate() {
                let n = ((index / strides[site]) % levels[site]) as f64;
                energy += (transmon.frequency - frame_hz) * n
                    + 0.5 * transmon.anharmonicity * n * (n - 1.0);
            }
            *slot = PI * energy * segment;
        }

        let mut coupling_edges = Vec::new();
        let mut row_radius = vec![0.0; dim];
        for &(a, b, g) in device.couplings() {
            for index in 0..dim {
                let na = (index / strides[a]) % levels[a];
                let nb = (index / strides[b]) % levels[b];
                if nb == 0 || na + 1 == levels[a] {
                    continue;
                }
                let target = index + strides[a] - strides[b];
                let entry = PI * g * (((na + 1) * nb) as f64).sqrt() * segment;
                coupling_edges.push((index as u32, target as u32, entry));
                let mag = entry.abs();
                row_radius[index] += mag;
                row_radius[target] += mag;
            }
        }

        let mut static_min = f64::INFINITY;
        let mut static_max = f64::NEG_INFINITY;
        for idx in 0..dim {
            let lo = static_diag[idx] - row_radius[idx];
            let hi = static_diag[idx] + row_radius[idx];
            if lo < static_min {
                static_min = lo;
            }
            if hi > static_max {
                static_max = hi;
            }
        }

        let mut drive_edges = Vec::with_capacity(sites.len());
        let mut drive_max_sqrt = Vec::with_capacity(sites.len());
        for site in 0..sites.len() {
            let stride = strides[site];
            let l = levels[site];
            drive_max_sqrt.push(((l - 1) as f64).sqrt());
            let mut edges = Vec::new();
            if dim > SPARSE_DIM_THRESHOLD {
                edges.reserve(dim);
                for index in 0..dim {
                    let n = (index / stride) % l;
                    if n + 1 == l {
                        continue;
                    }
                    edges.push((
                        index as u32,
                        (index + stride) as u32,
                        ((n + 1) as f64).sqrt(),
                    ));
                }
            }
            drive_edges.push(edges);
        }

        let static_phase = if dim <= SPARSE_DIM_THRESHOLD {
            let mut dense = vec![ZERO; dim * dim];
            for (index, &diag) in static_diag.iter().enumerate() {
                dense[index * dim + index] = Complex64::new(diag, 0.0);
            }
            for &(u, v, entry) in &coupling_edges {
                let ui = u as usize;
                let vi = v as usize;
                dense[ui * dim + vi] += entry;
                dense[vi * dim + ui] += entry;
            }
            dense
        } else {
            Vec::new()
        };

        Ok(Plan {
            levels,
            strides,
            comp_indices,
            dim,
            timeline,
            substeps,
            period,
            segment,
            site_hz,
            frame_hz,
            static_phase,
            static_diag,
            coupling_edges,
            drive_edges,
            static_min,
            static_max,
            drive_max_sqrt,
            dissipators,
            #[cfg(test)]
            reuse: true,
        })
    }

    pub(super) fn dimension(&self) -> usize {
        self.dim
    }

    /// Full propagator in the device basis, column major, in each site's line frame at
    /// the end of the schedule.
    pub(super) fn propagator(&self) -> Vec<Complex64> {
        let dim = self.dim;
        if dim <= SPARSE_DIM_THRESHOLD {
            let mut total = vec![ZERO; dim * dim];
            for index in 0..dim {
                total[index * dim + index] = ONE;
            }
            let mut product = vec![ZERO; dim * dim];
            let lags = self.walk(|step, _| {
                multiply_into(step, &total, &mut product, dim);
                std::mem::swap(&mut total, &mut product);
            });
            for (row, phase) in self.frame_phases(&lags).into_iter().enumerate() {
                for column in 0..dim {
                    total[column * dim + row] *= phase;
                }
            }
            return total;
        }

        let (steps, lags) = self.collect_half_steps();
        let (cheb_steps, order) = self.build_cheb_steps(&steps);
        let phases = self.frame_phases(&lags);
        let columns: Vec<Vec<Complex64>> = self.propagate_basis_columns(
            &(0..dim).collect::<Vec<_>>(),
            &cheb_steps,
            &order,
            &phases,
        );
        let mut total = vec![ZERO; dim * dim];
        for (col, vec_col) in columns.into_iter().enumerate() {
            total[col * dim..(col + 1) * dim].copy_from_slice(&vec_col);
        }
        total
    }

    /// Evolve only the `2^S` computational columns via matrix-free sparse Chebyshev steps.
    pub(super) fn closed_subspace(&self) -> ClosedSubspace {
        let dim = self.dim;
        let sites = self.levels.len();
        let width = self.comp_indices.len();
        let (steps, lags) = self.collect_half_steps();
        let (cheb_steps, order) = self.build_cheb_steps(&steps);
        let phases = self.frame_phases(&lags);
        let cols = self.propagate_basis_columns(&self.comp_indices, &cheb_steps, &order, &phases);

        let mut subspace = vec![ZERO; width * width];
        for c in 0..width {
            for r in 0..width {
                subspace[c * width + r] = cols[c][self.comp_indices[r]];
            }
        }

        let is_computational = |row: usize| -> bool {
            (0..sites).all(|site| (row / self.strides[site]) % self.levels[site] < 2)
        };
        let comp_leakage: Vec<f64> = cols
            .iter()
            .map(|col| {
                (0..dim)
                    .filter(|&row| !is_computational(row))
                    .map(|row| col[row].norm_sqr())
                    .sum()
            })
            .collect();

        let leakage = (0..sites)
            .map(|site| {
                [0, 1].map(|level| {
                    let packed = if level == 1 {
                        1usize << (sites - 1 - site)
                    } else {
                        0
                    };
                    let col = &cols[packed];
                    (0..dim)
                        .filter(|&row| (row / self.strides[site]) % self.levels[site] >= 2)
                        .map(|row| col[row].norm_sqr())
                        .sum()
                })
            })
            .collect();

        ClosedSubspace {
            subspace,
            leakage,
            comp_leakage,
        }
    }

    /// Lindblad channel via second-order Strang splitting per segment, evolving the upper
    /// triangular computational basis operators `|i><j|` (`i <= j`) alongside the coherent
    /// propagator.
    pub(super) fn channel(&self) -> OpenEvolution {
        let dim = self.dim;
        let sites = self.levels.len();
        let width = 1usize << sites;
        let comp_indices = &self.comp_indices;

        let is_computational = |row: usize| -> bool {
            (0..sites).all(|site| (row / self.strides[site]) % self.levels[site] < 2)
        };

        let mut pairs = Vec::with_capacity(width * (width + 1) / 2);
        let mut diag_slot = vec![0usize; width];
        let mut basis_ops = Vec::with_capacity(width * (width + 1) / 2);
        for i in 0..width {
            for j in i..width {
                if i == j {
                    diag_slot[i] = pairs.len();
                }
                pairs.push((i, j));
                let mut op = vec![ZERO; dim * dim];
                op[comp_indices[j] * dim + comp_indices[i]] = ONE;
                basis_ops.push(op);
            }
        }
        let mut leaked_states = Vec::new();
        let mut leaked_ops = Vec::new();
        if dim <= SPARSE_DIM_THRESHOLD {
            leaked_states.reserve(dim.saturating_sub(width));
            leaked_ops.reserve(dim.saturating_sub(width));
            for state_idx in 0..dim {
                if !is_computational(state_idx) {
                    leaked_states.push(state_idx);
                    let mut op = vec![ZERO; dim * dim];
                    op[state_idx * dim + state_idx] = ONE;
                    leaked_ops.push(op);
                }
            }
        }

        let mut total = vec![ZERO; dim * dim];
        for index in 0..dim {
            total[index * dim + index] = ONE;
        }

        let lags = if dim <= SPARSE_DIM_THRESHOLD {
            let mut product = vec![ZERO; dim * dim];
            let mut u_first = vec![ZERO; dim * dim];
            let mut u_seg = vec![ZERO; dim * dim];
            let mut tmp = vec![ZERO; dim * dim];
            let mut is_first_half = true;

            self.walk(|half_step, _| {
                if is_first_half {
                    u_first.copy_from_slice(half_step);
                    is_first_half = false;
                } else {
                    multiply_into(half_step, &u_first, &mut u_seg, dim);
                    is_first_half = true;

                    multiply_into(&u_seg, &total, &mut product, dim);
                    std::mem::swap(&mut total, &mut product);

                    for rho in &mut basis_ops {
                        self.strang_step(&u_seg, rho, &mut tmp);
                    }
                    for rho in &mut leaked_ops {
                        self.strang_step(&u_seg, rho, &mut tmp);
                    }
                }
            })
        } else {
            let (unique_u_seg, seg_order, lags) = self.build_segment_unitaries();
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                let (evolved_total, ()) = rayon::join(
                    || {
                        let mut tot = total;
                        let mut prod = vec![ZERO; dim * dim];
                        for &seg_idx in &seg_order {
                            multiply_into_fast(&unique_u_seg[seg_idx], &tot, &mut prod, dim);
                            std::mem::swap(&mut tot, &mut prod);
                        }
                        tot
                    },
                    || {
                        basis_ops.par_iter_mut().for_each(|rho| {
                            let mut tmp = vec![ZERO; dim * dim];
                            for &seg_idx in &seg_order {
                                self.strang_step_fast(&unique_u_seg[seg_idx], rho, &mut tmp);
                            }
                        });
                    },
                );
                total = evolved_total;
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut prod = vec![ZERO; dim * dim];
                for &seg_idx in &seg_order {
                    multiply_into_fast(&unique_u_seg[seg_idx], &total, &mut prod, dim);
                    std::mem::swap(&mut total, &mut prod);
                }
                let mut tmp = vec![ZERO; dim * dim];
                for rho in &mut basis_ops {
                    for &seg_idx in &seg_order {
                        self.strang_step_fast(&unique_u_seg[seg_idx], rho, &mut tmp);
                    }
                }
            }
            lags
        };

        let phases = self.frame_phases(&lags);

        for (row, &phase) in phases.iter().enumerate() {
            for column in 0..dim {
                total[column * dim + row] *= phase;
            }
        }

        let n = width * width;
        let mut choi = vec![ZERO; n * n];
        let mut comp_leakage = vec![0.0; width];
        let mut basis_leakage = (dim <= SPARSE_DIM_THRESHOLD).then(|| vec![0.0; dim]);

        for (&(i, j), rho) in pairs.iter().zip(&basis_ops) {
            if i == j {
                let leak: f64 = (0..dim)
                    .filter(|&row| !is_computational(row))
                    .map(|row| rho[row * dim + row].re.max(0.0))
                    .sum();
                comp_leakage[i] = leak;
                if let Some(bl) = &mut basis_leakage {
                    bl[comp_indices[i]] = leak;
                }
                for r in 0..width {
                    let dr = comp_indices[r];
                    for c in 0..width {
                        let dc = comp_indices[c];
                        let m_rc = phases[dr] * rho[dc * dim + dr] * phases[dc].conj();
                        let m_cr = phases[dc] * rho[dr * dim + dc] * phases[dr].conj();
                        choi[(i * width + c) * n + (i * width + r)] = (m_rc + m_cr.conj()) * 0.5;
                    }
                }
            } else {
                for r in 0..width {
                    let dr = comp_indices[r];
                    for c in 0..width {
                        let dc = comp_indices[c];
                        let entry = phases[dr] * rho[dc * dim + dr] * phases[dc].conj();
                        choi[(j * width + c) * n + (i * width + r)] = entry;
                        choi[(i * width + r) * n + (j * width + c)] = entry.conj();
                    }
                }
            }
        }
        if let Some(bl) = &mut basis_leakage {
            for (&state_idx, rho) in leaked_states.iter().zip(&leaked_ops) {
                bl[state_idx] = (0..dim)
                    .filter(|&row| !is_computational(row))
                    .map(|row| rho[row * dim + row].re.max(0.0))
                    .sum();
            }
        }

        let leakage = (0..sites)
            .map(|site| {
                [0, 1].map(|level| {
                    let packed = if level == 1 {
                        1usize << (sites - 1 - site)
                    } else {
                        0
                    };
                    let rho = &basis_ops[diag_slot[packed]];
                    (0..dim)
                        .filter(|&row| (row / self.strides[site]) % self.levels[site] >= 2)
                        .map(|row| rho[row * dim + row].re.max(0.0))
                        .sum()
                })
            })
            .collect();

        OpenEvolution {
            propagator: total,
            choi,
            leakage,
            basis_leakage,
            comp_leakage,
        }
    }

    /// Probability of ending outside the computational subspace after open Lindblad
    /// evolution from basis state `state_idx`.
    pub(super) fn open_state_leakage(&self, state_idx: usize) -> f64 {
        let dim = self.dim;
        let sites = self.levels.len();
        let mut rho = vec![ZERO; dim * dim];
        rho[state_idx * dim + state_idx] = ONE;
        let (unique_u_seg, seg_order, _) = self.build_segment_unitaries();
        let mut tmp = vec![ZERO; dim * dim];
        for &u_idx in &seg_order {
            self.strang_step_fast(&unique_u_seg[u_idx], &mut rho, &mut tmp);
        }
        (0..dim)
            .filter(|&row| {
                !(0..sites).all(|site| (row / self.strides[site]) % self.levels[site] < 2)
            })
            .map(|row| rho[row * dim + row].re.max(0.0))
            .sum()
    }

    pub(super) fn populations(&self, initial: &[Complex64]) -> Vec<Vec<f64>> {
        let dim = self.dim;
        if dim <= SPARSE_DIM_THRESHOLD {
            let mut state = initial.to_vec();
            let mut next = vec![ZERO; dim];
            let mut rows = Vec::with_capacity(self.timeline.samples);
            self.walk(|step, sample_end| {
                for (row, amplitude) in next.iter_mut().enumerate() {
                    *amplitude = (0..dim).map(|k| step[k * dim + row] * state[k]).sum();
                }
                std::mem::swap(&mut state, &mut next);
                if sample_end {
                    rows.push(state.iter().map(Complex64::norm_sqr).collect());
                }
            });
            return rows;
        }

        let (steps, _) = self.collect_half_steps();
        let (cheb_steps, order) = self.build_cheb_steps(&steps);
        let mut state = initial.to_vec();
        let mut out = vec![ZERO; dim];
        let mut t_prev = vec![ZERO; dim];
        let mut t_curr = vec![ZERO; dim];
        let mut t_next = vec![ZERO; dim];
        let mut rows = Vec::with_capacity(self.timeline.samples);

        for (step, &cheb_idx) in steps.iter().zip(&order) {
            self.chebyshev_apply_vec(
                &cheb_steps[cheb_idx],
                &state,
                &mut out,
                &mut t_prev,
                &mut t_curr,
                &mut t_next,
            );
            std::mem::swap(&mut state, &mut out);
            if step.sample_end {
                rows.push(state.iter().map(Complex64::norm_sqr).collect());
            }
        }
        rows
    }

    pub(super) fn open_populations(&self, initial: &[Complex64]) -> Vec<Vec<f64>> {
        let dim = self.dim;
        let mut rho = vec![ZERO; dim * dim];
        for column in 0..dim {
            let col_conj = initial[column].conj();
            for row in 0..dim {
                rho[column * dim + row] = initial[row] * col_conj;
            }
        }
        let mut rows = Vec::with_capacity(self.timeline.samples);

        if dim <= SPARSE_DIM_THRESHOLD {
            let mut u_first = vec![ZERO; dim * dim];
            let mut u_seg = vec![ZERO; dim * dim];
            let mut tmp = vec![ZERO; dim * dim];
            let mut is_first_half = true;

            self.walk(|half_step, sample_end| {
                if is_first_half {
                    u_first.copy_from_slice(half_step);
                    is_first_half = false;
                } else {
                    multiply_into(half_step, &u_first, &mut u_seg, dim);
                    is_first_half = true;
                    self.strang_step(&u_seg, &mut rho, &mut tmp);
                    if sample_end {
                        rows.push((0..dim).map(|k| rho[k * dim + k].re.max(0.0)).collect());
                    }
                }
            });
            return rows;
        }

        let (steps, _) = self.collect_half_steps();
        let (unique_u_seg, seg_order, _) = self.build_segment_unitaries();
        let mut tmp = vec![ZERO; dim * dim];
        for (seg_idx_pos, &u_idx) in seg_order.iter().enumerate() {
            self.strang_step_fast(&unique_u_seg[u_idx], &mut rho, &mut tmp);
            if steps[2 * seg_idx_pos + 1].sample_end {
                rows.push((0..dim).map(|k| rho[k * dim + k].re.max(0.0)).collect());
            }
        }
        rows
    }

    fn frame_phases(&self, lags: &[f64]) -> Vec<Complex64> {
        let sites = self.levels.len();
        (0..self.dim)
            .map(|row| {
                let angle: f64 = (0..sites)
                    .map(|site| {
                        lags[site] * ((row / self.strides[site]) % self.levels[site]) as f64
                    })
                    .sum();
                Complex64::from_polar(1.0, angle)
            })
            .collect()
    }

    fn strang_step(&self, u_seg: &[Complex64], rho: &mut [Complex64], tmp: &mut [Complex64]) {
        let dim = self.dim;
        for dissipator in &self.dissipators {
            dissipator.apply(rho, dim);
        }
        multiply_into(u_seg, rho, tmp, dim);
        multiply_adjoint_into(tmp, u_seg, rho, dim);
        for dissipator in &self.dissipators {
            dissipator.apply(rho, dim);
        }
    }

    fn strang_step_fast(&self, u_seg: &[Complex64], rho: &mut [Complex64], tmp: &mut [Complex64]) {
        let dim = self.dim;
        for dissipator in &self.dissipators {
            dissipator.apply(rho, dim);
        }
        multiply_into_fast(u_seg, rho, tmp, dim);
        multiply_adjoint_into_fast(tmp, u_seg, rho, dim);
        for dissipator in &self.dissipators {
            dissipator.apply(rho, dim);
        }
    }

    fn collect_half_steps(&self) -> (Vec<HalfStep>, Vec<f64>) {
        let sites = self.levels.len();
        let mut carrier = self.site_hz.clone();
        let mut phase = vec![0.0f64; sites];
        let mut lag = vec![0.0f64; sites];
        let mut next_update = vec![0usize; sites];
        let mut next_play = vec![0usize; sites];
        let mut steps = Vec::with_capacity(self.timeline.samples * self.substeps * 2);

        let apply_updates =
            |sample: usize, carrier: &mut [f64], phase: &mut [f64], next_update: &mut [usize]| {
                for (site, line) in self.timeline.lines.iter().enumerate() {
                    while let Some(&(at, update)) = line.updates.get(next_update[site]) {
                        if at > sample {
                            break;
                        }
                        match update {
                            Update::Frequency(hz) => carrier[site] = hz,
                            Update::Phase(radians) => phase[site] += radians,
                        }
                        next_update[site] += 1;
                    }
                }
            };

        for sample in 0..self.timeline.samples {
            apply_updates(sample, &mut carrier, &mut phase, &mut next_update);
            for (site, line) in self.timeline.lines.iter().enumerate() {
                while line
                    .plays
                    .get(next_play[site])
                    .is_some_and(|play| play.start + play.len <= sample)
                {
                    next_play[site] += 1;
                }
            }
            for sub in 0..self.substeps {
                let mut drives: [Option<[Complex64; 2]>; 3] = [None; 3];
                for (site, line) in self.timeline.lines.iter().enumerate() {
                    let Some(play) = line
                        .plays
                        .get(next_play[site])
                        .filter(|play| play.start <= sample)
                    else {
                        continue;
                    };
                    drives[site] = Some(NODES.map(|node| {
                        let offset = (sub as f64 + node) * self.segment;
                        let t = (sample - play.start) as f64 * self.period + offset;
                        let omega = play.envelope.value(t, play.duration, self.period);
                        let angle = phase[site]
                            - lag[site]
                            - TAU * (carrier[site] - self.frame_hz) * offset;
                        omega * Complex64::from_polar(PI * self.segment, angle)
                    }));
                }
                for (half, weights) in [WEIGHTS, [WEIGHTS[1], WEIGHTS[0]]].iter().enumerate() {
                    let mut step_drives = [ZERO; 3];
                    for (site, drive) in drives.iter().enumerate() {
                        if let Some([early, late]) = *drive {
                            step_drives[site] = early * weights[0] + late * weights[1];
                        }
                    }
                    let sample_end = half == 1 && sub + 1 == self.substeps;
                    steps.push(HalfStep {
                        drives: step_drives,
                        sample_end,
                    });
                }
            }
            for (lag, carrier) in lag.iter_mut().zip(&carrier) {
                *lag += TAU * (carrier - self.frame_hz) * self.period;
            }
        }
        apply_updates(
            self.timeline.samples,
            &mut carrier,
            &mut phase,
            &mut next_update,
        );
        let lags = lag
            .iter()
            .zip(&phase)
            .map(|(lag, phase)| lag - phase)
            .collect();
        (steps, lags)
    }

    fn make_cheb_step(&self, drives: [Complex64; 3]) -> ChebStep {
        let mut drive_radius = 0.0;
        for (site, &max_sq) in self.drive_max_sqrt.iter().enumerate() {
            drive_radius += 2.0 * drives[site].norm() * max_sq;
        }
        let e_min = self.static_min - drive_radius;
        let e_max = self.static_max + drive_radius;
        let center = 0.5 * (e_min + e_max);
        let half_width = (0.5 * (e_max - e_min)).max(1e-12);
        let coeffs = chebyshev_coeffs(half_width);
        ChebStep {
            drives,
            center,
            inv_half_width: 1.0 / half_width,
            phase_center: Complex64::from_polar(1.0, -center),
            coeffs,
        }
    }

    fn build_cheb_steps(&self, steps: &[HalfStep]) -> (Vec<ChebStep>, Vec<usize>) {
        let mut unique: Vec<ChebStep> = Vec::new();
        let mut index_by_key: HashMap<[u64; 6], usize> = HashMap::new();
        let mut order = Vec::with_capacity(steps.len());
        for s in steps {
            let key = drive_key(&s.drives);
            let idx = *index_by_key.entry(key).or_insert_with(|| {
                let id = unique.len();
                unique.push(self.make_cheb_step(s.drives));
                id
            });
            order.push(idx);
        }
        (unique, order)
    }

    fn propagate_basis_columns(
        &self,
        basis_indices: &[usize],
        cheb_steps: &[ChebStep],
        order: &[usize],
        phases: &[Complex64],
    ) -> Vec<Vec<Complex64>> {
        let evolve_one = |&basis_idx: &usize| -> Vec<Complex64> {
            let dim = self.dim;
            let mut state = vec![ZERO; dim];
            state[basis_idx] = ONE;
            let mut out = vec![ZERO; dim];
            let mut t_prev = vec![ZERO; dim];
            let mut t_curr = vec![ZERO; dim];
            let mut t_next = vec![ZERO; dim];
            for &cheb_idx in order {
                self.chebyshev_apply_vec(
                    &cheb_steps[cheb_idx],
                    &state,
                    &mut out,
                    &mut t_prev,
                    &mut t_curr,
                    &mut t_next,
                );
                std::mem::swap(&mut state, &mut out);
            }
            for (slot, &phase) in state.iter_mut().zip(phases) {
                *slot *= phase;
            }
            state
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            basis_indices.par_iter().map(evolve_one).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            basis_indices.iter().map(evolve_one).collect()
        }
    }

    /// `out = ((H - center * I) / half_width) * v` using the sparse transmon generator.
    #[inline]
    fn apply_scaled_hamiltonian(&self, step: &ChebStep, v: &[Complex64], out: &mut [Complex64]) {
        let center = step.center;
        let scale = step.inv_half_width;
        for ((dst, &src), &diag) in out.iter_mut().zip(v).zip(&self.static_diag) {
            let d = (diag - center) * scale;
            *dst = Complex64::new(d * src.re, d * src.im);
        }
        for &(u, w, entry) in &self.coupling_edges {
            let e = entry * scale;
            let vu = v[u as usize];
            let vw = v[w as usize];
            out[w as usize].re += e * vu.re;
            out[w as usize].im += e * vu.im;
            out[u as usize].re += e * vw.re;
            out[u as usize].im += e * vw.im;
        }
        for (site, edges) in self.drive_edges.iter().enumerate() {
            let coeff = step.drives[site];
            if coeff == ZERO {
                continue;
            }
            let c = coeff * scale;
            let c_conj = c.conj();
            for &(lo, hi, sq) in edges {
                let raised = Complex64::new(c.re * sq, c.im * sq);
                let lowered = Complex64::new(c_conj.re * sq, c_conj.im * sq);
                let vlo = v[lo as usize];
                let vhi = v[hi as usize];
                out[hi as usize] += raised * vlo;
                out[lo as usize] += lowered * vhi;
            }
        }
    }

    fn chebyshev_apply_vec(
        &self,
        step: &ChebStep,
        input: &[Complex64],
        out: &mut [Complex64],
        t_prev: &mut [Complex64],
        t_curr: &mut [Complex64],
        t_next: &mut [Complex64],
    ) {
        let dim = self.dim;
        let coeffs = &step.coeffs;
        t_prev.copy_from_slice(input);
        let c0 = coeffs[0];
        for i in 0..dim {
            out[i] = t_prev[i] * c0;
        }
        if coeffs.len() > 1 {
            self.apply_scaled_hamiltonian(step, t_prev, t_curr);
            let c1 = coeffs[1];
            for i in 0..dim {
                out[i] += t_curr[i] * c1;
            }
            for &ck in &coeffs[2..] {
                self.apply_scaled_hamiltonian(step, t_curr, t_next);
                for i in 0..dim {
                    let tn = Complex64::new(
                        2.0 * t_next[i].re - t_prev[i].re,
                        2.0 * t_next[i].im - t_prev[i].im,
                    );
                    t_next[i] = tn;
                    out[i] += tn * ck;
                }
                t_prev.swap_with_slice(t_curr);
                t_curr.swap_with_slice(t_next);
            }
        }
        let ph = step.phase_center;
        for slot in out.iter_mut() {
            *slot *= ph;
        }
    }

    fn build_segment_unitaries(&self) -> (Vec<Vec<Complex64>>, Vec<usize>, Vec<f64>) {
        let (steps, lags) = self.collect_half_steps();
        let num_segs = steps.len() / 2;
        let mut unique_pairs: Vec<([Complex64; 3], [Complex64; 3])> = Vec::new();
        let mut key_map: HashMap<[u64; 12], usize> = HashMap::new();
        let mut seg_order = Vec::with_capacity(num_segs);

        for s in 0..num_segs {
            let d0 = steps[2 * s].drives;
            let d1 = steps[2 * s + 1].drives;
            let k0 = drive_key(&d0);
            let k1 = drive_key(&d1);
            let key = [
                k0[0], k0[1], k0[2], k0[3], k0[4], k0[5], k1[0], k1[1], k1[2], k1[3], k1[4], k1[5],
            ];
            let idx = *key_map.entry(key).or_insert_with(|| {
                let id = unique_pairs.len();
                unique_pairs.push((d0, d1));
                id
            });
            seg_order.push(idx);
        }

        let compute_u_seg = |&(d0, d1): &([Complex64; 3], [Complex64; 3])| -> Vec<Complex64> {
            let s0 = self.make_cheb_step(d0);
            let s1 = self.make_cheb_step(d1);
            let dim = self.dim;
            #[cfg(feature = "parallel")]
            {
                let max_m = s0.coeffs.len().max(s1.coeffs.len());
                if dim <= 96 && max_m * 13 > dim * 4 {
                    let u0 = self.faer_exponential(&d0);
                    let u1 = self.faer_exponential(&d1);
                    let mut u_seg = vec![ZERO; dim * dim];
                    multiply_into_fast(&u1, &u0, &mut u_seg, dim);
                    return u_seg;
                }
            }
            let mut u_seg = vec![ZERO; dim * dim];
            let mut mid = vec![ZERO; dim];
            let mut col_in = vec![ZERO; dim];
            let mut t_prev = vec![ZERO; dim];
            let mut t_curr = vec![ZERO; dim];
            let mut t_next = vec![ZERO; dim];
            for col in 0..dim {
                col_in.fill(ZERO);
                col_in[col] = ONE;
                self.chebyshev_apply_vec(
                    &s0,
                    &col_in,
                    &mut mid,
                    &mut t_prev,
                    &mut t_curr,
                    &mut t_next,
                );
                self.chebyshev_apply_vec(
                    &s1,
                    &mid,
                    &mut u_seg[col * dim..(col + 1) * dim],
                    &mut t_prev,
                    &mut t_curr,
                    &mut t_next,
                );
            }
            u_seg
        };

        #[cfg(feature = "parallel")]
        let unique_u_seg: Vec<Vec<Complex64>> = {
            use rayon::prelude::*;
            unique_pairs.par_iter().map(compute_u_seg).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let unique_u_seg: Vec<Vec<Complex64>> = unique_pairs.iter().map(compute_u_seg).collect();

        (unique_u_seg, seg_order, lags)
    }

    #[cfg(feature = "parallel")]
    fn faer_exponential(&self, drives: &[Complex64; 3]) -> Vec<Complex64> {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par, Side};

        let dim = self.dim;
        let mut h = vec![ZERO; dim * dim];
        for (idx, &diag) in self.static_diag.iter().enumerate() {
            h[idx * dim + idx] = Complex64::new(diag, 0.0);
        }
        for &(u, v, entry) in &self.coupling_edges {
            let ui = u as usize;
            let vi = v as usize;
            h[ui * dim + vi] += entry;
            h[vi * dim + ui] += entry;
        }
        for (site, edges) in self.drive_edges.iter().enumerate() {
            let coeff = drives[site];
            if coeff == ZERO {
                continue;
            }
            for &(lo, hi, sq) in edges {
                let raised = coeff * sq;
                let li = lo as usize;
                let hi_i = hi as usize;
                h[li * dim + hi_i] += raised;
                h[hi_i * dim + li] += raised.conj();
            }
        }

        let m_ref = MatRef::from_column_major_slice(&h, dim, dim);
        let evd = m_ref
            .self_adjoint_eigen(Side::Lower)
            .expect("Hermitian transmon Hamiltonian eigendecomposition converges");
        let s = evd.S().column_vector();
        let u = evd.U();

        let mut u_buf = vec![ZERO; dim * dim];
        let mut u_scaled = vec![ZERO; dim * dim];
        for col in 0..dim {
            let phase = Complex64::from_polar(1.0, -s[col].re);
            for row in 0..dim {
                let v = u[(row, col)];
                let c = Complex64::new(v.re, v.im);
                u_buf[col * dim + row] = c;
                u_scaled[col * dim + row] = c * phase;
            }
        }
        let mut out = vec![ZERO; dim * dim];
        matmul(
            MatMut::from_column_major_slice_mut(&mut out, dim, dim),
            Accum::Replace,
            MatRef::from_column_major_slice(&u_scaled, dim, dim),
            MatRef::from_column_major_slice(&u_buf, dim, dim).adjoint(),
            ONE,
            Par::Seq,
        );
        out
    }

    /// Hand every exponential to `step` in time order, two per segment, flagging the last
    /// of each sample, and return each line's frame phase lag at the end, relative to the
    /// integration frame.
    ///
    /// The integration frame rotates every site at one reference frequency, so the
    /// static part of the Hamiltonian is time independent; only the drive terms are
    /// sampled, at the two nodes of each segment. A line's frame lags it by its
    /// accumulated carrier offset minus its phase shifts, which is the angle the output is
    /// rotated by per excitation.
    fn walk(&self, mut step: impl FnMut(&[Complex64], bool)) -> Vec<f64> {
        let dim = self.dim;
        let sites = self.levels.len();
        let mut carrier = self.site_hz.clone();
        let mut phase = vec![0.0f64; sites];
        let mut lag = vec![0.0f64; sites];
        let mut next_update = vec![0usize; sites];
        let mut next_play = vec![0usize; sites];
        let mut hamiltonian = vec![ZERO; dim * dim];
        let mut cache = StepCache {
            exponent: vec![ZERO; dim * dim],
            step: Vec::new(),
            filled: false,
        };

        let apply_updates =
            |sample: usize, carrier: &mut [f64], phase: &mut [f64], next_update: &mut [usize]| {
                for (site, line) in self.timeline.lines.iter().enumerate() {
                    while let Some(&(at, update)) = line.updates.get(next_update[site]) {
                        if at > sample {
                            break;
                        }
                        match update {
                            Update::Frequency(hz) => carrier[site] = hz,
                            Update::Phase(radians) => phase[site] += radians,
                        }
                        next_update[site] += 1;
                    }
                }
            };

        for sample in 0..self.timeline.samples {
            apply_updates(sample, &mut carrier, &mut phase, &mut next_update);
            for (site, line) in self.timeline.lines.iter().enumerate() {
                while line
                    .plays
                    .get(next_play[site])
                    .is_some_and(|play| play.start + play.len <= sample)
                {
                    next_play[site] += 1;
                }
            }
            for sub in 0..self.substeps {
                let mut drives: [Option<[Complex64; 2]>; 3] = [None; 3];
                for (site, line) in self.timeline.lines.iter().enumerate() {
                    let Some(play) = line
                        .plays
                        .get(next_play[site])
                        .filter(|play| play.start <= sample)
                    else {
                        continue;
                    };
                    drives[site] = Some(NODES.map(|node| {
                        let offset = (sub as f64 + node) * self.segment;
                        let t = (sample - play.start) as f64 * self.period + offset;
                        let omega = play.envelope.value(t, play.duration, self.period);
                        let angle = phase[site]
                            - lag[site]
                            - TAU * (carrier[site] - self.frame_hz) * offset;
                        omega * Complex64::from_polar(PI * self.segment, angle)
                    }));
                }
                for (half, weights) in [WEIGHTS, [WEIGHTS[1], WEIGHTS[0]]].iter().enumerate() {
                    hamiltonian.copy_from_slice(&self.static_phase);
                    for (site, drive) in drives.iter().enumerate() {
                        if let Some([early, late]) = *drive {
                            let coefficient = early * weights[0] + late * weights[1];
                            self.add_drive(&mut hamiltonian, site, coefficient);
                        }
                    }
                    #[cfg(test)]
                    if !self.reuse {
                        cache.filled = false;
                    }
                    let sample_end = half == 1 && sub + 1 == self.substeps;
                    step(cache.step(&hamiltonian, dim), sample_end);
                }
            }
            for (lag, carrier) in lag.iter_mut().zip(&carrier) {
                *lag += TAU * (carrier - self.frame_hz) * self.period;
            }
        }
        apply_updates(
            self.timeline.samples,
            &mut carrier,
            &mut phase,
            &mut next_update,
        );
        lag.iter()
            .zip(&phase)
            .map(|(lag, phase)| lag - phase)
            .collect()
    }

    /// Add `coefficient a^dagger + conj(coefficient) a` on `site`.
    fn add_drive(&self, hamiltonian: &mut [Complex64], site: usize, coefficient: Complex64) {
        let dim = self.dim;
        let stride = self.strides[site];
        for index in 0..dim {
            let n = (index / stride) % self.levels[site];
            if n + 1 == self.levels[site] {
                continue;
            }
            let raised = coefficient * ((n + 1) as f64).sqrt();
            hamiltonian[index * dim + index + stride] += raised;
            hamiltonian[(index + stride) * dim + index] += raised.conj();
        }
    }
}

fn drive_key(drives: &[Complex64; 3]) -> [u64; 6] {
    [
        drives[0].re.to_bits(),
        drives[0].im.to_bits(),
        drives[1].re.to_bits(),
        drives[1].im.to_bits(),
        drives[2].re.to_bits(),
        drives[2].im.to_bits(),
    ]
}

/// Chebyshev expansion coefficients `c_0 = J_0(r)`, `c_k = 2 (-i)^k J_k(r)` for
/// `exp(-i r x)` on `x in [-1, 1]`, via downward Miller recurrence with rescaling.
fn chebyshev_coeffs(r: f64) -> Vec<Complex64> {
    if r == 0.0 {
        return vec![ONE];
    }
    let m_top = ((r * 1.4).ceil() as usize + 56).max(r.ceil() as usize + 48);
    let mut j = vec![0.0f64; m_top + 1];
    let mut j_next = 0.0f64;
    let mut j_curr = 1e-30f64;
    for k in (0..m_top).rev() {
        let j_prev = (2.0 * (k + 1) as f64 / r) * j_curr - j_next;
        j[k] = j_prev;
        j_next = j_curr;
        j_curr = j_prev;
        if j_curr.abs() > 1e100 {
            let inv = 1e-100;
            j_curr *= inv;
            j_next *= inv;
            for slot in &mut j[k..m_top] {
                *slot *= inv;
            }
        }
    }
    let mut norm = j[0];
    let mut k = 2usize;
    while k < m_top {
        norm += 2.0 * j[k];
        k += 2;
    }
    let inv_norm = 1.0 / norm;
    for slot in &mut j {
        *slot *= inv_norm;
    }

    let mut last = m_top - 1;
    while last > 1 && 2.0 * j[last].abs() < CHEB_TOL {
        last -= 1;
    }

    let mut coeffs = Vec::with_capacity(last + 1);
    coeffs.push(Complex64::new(j[0], 0.0));
    for (idx, &val) in j[1..=last].iter().enumerate() {
        let k = idx + 1;
        let scaled = 2.0 * val;
        let c = match k & 3 {
            0 => Complex64::new(scaled, 0.0),
            1 => Complex64::new(0.0, -scaled),
            2 => Complex64::new(-scaled, 0.0),
            _ => Complex64::new(0.0, scaled),
        };
        coeffs.push(c);
    }
    coeffs
}

/// Carrier of the earliest play, so a schedule driving one carrier integrates with no
/// time dependence beyond its envelopes; site 0's frequency when nothing plays.
fn reference_frequency(timeline: &Timeline<'_>, site_hz: &[f64]) -> f64 {
    let first = timeline
        .lines
        .iter()
        .enumerate()
        .filter_map(|(site, line)| line.plays.first().map(|play| (play.start, site)))
        .min();
    let Some((start, site)) = first else {
        return site_hz[0];
    };
    timeline.lines[site]
        .updates
        .iter()
        .take_while(|&&(at, _)| at <= start)
        .fold(site_hz[site], |hz, &(_, update)| match update {
            Update::Frequency(next) => next,
            Update::Phase(_) => hz,
        })
}

/// The last segment's exponent and its exponential, reused while the exponent repeats bit
/// for bit, as it does on a flat top driven at the integration frame.
struct StepCache {
    exponent: Vec<Complex64>,
    step: Vec<Complex64>,
    filled: bool,
}

impl StepCache {
    fn step(&mut self, exponent: &[Complex64], dim: usize) -> &[Complex64] {
        let repeated =
            self.filled
                && self.exponent.iter().zip(exponent).all(|(a, b)| {
                    a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
                });
        if !repeated {
            self.exponent.copy_from_slice(exponent);
            self.step = exponential(exponent, dim);
            self.filled = true;
        }
        &self.step
    }
}

/// `exp(-i H)` for a Hermitian `H` of dimensionless phases, column major.
fn exponential(hamiltonian: &[Complex64], dim: usize) -> Vec<Complex64> {
    let (values, vectors) = hermitian_eigen(hamiltonian, dim);
    spectral_map(&values, &vectors, dim, |value| {
        Complex64::from_polar(1.0, -value)
    })
}

/// `a * b` for column-major square matrices.
pub(super) fn multiply(a: &[Complex64], b: &[Complex64], dim: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; dim * dim];
    multiply_into(a, b, &mut out, dim);
    out
}

fn multiply_into(a: &[Complex64], b: &[Complex64], out: &mut [Complex64], dim: usize) {
    out.fill(ZERO);
    for column in 0..dim {
        for k in 0..dim {
            let scale = b[column * dim + k];
            for row in 0..dim {
                out[column * dim + row] += a[k * dim + row] * scale;
            }
        }
    }
}

/// `a * b^dagger` for column-major square matrices.
fn multiply_adjoint_into(a: &[Complex64], b: &[Complex64], out: &mut [Complex64], dim: usize) {
    out.fill(ZERO);
    for k in 0..dim {
        for column in 0..dim {
            let scale = b[k * dim + column].conj();
            for row in 0..dim {
                out[column * dim + row] += a[k * dim + row] * scale;
            }
        }
    }
}

fn multiply_into_fast(a: &[Complex64], b: &[Complex64], out: &mut [Complex64], dim: usize) {
    #[cfg(feature = "parallel")]
    {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, dim, dim),
            Accum::Replace,
            MatRef::from_column_major_slice(a, dim, dim),
            MatRef::from_column_major_slice(b, dim, dim),
            ONE,
            Par::Seq,
        );
    }
    #[cfg(not(feature = "parallel"))]
    multiply_into(a, b, out, dim);
}

fn multiply_adjoint_into_fast(a: &[Complex64], b: &[Complex64], out: &mut [Complex64], dim: usize) {
    #[cfg(feature = "parallel")]
    {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, dim, dim),
            Accum::Replace,
            MatRef::from_column_major_slice(a, dim, dim),
            MatRef::from_column_major_slice(b, dim, dim).adjoint(),
            ONE,
            Par::Seq,
        );
    }
    #[cfg(not(feature = "parallel"))]
    multiply_adjoint_into(a, b, out, dim);
}

#[cfg(test)]
mod tests {
    use super::super::{Envelope, Transmon};
    use super::*;

    const NS: f64 = 1e-9;

    fn transmon(frequency: f64) -> Transmon {
        Transmon {
            frequency,
            anharmonicity: -300e6,
            levels: 3,
        }
    }

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn flatten(matrix: &[Complex64]) -> Vec<f64> {
        matrix.iter().flat_map(|z| [z.re, z.im]).collect()
    }

    #[test]
    fn reused_steps_match_fresh_exponentials_bit_for_bit() {
        let device = Device::new([transmon(5.0e9), transmon(4.9e9)]).couple(0, 1, 3e6);
        let mut cross = Schedule::new(NS);
        cross.set_frequency(0, 0.0, 4.9e9).play(
            0,
            0.0,
            300.0 * NS,
            Envelope::GaussianSquare {
                amp: 20e6,
                sigma: 10.0 * NS,
                width: 260.0 * NS,
            },
        );
        let mut mixed = cross.clone();
        mixed.set_frequency(1, 0.0, 5.0e9).play(
            1,
            100.0 * NS,
            50.0 * NS,
            Envelope::Constant { amp: 5e6 },
        );

        for schedule in [&cross, &mixed] {
            let mut plan = Plan::new(&device, schedule, 4).unwrap();
            let mut previous: Vec<Complex64> = Vec::new();
            let mut repeats = 0;
            plan.walk(|step, _| {
                if same_bits(&flatten(step), &flatten(&previous)) {
                    repeats += 1;
                }
                previous = step.to_vec();
            });
            assert!(repeats > 500, "{repeats} repeated steps");

            let initial = vec![Complex64::new(0.6, 0.0), Complex64::new(0.0, 0.8)]
                .into_iter()
                .chain(std::iter::repeat(ZERO))
                .take(plan.dimension())
                .collect::<Vec<_>>();
            let cached = (plan.propagator(), plan.populations(&initial));
            plan.reuse = false;
            let fresh = (plan.propagator(), plan.populations(&initial));
            assert!(same_bits(&flatten(&cached.0), &flatten(&fresh.0)));
            assert_eq!(cached.1.len(), fresh.1.len());
            for (a, b) in cached.1.iter().zip(&fresh.1) {
                assert!(same_bits(a, b));
            }
        }
    }

    #[test]
    fn site_dissipator_matches_three_level_closed_form() {
        let (t1, t2, dt) = (40e-6_f64, 30e-6_f64, 1e-6_f64);
        let gamma1 = 1.0 / t1;
        let gamma_phi = 1.0 / t2 - 0.5 / t1;
        let p = -(-gamma1 * dt).exp_m1();
        let q = (-gamma1 * dt).exp();
        let dissipator = SiteDissipator::new(3, 1, t1, t2, dt);

        // Starting from |2><2|: populations follow Binomial(2, p).
        let mut rho = vec![ZERO; 9];
        rho[2 * 3 + 2] = ONE;
        dissipator.apply(&mut rho, 3);
        assert!((rho[2 * 3 + 2].re - q * q).abs() < 1e-14);
        assert!((rho[3 + 1].re - 2.0 * q * p).abs() < 1e-14);
        assert!((rho[0].re - p * p).abs() < 1e-14);

        // Starting from |0><2|: off-diagonal decays as exp(-(gamma1 + 4 gamma_phi) dt).
        let mut coh = vec![ZERO; 9];
        coh[2 * 3] = ONE;
        dissipator.apply(&mut coh, 3);
        let expected = (-(gamma1 + 4.0 * gamma_phi) * dt).exp();
        assert!((coh[2 * 3].re - expected).abs() < 1e-14);
    }

    #[test]
    fn driven_x_gate_raw_choi_matrix_is_positive_semidefinite() {
        let device = Device::new([transmon(5.0e9)]).relaxation(0, 20e-6, 15e-6);
        let duration = 20.0 * NS;
        let mut schedule = Schedule::new(NS);
        schedule.play(
            0,
            0.0,
            duration,
            Envelope::Constant {
                amp: 0.5 / duration,
            },
        );
        let plan = Plan::new(&device, &schedule, 8).unwrap();
        let open = plan.channel();
        let (values, _) = hermitian_eigen(&open.choi, 4);
        assert!(
            values[0] >= -1e-12,
            "raw Choi matrix has negative eigenvalue {:e}",
            values[0]
        );
        let trace: f64 = values.iter().sum();
        assert!(trace > 1.9 && trace <= 2.0 + 1e-12, "trace {trace}");
    }

    #[test]
    fn chebyshev_coeffs_reconstruct_complex_exponential_across_radii() {
        for &r in &[0.0, 1e-4, 0.5, 5.0, 25.0, 120.0] {
            let coeffs = chebyshev_coeffs(r);
            for &x in &[-1.0, -0.7, 0.0, 0.35, 1.0] {
                let mut t_prev = 1.0;
                let mut t_curr = x;
                let mut sum = coeffs[0] * t_prev;
                if coeffs.len() > 1 {
                    sum += coeffs[1] * t_curr;
                    for &c in &coeffs[2..] {
                        let t_next = 2.0 * x * t_curr - t_prev;
                        sum += c * t_next;
                        t_prev = t_curr;
                        t_curr = t_next;
                    }
                }
                let exact = Complex64::from_polar(1.0, -r * x);
                let err = (sum - exact).norm();
                assert!(err < 1e-13, "r={r} x={x}: err={err:e}");
            }
        }
    }
}
