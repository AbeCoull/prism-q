//! A compiled propagator or Lindblad channel, its computational block and what the gate
//! level takes from it.

use std::sync::OnceLock;

use num_complex::Complex64;

use super::integrate::{ClosedSubspace, OpenEvolution, Plan, multiply};
use super::{Device, PulseError, Schedule};
use crate::gates::spectral::{hermitian_eigen, spectral_map};
use crate::{Gate, NoiseChannel};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Smallest singular value of the computational block that still has a nearest unitary
/// worth reporting.
const MIN_SINGULAR_VALUE: f64 = 1e-6;

/// Eigenvalues of the computational Choi matrix at or below this floor are dropped as
/// numerical rounding noise when extracting the minimal Kraus set.
const KRAUS_EIGENVALUE_TOL: f64 = 1e-13;

/// The result of [`compile`](super::compile).
///
/// Every matrix is row major. [`CompiledGate::propagator`] is in the device basis of
/// [`Device`]; [`CompiledGate::subspace`] and [`CompiledGate::unitary`] use the
/// [`Gate::unitary`] packing, site 0 the most significant bit, so they apply with targets
/// `[q0, q1, ...]` naming the qubits that stand for sites 0, 1 and so on.
///
/// # Panics
///
/// [`CompiledGate::average_fidelity`], [`CompiledGate::error_after`] and
/// [`CompiledGate::pauli_rates`] panic when the ideal gate's width differs from the number
/// of sites, or on a three-qubit gate other than [`Gate::Unitary`] and [`Gate::Mcu`];
/// [`CompiledGate::error_after`] and [`CompiledGate::pauli_rates`] also panic on a
/// three-site device. [`CompiledGate::leakage_from`] panics unless `levels` names one
/// level per site, each below that site's truncation.
#[derive(Debug, Clone, PartialEq)]
struct LazyPropagator {
    device: Device,
    schedule: Schedule,
    substeps: usize,
}

#[derive(Debug)]
pub struct CompiledGate {
    sites: usize,
    levels: Vec<usize>,
    propagator: OnceLock<Vec<Complex64>>,
    lazy_propagator: Option<Box<LazyPropagator>>,
    subspace: Vec<Complex64>,
    unitary: Vec<Complex64>,
    leakage: Vec<[f64; 2]>,
    choi: Option<Vec<Complex64>>,
    kraus: Option<Vec<Vec<Complex64>>>,
    basis_leakage: Option<Vec<f64>>,
    comp_leakage: Option<Vec<f64>>,
}

impl Clone for CompiledGate {
    fn clone(&self) -> Self {
        let propagator = OnceLock::new();
        if let Some(p) = self.propagator.get() {
            let _ = propagator.set(p.clone());
        }
        Self {
            sites: self.sites,
            levels: self.levels.clone(),
            propagator,
            lazy_propagator: self.lazy_propagator.clone(),
            subspace: self.subspace.clone(),
            unitary: self.unitary.clone(),
            leakage: self.leakage.clone(),
            choi: self.choi.clone(),
            kraus: self.kraus.clone(),
            basis_leakage: self.basis_leakage.clone(),
            comp_leakage: self.comp_leakage.clone(),
        }
    }
}

impl PartialEq for CompiledGate {
    fn eq(&self, other: &Self) -> bool {
        if self.sites != other.sites
            || self.levels != other.levels
            || self.subspace != other.subspace
            || self.unitary != other.unitary
            || self.leakage != other.leakage
            || self.choi != other.choi
            || self.kraus != other.kraus
            || self.basis_leakage != other.basis_leakage
            || self.comp_leakage != other.comp_leakage
        {
            return false;
        }
        if self.lazy_propagator.is_some() && self.lazy_propagator == other.lazy_propagator {
            return true;
        }
        self.propagator() == other.propagator()
    }
}

impl CompiledGate {
    pub(super) fn new(device: &Device, propagator: Vec<Complex64>) -> Result<Self, PulseError> {
        let levels: Vec<usize> = device.sites().iter().map(|site| site.levels).collect();
        let sites = levels.len();
        let dim = propagator.len().isqrt();
        let strides = device.strides();
        let width = 1usize << sites;
        let block = computational_block(device, &propagator);
        let unitary = nearest_unitary(&block, width)?;

        let leakage = (0..sites)
            .map(|site| {
                [0, 1].map(|level| {
                    let column = level * strides[site];
                    (0..dim)
                        .filter(|&row| (row / strides[site]) % levels[site] >= 2)
                        .map(|row| propagator[column * dim + row].norm_sqr())
                        .sum()
                })
            })
            .collect();

        let cell = OnceLock::new();
        let _ = cell.set(to_row_major(&propagator, dim));

        Ok(CompiledGate {
            sites,
            levels,
            propagator: cell,
            lazy_propagator: None,
            subspace: to_row_major(&block, width),
            unitary: to_row_major(&unitary, width),
            leakage,
            choi: None,
            kraus: None,
            basis_leakage: None,
            comp_leakage: None,
        })
    }

    pub(super) fn from_closed_subspace(
        device: &Device,
        schedule: &Schedule,
        substeps: usize,
        closed: ClosedSubspace,
    ) -> Result<Self, PulseError> {
        let levels: Vec<usize> = device.sites().iter().map(|site| site.levels).collect();
        let sites = levels.len();
        let width = 1usize << sites;
        let unitary = nearest_unitary(&closed.subspace, width)?;

        Ok(CompiledGate {
            sites,
            levels,
            propagator: OnceLock::new(),
            lazy_propagator: Some(Box::new(LazyPropagator {
                device: device.clone(),
                schedule: schedule.clone(),
                substeps,
            })),
            subspace: to_row_major(&closed.subspace, width),
            unitary: to_row_major(&unitary, width),
            leakage: closed.leakage,
            choi: None,
            kraus: None,
            basis_leakage: None,
            comp_leakage: Some(closed.comp_leakage),
        })
    }

    pub(super) fn with_channel(
        device: &Device,
        schedule: &Schedule,
        substeps: usize,
        open: OpenEvolution,
    ) -> Result<Self, PulseError> {
        let levels: Vec<usize> = device.sites().iter().map(|site| site.levels).collect();
        let sites = levels.len();
        let dim = open.propagator.len().isqrt();
        let width = 1usize << sites;
        let block = computational_block(device, &open.propagator);
        let unitary = nearest_unitary(&block, width)?;
        let kraus = if sites <= 2 {
            Some(kraus_from_choi(&open.choi, width)?)
        } else {
            None
        };

        let cell = OnceLock::new();
        let _ = cell.set(to_row_major(&open.propagator, dim));
        let lazy_propagator = if open.basis_leakage.is_none() {
            Some(Box::new(LazyPropagator {
                device: device.clone(),
                schedule: schedule.clone(),
                substeps,
            }))
        } else {
            None
        };

        Ok(CompiledGate {
            sites,
            levels,
            propagator: cell,
            lazy_propagator,
            subspace: to_row_major(&block, width),
            unitary: to_row_major(&unitary, width),
            leakage: open.leakage,
            choi: Some(open.choi),
            kraus,
            basis_leakage: open.basis_leakage,
            comp_leakage: Some(open.comp_leakage),
        })
    }

    /// The full propagator over the device basis.
    pub fn propagator(&self) -> &[Complex64] {
        self.propagator.get_or_init(|| {
            let lazy = self
                .lazy_propagator
                .as_ref()
                .expect("eager propagator is already populated when no lazy plan is stored");
            let plan = Plan::new(&lazy.device, &lazy.schedule, lazy.substeps)
                .expect("device and schedule were validated during compile");
            let col_major = plan.propagator();
            to_row_major(&col_major, plan.dimension())
        })
    }

    /// The propagator restricted to states with every site in `|0>` or `|1>`; not unitary
    /// when anything leaks.
    pub fn subspace(&self) -> &[Complex64] {
        &self.subspace
    }

    /// The unitary nearest [`CompiledGate::subspace`] by polar decomposition, ready for
    /// [`Gate::unitary`] or [`Circuit::add_unitary`](crate::Circuit::add_unitary).
    pub fn unitary(&self) -> Vec<Complex64> {
        self.unitary.clone()
    }

    /// Per site, the probability that the site itself leaves `{|0>, |1>}` from `|0>` and
    /// from `|1>`, with every other site starting in `|0>`. Leakage that needs an excited
    /// neighbour, such as `|11>` to `|02>`, does not show here; see
    /// [`CompiledGate::leakage_from`].
    pub fn leakage(&self) -> &[[f64; 2]] {
        &self.leakage
    }

    /// Total probability of ending outside the computational subspace, from the device
    /// basis state with site `j` at level `levels[j]`.
    ///
    /// From a state with some site at `|2>` or above, one minus this is the probability of
    /// returning to the computational subspace.
    pub fn leakage_from(&self, levels: &[usize]) -> f64 {
        assert_eq!(
            levels.len(),
            self.sites,
            "{} levels for a device of {} sites",
            levels.len(),
            self.sites
        );
        let mut column = 0;
        let mut stride = 1;
        for (site, (&level, &truncation)) in levels.iter().zip(&self.levels).enumerate() {
            assert!(
                level < truncation,
                "site {site} keeps {truncation} levels, asked for level {level}"
            );
            column += level * stride;
            stride *= truncation;
        }
        let dim = stride;
        if let Some(basis_leakage) = &self.basis_leakage {
            return basis_leakage[column];
        }
        if let Some(comp_leakage) = &self.comp_leakage
            && levels.iter().all(|&level| level < 2)
        {
            let packed = levels.iter().fold(0usize, |acc, &level| (acc << 1) | level);
            return comp_leakage[packed];
        }
        if self.choi.is_some()
            && let Some(lazy) = &self.lazy_propagator
        {
            let plan = Plan::new(&lazy.device, &lazy.schedule, lazy.substeps)
                .expect("device and schedule were validated during compile");
            return plan.open_state_leakage(column);
        }
        let propagator = self.propagator();
        (0..dim)
            .filter(|&row| {
                let mut rest = row;
                self.levels.iter().any(|&truncation| {
                    let level = rest % truncation;
                    rest /= truncation;
                    level >= 2
                })
            })
            .map(|row| propagator[row * dim + column].norm_sqr())
            .sum()
    }

    /// Average gate fidelity against `ideal`, counting leakage out of the computational
    /// subspace and any configured relaxation as error.
    pub fn average_fidelity(&self, ideal: &Gate) -> f64 {
        let target = ideal_matrix(ideal, self.sites);
        let width = 1usize << self.sites;
        let d = width as f64;
        if let Some(choi) = &self.choi {
            let n = width * width;
            let mut u = vec![ZERO; n];
            for col in 0..width {
                for row in 0..width {
                    u[col * width + row] = target[row * width + col];
                }
            }
            let retained: f64 = (0..n).map(|a| choi[a * n + a].re).sum();
            let overlap: f64 = (0..n)
                .map(|b| {
                    let inner: Complex64 = (0..n).map(|a| u[a].conj() * choi[b * n + a]).sum();
                    (u[b] * inner).re
                })
                .sum();
            return (retained + overlap) / (d * (d + 1.0));
        }
        let overlap: Complex64 = (0..width * width)
            .map(|index| target[index].conj() * self.subspace[index])
            .sum();
        let retained: f64 = self.subspace.iter().map(Complex64::norm_sqr).sum();
        (retained + overlap.norm_sqr()) / (d * (d + 1.0))
    }

    /// The trace-preserving residual channel to attach after `ideal`.
    ///
    /// Without relaxation this is the single coherent operator `unitary * ideal^dagger`.
    /// With relaxation it is the minimal Kraus set extracted from the computational Choi
    /// matrix and composed with `ideal^dagger`.
    pub fn error_after(&self, ideal: &Gate) -> NoiseChannel {
        assert!(
            self.sites <= 2,
            "error_after needs one or two sites; no channel carries a three-qubit Kraus set"
        );
        let residuals = self.residual_kraus(ideal);
        if self.sites == 1 {
            NoiseChannel::Custom {
                kraus: residuals
                    .into_iter()
                    .map(|k| [[k[0], k[1]], [k[2], k[3]]])
                    .collect(),
            }
        } else {
            NoiseChannel::Kraus2q {
                kraus: residuals
                    .into_iter()
                    .map(|k| std::array::from_fn(|row| std::array::from_fn(|col| k[row * 4 + col])))
                    .collect(),
            }
        }
    }

    /// Non-identity Pauli twirl error rates of [`CompiledGate::error_after`] against
    /// `ideal`.
    ///
    /// Returns `[px, py, pz]` for one site, or 15 rates in
    /// [`QecNoise::PauliChannel2`](crate::QecNoise::PauliChannel2) order (`IX, IY, IZ, XI,
    /// XX, XY, XZ, YI, YX, YY, YZ, ZI, ZX, ZY, ZZ`) for two sites.
    pub fn pauli_rates(&self, ideal: &Gate) -> Vec<f64> {
        assert!(
            self.sites <= 2,
            "pauli_rates needs one or two sites; got {} sites",
            self.sites
        );
        let residuals = self.residual_kraus(ideal);
        if self.sites == 1 {
            (1..4)
                .map(|p| {
                    let sum: f64 = residuals
                        .iter()
                        .map(|k| trace_pauli_1q(p, k).norm_sqr())
                        .sum();
                    sum * 0.25
                })
                .collect()
        } else {
            (1..16)
                .map(|sample| {
                    let p0 = sample / 4;
                    let p1 = sample % 4;
                    let sum: f64 = residuals
                        .iter()
                        .map(|k| trace_pauli_2q(p0, p1, k).norm_sqr())
                        .sum();
                    sum / 16.0
                })
                .collect()
        }
    }

    fn residual_kraus(&self, ideal: &Gate) -> Vec<Vec<Complex64>> {
        let target = ideal_matrix(ideal, self.sites);
        let width = 1usize << self.sites;
        let compose = |op: &[Complex64]| -> Vec<Complex64> {
            let mut out = vec![ZERO; width * width];
            for row in 0..width {
                for column in 0..width {
                    out[row * width + column] = (0..width)
                        .map(|k| op[row * width + k] * target[column * width + k].conj())
                        .sum();
                }
            }
            out
        };
        match &self.kraus {
            Some(kraus) => kraus.iter().map(|op| compose(op)).collect(),
            None => vec![compose(&self.unitary)],
        }
    }
}

fn computational_block(device: &Device, propagator: &[Complex64]) -> Vec<Complex64> {
    let dim = propagator.len().isqrt();
    let indices = device.computational_indices();
    let width = indices.len();
    let mut block = vec![ZERO; width * width];
    for column in 0..width {
        for row in 0..width {
            block[column * width + row] = propagator[indices[column] * dim + indices[row]];
        }
    }
    block
}

/// Extract trace-preserving row-major Kraus operators from a column-major computational
/// Choi matrix by eigendecomposition, clipping rounding eigenvalues and applying polar
/// renormalization `(sum_k K_k^dagger K_k)^(-1/2)` to absorb leakage.
fn kraus_from_choi(choi: &[Complex64], width: usize) -> Result<Vec<Vec<Complex64>>, PulseError> {
    let n = width * width;
    let (values, vectors) = hermitian_eigen(choi, n);
    let mut raw_kraus = Vec::new();
    for k in (0..n).rev() {
        let value = values[k];
        if value <= KRAUS_EIGENVALUE_TOL {
            continue;
        }
        let scale = value.sqrt();
        let vec_slice = &vectors[k * n..k * n + n];
        raw_kraus.push(
            vec_slice
                .iter()
                .map(|&entry| entry * scale)
                .collect::<Vec<_>>(),
        );
    }
    if raw_kraus.is_empty() {
        return Err(PulseError::Leaked(0.0));
    }

    let mut gram = vec![ZERO; width * width];
    for op in &raw_kraus {
        let prod = multiply(&adjoint(op, width), op, width);
        for (g, p) in gram.iter_mut().zip(&prod) {
            *g += p;
        }
    }
    for col in 0..width {
        for row in col..width {
            let avg = (gram[col * width + row] + gram[row * width + col].conj()) * 0.5;
            gram[col * width + row] = avg;
            gram[row * width + col] = avg.conj();
        }
    }

    let (s_vals, s_vecs) = hermitian_eigen(&gram, width);
    let smallest = s_vals[0].max(0.0).sqrt();
    if smallest < MIN_SINGULAR_VALUE {
        return Err(PulseError::Leaked(smallest));
    }
    let inverse_root = spectral_map(&s_vals, &s_vecs, width, |value| {
        Complex64::new(1.0 / value.sqrt(), 0.0)
    });
    Ok(raw_kraus
        .iter()
        .map(|op| to_row_major(&multiply(op, &inverse_root, width), width))
        .collect())
}

fn pauli_entry(pauli: usize, row: usize) -> (usize, Complex64) {
    match pauli {
        0 => (row, Complex64::new(1.0, 0.0)),
        1 => (row ^ 1, Complex64::new(1.0, 0.0)),
        2 => (
            row ^ 1,
            if row == 0 {
                Complex64::new(0.0, -1.0)
            } else {
                Complex64::new(0.0, 1.0)
            },
        ),
        _ => (
            row,
            if row == 0 {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(-1.0, 0.0)
            },
        ),
    }
}

fn trace_pauli_1q(pauli: usize, matrix: &[Complex64]) -> Complex64 {
    let mut sum = ZERO;
    for row in 0..2 {
        let (col, val) = pauli_entry(pauli, row);
        sum += val * matrix[col * 2 + row];
    }
    sum
}

fn trace_pauli_2q(p0: usize, p1: usize, matrix: &[Complex64]) -> Complex64 {
    let mut sum = ZERO;
    for r0 in 0..2 {
        let (c0, v0) = pauli_entry(p0, r0);
        for r1 in 0..2 {
            let (c1, v1) = pauli_entry(p1, r1);
            let u = (r0 << 1) | r1;
            let v = (c0 << 1) | c1;
            sum += v0 * v1 * matrix[v * 4 + u];
        }
    }
    sum
}

/// `ideal` as a row-major matrix in the [`Gate::unitary`] packing.
fn ideal_matrix(ideal: &Gate, sites: usize) -> Vec<Complex64> {
    assert_eq!(
        ideal.num_qubits(),
        sites,
        "the ideal gate acts on {} qubits, the device has {sites} sites",
        ideal.num_qubits()
    );
    match sites {
        1 => ideal.matrix_2x2().concat(),
        2 => ideal.matrix_4x4().concat(),
        _ => match ideal {
            Gate::Unitary(data) => data.matrix().to_vec(),
            Gate::Mcu(data) => {
                let width = 1usize << sites;
                let mut out = vec![ZERO; width * width];
                for index in 0..width - 2 {
                    out[index * width + index] = Complex64::new(1.0, 0.0);
                }
                for (row, entries) in data.mat().iter().enumerate() {
                    for (column, &entry) in entries.iter().enumerate() {
                        out[(width - 2 + row) * width + width - 2 + column] = entry;
                    }
                }
                out
            }
            other => panic!(
                "a three-site ideal gate must be Unitary or Mcu, got `{}`",
                other.name()
            ),
        },
    }
}

/// `block (block^dagger block)^(-1/2)`, column major.
fn nearest_unitary(block: &[Complex64], width: usize) -> Result<Vec<Complex64>, PulseError> {
    let gram = multiply(&adjoint(block, width), block, width);
    let (values, vectors) = hermitian_eigen(&gram, width);
    let smallest = values[0].max(0.0).sqrt();
    if smallest < MIN_SINGULAR_VALUE {
        return Err(PulseError::Leaked(smallest));
    }
    let inverse_root = spectral_map(&values, &vectors, width, |value| {
        Complex64::new(1.0 / value.sqrt(), 0.0)
    });
    Ok(multiply(block, &inverse_root, width))
}

fn to_row_major(matrix: &[Complex64], dim: usize) -> Vec<Complex64> {
    (0..dim * dim)
        .map(|index| matrix[(index % dim) * dim + index / dim])
        .collect()
}

fn adjoint(matrix: &[Complex64], dim: usize) -> Vec<Complex64> {
    (0..dim * dim)
        .map(|index| matrix[(index % dim) * dim + index / dim].conj())
        .collect()
}
