//! Matrix Product Operator (MPO) mixed-state simulation backend.
//!
//! Represents an `n`-qubit density operator in the orthonormal Pauli basis
//! `{I, X, Y, Z} / sqrt(2)` as a chain of real rank-3 site tensors `W[k]` of shape
//! `(bond_left, 4, bond_right)`. Every Hermitian density matrix has real coordinates in
//! this basis, so unitary gates and CPTP noise channels act through real 4x4 and 16x16
//! Pauli transfer matrices with real `f64` GEMM, QR, and SVD kernels.
//!
//! # Memory layout
//!
//! - Each site tensor: contiguous `Vec<f64>` of length `bond_left * 4 * bond_right`.
//! - Element `W[alpha, p, beta]` sits at `alpha * (4 * bond_right) + p * bond_right + beta`,
//!   with `p in 0..4` indexing `(I, X, Y, Z) / sqrt(2)`.
//! - Operator bond dimension is capped at `max_bond_dim` with relative SVD truncation
//!   threshold `svd_epsilon` (default `1e-12`).
//!
//! # Gate support
//!
//! All single-qubit and two-qubit unitary gates, `Reset` (as the exact reset-to-zero
//! channel), and memoryless 1-qubit and 2-qubit noise channels (`Pauli`, `Depolarizing`,
//! `PhaseDamping`, `AmplitudeDamping`, `ThermalRelaxation`, `Custom`,
//! `TwoQubitDepolarizing`, `Kraus2q`). Non-adjacent two-qubit gates and channels route
//! via virtual SWAP chains. Dense 3+ qubit `Gate::Unitary` and 4+ qubit `Gate::Mcu`
//! decline with `BackendUnsupported`.
//!
//! # When to prefer this backend
//!
//! - Noisy 1D or weakly entangled circuits past the dense `DensityMatrix` qubit ceiling
//!   (14 to 100+ qubits) where dissipation bounds the operator-Schmidt rank.
//! - Mixed-state expectation values, marginals, reduced density matrices, purity, and
//!   conditional Born sampling at widths where `4^n` storage does not fit.
//!
//! # When NOT to use this backend
//!
//! - Small noisy circuits (under 12 qubits) where `DensityMatrix` is exact and faster.
//! - Deep, low-noise 2D or all-to-all circuits whose operator-Schmidt rank grows
//!   exponentially past `max_bond_dim`.
//! - Noise models with per-shot memory (`Leakage`, `Seepage`, `LeakageTransport`,
//!   `QuasiStatic`) or mid-circuit measurement feedback.

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(test)]
use crate::backend::Backend;
use crate::backend::NORM_CLAMP_MIN;
use crate::backend::gemm::gemm_nn_f64;
use crate::backend::tensor_linalg::{
    ChainSite, SvdWorkspace, ThinQr, fill_isometry_left, svd_with_workspace, truncated_svd_rank,
};
use crate::limits::ResolvedLimits;

mod backend_impl;
mod daoe;
mod ops;
pub(crate) mod ptm;
mod sweep;

pub use daoe::{DaoeAutocorrelatorReport, DaoeOptions};

type RealThinQr = ThinQr<f64>;
type RealSvdWorkspace = SvdWorkspace<f64>;

const DEFAULT_SVD_EPSILON: f64 = 1e-12;
const EXACT_DISCARD_BOUND: f64 = DEFAULT_SVD_EPSILON * DEFAULT_SVD_EPSILON;
#[cfg(feature = "parallel")]
const MIN_SHOTS_FOR_PAR: usize = 32;

#[inline]
fn with_narrow_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    #[cfg(feature = "parallel")]
    {
        crate::backend::hybrid::on_narrow_pool(true, f)
    }
    #[cfg(not(feature = "parallel"))]
    {
        f()
    }
}

type MpoSite = ChainSite<f64>;

impl MpoSite {
    fn new_zero_state() -> Self {
        Self {
            bond_left: 1,
            bond_right: 1,
            data: vec![FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2],
        }
    }
}

/// Matrix Product Operator mixed-state backend with bounded operator bond dimension.
pub struct MpoBackend {
    num_qubits: usize,
    max_bond_dim: usize,
    svd_epsilon: f64,
    sites: Vec<MpoSite>,
    logical_to_site: Vec<usize>,
    site_to_logical: Vec<usize>,
    fresh_zero: bool,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    truncation_discarded: f64,
    center_range: Option<(usize, usize)>,
    bond_high_water: usize,
    workspace_cap: u128,
    limits: ResolvedLimits,
    scratch_theta: Vec<f64>,
    scratch_mat: Vec<f64>,
    scratch_absorb: Vec<f64>,
    qr: RealThinQr,
    svd: RealSvdWorkspace,
    #[cfg(test)]
    svd_count: usize,
    #[cfg(test)]
    center_steps: usize,
}

impl Clone for MpoBackend {
    fn clone(&self) -> Self {
        Self {
            num_qubits: self.num_qubits,
            max_bond_dim: self.max_bond_dim,
            svd_epsilon: self.svd_epsilon,
            sites: self.sites.clone(),
            logical_to_site: self.logical_to_site.clone(),
            site_to_logical: self.site_to_logical.clone(),
            fresh_zero: self.fresh_zero,
            classical_bits: self.classical_bits.clone(),
            rng: self.rng.clone(),
            truncation_discarded: self.truncation_discarded,
            center_range: self.center_range,
            bond_high_water: self.bond_high_water,
            workspace_cap: self.workspace_cap,
            limits: self.limits,
            scratch_theta: Vec::new(),
            scratch_mat: Vec::new(),
            scratch_absorb: Vec::new(),
            qr: RealThinQr::default(),
            svd: RealSvdWorkspace::default(),
            #[cfg(test)]
            svd_count: self.svd_count,
            #[cfg(test)]
            center_steps: self.center_steps,
        }
    }
}

impl MpoBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64, max_bond_dim: usize) -> Self {
        Self::with_limits(seed, max_bond_dim, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, max_bond_dim: usize, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            max_bond_dim,
            svd_epsilon: DEFAULT_SVD_EPSILON,
            sites: Vec::new(),
            logical_to_site: Vec::new(),
            site_to_logical: Vec::new(),
            fresh_zero: false,
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            truncation_discarded: 0.0,
            center_range: None,
            bond_high_water: 1,
            workspace_cap: limits.mps_workspace_elements(),
            limits: *limits,
            scratch_theta: Vec::new(),
            scratch_mat: Vec::new(),
            scratch_absorb: Vec::new(),
            qr: RealThinQr::default(),
            svd: RealSvdWorkspace::default(),
            #[cfg(test)]
            svd_count: 0,
            #[cfg(test)]
            center_steps: 0,
        }
    }

    /// Set the relative singular-value truncation threshold in `[0, 1)`.
    ///
    /// # Panics
    /// Panics unless `0 <= epsilon < 1`.
    pub fn set_svd_epsilon(&mut self, epsilon: f64) {
        assert!(
            (0.0..1.0).contains(&epsilon),
            "svd epsilon must lie in [0, 1)"
        );
        self.svd_epsilon = epsilon;
    }

    /// Cumulative relative squared Hilbert-Schmidt weight discarded by SVD truncation.
    pub fn truncation_discarded(&self) -> f64 {
        self.truncation_discarded
    }

    /// Largest internal operator bond dimension currently held in the chain.
    pub fn current_max_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.bond_right).max().unwrap_or(1)
    }

    /// Trace `Tr(rho)` of the density operator (`1.0` when untruncated).
    pub fn trace(&self) -> f64 {
        self.contract_pauli_chain(|_| 0)
    }

    fn contract_pauli_chain(&self, pauli_at: impl Fn(usize) -> usize) -> f64 {
        if self.num_qubits == 0 {
            return 1.0;
        }
        let mut vec = vec![1.0f64];
        let mut next = Vec::new();
        for (k, site) in self.sites.iter().enumerate() {
            let bl = site.bond_left;
            let br = site.bond_right;
            let p = pauli_at(k);
            next.clear();
            next.resize(br, 0.0);
            for (alpha, &v) in vec.iter().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br) + p * br..alpha * (4 * br) + (p + 1) * br];
                let scaled = v * SQRT_2;
                for (dst, &w) in next.iter_mut().zip(row) {
                    *dst += scaled * w;
                }
            }
            std::mem::swap(&mut vec, &mut next);
        }
        vec[0]
    }

    /// Purity `Tr(rho^2) = ||rho||_F^2`, equal to `1.0` for a pure state and `1 / 2^n` for
    /// the maximally mixed state.
    pub fn purity(&self) -> f64 {
        if self.num_qubits == 0 {
            return 1.0;
        }
        let tr = self.trace();
        let raw = match self.center_range {
            Some((c, hi)) if c == hi => self.sites[c].data.iter().map(|x| x * x).sum::<f64>(),
            range => {
                let (lo, hi) = range.unwrap_or((0, self.num_qubits - 1));
                let bl0 = self.sites[lo].bond_left;
                let mut env = vec![0.0f64; bl0 * bl0];
                for a in 0..bl0 {
                    env[a * bl0 + a] = 1.0;
                }
                let mut half = Vec::new();
                let mut next = Vec::new();
                for site in &self.sites[lo..=hi] {
                    let bl = site.bond_left;
                    let br = site.bond_right;
                    half.resize(bl * 4 * br, 0.0);
                    gemm_nn_f64(&mut half, &env, &site.data, bl, bl, 4 * br);
                    next.resize(br * br, 0.0);
                    next.fill(0.0);
                    for a2 in 0..bl {
                        for p in 0..4 {
                            let h_row = &half[a2 * (4 * br) + p * br..a2 * (4 * br) + (p + 1) * br];
                            let w_row =
                                &site.data[a2 * (4 * br) + p * br..a2 * (4 * br) + (p + 1) * br];
                            for b1 in 0..br {
                                let h = h_row[b1];
                                let out_row = &mut next[b1 * br..(b1 + 1) * br];
                                for (dst, &w) in out_row.iter_mut().zip(w_row) {
                                    *dst += h * w;
                                }
                            }
                        }
                    }
                    std::mem::swap(&mut env, &mut next);
                }
                let br_last = self.sites[hi].bond_right;
                (0..br_last).map(|b| env[b * br_last + b]).sum::<f64>()
            }
        };
        if tr.abs() > NORM_CLAMP_MIN {
            raw / (tr * tr)
        } else {
            0.0
        }
    }
}

use ops::*;

#[cfg(test)]
mod tests;
