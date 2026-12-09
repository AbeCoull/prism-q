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

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::gemm::{gemm_nn_f64, gemm_nt_f64};
use crate::backend::mps::{WeightSide, scratch_slice, truncated_svd_rank};
use crate::backend::{
    Backend, BasisSamples, NORM_CLAMP_MIN, dense_probability_len, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::circuit::{Circuit, Instruction, pauli_rotation_lowering};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, adjoint_2x2, cu_matrix_4x4};
use crate::limits::ResolvedLimits;
use crate::metadata::{BondReport, Exactness, ResolvedBackend};
use crate::pauli::{PauliAxis, PauliTerm};

mod daoe;
mod linalg;
mod ptm;

pub use daoe::{DaoeAutocorrelatorReport, DaoeOptions};

use linalg::{RealSvdWorkspace, RealThinQr, svd_real_into};
#[cfg(feature = "parallel")]
use linalg::{
    absorb_lower_left_f64, absorb_upper_right_f64, try_full_rank_no_svd_real,
    try_gram_evd_factor_real, write_gram_evd_sites_real,
};
use ptm::{
    ChannelPtm, PAULI_1Q, RESET_PTM_1Q, channel_ptm, permute_ptm_2q_qubits, ptm_1q_from_unitary,
    ptm_2q_from_unitary, swap_ptm_2q_gate,
};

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

#[derive(Clone)]
struct MpoSite {
    bond_left: usize,
    bond_right: usize,
    data: Vec<f64>,
}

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
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    truncation_discarded: f64,
    center: Option<usize>,
    bond_high_water: usize,
    workspace_cap: u128,
    limits: ResolvedLimits,
    scratch_theta: Vec<f64>,
    scratch_mat: Vec<f64>,
    scratch_absorb: Vec<f64>,
    qr: RealThinQr,
    svd: RealSvdWorkspace,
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
            classical_bits: self.classical_bits.clone(),
            rng: self.rng.clone(),
            truncation_discarded: self.truncation_discarded,
            center: self.center,
            bond_high_water: self.bond_high_water,
            workspace_cap: self.workspace_cap,
            limits: self.limits,
            scratch_theta: Vec::new(),
            scratch_mat: Vec::new(),
            scratch_absorb: Vec::new(),
            qr: RealThinQr::default(),
            svd: RealSvdWorkspace::default(),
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
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            truncation_discarded: 0.0,
            center: None,
            bond_high_water: 1,
            workspace_cap: limits.mps_workspace_elements(),
            limits: *limits,
            scratch_theta: Vec::new(),
            scratch_mat: Vec::new(),
            scratch_absorb: Vec::new(),
            qr: RealThinQr::default(),
            svd: RealSvdWorkspace::default(),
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
        let raw = if let Some(c) = self.center {
            self.sites[c].data.iter().map(|x| x * x).sum::<f64>()
        } else {
            // Contract E[b1, b2] = sum_{a1, a2, p} E[a1, a2] W[a1, p, b1] W[a2, p, b2].
            let mut env = vec![1.0f64];
            let mut half = Vec::new();
            let mut next = Vec::new();
            for site in &self.sites {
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
            env[0]
        };
        if tr.abs() > NORM_CLAMP_MIN {
            raw / (tr * tr)
        } else {
            0.0
        }
    }

    /// Apply a memoryless 1-qubit or 2-qubit [`NoiseChannel`] to `qubits`.
    pub fn apply_noise_channel(&mut self, channel: &NoiseChannel, qubits: &[usize]) -> Result<()> {
        match channel_ptm(channel)? {
            ChannelPtm::OneQ(ptm) => {
                let site = self.site_for_logical(qubits[0]);
                self.invalidate_center_unless(site);
                self.apply_1q_ptm(site, &ptm);
                Ok(())
            }
            ChannelPtm::TwoQ(ptm) => self.apply_2q_ptm(&ptm, qubits[0], qubits[1]),
        }
    }

    /// Evolve `circuit` with optional `noise` through this MPO chain.
    ///
    /// Measurements are not collapsed so observables, marginals, reduced density matrices,
    /// and Born samples read from the final mixed state; mid-circuit measurements and
    /// classical conditionals are rejected.
    pub fn evolve_with_noise(
        &mut self,
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
    ) -> Result<()> {
        if !circuit.has_terminal_measurements_under_reset_channel() {
            return Err(PrismError::IncompatibleBackend {
                backend: "Mpo".into(),
                reason: "MPO mixed-state evolution holds every branch at once; move measurements \
                         to the end of the circuit without classical conditionals"
                    .into(),
            });
        }
        if let Some(model) = noise {
            model.validate_for(circuit)?;
            model.ensure_memoryless("mpo")?;
        }

        self.init(circuit.num_qubits, circuit.num_classical_bits)?;
        with_narrow_pool(|| {
            if let Some(model) = noise {
                for (inst, events) in circuit.instructions.iter().zip(&model.after_gate) {
                    self.apply_circuit_instruction(inst)?;
                    for event in events {
                        self.apply_noise_event(event)?;
                    }
                }
            } else {
                for inst in &circuit.instructions {
                    self.apply_circuit_instruction(inst)?;
                }
            }
            Ok(())
        })
    }

    fn apply_measure(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        let site = self.site_for_logical(qubit);
        let (p0, p1) = self.marginals()[qubit];
        let outcome = usize::from(self.rng.random::<f64>() < p1);
        self.classical_bits[classical_bit] = outcome == 1;
        let prob = if outcome == 0 { p0 } else { p1 };
        if prob <= NORM_CLAMP_MIN {
            return Err(PrismError::InvalidParameter {
                message: "MPO measurement encountered zero branch weight".into(),
            });
        }
        let inv = 0.5 / prob;
        let sign = if outcome == 0 { 1.0 } else { -1.0 };
        let mut proj = [[0.0; 4]; 4];
        proj[0][0] = inv;
        proj[0][3] = sign * inv;
        proj[3][0] = sign * inv;
        proj[3][3] = inv;
        self.invalidate_center_unless(site);
        self.apply_1q_ptm(site, &proj);
        Ok(())
    }

    fn apply_circuit_instruction(&mut self, inst: &Instruction) -> Result<()> {
        match inst {
            Instruction::Measure { .. } | Instruction::Barrier { .. } => Ok(()),
            other => self.apply(other),
        }
    }

    fn apply_noise_event(&mut self, event: &NoiseEvent) -> Result<()> {
        self.apply_noise_channel(&event.channel, &event.qubits)
    }

    #[inline(always)]
    fn site_for_logical(&self, logical: usize) -> usize {
        self.logical_to_site[logical]
    }

    #[inline(always)]
    fn logical_for_site(&self, site: usize) -> usize {
        self.site_to_logical[site]
    }

    fn swap_layout_labels(&mut self, left_site: usize) {
        let right_site = left_site + 1;
        let q_left = self.site_to_logical[left_site];
        let q_right = self.site_to_logical[right_site];
        self.site_to_logical.swap(left_site, right_site);
        self.logical_to_site[q_left] = right_site;
        self.logical_to_site[q_right] = left_site;
    }

    fn invalidate_center_unless(&mut self, site: usize) {
        if self.center != Some(site) {
            self.center = None;
        }
    }

    fn apply_1q_ptm(&mut self, site: usize, r: &[[f64; 4]; 4]) {
        let t = &mut self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;
        for alpha in 0..bl {
            let base = alpha * (4 * br);
            for beta in 0..br {
                let c0 = t.data[base + beta];
                let c1 = t.data[base + br + beta];
                let c2 = t.data[base + 2 * br + beta];
                let c3 = t.data[base + 3 * br + beta];
                t.data[base + beta] = r[0][0] * c0 + r[0][1] * c1 + r[0][2] * c2 + r[0][3] * c3;
                t.data[base + br + beta] =
                    r[1][0] * c0 + r[1][1] * c1 + r[1][2] * c2 + r[1][3] * c3;
                t.data[base + 2 * br + beta] =
                    r[2][0] * c0 + r[2][1] * c1 + r[2][2] * c2 + r[2][3] * c3;
                t.data[base + 3 * br + beta] =
                    r[3][0] * c0 + r[3][1] * c1 + r[3][2] * c2 + r[3][3] * c3;
            }
        }
    }

    fn move_center(&mut self, to: usize) {
        let mut at = self.center.expect("move_center requires a recorded center");
        while at < to {
            self.shift_center_right(at);
            at += 1;
        }
        while at > to {
            self.shift_center_left(at);
            at -= 1;
        }
        self.center = Some(to);
    }

    fn establish_center(&mut self, to: usize) {
        if self.sites.is_empty() {
            return;
        }
        let last = self.sites.len() - 1;
        let (from, via) = if 2 * to <= last { (last, 0) } else { (0, last) };
        self.center = Some(from);
        self.move_center(via);
        self.move_center(to);
    }

    fn prepare_center(&mut self, left_site: usize) -> WeightSide {
        match self.center {
            Some(at) if at <= left_site => {
                self.move_center(left_site);
                WeightSide::Right
            }
            Some(_) => {
                self.move_center(left_site + 1);
                WeightSide::Left
            }
            None => {
                self.establish_center(left_site);
                WeightSide::Right
            }
        }
    }

    fn shift_center_right(&mut self, site: usize) {
        let bl = self.sites[site].bond_left;
        let bond = self.sites[site].bond_right;
        let rows = bl * 4;

        #[cfg(feature = "parallel")]
        if self
            .qr
            .try_cholesky_qr_right(&self.sites[site].data, rows, bond)
        {
            let br = self.sites[site + 1].bond_right;
            let width = 4 * br;
            self.scratch_absorb.resize(bond * width, 0.0);
            absorb_upper_right_f64(
                &mut self.scratch_absorb,
                &self.qr.r[..bond * bond],
                &self.sites[site + 1].data,
                bond,
                width,
            );
            let right = &mut self.sites[site + 1];
            right.bond_left = bond;
            std::mem::swap(&mut right.data, &mut self.scratch_absorb);

            self.sites[site].data.resize(rows * bond, 0.0);
            self.sites[site]
                .data
                .copy_from_slice(&self.qr.q[..rows * bond]);
            self.sites[site].bond_right = bond;
            return;
        }

        let data = &self.sites[site].data;
        let mat = scratch_slice(&mut self.scratch_mat, rows * bond);
        for alpha in 0..bl {
            for p in 0..4 {
                let row = alpha * 4 + p;
                let src = &data[alpha * (4 * bond) + p * bond..alpha * (4 * bond) + (p + 1) * bond];
                for (gamma, &val) in src.iter().enumerate() {
                    mat[gamma * rows + row] = val;
                }
            }
        }

        self.qr.factorize(mat, rows, bond);
        let chi = self.qr.rank;

        let br = self.sites[site + 1].bond_right;
        let width = 4 * br;
        self.scratch_absorb.resize(chi * width, 0.0);
        gemm_nn_f64(
            &mut self.scratch_absorb,
            &self.qr.r[..chi * bond],
            &self.sites[site + 1].data,
            chi,
            bond,
            width,
        );
        let right = &mut self.sites[site + 1];
        right.bond_left = chi;
        std::mem::swap(&mut right.data, &mut self.scratch_absorb);

        fill_isometry_left(&mut self.sites[site].data, &self.qr.q, rows, bl, chi);
        self.sites[site].bond_right = chi;
    }

    fn shift_center_left(&mut self, site: usize) {
        let bond = self.sites[site].bond_left;
        let br = self.sites[site].bond_right;
        let rows = 4 * br;

        #[cfg(feature = "parallel")]
        if self
            .qr
            .try_cholesky_qr_left(&self.sites[site].data, bond, rows)
        {
            let bl = self.sites[site - 1].bond_left;
            self.scratch_absorb.resize(bl * 4 * bond, 0.0);
            absorb_lower_left_f64(
                &mut self.scratch_absorb,
                &self.sites[site - 1].data,
                &self.qr.r[..bond * bond],
                bl * 4,
                bond,
            );
            let left = &mut self.sites[site - 1];
            left.bond_right = bond;
            std::mem::swap(&mut left.data, &mut self.scratch_absorb);

            let t = &mut self.sites[site];
            t.bond_left = bond;
            t.data.resize(bond * rows, 0.0);
            t.data.copy_from_slice(&self.qr.q[..bond * rows]);
            return;
        }

        let data = &self.sites[site].data;
        let mat = scratch_slice(&mut self.scratch_mat, rows * bond);
        mat.copy_from_slice(&data[..rows * bond]);

        self.qr.factorize(mat, rows, bond);
        let chi = self.qr.rank;

        let bl = self.sites[site - 1].bond_left;
        self.scratch_absorb.resize(bl * 4 * chi, 0.0);
        gemm_nt_f64(
            &mut self.scratch_absorb,
            &self.sites[site - 1].data,
            &self.qr.r[..chi * bond],
            bl * 4,
            bond,
            chi,
        );
        let left = &mut self.sites[site - 1];
        left.bond_right = chi;
        std::mem::swap(&mut left.data, &mut self.scratch_absorb);

        let t = &mut self.sites[site];
        t.bond_left = chi;
        t.data.clear();
        t.data.extend_from_slice(&self.qr.q[..rows * chi]);
    }

    fn apply_adjacent_2q_ptm(
        &mut self,
        ptm: &[[f64; 16]; 16],
        left_site: usize,
        left_is_first: bool,
    ) -> Result<()> {
        let right_site = left_site + 1;
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;

        // Contraction, reshaped SVD input, and SVD workspace in f64 elements (half complex size).
        let workspace =
            20u128 * bl as u128 * br as u128 * 4 + 4u128 * bond_mid as u128 * br as u128;
        if workspace > self.workspace_cap * 2 {
            return Err(crate::backend::workspace_allocation_error(
                "mpo",
                "two-qubit operator gate application",
                workspace / 2,
                &self.limits,
            ));
        }

        let weight = self.prepare_center(left_site);
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;

        let r = if left_is_first {
            *ptm
        } else {
            permute_ptm_2q_qubits(ptm)
        };

        let chunk_size = 16 * br;
        let theta = scratch_slice(&mut self.scratch_theta, bl * chunk_size);
        gemm_nn_f64(
            theta,
            &self.sites[left_site].data,
            &self.sites[right_site].data,
            bl * 4,
            bond_mid,
            4 * br,
        );

        // Apply 16x16 real PTM and reshape into column-major M (rows = 4*bl, cols = 4*br).
        let rows = bl * 4;
        let cols = 4 * br;
        let theta = &self.scratch_theta[..bl * chunk_size];
        let mat = scratch_slice(&mut self.scratch_mat, rows * cols);

        for alpha in 0..bl {
            let base = alpha * chunk_size;
            let r0 = alpha * 4;
            for beta in 0..br {
                let mut v = [0.0f64; 16];
                for (p, dst) in v.iter_mut().enumerate() {
                    *dst = theta[base + p * br + beta];
                }
                for p0p in 0..4 {
                    for p1p in 0..4 {
                        let row_ptm = &r[p0p * 4 + p1p];
                        let mut acc = 0.0;
                        for p in 0..16 {
                            acc += row_ptm[p] * v[p];
                        }
                        let col_idx = p1p * br + beta;
                        mat[col_idx * rows + r0 + p0p] = acc;
                    }
                }
            }
        }

        #[cfg(feature = "parallel")]
        {
            let mut left_data = std::mem::take(&mut self.sites[left_site].data);
            let mut right_data = std::mem::take(&mut self.sites[right_site].data);
            if let Some((chi_new, actual_weight)) = try_full_rank_no_svd_real(
                &mut self.svd,
                &self.scratch_mat[..rows * cols],
                (rows, cols, bond_mid),
                self.svd_epsilon,
                self.max_bond_dim,
                (&mut left_data, &mut right_data),
            ) {
                self.commit_two_site_split(
                    left_site,
                    right_site,
                    (bl, chi_new, br),
                    actual_weight,
                    (left_data, right_data),
                );
                return Ok(());
            }
            if let Some((chi_new, actual_weight)) = try_gram_evd_factor_real(
                &mut self.svd,
                &self.scratch_mat[..rows * cols],
                (rows, cols, bond_mid),
                weight,
                self.svd_epsilon,
                self.max_bond_dim,
            ) {
                self.record_truncation(chi_new);
                write_gram_evd_sites_real(
                    &self.svd,
                    &self.scratch_mat[..rows * cols],
                    rows,
                    cols,
                    chi_new,
                    actual_weight,
                    (&mut left_data, &mut right_data),
                );
                self.commit_two_site_split(
                    left_site,
                    right_site,
                    (bl, chi_new, br),
                    actual_weight,
                    (left_data, right_data),
                );
                return Ok(());
            }
            self.sites[left_site].data = left_data;
            self.sites[right_site].data = right_data;
        }

        svd_real_into(&mut self.svd, &self.scratch_mat[..rows * cols], rows, cols);
        let chi_new = truncated_svd_rank(&self.svd.result.s, self.svd_epsilon, self.max_bond_dim);
        self.record_truncation(chi_new);

        let mut left_data = std::mem::take(&mut self.sites[left_site].data);
        let mut right_data = std::mem::take(&mut self.sites[right_site].data);
        let svd = &self.svd.result;
        match weight {
            WeightSide::Right => {
                fill_isometry_left(&mut left_data, &svd.u, svd.u_rows, bl, chi_new);
                fill_scaled_vt_right(&mut right_data, svd, chi_new, br);
            }
            WeightSide::Left => {
                fill_scaled_u_left(&mut left_data, svd, bl, chi_new);
                fill_vt_right(&mut right_data, svd, chi_new, br);
            }
        }

        self.commit_two_site_split(
            left_site,
            right_site,
            (bl, chi_new, br),
            weight,
            (left_data, right_data),
        );
        Ok(())
    }

    fn commit_two_site_split(
        &mut self,
        left_site: usize,
        right_site: usize,
        (bl, chi_new, br): (usize, usize, usize),
        weight: WeightSide,
        (left_data, right_data): (Vec<f64>, Vec<f64>),
    ) {
        self.sites[left_site] = MpoSite {
            bond_left: bl,
            bond_right: chi_new,
            data: left_data,
        };
        self.sites[right_site] = MpoSite {
            bond_left: chi_new,
            bond_right: br,
            data: right_data,
        };
        self.bond_high_water = self.bond_high_water.max(chi_new);
        self.center = Some(match weight {
            WeightSide::Right => right_site,
            WeightSide::Left => left_site,
        });
    }

    fn record_truncation(&mut self, chi_new: usize) {
        let s = &self.svd.result.s;
        if chi_new >= s.len() {
            return;
        }
        let total: f64 = s.iter().map(|x| x * x).sum();
        if total <= 0.0 {
            return;
        }
        let dropped: f64 = s[chi_new..].iter().map(|x| x * x).sum();
        self.truncation_discarded += dropped / total;
    }

    fn apply_2q_ptm(&mut self, ptm: &[[f64; 16]; 16], q0: usize, q1: usize) -> Result<()> {
        let p0 = self.site_for_logical(q0);
        let p1 = self.site_for_logical(q1);
        let k = p0.min(p1);
        let m = p0.max(p1);
        let left_is_first = p0 < p1;
        if m - k == 1 {
            self.apply_adjacent_2q_ptm(ptm, k, left_is_first)
        } else {
            let swap_ptm = swap_ptm_2q_gate();
            for s in (k + 1..m).rev() {
                self.apply_adjacent_2q_ptm(&swap_ptm, s, true)?;
                self.swap_layout_labels(s);
            }
            self.apply_adjacent_2q_ptm(ptm, k, left_is_first)
        }
    }

    fn apply_1q_unitary(&mut self, qubit: usize, u: &[[Complex64; 2]; 2]) {
        let site = self.site_for_logical(qubit);
        let ptm = ptm_1q_from_unitary(u);
        // Unitary PTMs are orthogonal so the orthogonality center survives untouched.
        self.apply_1q_ptm(site, &ptm);
    }

    fn apply_2q_unitary(&mut self, u: &[[Complex64; 4]; 4], q0: usize, q1: usize) -> Result<()> {
        let ptm = ptm_2q_from_unitary(u);
        self.apply_2q_ptm(&ptm, q0, q1)
    }

    /// Barenco decomposition of any 2-control unitary `CCu` via `V = sqrt(U)`:
    /// `CV(c1, t)`, `CX(c0, c1)`, `CV†(c1, t)`, `CX(c0, c1)`, `CV(c0, t)`.
    fn apply_ccu(
        &mut self,
        c0: usize,
        c1: usize,
        target: usize,
        u: &[[Complex64; 2]; 2],
    ) -> Result<()> {
        let v = unitary_2x2_sqrt(u);
        let cv = cu_matrix_4x4(&v);
        let cv_dag = cu_matrix_4x4(&adjoint_2x2(&v));
        let cx = Gate::Cx.matrix_4x4();
        self.apply_2q_unitary(&cv, c1, target)?;
        self.apply_2q_unitary(&cx, c0, c1)?;
        self.apply_2q_unitary(&cv_dag, c1, target)?;
        self.apply_2q_unitary(&cx, c0, c1)?;
        self.apply_2q_unitary(&cv, c0, target)
    }

    fn apply_pauli_rotation(
        &mut self,
        theta: f64,
        targets: &[usize],
        axes: &[PauliAxis],
    ) -> Result<()> {
        let mut error = None;
        pauli_rotation_lowering(theta, targets, axes, |gate, tgts| {
            if error.is_none()
                && let Err(err) = self.dispatch_gate(&gate, tgts)
            {
                error = Some(err);
            }
        });
        match error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Id => Ok(()),
            Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Fused(_) => {
                self.apply_1q_unitary(targets[0], &gate.matrix_2x2());
                Ok(())
            }
            Gate::Swap => {
                let ptm = swap_ptm_2q_gate();
                self.apply_2q_ptm(&ptm, targets[0], targets[1])
            }
            Gate::Cx | Gate::Cz | Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
                self.apply_2q_unitary(&gate.matrix_4x4(), targets[0], targets[1])
            }
            Gate::MultiFused(data) => {
                for (q, mat) in &data.gates {
                    self.apply_1q_unitary(*q, mat);
                }
                Ok(())
            }
            Gate::Multi2q(data) => {
                for (q0, q1, mat) in &data.gates {
                    self.apply_2q_unitary(mat, *q0, *q1)?;
                }
                Ok(())
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in &data.edges {
                    self.apply_2q_unitary(&Gate::Rzz(theta).matrix_4x4(), q0, q1)?;
                }
                Ok(())
            }
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                for &(tgt, phase) in &data.phases {
                    let u = [
                        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                        [Complex64::new(0.0, 0.0), phase],
                    ];
                    self.apply_2q_unitary(&cu_matrix_4x4(&u), ctrl, tgt)?;
                }
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                for entry in &data.entries {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        self.apply_1q_unitary(q, &mat);
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        self.apply_2q_unitary(&mat, q0, q1)?;
                    }
                }
                Ok(())
            }
            Gate::Mcu(data) => match targets.len() {
                1 => {
                    self.apply_1q_unitary(targets[0], &data.mat);
                    Ok(())
                }
                2 => self.apply_2q_unitary(&cu_matrix_4x4(&data.mat), targets[0], targets[1]),
                3 => self.apply_ccu(targets[0], targets[1], targets[2], &data.mat),
                n => Err(PrismError::BackendUnsupported {
                    backend: "mpo".into(),
                    operation: format!("{n}-qubit multi-controlled gate"),
                }),
            },
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                use crate::circuit::QftTextbookStep;
                for step in crate::circuit::qft_textbook_steps(
                    *start as usize,
                    *num as usize,
                    *inverse,
                    *swaps,
                    *big_endian,
                ) {
                    match step {
                        QftTextbookStep::Hadamard(q) => {
                            self.apply_1q_unitary(q, &Gate::H.matrix_2x2());
                        }
                        QftTextbookStep::CPhase {
                            control,
                            target,
                            theta,
                        } => {
                            let u = Gate::P(theta).matrix_2x2();
                            self.apply_2q_unitary(&cu_matrix_4x4(&u), control, target)?;
                        }
                        QftTextbookStep::Swap(q0, q1) => {
                            let ptm = swap_ptm_2q_gate();
                            self.apply_2q_ptm(&ptm, q0, q1)?;
                        }
                    }
                }
                Ok(())
            }
            Gate::PauliRot(data) => self.apply_pauli_rotation(data.theta, targets, &data.axes),
            Gate::MultiPauliRot(data) => {
                let mut rot_targets = Vec::new();
                let mut rot_axes = Vec::new();
                for &(xmask, zmask, theta) in &data.rotations {
                    rot_targets.clear();
                    rot_axes.clear();
                    let mut rest = xmask | zmask;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        let axis = match ((xmask >> q) & 1, (zmask >> q) & 1) {
                            (1, 1) => PauliAxis::Y,
                            (1, _) => PauliAxis::X,
                            _ => PauliAxis::Z,
                        };
                        rot_targets.push(q);
                        rot_axes.push(axis);
                    }
                    self.apply_pauli_rotation(theta, &rot_targets, &rot_axes)?;
                }
                Ok(())
            }
            Gate::Unitary(data) => Err(PrismError::BackendUnsupported {
                backend: "mpo".into(),
                operation: format!("{}-qubit dense unitary gate", data.num_qubits()),
            }),
        }
    }

    /// Precompute left trace vectors `left[k]` (length `sites[k].bond_left`) and right
    /// trace vectors `right[k]` (length `sites[k].bond_right`) so single-site Pauli
    /// expectations and Born sampling cost `O(n * chi^2)` once.
    fn trace_environments(&self) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let n = self.sites.len();
        let mut left = Vec::with_capacity(n);
        let mut v = vec![1.0f64];
        for site in &self.sites {
            let bl = site.bond_left;
            let br = site.bond_right;
            left.push(v.clone());
            let mut next = vec![0.0f64; br];
            for (alpha, &va) in v.iter().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                let scaled = va * SQRT_2;
                for (dst, &w) in next.iter_mut().zip(row) {
                    *dst += scaled * w;
                }
            }
            v = next;
        }

        let mut right = vec![Vec::new(); n];
        let mut rv = vec![1.0f64];
        for k in (0..n).rev() {
            let site = &self.sites[k];
            let bl = site.bond_left;
            let br = site.bond_right;
            right[k] = rv.clone();
            let mut prev = vec![0.0f64; bl];
            for (alpha, dst) in prev.iter_mut().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                let sum: f64 = row.iter().zip(&rv).map(|(&w, &r)| w * r).sum();
                *dst = sum * SQRT_2;
            }
            rv = prev;
        }
        (left, right)
    }

    fn pauli_string_raw(&self, paulis_by_site: &[usize]) -> f64 {
        self.contract_pauli_chain(|k| paulis_by_site[k])
    }

    /// Per-qubit `(P(0), P(1))` marginals in `O(n * chi^2)` without forming a dense vector.
    pub fn marginals(&self) -> Vec<(f64, f64)> {
        if self.num_qubits == 0 {
            return Vec::new();
        }
        let (left, right) = self.trace_environments();
        let tr = {
            let site = &self.sites[0];
            let br = site.bond_right;
            let row = &site.data[..br];
            let sum: f64 = row.iter().zip(&right[0]).map(|(&w, &r)| w * r).sum();
            sum * SQRT_2
        };
        let inv_tr = if tr.abs() > NORM_CLAMP_MIN {
            1.0 / tr
        } else {
            0.0
        };
        let mut out = vec![(0.5, 0.5); self.num_qubits];
        for (site_idx, site) in self.sites.iter().enumerate() {
            let bl = site.bond_left;
            let br = site.bond_right;
            let l = &left[site_idx];
            let r = &right[site_idx];
            let mut z_val = 0.0;
            for (alpha, &lv) in l.iter().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br) + 3 * br..alpha * (4 * br) + 4 * br];
                let dot: f64 = row.iter().zip(r).map(|(&w, &rv)| w * rv).sum();
                z_val += lv * dot;
            }
            let ez = (z_val * SQRT_2 * inv_tr).clamp(-1.0, 1.0);
            let p0 = (0.5 * (1.0 + ez)).clamp(0.0, 1.0);
            let p1 = (1.0 - p0).clamp(0.0, 1.0);
            out[self.logical_for_site(site_idx)] = (p0, p1);
        }
        out
    }

    fn expand_probabilities_rec(
        &self,
        site_idx: usize,
        vec: &[f64],
        bitmask: usize,
        out: &mut [f64],
    ) {
        if site_idx == self.num_qubits {
            out[bitmask] = vec[0];
            return;
        }
        let site = &self.sites[site_idx];
        let bl = site.bond_left;
        let br = site.bond_right;
        let qubit = self.logical_for_site(site_idx);
        let mut v0 = vec![0.0f64; br];
        let mut v1 = vec![0.0f64; br];
        for (alpha, &va) in vec.iter().enumerate().take(bl) {
            let base = alpha * (4 * br);
            let r0 = &site.data[base..base + br];
            let r3 = &site.data[base + 3 * br..base + 4 * br];
            let s = va * FRAC_1_SQRT_2;
            for beta in 0..br {
                v0[beta] += s * (r0[beta] + r3[beta]);
                v1[beta] += s * (r0[beta] - r3[beta]);
            }
        }
        self.expand_probabilities_rec(site_idx + 1, &v0, bitmask, out);
        self.expand_probabilities_rec(site_idx + 1, &v1, bitmask | (1usize << qubit), out);
    }
}

fn fill_isometry_left(out: &mut Vec<f64>, q_col_major: &[f64], rows: usize, bl: usize, chi: usize) {
    out.resize(bl * 4 * chi, 0.0);
    for alpha in 0..bl {
        for p in 0..4 {
            let row = alpha * 4 + p;
            let dst = &mut out[alpha * (4 * chi) + p * chi..alpha * (4 * chi) + (p + 1) * chi];
            for (gamma, d) in dst.iter_mut().enumerate() {
                *d = q_col_major[gamma * rows + row];
            }
        }
    }
}

fn fill_scaled_u_left(out: &mut Vec<f64>, svd: &linalg::RealSvdResult, bl: usize, chi: usize) {
    let rows = svd.u_rows;
    out.resize(bl * 4 * chi, 0.0);
    for alpha in 0..bl {
        for p in 0..4 {
            let row = alpha * 4 + p;
            let dst = &mut out[alpha * (4 * chi) + p * chi..alpha * (4 * chi) + (p + 1) * chi];
            for (gamma, d) in dst.iter_mut().enumerate() {
                *d = svd.u[gamma * rows + row] * svd.s[gamma];
            }
        }
    }
}

fn fill_vt_right(out: &mut Vec<f64>, svd: &linalg::RealSvdResult, chi: usize, br: usize) {
    let cols = 4 * br;
    out.resize(chi * cols, 0.0);
    out.copy_from_slice(&svd.vt[..chi * cols]);
}

fn fill_scaled_vt_right(out: &mut Vec<f64>, svd: &linalg::RealSvdResult, chi: usize, br: usize) {
    let cols = 4 * br;
    out.resize(chi * cols, 0.0);
    for gamma in 0..chi {
        let s = svd.s[gamma];
        let src = &svd.vt[gamma * cols..(gamma + 1) * cols];
        let dst = &mut out[gamma * cols..(gamma + 1) * cols];
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = v * s;
        }
    }
}

/// Principal square root of a 2x2 unitary matrix `u` (`v * v == u`, `v^H v == I`).
fn unitary_2x2_sqrt(u: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    // Eigenvalues of 2x2 unitary: lambda = (tr +/- sqrt(tr^2 - 4 det)) / 2.
    let tr = u[0][0] + u[1][1];
    let det = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let disc = (tr * tr - det * 4.0).sqrt();
    let l1 = (tr + disc) * 0.5;
    let l2 = (tr - disc) * 0.5;
    let s1 = l1.sqrt();
    let s2 = l2.sqrt();
    if (l1 - l2).norm() < 1e-12 {
        return [
            [s1, Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), s1],
        ];
    }
    // Sylvester's formula: V = (s1 - s2)/(l1 - l2) * U + (l1*s2 - l2*s1)/(l1 - l2) * I.
    let inv = 1.0 / (l1 - l2);
    let a = (s1 - s2) * inv;
    let b = (l1 * s2 - l2 * s1) * inv;
    [
        [a * u[0][0] + b, a * u[0][1]],
        [a * u[1][0], a * u[1][1] + b],
    ]
}

impl crate::backend::sealed::Sealed for MpoBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }
}

impl Backend for MpoBackend {
    fn name(&self) -> &'static str {
        "mpo"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> ResolvedBackend {
        ResolvedBackend::Mpo
    }

    fn exactness(&self) -> Exactness {
        if self.truncation_discarded <= EXACT_DISCARD_BOUND {
            Exactness::Exact
        } else {
            Exactness::Approximate {
                fidelity_lower_bound: None,
            }
        }
    }

    fn bond_report(&self) -> Option<BondReport> {
        Some(BondReport {
            peak: self.bond_high_water,
            cap: self.max_bond_dim,
        })
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.limits.validate()?;
        self.num_qubits = num_qubits;
        self.truncation_discarded = 0.0;
        self.center = None;
        self.bond_high_water = 1;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        self.sites = (0..num_qubits).map(|_| MpoSite::new_zero_state()).collect();
        self.logical_to_site = (0..num_qubits).collect();
        self.site_to_logical = (0..num_qubits).collect();
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Reset { qubit } => self.reset(*qubit),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => self.apply_measure(*qubit, *classical_bit),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
                Ok(())
            }
            Instruction::Save { label, .. } => Err(crate::backend::save_not_applied("Mpo", label)),
            Instruction::Region(_) => Err(PrismError::IncompatibleBackend {
                backend: "Mpo".into(),
                reason: "guarded dynamic regions are not supported on the MPO mixture".into(),
            }),
        }
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        with_narrow_pool(|| {
            for inst in instructions {
                self.apply(inst)?;
            }
            Ok(())
        })
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        let site = self.site_for_logical(qubit);
        self.invalidate_center_unless(site);
        self.apply_1q_ptm(site, &RESET_PTM_1Q);
        Ok(())
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        probs.resize(dim, 0.0);
        if self.num_qubits == 0 {
            probs[0] = 1.0;
            return Ok(probs);
        }
        self.expand_probabilities_rec(0, &[1.0], 0, &mut probs);
        let sum: f64 = probs.iter().map(|&p| p.max(0.0)).sum();
        if sum > NORM_CLAMP_MIN {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p = p.max(0.0) * inv;
            }
        }
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        for obs in observables {
            crate::observable::validate_observable(obs, self.num_qubits)?;
        }
        if self.num_qubits == 0 {
            return Ok(vec![1.0; observables.len()]);
        }
        let tr = self.trace();
        let inv_tr = if tr.abs() > NORM_CLAMP_MIN {
            1.0 / tr
        } else {
            0.0
        };
        let mut site_paulis = vec![0usize; self.num_qubits];
        let mut out = Vec::with_capacity(observables.len());
        for obs in observables {
            site_paulis.fill(0);
            for term in obs {
                let axis = match term.axis {
                    PauliAxis::X => 1,
                    PauliAxis::Y => 2,
                    PauliAxis::Z => 3,
                };
                site_paulis[self.site_for_logical(term.qubit)] = axis;
            }
            out.push(self.pauli_string_raw(&site_paulis) * inv_tr);
        }
        Ok(out)
    }

    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let k = subsystem.len();
        let dim = reduced_density::reduced_density_side(self.name(), k, &self.limits)?;
        let tr = self.trace();
        let inv_tr = if tr.abs() > NORM_CLAMP_MIN {
            1.0 / tr
        } else {
            0.0
        };
        let scale = 1.0 / (dim as f64);

        let sub_sites: Vec<usize> = subsystem
            .iter()
            .map(|&q| self.site_for_logical(q))
            .collect();
        let mut rho = vec![Complex64::new(0.0, 0.0); dim * dim];
        let mut site_paulis = vec![0usize; self.num_qubits];
        let mut local = vec![0usize; k];
        let total_strings = 1usize << (2 * k);

        for code in 0..total_strings {
            site_paulis.fill(0);
            for j in 0..k {
                let p = (code >> (2 * j)) & 3;
                local[j] = p;
                site_paulis[sub_sites[j]] = p;
            }
            let coeff = self.pauli_string_raw(&site_paulis) * inv_tr * scale;
            if coeff.abs() <= 1e-18 {
                continue;
            }
            for r in 0..dim {
                for c in 0..dim {
                    let mut entry = Complex64::new(coeff, 0.0);
                    for (j, &p) in local.iter().enumerate().take(k) {
                        let rb = (r >> j) & 1;
                        let cb = (c >> j) & 1;
                        entry *= PAULI_1Q[p][rb][cb];
                        if entry == Complex64::new(0.0, 0.0) {
                            break;
                        }
                    }
                    rho[r * dim + c] += entry;
                }
            }
        }
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    /// Conditional Born sampling over the MPO diagonal in `O(n * chi^2)` setup and
    /// `O(n * chi^2)` per shot, using independent ChaCha8 substreams per shot so results
    /// are invariant to thread count.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let n = self.num_qubits;
        let mut samples = BasisSamples::new(num_shots, n);
        if n == 0 || num_shots == 0 {
            return Ok(samples);
        }
        let (_, right) = self.trace_environments();
        let max_bond = self.current_max_bond_dim();

        let words_per_shot = samples.words_per_shot();
        let sample_shot = |shot: usize,
                           shot_words: &mut [u64],
                           left: &mut [f64],
                           w0: &mut [f64],
                           w1: &mut [f64]| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(shot as u64 + 2);
            left[0] = 1.0;
            left[1..].fill(0.0);
            for (site_idx, site) in self.sites.iter().enumerate() {
                let bl = site.bond_left;
                let br = site.bond_right;
                w0[..br].fill(0.0);
                w1[..br].fill(0.0);
                for (alpha, &lv) in left.iter().enumerate().take(bl) {
                    let base = alpha * (4 * br);
                    let r0 = &site.data[base..base + br];
                    let r3 = &site.data[base + 3 * br..base + 4 * br];
                    let s = lv * FRAC_1_SQRT_2;
                    for beta in 0..br {
                        w0[beta] += s * (r0[beta] + r3[beta]);
                        w1[beta] += s * (r0[beta] - r3[beta]);
                    }
                }
                let r_env = &right[site_idx];
                let p0 = w0[..br]
                    .iter()
                    .zip(r_env)
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>()
                    .max(0.0);
                let p1 = w1[..br]
                    .iter()
                    .zip(r_env)
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>()
                    .max(0.0);
                let total = p0 + p1;
                let prob_one = if total > 0.0 {
                    (p1 / total).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let outcome = usize::from(rng.random::<f64>() < prob_one);
                if outcome == 1 {
                    let qubit = self.logical_for_site(site_idx);
                    shot_words[qubit / 64] |= 1u64 << (qubit % 64);
                }
                let chosen_p = if outcome == 0 { p0 } else { p1 };
                let inv_p = 1.0 / chosen_p.max(NORM_CLAMP_MIN);
                let src = if outcome == 0 { &w0[..br] } else { &w1[..br] };
                for (dst, &val) in left[..br].iter_mut().zip(src) {
                    *dst = val * inv_p;
                }
            }
        };

        #[cfg(feature = "parallel")]
        if num_shots >= MIN_SHOTS_FOR_PAR {
            samples
                .words_mut()
                .par_chunks_mut(words_per_shot)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![0.0; max_bond],
                            vec![0.0; max_bond],
                            vec![0.0; max_bond],
                        )
                    },
                    |(left, w0, w1), (shot, shot_words)| {
                        sample_shot(shot, shot_words, left, w0, w1)
                    },
                );
            return Ok(samples);
        }

        let mut left = vec![0.0; max_bond];
        let mut w0 = vec![0.0; max_bond];
        let mut w1 = vec![0.0; max_bond];
        for shot in 0..num_shots {
            let start = shot * words_per_shot;
            sample_shot(
                shot,
                &mut samples.words_mut()[start..start + words_per_shot],
                &mut left,
                &mut w0,
                &mut w1,
            );
        }
        Ok(samples)
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: "statevector export of a mixed state".into(),
        })
    }

    fn schmidt_values(&mut self, _subsystem: &[usize]) -> Result<Vec<f64>> {
        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: "Schmidt values of a mixed state".into(),
        })
    }
}

#[cfg(test)]
mod tests;
