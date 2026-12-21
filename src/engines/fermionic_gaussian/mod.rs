//! AS-SFGS: Wick-Adapted Pivoted-Thouless Superposition of Fermionic Gaussian States.
//!
//! Represents an `n`-qubit fixed-parity pure state as a linear combination of `R`
//! log-scaled pivoted-Thouless fermionic Gaussian states:
//!
//! `|psi> = sum_{r=1}^R c_r |phi_r>`,
//! `|phi_r> = alpha_r exp((1/2) sum_{p,q} (Z_r)_{pq} c_tilde_{r,p}^dag c_tilde_{r,q}^dag) |x^{(r)}>`,
//!
//! maintaining `max_{p,q} |(Z_r)_{pq}| <= 2.0` via exact `G = I` 2-bit pivot flips,
//! exact pole-free `O(n^2)` 2-mode Gaussian updates (zero rank growth), bounded-condition
//! adaptive quartic splitting (Splits A/B/C), incremental rank-4 Woodbury Gram maintenance
//! refreshed every `K_ref = 8` compressions, residual-pivoted Cholesky / OMP compression
//! with certified Fubini-Study fidelity lower bound `F_lb = cos^2(min(pi/2, sum theta_t))`,
//! and exact `O(R^2 n^3)` `rayon`-parallel autoregressive bitstring sampling.

pub(crate) mod compress;
pub(crate) mod lower;
pub(crate) mod observables;
pub(crate) mod overlap;
pub(crate) mod pfaffian;
pub(crate) mod ratios;
pub(crate) mod sample;
pub(crate) mod state;

#[cfg(test)]
mod tests;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::circuit::Circuit;
use crate::error::{PrismError, Result};
use crate::pauli::{PauliAxis, PauliTerm};

pub use lower::{
    FermionicCircuitProbe, add_bdg, add_fsim, add_fswap, add_givens, add_heisenberg,
    add_jw_hopping, add_jw_pairing, probe_circuit,
};
pub use state::BitString;

use compress::{GramCache, apply_quartic_rzz};
use lower::{LoweredOp, lower_circuit, lower_circuit_allowing_terminal_measures};
use overlap::overlap_complex;
use pfaffian::PfaffianScratch;
use state::{BranchScratch, GaussianBranch, apply_prefix_swap_branch, tensor_product_branch};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Configuration options for AS-SFGS simulation.
#[derive(Debug, Clone)]
pub struct AsSfgsOptions {
    /// Maximum Gaussian superposition rank `R_max` enforced by deferred-doubling compression.
    pub r_max: usize,
    /// Optional initial computational basis bitstring (defaults to `|0^n>`).
    pub initial_state: Option<BitString>,
}

impl Default for AsSfgsOptions {
    fn default() -> Self {
        Self {
            r_max: 32,
            initial_state: None,
        }
    }
}

/// Day-1 online self-certifying breakdown and numerical health diagnostics.
#[derive(Debug, Clone)]
pub struct AsSfgsDiagnostics {
    /// Certified exact Fubini-Study fidelity lower bound
    /// `F_lb = cos^2(min(pi/2, sum_t theta_t))` (apples-to-apples with `MpsBackend::fidelity_lower_bound`).
    pub f_lb: f64,
    /// Cumulative Fubini-Study geodesic truncation angle `sum_t theta_t` (radians).
    pub sum_theta: f64,
    /// First-order Euclidean fidelity lower bound `max(0, 1 - sum_t eps_step,t)^2`.
    pub f_lb_euclidean: f64,
    /// Cumulative Hilbert-space unit-vector truncation error `sum_t eps_step,t`.
    pub sum_eps_step: f64,
    /// Peak Gram spectral condition number `kappa(G_{SS}) = lambda_max / lambda_min`.
    pub kappa_gram: f64,
    /// Peak swamp cancellation ratio `kappa_cancel = (sum_r |c_r|^2) / ||psi||^2`.
    pub kappa_cancel: f64,
    /// Maximum drift `max |G_inc - G_exact|` between incremental and exact Gram
    /// matrices across refreshes.
    pub max_refresh_drift: f64,
    /// Global pivot health invariant `max_{r,p,q} |(Z_r)_{pq}|` (must stay `<= 2.0`).
    pub max_abs_z: f64,
    /// Peak Gaussian branch rank observed during execution (before compression).
    pub peak_rank: usize,
    /// Number of `2R -> R` compression steps executed.
    pub num_compressions: usize,
    /// Number of rank-preserving Gaussian ops executed.
    pub num_gaussian_ops: usize,
    /// Number of non-Gaussian quartic `Rzz` ops executed.
    pub num_quartic_ops: usize,
    /// Counts of adaptive split selections `[SplitA, SplitB, SplitC]`.
    pub split_counts: [usize; 3],
}

impl Default for AsSfgsDiagnostics {
    fn default() -> Self {
        Self {
            f_lb: 1.0,
            sum_theta: 0.0,
            f_lb_euclidean: 1.0,
            sum_eps_step: 0.0,
            kappa_gram: 1.0,
            kappa_cancel: 1.0,
            max_refresh_drift: 0.0,
            max_abs_z: 0.0,
            peak_rank: 1,
            num_compressions: 0,
            num_gaussian_ops: 0,
            num_quartic_ops: 0,
            split_counts: [0; 3],
        }
    }
}

/// Superposition of `R` pivoted-Thouless fermionic Gaussian states plus live diagnostics.
#[derive(Debug, Clone)]
pub struct AsSfgsState {
    pub n: usize,
    pub(crate) branches: Vec<GaussianBranch>,
    pub(crate) coeffs: Vec<Complex64>,
    pub diagnostics: AsSfgsDiagnostics,
    cache: GramCache,
}

impl AsSfgsState {
    /// Initialize `|0^n>` with rank 1.
    pub fn new(n: usize) -> Self {
        Self::from_bitstring(BitString::zeros(n))
    }

    /// Initialize computational basis state `|x>` with rank 1.
    pub fn from_bitstring(bits: BitString) -> Self {
        let n = bits.n;
        Self {
            n,
            branches: vec![GaussianBranch::basis_state(bits)],
            coeffs: vec![ONE],
            diagnostics: AsSfgsDiagnostics::default(),
            cache: GramCache::default(),
        }
    }

    /// Simulate a standard `prism_q::Circuit` from `|0^n>` (or `options.initial_state`).
    pub fn simulate(circuit: &Circuit, options: &AsSfgsOptions) -> Result<Self> {
        let mut state = match &options.initial_state {
            Some(bits) => {
                assert_eq!(bits.n, circuit.num_qubits, "initial_state width mismatch");
                Self::from_bitstring(bits.clone())
            }
            None => Self::new(circuit.num_qubits),
        };
        state.run_circuit(circuit, options)?;
        Ok(state)
    }

    /// Simulate a circuit allowing trailing terminal measurements, enforcing an optional
    /// certified fidelity floor after each compression step.
    pub(crate) fn simulate_for_sim(
        circuit: &Circuit,
        max_rank: usize,
        min_fidelity: Option<f64>,
    ) -> Result<Self> {
        let mut state = Self::new(circuit.num_qubits);
        let ops = lower_circuit_allowing_terminal_measures(circuit)?;
        state.run_lowered_ops(&ops, max_rank.max(1), min_fidelity)?;
        Ok(state)
    }

    /// Number of qubits in this state.
    #[inline]
    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Current superposition rank `R`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.branches.len()
    }

    /// Whether evolution completed with zero rank-truncating compressions.
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.diagnostics.num_compressions == 0
    }

    /// Live diagnostic summary for this state.
    #[inline]
    pub fn diagnostics(&self) -> &AsSfgsDiagnostics {
        &self.diagnostics
    }

    /// Certified Fubini-Study fidelity lower bound (`1.0` when exact).
    #[inline]
    pub fn fidelity_lower_bound(&self) -> f64 {
        self.diagnostics.f_lb
    }

    /// Apply a standard `prism_q::Circuit` to this state under `options`.
    pub fn run_circuit(&mut self, circuit: &Circuit, options: &AsSfgsOptions) -> Result<()> {
        assert_eq!(circuit.num_qubits, self.n, "circuit qubit count mismatch");
        let ops = lower_circuit(circuit)?;
        self.run_lowered_ops(&ops, options.r_max.max(1), None)
    }

    fn run_lowered_ops(
        &mut self,
        ops: &[LoweredOp],
        r_max: usize,
        min_fidelity: Option<f64>,
    ) -> Result<()> {
        let mut b_scratch = BranchScratch::with_qubits(self.n);

        let mut idx = 0usize;
        while idx < ops.len() {
            if let LoweredOp::QuarticRzz { p, q, theta } = ops[idx] {
                let next_is_quartic =
                    matches!(ops.get(idx + 1), Some(LoweredOp::QuarticRzz { .. }));
                let pre_rank = self.branches.len();
                if 2 * pre_rank > self.diagnostics.peak_rank {
                    self.diagnostics.peak_rank = 2 * pre_rank;
                }
                if let Some(stats) = apply_quartic_rzz(
                    &mut self.branches,
                    &mut self.coeffs,
                    p,
                    q,
                    theta,
                    r_max,
                    &mut self.cache,
                    next_is_quartic,
                    &mut b_scratch,
                    &mut self.diagnostics.split_counts,
                ) {
                    self.diagnostics.num_compressions += 1;
                    self.diagnostics.sum_eps_step += stats.eps_step;
                    self.diagnostics.sum_theta += stats.theta_step;
                    self.diagnostics.f_lb_euclidean =
                        (1.0 - self.diagnostics.sum_eps_step).max(0.0).powi(2);
                    self.diagnostics.f_lb =
                        if self.diagnostics.sum_theta >= std::f64::consts::FRAC_PI_2 {
                            0.0
                        } else {
                            let c = self.diagnostics.sum_theta.cos();
                            c * c
                        };
                    if stats.kappa_gram > self.diagnostics.kappa_gram {
                        self.diagnostics.kappa_gram = stats.kappa_gram;
                    }
                    if stats.kappa_cancel > self.diagnostics.kappa_cancel {
                        self.diagnostics.kappa_cancel = stats.kappa_cancel;
                    }
                    if let Some(drift) = stats.refresh_drift
                        && drift > self.diagnostics.max_refresh_drift
                    {
                        self.diagnostics.max_refresh_drift = drift;
                    }
                    if let Some(floor) = min_fidelity
                        && self.diagnostics.f_lb < floor
                    {
                        return Err(PrismError::IncompatibleBackend {
                            backend: "FermionicGaussian".to_string(),
                            reason: format!(
                                "fidelity lower bound {:.6} fell below min_fidelity_estimate ({floor:.6})",
                                self.diagnostics.f_lb
                            ),
                        });
                    }
                } else if self.branches.len() > self.diagnostics.peak_rank {
                    self.diagnostics.peak_rank = self.branches.len();
                }
                self.diagnostics.num_quartic_ops += 1;
                idx += 1;
            } else {
                // Batch an entire contiguous run of Gaussian operations per branch so each
                // branch stays hot in L1/L2 cache with ONE Rayon dispatch per run instead
                // of per gate!
                let run_start = idx;
                let mut global_phase = ONE;
                let mut touched_branches = false;
                while idx < ops.len() && !matches!(ops[idx], LoweredOp::QuarticRzz { .. }) {
                    match ops[idx] {
                        LoweredOp::GlobalPhase(ph) => {
                            global_phase *= ph;
                        }
                        _ => {
                            touched_branches = true;
                        }
                    }
                    idx += 1;
                }
                let run_ops = &ops[run_start..idx];
                self.diagnostics.num_gaussian_ops += run_ops.len();

                if (global_phase - ONE).norm_sqr() > 1e-30 {
                    for c in &mut self.coeffs {
                        *c *= global_phase;
                    }
                }

                if touched_branches {
                    self.cache.invalidate_inv();
                    let apply_run = |br: &mut GaussianBranch, scratch: &mut BranchScratch| {
                        for op in run_ops {
                            match *op {
                                LoweredOp::GlobalPhase(_) | LoweredOp::QuarticRzz { .. } => {}
                                LoweredOp::Diag1q { q, e0, e1 } => {
                                    br.apply_diag_1q(q, e0, e1);
                                }
                                LoweredOp::BitFlipX { q } => {
                                    br.apply_x(q);
                                }
                                LoweredOp::TwoModeGaussian {
                                    p,
                                    q,
                                    g00,
                                    h00,
                                    ortho,
                                } => {
                                    br.apply_two_mode_gaussian(p, q, &g00, &h00, &ortho, scratch);
                                }
                            }
                        }
                    };

                    #[cfg(feature = "parallel")]
                    if self.branches.len() >= 4 {
                        let n_q = self.n;
                        self.branches.par_iter_mut().for_each_init(
                            || BranchScratch::with_qubits(n_q),
                            |local_scratch, br| apply_run(br, local_scratch),
                        );
                    } else {
                        for br in &mut self.branches {
                            apply_run(br, &mut b_scratch);
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    for br in &mut self.branches {
                        apply_run(br, &mut b_scratch);
                    }
                }
            }
        }

        // Update final pivot health & cancellation monitor.
        let mut max_z = self.diagnostics.max_abs_z;
        for br in &self.branches {
            let bz = br.max_abs_z();
            if bz > max_z {
                max_z = bz;
            }
        }
        self.diagnostics.max_abs_z = max_z;

        let norm_sq = self.norm_squared();
        if norm_sq > 1e-30 {
            let l2_sq: f64 = self.coeffs.iter().map(|c| c.norm_sqr()).sum();
            let kc = (l2_sq / norm_sq).max(1.0);
            if kc > self.diagnostics.kappa_cancel {
                self.diagnostics.kappa_cancel = kc;
            }
        }
        Ok(())
    }

    /// Exact squared Hilbert-space norm `<psi | psi>`.
    pub fn norm_squared(&mut self) -> f64 {
        if self.branches.is_empty() {
            return 0.0;
        }
        if self.branches.len() == 1 {
            let mut scratch = PfaffianScratch::with_capacity(2 * self.n);
            let ov = overlap_complex(&self.branches[0], &self.branches[0], &mut scratch).re;
            return self.coeffs[0].norm_sqr() * ov;
        }
        if !self.cache.gram_valid || self.cache.r_len != self.branches.len() {
            let gram = compress::build_gram_exact(&self.branches);
            self.cache.r_len = self.branches.len();
            self.cache.gram = gram;
            self.cache.gram_valid = true;
            self.cache.inv_valid = false;
        }
        let r_len = self.branches.len();
        let mut sum = 0.0f64;
        for r in 0..r_len {
            for s in r..r_len {
                let term =
                    (self.coeffs[r].conj() * self.coeffs[s] * self.cache.gram[r * r_len + s]).re;
                sum += if r == s { term } else { 2.0 * term };
            }
        }
        sum.max(0.0)
    }

    /// Exact computational-basis amplitude `<y | psi>` in `O(R n^3)`.
    pub fn amplitude(&self, y: &BitString) -> Complex64 {
        let mut scratch = PfaffianScratch::with_capacity(self.n);
        let mut sum = ZERO;
        for (br, &c) in self.branches.iter().zip(&self.coeffs) {
            sum += c * br.amplitude(y, &mut scratch);
        }
        sum
    }

    /// Extract the full `2^n` dense statevector (for small-`n` verification vs `StatevectorBackend`).
    pub fn to_statevector(&self) -> Vec<Complex64> {
        assert!(self.n <= 20, "to_statevector only supports n <= 20");
        let dim = 1usize << self.n;
        let mut out = vec![ZERO; dim];
        let mut scratch = PfaffianScratch::with_capacity(self.n);
        for (mask, slot) in out.iter_mut().enumerate().take(dim) {
            let y = BitString::from_usize(self.n, mask);
            let mut sum = ZERO;
            for (br, &c) in self.branches.iter().zip(&self.coeffs) {
                sum += c * br.amplitude(&y, &mut scratch);
            }
            *slot = sum;
        }
        out
    }

    /// Exact Loschmidt echo `|<psi_0 | psi>|^2 / ||psi||^2` against a computational
    /// basis state `|psi_0> = |initial_bits>` in `O(R n^3)`.
    pub fn loschmidt_echo(&mut self, initial_bits: &BitString) -> f64 {
        let amp = self.amplitude(initial_bits);
        let norm_sq = self.norm_squared();
        if norm_sq > 1e-30 {
            amp.norm_sqr() / norm_sq
        } else {
            0.0
        }
    }

    /// Exact fidelity `|<other | self>|^2 / (||other||^2 ||self||^2)` between two AS-SFGS states.
    pub fn fidelity_with(&mut self, other: &mut AsSfgsState) -> f64 {
        let mut scratch = PfaffianScratch::with_capacity(2 * self.n);
        let mut ip = ZERO;
        for (br, &cr) in other.branches.iter().zip(&other.coeffs) {
            for (bs, &cs) in self.branches.iter().zip(&self.coeffs) {
                ip += cr.conj() * cs * overlap_complex(br, bs, &mut scratch);
            }
        }
        let n1 = self.norm_squared();
        let n2 = other.norm_squared();
        if n1 > 1e-30 && n2 > 1e-30 {
            (ip.norm_sqr() / (n1 * n2)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Extract normalized computational-basis probabilities for `n <= 20`.
    pub fn probabilities(&self) -> Vec<f64> {
        let amps = self.to_statevector();
        let norm_sq: f64 = amps.iter().map(Complex64::norm_sqr).sum();
        if norm_sq <= 1e-30 {
            return vec![0.0; amps.len()];
        }
        let inv = 1.0 / norm_sq;
        amps.into_iter().map(|a| a.norm_sqr() * inv).collect()
    }

    /// Exact `<psi | Z_q | psi> / <psi | psi>` in `O(R^2)`.
    pub fn expectation_z(&mut self, q: usize) -> f64 {
        observables::expectation_z(&self.branches, &self.coeffs, q, &mut self.cache)
    }

    /// Exact `<psi | Z_p Z_q | psi> / <psi | psi>` in `O(R^2)`.
    pub fn expectation_zz(&mut self, p: usize, q: usize) -> f64 {
        observables::expectation_zz(&self.branches, &self.coeffs, p, q, &mut self.cache)
    }

    /// Exact non-local weight-`O(n)` Jordan-Wigner string expectation
    /// `<psi | A_i Z_{i+1}..Z_{j-1} B_j | psi> / <psi | psi>` (`i < j`, `A, B in {X, Y}`)
    /// in `O(R^2)` from cached `W_{rs}`.
    pub fn expectation_jw_string(
        &mut self,
        i: usize,
        j: usize,
        axis_i: PauliAxis,
        axis_j: PauliAxis,
    ) -> f64 {
        observables::expectation_jw_string(
            &self.branches,
            &self.coeffs,
            i,
            j,
            axis_i,
            axis_j,
            &mut self.cache,
        )
    }

    /// Exact expectation `<psi | P | psi> / <psi | psi>` for any Pauli product `terms`.
    pub fn expectation_pauli(&mut self, terms: &[PauliTerm]) -> f64 {
        observables::expectation_pauli(&self.branches, &self.coeffs, terms, &mut self.cache)
    }

    /// Exact `O(R^2 n^3)` `rayon`-parallel autoregressive bitstring sampling
    /// (reuses cached `W_{rs}` if already populated by observables!).
    pub fn sample_bitstrings(&self, num_shots: usize, seed: u64) -> Vec<BitString> {
        let cached = if self.cache.inv_valid && self.cache.r_len == self.branches.len() {
            Some(&self.cache)
        } else {
            None
        };
        sample::sample_bitstrings_with_cache(&self.branches, &self.coeffs, num_shots, seed, cached)
    }

    /// Exact Renyi-2 purity `Tr(rho_A^2)` for subsystem `subsystem`:
    /// - For `R = 1`: exact `O(|A|^3)` Cholesky formula from `Gamma_A` (arbitrary subset `A`).
    /// - For `R > 1`: exact doubled-system `SWAP_A` Pfaffian formula for prefix `A = 0..k`.
    pub fn renyi2_purity(&mut self, subsystem: &[usize]) -> f64 {
        if subsystem.is_empty() || self.branches.is_empty() {
            return 1.0;
        }
        if self.branches.len() == 1 {
            return self.branches[0].renyi2_purity(subsystem);
        }
        // Check contiguous prefix 0..k for doubled-system exact Gaussian SWAP_A.
        let k = subsystem.len();
        let is_prefix = subsystem.iter().enumerate().all(|(idx, &q)| q == idx);
        assert!(
            is_prefix,
            "multi-branch (R > 1) renyi2_purity requires contiguous prefix subsystem 0..k"
        );
        let norm_sq = self.norm_squared();
        if norm_sq <= 1e-30 {
            return 0.0;
        }

        let r_len = self.branches.len();
        let n = self.n;
        let odd_parity = self.branches[0].pivot.parity();

        // Build doubled states |phi_r (x) phi_t> and swapped states SWAP_A |phi_r (x) phi_t>.
        let mut doubled: Vec<GaussianBranch> = Vec::with_capacity(r_len * r_len);
        let mut swapped: Vec<GaussianBranch> = Vec::with_capacity(r_len * r_len);
        for r in 0..r_len {
            for t in 0..r_len {
                let d_rt = tensor_product_branch(&self.branches[r], &self.branches[t]);
                let s_rt = apply_prefix_swap_branch(&d_rt, n, k, odd_parity);
                doubled.push(d_rt);
                swapped.push(s_rt);
            }
        }

        let mut scratch = PfaffianScratch::with_capacity(4 * n);
        let mut sum = ZERO;
        for r in 0..r_len {
            for t in 0..r_len {
                let c_rt = self.coeffs[r] * self.coeffs[t];
                let ket = &swapped[r * r_len + t];
                for s in 0..r_len {
                    for u in 0..r_len {
                        let c_su = self.coeffs[s].conj() * self.coeffs[u].conj();
                        let bra = &doubled[s * r_len + u];
                        sum += c_su * c_rt * overlap_complex(bra, ket, &mut scratch);
                    }
                }
            }
        }
        (sum.re / (norm_sq * norm_sq)).clamp(0.0, 1.0)
    }
}
