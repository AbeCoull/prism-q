//! Matrix Product State (MPS) simulation backend.
//!
//! Represents an n-qubit state as a chain of rank-3 tensors:
//!
//! ```text
//!   A[0] - A[1] - A[2] - ... - A[n-1]
//! ```
//!
//! Each tensor `A[k]` has shape (χ_left, 2, χ_right) where χ is the bond dimension.
//! Single-qubit gates are absorbed into the local tensor in O(χ²).
//! Two-qubit gates on adjacent sites use SVD truncation in O(χ³).
//! Non-adjacent two-qubit gates are routed via SWAP chains.
//!
//! # Memory layout
//!
//! - Each site tensor: contiguous `Vec<Complex64>` of length bond_left × 2 × bond_right.
//! - Element A[α, i, β] at index: `α * (2 * bond_right) + i * bond_right + β`.
//! - Bond dimension capped at `max_bond_dim`, which has no default: `MpsBackend::new`
//!   takes it, and automatic dispatch passes 256.
//! - SVD truncation applies both a relative tolerance (default 1e-12) and the
//!   bond cap, tracking certified Fubini-Study truncation bounds
//!   ([`MpsBackend::truncation_angle`], [`MpsBackend::truncation_2norm_bound`],
//!   [`MpsBackend::fidelity_lower_bound`]). Setting
//!   [`Limits::min_fidelity_estimate`](crate::Limits::min_fidelity_estimate) aborts
//!   mid-circuit if the certified lower bound drops below the floor.
//! - Leading `U(1)` (`Sz`) conserving prefixes from `|0...0>` run automatically
//!   through a block-sparse parallel TEBD accelerator before handing off to the
//!   dense chain when symmetry breaks.
//! - With the `gpu` feature and a `GpuContext` attached via `with_gpu`, large
//!   two-site SVDs offload to cuSOLVER above `PRISM_GPU_MPS_SVD_MIN_ELEMS`
//!   (default `65536` complex elements).
//!
//! # Gate support
//!
//! Every single-qubit gate is absorbed into its site tensor. Adjacent
//! two-qubit gates (`Cx`, `Cz`, `Swap`, `Rzz`, `Cu`, `Fused2q`) go through the
//! SVD kernel, and non-adjacent pairs route via SWAP chains. `Mcu` expands to
//! a dense matrix over the gathered sites, `BatchPhase` sweeps its control
//! toward each target (a single phase reduces to the pair kernel), and the
//! other fused families (`Multi2q`, `BatchRzz`, `DiagonalBatch`, `MultiFused`)
//! decompose into the single-site and adjacent-pair kernels.
//!
//! # When to prefer this backend
//!
//! - 1D circuits with limited entanglement growth.
//! - Variational circuits with hardware-efficient ansatz.
//! - Large qubit counts (50+) with low entanglement.
//!
//! # When NOT to use this backend
//!
//! - Circuits with high entanglement across the chain (many Hadamards + random CX).
//! - Small qubit counts where statevector is faster and exact.

#[cfg(feature = "gpu")]
use std::sync::Arc;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::{
    Backend, BasisSamples, NORM_CLAMP_MIN, dense_probability_len, dense_statevector_len, overlap,
    reserve_dense_output, schmidt,
};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
use crate::limits::ResolvedLimits;
use crate::pauli::PauliTerm;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod canonical;
mod depolarizing;
mod env;
mod gates;
mod linalg;
mod measure;
mod mitm_contract;
mod nsite;
mod routing;
mod sample;
pub(crate) mod stab_overlap;
mod svd;
#[cfg(any(feature = "parallel", test))]
mod tebd;
mod u1;

pub(crate) use env::MpsPauliAxis;
use env::mps_pauli_factors;
use gates::pair_entries;
use measure::require_weight;
#[cfg(test)]
pub(crate) use mitm_contract::MitmContractKernel;
pub(crate) use mitm_contract::{PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, SitePauliTerm};

// Benchmark-only surface: benches link the crate externally and cannot see
// pub(crate), so the SVD entry points are pub; doc(hidden) keeps them out of
// the rendered API.
#[cfg(feature = "parallel")]
#[doc(hidden)]
pub use svd::svd_faer;
pub(crate) use svd::svd_singular_values;
#[doc(hidden)]
pub use svd::{SvdResult, svd, svd_jacobi};

use svd::WeightSide;
pub(crate) use svd::{SvdWorkspace, ThinQr, svd_with_workspace};
pub(in crate::backend) use svd::{scratch_slice, truncated_svd_rank};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const DEFAULT_SVD_EPSILON: f64 = 1e-12;
/// Summed relative squared weight, in the unit of
/// [`MpsBackend::truncation_discarded`], at or under which a run reports
/// `Exact`: the weight of one singular value at the default threshold.
const EXACT_DISCARD_BOUND: f64 = DEFAULT_SVD_EPSILON * DEFAULT_SVD_EPSILON;
/// Bond dimension at or above which a threshold cut takes the orthogonality
/// center whatever it drops. The environment of an ungauged chain amplifies
/// what a cut sheds by its own conditioning, which grows with the bonds:
/// brickwork chains at bonds to 128 read 1e-15 from the statevector at every
/// threshold to 1e-12, while at bond 256 a 16-qubit chain read 2.8e-7 from
/// values dropped at 8.6e-16 of the largest, under [`SVD_RESOLUTION`], and
/// another seed read 1.0e-8 with nothing dropped at all.
const GAUGE_RANK: usize = 128;
/// Relative size under which a value dropped by a cut on a chain under
/// [`GAUGE_RANK`] is taken as the factorization's own rounding.
const SVD_RESOLUTION: f64 = 4.0 * f64::EPSILON;
#[cfg(feature = "parallel")]
const MIN_BOND_FOR_PAR: usize = 32;
/// Shot count at or above which native sampling splits the shot loop across
/// the Rayon pool; per-shot substreams keep the output identical either way.
#[cfg(feature = "parallel")]
const MIN_SHOTS_FOR_PAR: usize = 32;

pub(crate) fn check_density_workspace(k: usize, chi: usize, limits: &ResolvedLimits) -> Result<()> {
    check_contraction_workspace(
        k,
        chi,
        limits,
        "a reduced density matrix over the span these qubits occupy",
    )
}

fn check_contraction_workspace(
    k: usize,
    chi: usize,
    limits: &ResolvedLimits,
    operation: &str,
) -> Result<()> {
    // Transfer object, half-contracted form and successor over 4^k open index pairs.
    let workspace = (7 * (chi as u128).pow(2)) << (2 * k);
    if workspace > limits.mps_workspace_elements() {
        return Err(crate::backend::workspace_allocation_error(
            "mps", operation, workspace, limits,
        ));
    }
    Ok(())
}

type SiteTensor = crate::backend::tensor_linalg::ChainSite<Complex64>;

impl SiteTensor {
    fn new_zero_state() -> Self {
        Self {
            bond_left: 1,
            bond_right: 1,
            data: vec![ONE, ZERO],
        }
    }

    #[inline(always)]
    fn idx(&self, alpha: usize, i: usize, beta: usize) -> usize {
        alpha * (2 * self.bond_right) + i * self.bond_right + beta
    }
}

/// Isometry deviation [`MpsBackend::assert_gauge`] admits. A move refactorizes
/// the site it leaves, so the deviation is that factorization's own and does
/// not accumulate: 420 moves over the eight-site fixture in `tests/canonical_svd.rs`
/// take the worst site from 4.4e-16 to 1.1e-15.
#[cfg(test)]
const GAUGE_TOLERANCE: f64 = 1e-14;

/// Matrix Product State backend with bounded bond dimension.
pub struct MpsBackend {
    num_qubits: usize,
    max_bond_dim: usize,
    svd_epsilon: f64,
    sites: Vec<SiteTensor>,
    logical_to_site: Vec<usize>,
    site_to_logical: Vec<usize>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    truncation_discarded: f64,
    truncation_angle: f64,
    min_fidelity_estimate: Option<f64>,
    /// Site the chain is canonical about, or `None` when no gauge is
    /// recorded. `Some` claims that every site left of it is a left isometry
    /// and every site right of it a right isometry, which is what makes a
    /// cut's discarded singular weight the state's 2-norm error. The two-site
    /// path establishes it where a cut is going to happen and maintains it
    /// from there; a write that cannot hold the claim clears it.
    center: Option<usize>,
    /// Widest bond any cut has written since [`Backend::init`], which decides
    /// with [`GAUGE_RANK`] whether a threshold cut takes the center and is the
    /// peak the result reports through [`Backend::bond_report`]. Read as a
    /// high-water mark so the decision costs a compare per gate rather than a
    /// scan of the chain.
    bond_high_water: usize,
    /// `limits.mps_workspace_elements()` read once at construction, so the
    /// per-gate check is a field compare.
    workspace_cap: u128,
    limits: ResolvedLimits,
    /// Grow-only scratch for [`Self::apply_adjacent_two_qubit`], held across
    /// calls so the contraction buffers cost no allocation per gate.
    /// Every element of each call's window is written by assignment before
    /// any read, so stale contents never leak between calls.
    scratch_theta: Vec<Complex64>,
    scratch_mat: Vec<Complex64>,
    /// Steps [`MpsBackend::move_center`] has taken since construction, so a
    /// test can price the walk a gate order asks for.
    #[cfg(test)]
    center_steps: usize,
    /// Relative squared weight the walk's factorizations have left behind in
    /// the columns they dropped, so a test can hold the walk to its own
    /// rounding.
    #[cfg(test)]
    qr_discarded: f64,
    /// Grow-only scratch for one step of [`MpsBackend::move_center`], which
    /// runs one to three times per two-qubit gate once the center is
    /// maintained: the factorization buffers and the neighbour the step
    /// absorbs `R` into.
    qr: ThinQr,
    scratch_absorb: Vec<Complex64>,
    svd: SvdWorkspace,
    /// True only immediately after [`Backend::init`] before any state mutation,
    /// guarding entry into the `U(1)` block-sparse prefix accelerator.
    fresh_zero: bool,
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<GpuContext>>,
}

// Manual so clones start with empty scratch: the buffers are write-before-read
// and the stabilizer-rank path clones branch states per shot, so copying their
// contents would be pure memcpy waste.
impl Clone for MpsBackend {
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
            truncation_angle: self.truncation_angle,
            min_fidelity_estimate: self.min_fidelity_estimate,
            center: self.center,
            bond_high_water: self.bond_high_water,
            #[cfg(test)]
            center_steps: self.center_steps,
            #[cfg(test)]
            qr_discarded: self.qr_discarded,
            workspace_cap: self.workspace_cap,
            limits: self.limits,
            scratch_theta: Vec::new(),
            scratch_mat: Vec::new(),
            qr: ThinQr::default(),
            scratch_absorb: Vec::new(),
            svd: SvdWorkspace::default(),
            fresh_zero: self.fresh_zero,
            #[cfg(feature = "gpu")]
            gpu: self.gpu.clone(),
        }
    }
}

impl MpsBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64, max_bond_dim: usize) -> Self {
        Self::with_limits(seed, max_bond_dim, &ResolvedLimits::process_default())
    }

    pub(crate) fn max_bond_dim(&self) -> usize {
        self.max_bond_dim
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
            truncation_angle: 0.0,
            min_fidelity_estimate: limits.min_fidelity_estimate,
            center: None,
            bond_high_water: 1,
            #[cfg(test)]
            center_steps: 0,
            #[cfg(test)]
            qr_discarded: 0.0,
            workspace_cap: limits.mps_workspace_elements(),
            limits: *limits,
            scratch_theta: Vec::new(),
            scratch_mat: Vec::new(),
            qr: ThinQr::default(),
            scratch_absorb: Vec::new(),
            svd: SvdWorkspace::default(),
            fresh_zero: false,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Attach a [`GpuContext`] so large two-site SVDs offload to cuSOLVER when
    /// available, falling back to the host SVD path when cuSOLVER is absent or
    /// below the element threshold.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu = Some(context);
        self
    }

    /// Create an MPS backend that keeps every non-zero singular value.
    pub(crate) fn new_exact(seed: u64) -> Self {
        let mut backend = Self::new(seed, usize::MAX);
        backend.svd_epsilon = 0.0;
        backend
    }

    /// Set the relative singular-value truncation threshold: each SVD drops
    /// values at or below `epsilon` times the largest, booked in
    /// [`Self::truncation_discarded`].
    ///
    /// The default 1e-12 keeps every numerically meaningful value. A larger
    /// threshold trades fidelity for bond dimension, and at a fixed cap can
    /// lower the total discarded weight by cutting low-weight Schmidt tails
    /// before the cap discards real weight.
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

    /// Zero the cumulative SVD truncation weight and Fubini-Study angle. [`Backend::init`]
    /// does this, so a caller needs it only to scope the total to a sequence shorter than a
    /// run: the CAMPS T-gate path, which must reject silent truncation, brackets its
    /// sequence with this and [`Self::truncation_discarded`].
    ///
    /// [`Backend::init`]: crate::backend::Backend::init
    pub fn reset_truncation_tracking(&mut self) {
        self.truncation_discarded = 0.0;
        self.truncation_angle = 0.0;
    }

    /// Cumulative fraction of the state's squared weight discarded by SVD
    /// truncation since [`Backend::init`] or the last
    /// [`Self::reset_truncation_tracking`].
    ///
    /// The unit is squared: a cut that moves the state by `d` in the 2-norm
    /// books `d * d`, so a total of 1e-24 answers for a distance of 1e-12 and
    /// for an infidelity of 1e-24. Comparing it against a distance reads
    /// twelve orders too small.
    ///
    /// At the default threshold a meaningful value means the bond cap discarded
    /// real weight; after [`Self::set_svd_epsilon`] both sources contribute.
    ///
    /// A cut that can lose weight first moves the orthogonality center onto its
    /// own sites via exact thin-QR gauge sweeps so what it books is the error
    /// it made rather than a figure against a non-orthogonal environment. This
    /// covers every cut that can reach the bond cap, every threshold cut once
    /// chain bonds grow past the small-rank threshold, any smaller-rank
    /// threshold cut that would drop a singular value resolvable above SVD
    /// precision, and every cut on a chain already carrying a center (for
    /// instance after a measurement). Because the gauge sweep uses exact QR
    /// factorizations, moving the center never truncates or books discard.
    ///
    /// For a certified compositional bound across multiple SVDs, use
    /// [`Self::fidelity_lower_bound`] or [`Self::truncation_2norm_bound`].
    ///
    /// Truncation does not renormalize the chain. Every read rescales instead:
    /// expectation values, shot sampling, the probability terminal and
    /// [`Self::export_statevector`] all describe the normalized state.
    ///
    /// [`Backend::init`]: crate::backend::Backend::init
    pub fn truncation_discarded(&self) -> f64 {
        self.truncation_discarded
    }

    /// Cumulative Fubini-Study truncation angle in radians since [`Backend::init`] or the
    /// last [`Self::reset_truncation_tracking`], summing `arcsin(sqrt(d_i))` over each
    /// truncating SVD.
    ///
    /// [`Backend::init`]: crate::backend::Backend::init
    pub fn truncation_angle(&self) -> f64 {
        self.truncation_angle
    }

    /// Certified upper bound on the pure-state 2-norm error `||psi - psi_hat||_2` (up to
    /// global phase) accumulated by SVD truncation since [`Backend::init`] or the last
    /// [`Self::reset_truncation_tracking`].
    ///
    /// [`Backend::init`]: crate::backend::Backend::init
    pub fn truncation_2norm_bound(&self) -> f64 {
        if self.truncation_angle >= std::f64::consts::FRAC_PI_2 {
            return std::f64::consts::SQRT_2;
        }
        2.0 * (self.truncation_angle * 0.5).sin()
    }

    /// Certified lower bound on the pure-state fidelity `|<psi|psi_hat>|^2`, computed as
    /// `cos^2(min(Theta, pi/2))` from [`Self::truncation_angle`].
    pub fn fidelity_lower_bound(&self) -> f64 {
        if self.truncation_angle >= std::f64::consts::FRAC_PI_2 {
            return 0.0;
        }
        let c = self.truncation_angle.cos();
        c * c
    }

    pub(super) fn record_svd_truncation(&mut self, chi_kept: usize) {
        let singular_values = &self.svd.result.s;
        if chi_kept >= singular_values.len() {
            return;
        }
        let total: f64 = singular_values.iter().map(|s| s * s).sum();
        if total <= 0.0 {
            return;
        }
        let discarded: f64 = singular_values[chi_kept..].iter().map(|s| s * s).sum();
        let d = discarded / total;
        self.truncation_discarded += d;
        self.truncation_angle += d.clamp(0.0, 1.0).sqrt().asin();
    }

    #[inline(always)]
    pub(super) fn check_min_fidelity(&self) -> Result<()> {
        let Some(floor) = self.min_fidelity_estimate else {
            return Ok(());
        };
        let bound = self.fidelity_lower_bound();
        if bound < floor || (floor == 1.0 && self.truncation_discarded > EXACT_DISCARD_BOUND) {
            return Err(self.min_fidelity_error(bound, floor));
        }
        Ok(())
    }

    #[cold]
    fn min_fidelity_error(&self, estimate: f64, floor: f64) -> crate::error::PrismError {
        let reason = if estimate >= 0.999_999_5 {
            format!(
                "MPS truncation fidelity estimate {estimate:.6} (discarded {:.3e}) fell below \
                 min_fidelity_estimate floor {floor}; raise max_bond_dim or lower the floor",
                self.truncation_discarded
            )
        } else {
            format!(
                "MPS truncation fidelity estimate {estimate:.6} fell below \
                 min_fidelity_estimate floor {floor}; raise max_bond_dim or lower the floor"
            )
        };
        crate::error::PrismError::IncompatibleBackend {
            backend: "Mps".to_string(),
            reason,
        }
    }

    /// Widest bond the chain holds now, 1 for a product state. The run's peak
    /// is `Backend::bond_report`.
    pub fn current_max_bond_dim(&self) -> usize {
        self.sites.iter().map(|s| s.bond_right).max().unwrap_or(1)
    }

    /// Restore the internal MPS site order to logical qubit order without
    /// changing the represented logical state.
    #[cfg(test)]
    pub(crate) fn canonicalize_logical_order(&mut self) -> Result<()> {
        let target: Vec<usize> = (0..self.num_qubits).collect();
        self.align_to_layout(&target)
    }

    /// Reorder sites by virtual SWAPs until `self.site_to_logical` matches
    /// `target_site_to_logical`.
    fn align_to_layout(&mut self, target_site_to_logical: &[usize]) -> Result<()> {
        let swap_mat = Gate::Swap.matrix_4x4();
        for (target_site, &logical) in target_site_to_logical.iter().enumerate() {
            while self.site_to_logical[target_site] != logical {
                let site = self.logical_to_site[logical];
                debug_assert!(site > target_site);
                self.apply_virtual_swap(site - 1, &swap_mat)?;
            }
        }
        Ok(())
    }

    /// Site currently hosting logical qubit `q`. SWAP routing changes this
    /// mapping: non-adjacent two-qubit gates run as chains of nearest-neighbour
    /// SWAPs and grow bond dimension in proportion to site distance. CAMPS
    /// anchor selection uses this to score candidate cascades.
    pub(crate) fn site_for_qubit(&self, q: usize) -> usize {
        self.logical_to_site[q]
    }

    /// Whether `P(q = |1⟩) = (1 − Re⟨Z_q⟩)/2` is below `tol`. For a qubit just
    /// disentangled by an OFD cascade, this is the qubit being in the pure `|0⟩`
    /// state on its site.
    pub(crate) fn is_qubit_in_zero_state(&self, q: usize, tol: f64) -> Result<bool> {
        let z = self.pauli_expectation(&[(q, MpsPauliAxis::Z)])?;
        let p_one = 0.5 * (1.0 - z.re);
        Ok(p_one < tol)
    }

    /// Logical qubit currently hosted at `site`.
    #[inline(always)]
    pub(crate) fn logical_at_site(&self, site: usize) -> usize {
        self.site_to_logical[site]
    }

    /// Current bond dimension between `bond` and `bond + 1`.
    #[inline(always)]
    pub(crate) fn bond_dim(&self, bond: usize) -> usize {
        self.sites[bond].bond_right
    }

    /// Local O(chi^2) check that the `|1>` slice of `qubit`'s site tensor vanishes
    /// relative to the `|0>` slice, guaranteeing `qubit` is in pure `|0>` without
    /// contracting environments.
    pub(crate) fn is_site_strictly_zero(&self, qubit: usize, tol_sq: f64) -> bool {
        let t = &self.sites[self.logical_to_site[qubit]];
        let br = t.bond_right;
        let mut w0 = 0.0f64;
        let mut w1 = 0.0f64;
        for alpha in 0..t.bond_left {
            let base = alpha * (2 * br);
            for beta in 0..br {
                w0 += t.data[base + beta].norm_sqr();
                w1 += t.data[base + br + beta].norm_sqr();
            }
        }
        w0 > 0.0 && w1 <= tol_sq * w0
    }

    /// Local state vector `[a0, a1]` when `qubit`'s site is unentangled (`bond_left == 1`
    /// and `bond_right == 1`), or `None` otherwise.
    pub(crate) fn site_product_vector(&self, qubit: usize) -> Option<[Complex64; 2]> {
        let t = &self.sites[self.logical_to_site[qubit]];
        if t.bond_left == 1 && t.bond_right == 1 {
            Some([t.data[0], t.data[1]])
        } else {
            None
        }
    }

    /// Apply a single-qubit unitary to `qubit` in place without boxing a `Gate::Fused`.
    pub(crate) fn apply_single_qubit_unitary(&mut self, qubit: usize, u: &[[Complex64; 2]; 2]) {
        let site = self.site_for_logical(qubit);
        self.apply_single_qubit_gate(site, u);
    }

    /// Put the orthogonality center on `(left_site, left_site + 1)` and contract both
    /// sites into `scratch_theta` with shape `(bl, 4, br)`, returning the slice and bond
    /// dimensions.
    pub(crate) fn contract_two_site_for_disentangle(
        &mut self,
        left_site: usize,
    ) -> (&[Complex64], usize, usize) {
        let _ = self.prepare_center(left_site);
        let right_site = left_site + 1;
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;
        let len = bl * 4 * br;
        let theta = scratch_slice(&mut self.scratch_theta, len);
        crate::backend::gemm::gemm_nn(
            theta,
            &self.sites[left_site].data,
            &self.sites[right_site].data,
            bl * 2,
            bond_mid,
            2 * br,
        );
        (&self.scratch_theta[..len], bl, br)
    }

    /// Apply an optional 4x4 unitary (with `left_site` as the first qubit, or `None` for
    /// identity) directly to the two-site tensor already contracted into `scratch_theta`
    /// by [`Self::contract_two_site_for_disentangle`], then SVD-split and update both sites.
    pub(crate) fn apply_adjacent_two_qubit_from_contracted_theta(
        &mut self,
        gate: Option<&[[Complex64; 4]; 4]>,
        left_site: usize,
    ) -> Result<()> {
        self.fresh_zero = false;
        let right_site = left_site + 1;
        debug_assert!(
            self.center == Some(left_site) || self.center == Some(right_site),
            "contract_two_site_for_disentangle must place the center on the pair"
        );
        let bl = self.sites[left_site].bond_left;
        let bond_mid = self.sites[left_site].bond_right;
        let br = self.sites[right_site].bond_right;
        let workspace = 20u128 * bl as u128 * br as u128 + 2u128 * bond_mid as u128 * br as u128;
        if workspace > self.workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "two-qubit gate application",
                workspace,
                &self.limits,
            ));
        }
        let weight = if self.center == Some(left_site) {
            WeightSide::Right
        } else {
            WeightSide::Left
        };
        let ok = self.split_contracted_two_site(gate, left_site, weight, true)?;
        debug_assert!(ok);
        Ok(())
    }

    /// Compress an uncompressed MPO span `[first..=last]` left-to-right via exact
    /// one-site SVDs (dropping only numerical-zero singular values, never clamping to
    /// `max_bond_dim`), moving the orthogonality center from `first` to `last`.
    pub(crate) fn compress_span_exact(&mut self, first: usize, last: usize) -> Result<()> {
        self.fresh_zero = false;
        debug_assert_eq!(self.center, Some(first));
        debug_assert!(first < last);
        let eps = self.svd_epsilon.clamp(SVD_RESOLUTION, DEFAULT_SVD_EPSILON);

        for s in first..last {
            let bl = self.sites[s].bond_left;
            let bond_mid = self.sites[s].bond_right;
            let br = self.sites[s + 1].bond_right;

            if bond_mid == 1 {
                let norm_sq: f64 = self.sites[s].data.iter().map(Complex64::norm_sqr).sum();
                if norm_sq > 0.0 {
                    let norm = norm_sq.sqrt();
                    let inv = 1.0 / norm;
                    for v in &mut self.sites[s].data {
                        *v *= inv;
                    }
                    for v in &mut self.sites[s + 1].data {
                        *v *= norm;
                    }
                }
                continue;
            }

            let rows = bl * 2;
            let cols = bond_mid;
            let workspace = 5u128 * rows as u128 * cols as u128 + 2u128 * cols as u128 * br as u128;
            if workspace > self.workspace_cap {
                return Err(crate::backend::workspace_allocation_error(
                    "camps",
                    "MPO span compression",
                    workspace,
                    &self.limits,
                ));
            }

            let mat = scratch_slice(&mut self.scratch_mat, rows * cols);
            let src = &self.sites[s].data;
            for r in 0..rows {
                let row_base = r * cols;
                for c in 0..cols {
                    mat[c * rows + r] = src[row_base + c];
                }
            }
            svd_with_workspace(&mut self.svd, &self.scratch_mat[..rows * cols], rows, cols);
            let chi_new = truncated_svd_rank(&self.svd.result.s, eps, usize::MAX);
            self.record_svd_truncation(chi_new);
            self.check_min_fidelity()?;

            let mut left_data = std::mem::take(&mut self.sites[s].data);
            svd::fill_isometry_site_data(
                &mut left_data,
                &self.svd.result.u,
                self.svd.result.u_rows,
                bl,
                chi_new,
            );
            self.sites[s] = SiteTensor {
                bond_left: bl,
                bond_right: chi_new,
                data: left_data,
            };

            let svt = scratch_slice(&mut self.scratch_theta, chi_new * cols);
            let svd_result = &self.svd.result;
            for r in 0..chi_new {
                let sr = svd_result.s[r];
                let src_base = r * svd_result.vt_cols;
                let dst_base = r * cols;
                for c in 0..cols {
                    svt[dst_base + c] = svd_result.vt[src_base + c] * sr;
                }
            }

            let right_len = chi_new * 2 * br;
            let absorb = scratch_slice(&mut self.scratch_absorb, right_len);
            crate::backend::gemm::gemm_nn(
                absorb,
                &self.scratch_theta[..chi_new * cols],
                &self.sites[s + 1].data,
                chi_new,
                cols,
                2 * br,
            );
            self.sites[s + 1].bond_left = chi_new;
            self.sites[s + 1].data.resize(right_len, ZERO);
            self.sites[s + 1]
                .data
                .copy_from_slice(&self.scratch_absorb[..right_len]);
            self.bond_high_water = self.bond_high_water.max(chi_new.min(self.max_bond_dim));
        }

        self.center = Some(last);
        Ok(())
    }

    /// Overwrite this MPS state's site tensors and layout from `src`, reusing allocated
    /// site and scratch buffers across repeated shots.
    pub(crate) fn copy_state_from(&mut self, src: &Self) {
        self.num_qubits = src.num_qubits;
        self.max_bond_dim = src.max_bond_dim;
        self.svd_epsilon = src.svd_epsilon;
        if self.sites.len() != src.sites.len() {
            self.sites.clone_from(&src.sites);
        } else {
            for (dst, s) in self.sites.iter_mut().zip(&src.sites) {
                dst.bond_left = s.bond_left;
                dst.bond_right = s.bond_right;
                dst.data.clone_from(&s.data);
            }
        }
        self.logical_to_site.clone_from(&src.logical_to_site);
        self.site_to_logical.clone_from(&src.site_to_logical);
        self.truncation_discarded = src.truncation_discarded;
        self.truncation_angle = src.truncation_angle;
        self.min_fidelity_estimate = src.min_fidelity_estimate;
        self.center = src.center;
        self.bond_high_water = src.bond_high_water;
        self.fresh_zero = src.fresh_zero;
    }

    /// Apply the exact bond-2 MPO `cos_half * I + neg_i_sin_half * prod P_s` across
    /// `site_paulis` (sorted ascending by site index, length at least 2) without
    /// truncating, then shift the orthogonality center to the first site via exact QR.
    pub(crate) fn apply_pauli_rotation_mpo_uncompressed(
        &mut self,
        site_paulis: &[(usize, MpsPauliAxis)],
        cos_half: f64,
        neg_i_sin_half: Complex64,
    ) -> Result<(usize, usize)> {
        self.fresh_zero = false;
        debug_assert!(site_paulis.len() >= 2);
        let first = site_paulis[0].0;
        let last = site_paulis[site_paulis.len() - 1].0;
        debug_assert!(first < last);

        // Place orthogonality center at `last` so sites outside `[first..=last]` keep
        // exact left/right isometries across the MPO update.
        match self.center {
            Some(_) => self.move_center(last),
            None => self.establish_center(last),
        }

        let mut axes = vec![None; last - first + 1];
        for &(site, axis) in site_paulis {
            axes[site - first] = Some(axis);
        }

        // Check workspace budget for the doubled site tensors before allocating.
        let mut total_elems = 0u128;
        for s in first..=last {
            let bl = self.sites[s].bond_left as u128;
            let br = self.sites[s].bond_right as u128;
            let mult = if s == first || s == last { 2 } else { 4 };
            total_elems = total_elems.saturating_add(mult * 2 * bl * br);
        }
        if total_elems > self.workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "camps",
                "Pauli rotation MPO application",
                total_elems,
                &self.limits,
            ));
        }

        let a = Complex64::new(cos_half, 0.0);
        let b = neg_i_sin_half;
        let apply_p = |axis: Option<MpsPauliAxis>, v0: Complex64, v1: Complex64| match axis {
            None => (v0, v1),
            Some(MpsPauliAxis::X) => (v1, v0),
            Some(MpsPauliAxis::Y) => (Complex64::new(v1.im, -v1.re), Complex64::new(-v0.im, v0.re)),
            Some(MpsPauliAxis::Z) => (v0, -v1),
        };

        for s in first..=last {
            let old = &self.sites[s];
            let bl = old.bond_left;
            let br = old.bond_right;
            let axis = axes[s - first];

            if s == first {
                let new_br = 2 * br;
                let mut data = vec![ZERO; bl * 2 * new_br];
                for alpha in 0..bl {
                    let old_base = alpha * (2 * br);
                    let new_base = alpha * (2 * new_br);
                    for beta in 0..br {
                        let v0 = old.data[old_base + beta];
                        let v1 = old.data[old_base + br + beta];
                        let (p0, p1) = apply_p(axis, v0, v1);
                        data[new_base + beta] = a * v0;
                        data[new_base + new_br + beta] = a * v1;
                        data[new_base + br + beta] = b * p0;
                        data[new_base + new_br + br + beta] = b * p1;
                    }
                }
                self.sites[s] = SiteTensor {
                    bond_left: bl,
                    bond_right: new_br,
                    data,
                };
            } else if s == last {
                let new_bl = 2 * bl;
                let mut data = vec![ZERO; new_bl * 2 * br];
                for alpha in 0..bl {
                    let old_base = alpha * (2 * br);
                    let top_base = alpha * (2 * br);
                    let bot_base = (bl + alpha) * (2 * br);
                    for beta in 0..br {
                        let v0 = old.data[old_base + beta];
                        let v1 = old.data[old_base + br + beta];
                        let (p0, p1) = apply_p(axis, v0, v1);
                        data[top_base + beta] = v0;
                        data[top_base + br + beta] = v1;
                        data[bot_base + beta] = p0;
                        data[bot_base + br + beta] = p1;
                    }
                }
                self.sites[s] = SiteTensor {
                    bond_left: new_bl,
                    bond_right: br,
                    data,
                };
            } else {
                let new_bl = 2 * bl;
                let new_br = 2 * br;
                let mut data = vec![ZERO; new_bl * 2 * new_br];
                for alpha in 0..bl {
                    let old_base = alpha * (2 * br);
                    let top_base = alpha * (2 * new_br);
                    let bot_base = (bl + alpha) * (2 * new_br);
                    for beta in 0..br {
                        let v0 = old.data[old_base + beta];
                        let v1 = old.data[old_base + br + beta];
                        let (p0, p1) = apply_p(axis, v0, v1);
                        data[top_base + beta] = v0;
                        data[top_base + new_br + beta] = v1;
                        data[bot_base + br + beta] = p0;
                        data[bot_base + new_br + br + beta] = p1;
                    }
                }
                self.sites[s] = SiteTensor {
                    bond_left: new_bl,
                    bond_right: new_br,
                    data,
                };
            }
        }

        // Exact QR sweep right-to-left restores right-canonical form on `(first..=last]`,
        // leaving the orthogonality center at `first`.
        for s in (first + 1..=last).rev() {
            self.shift_center_left(s);
        }
        self.center = Some(first);
        Ok((first, last))
    }

    #[inline(always)]
    fn site_for_logical(&self, qubit: usize) -> usize {
        self.logical_to_site[qubit]
    }

    #[inline(always)]
    fn logical_for_site(&self, site: usize) -> usize {
        self.site_to_logical[site]
    }

    fn swap_layout_labels(&mut self, left_site: usize) {
        self.fresh_zero = false;
        let left_logical = self.site_to_logical[left_site];
        let right_logical = self.site_to_logical[left_site + 1];
        self.site_to_logical.swap(left_site, left_site + 1);
        self.logical_to_site[left_logical] = left_site + 1;
        self.logical_to_site[right_logical] = left_site;
    }

    fn apply_virtual_swap(
        &mut self,
        left_site: usize,
        swap_mat: &[[Complex64; 4]; 4],
    ) -> Result<()> {
        self.apply_adjacent_two_qubit(swap_mat, left_site, true)?;
        self.swap_layout_labels(left_site);
        Ok(())
    }
}

impl crate::backend::sealed::Sealed for MpsBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            pauli_rotation: true,
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::Mps(self)
    }

    fn damping_probability(&mut self, qubit: usize) -> Option<Result<f64>> {
        let site = self.site_for_logical(qubit);
        Some(self.born_weights(site).map(|[w0, w1]| w1 / (w0 + w1)))
    }

    fn as_mps_mut(&mut self) -> Option<&mut MpsBackend> {
        Some(self)
    }

    fn depolarizing_1q_trajectory(
        &mut self,
        qubit: usize,
        px: f64,
        py: f64,
        pz: f64,
        rng: &mut ChaCha8Rng,
    ) -> Option<Result<()>> {
        self.try_depolarizing_1q(qubit, px, py, pz, rng)
    }

    fn depolarizing_2q_trajectory(
        &mut self,
        q0: usize,
        q1: usize,
        p: f64,
        rng: &mut ChaCha8Rng,
    ) -> Option<Result<()>> {
        self.try_depolarizing_2q_toward(q0, q1, p, None, rng)
    }
}

impl Backend for MpsBackend {
    fn name(&self) -> &'static str {
        "mps"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Mps
    }

    /// A run whose [`Self::truncation_discarded`] stays at or under
    /// `EXACT_DISCARD_BOUND` reports `Exact` at any bond cap; past it, the run
    /// reports `Approximate` with [`Self::fidelity_lower_bound`].
    fn exactness(&self) -> crate::metadata::Exactness {
        if self.truncation_discarded <= EXACT_DISCARD_BOUND {
            return crate::metadata::Exactness::Exact;
        }
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(self.fidelity_lower_bound()),
        }
    }

    fn bond_report(&self) -> Option<crate::metadata::BondReport> {
        Some(crate::metadata::BondReport {
            peak: self.bond_high_water,
            cap: self.max_bond_dim,
        })
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.limits.validate()?;
        self.num_qubits = num_qubits;
        self.truncation_discarded = 0.0;
        self.truncation_angle = 0.0;
        self.center = None;
        self.bond_high_water = 1;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        self.sites = (0..num_qubits)
            .map(|_| SiteTensor::new_zero_state())
            .collect();
        self.logical_to_site = (0..num_qubits).collect();
        self.site_to_logical = (0..num_qubits).collect();
        self.fresh_zero = true;
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        self.fresh_zero = false;
        match instruction {
            Instruction::Gate { gate, targets } => {
                let list = matches!(gate, Gate::Multi2q(_) | Gate::BatchRzz(_));
                if list && pair_entries(instruction) > 0 {
                    self.apply_by_center(std::slice::from_ref(instruction))?;
                } else {
                    self.dispatch_gate(gate, targets)?;
                }
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.apply_measure(self.site_for_logical(*qubit), *classical_bit)?;
            }
            Instruction::Reset { qubit } => {
                self.apply_reset(self.site_for_logical(*qubit))?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("Mps", label));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        if instructions.is_empty() {
            return Ok(());
        }
        let mut remaining = instructions;
        if let Some(consumed) = self.try_apply_u1_prefix(instructions)? {
            remaining = &instructions[consumed..];
            if remaining.is_empty() {
                return Ok(());
            }
        }
        if self.fresh_zero
            && let Some(order) =
                crate::circuit::reorder::recover_1d_order(self.num_qubits, remaining, None)
        {
            self.logical_to_site = order.old_to_new;
            self.site_to_logical = order.new_to_old;
        }
        self.fresh_zero = false;
        #[cfg(feature = "parallel")]
        return self.apply_instructions_dense(remaining);
        #[cfg(not(feature = "parallel"))]
        self.apply_by_center(remaining)
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.fresh_zero = false;
        self.apply_reset(self.site_for_logical(qubit))
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        self.fresh_zero = false;
        let site = self.site_for_logical(qubit);
        self.invalidate_center_unless(site);
        self.apply_single_qubit_gate(site, matrix);
        Ok(())
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        Ok(self.reduced_density_site(self.site_for_logical(qubit)))
    }

    /// Contracted out of the chain rather than traced out of a vector: with the
    /// center inside the span, the sites on either side of it collapse to
    /// identities and one sweep carries a transfer object that grows fourfold
    /// per kept site. The sweep indexes by chain position, so a SWAP-routed
    /// layout is permuted back into the requested qubit order at the end.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let k = subsystem.len();
        let dim =
            crate::backend::reduced_density::reduced_density_side(self.name(), k, &self.limits)?;

        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by_key(|&i| self.site_for_logical(subsystem[i]));
        let sites: Vec<usize> = order
            .iter()
            .map(|&i| self.site_for_logical(subsystem[i]))
            .collect();

        let (first, last) = (sites[0], sites[k - 1]);
        let chi = self.sites[first..=last]
            .iter()
            .fold(1usize, |chi, t| chi.max(t.bond_left).max(t.bond_right));
        check_density_workspace(k, chi, &self.limits)?;

        let end = self.sites.len() - 1;
        match self.center {
            Some(at) => self.move_center(at.clamp(first, last)),
            None if first <= end - last => self.establish_center(first),
            None => self.establish_center(last),
        }
        let contracted = self.reduced_density_sites(&sites);

        // Bit `k - 1 - j` of a contracted index is the site at position `j`,
        // which hosts `subsystem[order[j]]` and so becomes bit `order[j]`.
        let permuted: Vec<usize> = (0..dim)
            .map(|t| {
                (0..k)
                    .filter(|&j| (t >> (k - 1 - j)) & 1 == 1)
                    .fold(0, |index, j| index | (1 << order[j]))
            })
            .collect();
        let mut rho = vec![ZERO; dim * dim];
        for (t, row) in contracted.chunks_exact(dim).enumerate() {
            for (tp, &amp) in row.iter().enumerate() {
                rho[permuted[t] * dim + permuted[tp]] = amp;
            }
        }
        crate::backend::reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    /// The one-SVD route when the subsystem is a run of sites at either end
    /// of the chain; otherwise the eigenvalues of the reduced density matrix
    /// over the smaller side of the cut, under the dense cap. The chain order
    /// is never re-sorted for it.
    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let n = self.num_qubits;
        let mut sites: Vec<usize> = subsystem
            .iter()
            .map(|&q| self.site_for_logical(q))
            .collect();
        sites.sort_unstable();
        let k = sites.len();
        if sites[k - 1] - sites[0] + 1 == k {
            if sites[0] == 0 {
                return Ok(self.schmidt_values_at_bond(k - 1));
            }
            if sites[k - 1] == n - 1 {
                return Ok(self.schmidt_values_at_bond(sites[0] - 1));
            }
        }
        if 2 * k > n {
            let mut inside = vec![false; n];
            for &site in &sites {
                inside[site] = true;
            }
            sites = (0..n).filter(|&site| !inside[site]).collect();
        }
        self.schmidt_values_by_reduced_density(&sites)
    }

    /// [`MpsBackend::inner_product`] in `O(n chi^3)` with no width cap. When
    /// virtual SWAPs left the two chains in different site orders, a clone of
    /// the narrower chain is aligned to the other's layout first.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::Mps(chain) = other.backend_ref()
            && chain.num_qubits == self.num_qubits
        {
            if chain.logical_to_site == self.logical_to_site {
                let inner = self.inner_product(chain)?;
                let left = self.inner_product(self)?.re;
                let right = chain.inner_product(chain)?.re;
                return Ok(overlap::normalized(inner.norm_sqr(), left, right));
            }
            if self.current_max_bond_dim() <= chain.current_max_bond_dim() {
                let mut aligned = self.clone();
                aligned.max_bond_dim = usize::MAX;
                aligned.svd_epsilon = aligned
                    .svd_epsilon
                    .clamp(SVD_RESOLUTION, DEFAULT_SVD_EPSILON);
                aligned.min_fidelity_estimate = None;
                aligned.align_to_layout(&chain.site_to_logical)?;
                let inner = aligned.inner_product(chain)?;
                let left = aligned.inner_product(&aligned)?.re;
                let right = chain.inner_product(chain)?.re;
                return Ok(overlap::normalized(inner.norm_sqr(), left, right));
            }
            let mut aligned = chain.clone();
            aligned.max_bond_dim = usize::MAX;
            aligned.svd_epsilon = aligned
                .svd_epsilon
                .clamp(SVD_RESOLUTION, DEFAULT_SVD_EPSILON);
            aligned.min_fidelity_estimate = None;
            aligned.align_to_layout(&self.site_to_logical)?;
            let inner = self.inner_product(&aligned)?;
            let left = self.inner_product(self)?.re;
            let right = aligned.inner_product(&aligned)?.re;
            return Ok(overlap::normalized(inner.norm_sqr(), left, right));
        }
        if let crate::backend::BackendRef::Stabilizer(tableau) = other.backend_ref()
            && tableau.num_qubits() == self.num_qubits
        {
            let (xz, phase) = tableau.stabilizer_rows()?;
            let (ov, _) = stab_overlap::mps_stabilizer_overlap_sq(
                self,
                &xz,
                &phase,
                self.num_qubits,
                self.max_bond_dim,
            )?;
            return Ok(ov);
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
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
        self.expand_dense(&mut probs, |amp| amp.norm_sqr());
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Sequential conditional sampling over the chain: moves the orthogonality
    /// center to site 0 so every right environment is the identity, then draws
    /// each shot in `O(n·χ²)` work without allocating or contracting right
    /// environment matrices.
    ///
    /// Each shot draws from its own ChaCha8 substream keyed on `(seed, shot)`
    /// (streams 2 and up: 0 is the backend's own draw stream, 1 the
    /// trajectory noise stream), so the sampled words are identical at any
    /// thread count and the shot loop parallelizes at or above
    /// `MIN_SHOTS_FOR_PAR`.
    ///
    /// Sites are visited left to right and each bit is recorded against the
    /// logical qubit currently hosted there.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let n = self.num_qubits;
        let mut samples = BasisSamples::new(num_shots, n);
        if n == 0 {
            return Ok(samples);
        }

        if self.center.is_some() {
            self.move_center(0);
        } else {
            self.establish_center(0);
        }

        let mut first = vec![ZERO; 2 * self.sites[0].bond_right];
        require_weight(self.site_conditional_weights_canonical(0, &[ONE], &mut first))?;
        let max_bond = self
            .sites
            .iter()
            .map(|site| site.bond_left.max(site.bond_right))
            .max()
            .unwrap_or(1);

        let words_per_shot = samples.words_per_shot();
        let sample_shot =
            |shot: usize, shot_words: &mut [u64], left: &mut [Complex64], w: &mut [Complex64]| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(shot as u64 + 2);
                left[0] = ONE;
                left[1..].fill(ZERO);
                for site in 0..n {
                    let br = self.sites[site].bond_right;
                    let prob = self.site_conditional_weights_canonical(site, left, w);

                    let total = prob[0] + prob[1];
                    let prob_one = if total > 0.0 {
                        (prob[1] / total).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let outcome = usize::from(rng.random::<f64>() < prob_one);
                    if outcome == 1 {
                        let qubit = self.logical_for_site(site);
                        shot_words[qubit / 64] |= 1u64 << (qubit % 64);
                    }

                    let scale = 1.0 / prob[outcome].max(NORM_CLAMP_MIN).sqrt();
                    left[..br].copy_from_slice(&w[outcome * br..(outcome + 1) * br]);
                    for value in &mut left[..br] {
                        *value *= scale;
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
                    || (vec![ZERO; max_bond], vec![ZERO; 2 * max_bond]),
                    |(left, w), (shot, shot_words)| sample_shot(shot, shot_words, left, w),
                );
            return Ok(samples);
        }

        let mut left = vec![ZERO; max_bond];
        let mut w = vec![ZERO; 2 * max_bond];
        for shot in 0..num_shots {
            let start = shot * words_per_shot;
            sample_shot(
                shot,
                &mut samples.words_mut()[start..start + words_per_shot],
                &mut left,
                &mut w,
            );
        }
        Ok(samples)
    }

    /// With two or more observables, identity environments are swept once in
    /// each direction and shared, so an observable contracts only the sites
    /// between its first and last
    /// non-identity factor: a single-qubit observable costs no environment
    /// step at all. Divided by `⟨ψ|ψ⟩` because a truncated chain is not exactly
    /// normalized.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        if self.num_qubits == 0 {
            return Ok(vec![1.0; observables.len()]);
        }
        let compute = || {
            if observables.len() < 2 {
                // One observable costs the same two sweeps either way, and keeping
                // the plain contraction here leaves a route that shares no code
                // with the windowed one for a test to compare against.
                let norm = self.pauli_expectation(&[])?.re;
                return observables
                    .iter()
                    .map(|observable| {
                        let value = self.pauli_expectation(&mps_pauli_factors(observable))?;
                        Ok(if norm == 0.0 { 0.0 } else { value.re / norm })
                    })
                    .collect();
            }
            self.windowed_pauli_expectations(observables)
        };
        #[cfg(feature = "parallel")]
        return crate::backend::hybrid::on_narrow_pool(self.env_uses_faer(), compute);
        #[cfg(not(feature = "parallel"))]
        compute()
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        self.export_statevector_with_dim(dim, "statevector export")
    }
}

impl MpsBackend {
    pub(crate) fn export_statevector_with_dim(
        &self,
        dim: usize,
        operation: &str,
    ) -> Result<Vec<Complex64>> {
        let mut state = Vec::new();
        reserve_dense_output(&mut state, dim, self.name(), operation)?;
        state.resize(dim, ZERO);
        self.expand_dense(&mut state, |amp| amp);
        Ok(state)
    }
}

#[cfg(test)]
mod tests;
