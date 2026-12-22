//! Super-site statevector tensor network for clustered and modular quantum circuits.
//!
//! Represents an `N`-qubit state as a coarse-grained Matrix Product State whose sites
//! are dense `b`-qubit statevector patches. Intra-patch gates fuse and run through
//! [`StatevectorBackend`]; inter-patch two-qubit gates use exact operator Schmidt
//! decomposition and canonical-gauge bond compression via tall-skinny Householder QR.
//! [`SuperSiteState::new_with_gpu`] keeps the patches on a device and compresses bonds by
//! Cholesky QR on Gram matrices accumulated in double-double arithmetic.

#[cfg(feature = "gpu")]
mod dd;
#[cfg(feature = "gpu")]
mod gpu;
mod tsqr;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::Backend;
use crate::backend::mps::{SvdWorkspace, svd_with_workspace};
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::fusion::fuse_circuit;
use crate::circuit::{Circuit, Instruction, SmallVec};
use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::gates::{Gate, swap_qubit_order_4x4};
use crate::limits::{LimitSource, ResolvedLimits};
use crate::pauli::{PauliAxis, PauliTerm};
use tsqr::{operator_schmidt_2q, tsqr_tall_skinny};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const MAX_PATCH_QUBITS: usize = 24;
const DEFAULT_MAX_BOND_DIM: usize = 16;
const DEFAULT_SVD_EPSILON: f64 = 1e-12;
const DEFAULT_MAX_MEMORY_BYTES: usize = 4 * 1024 * 1024 * 1024;
const BYTES_PER_COMPLEX: usize = std::mem::size_of::<Complex64>();

/// Configuration for [`SuperSiteState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuperSiteOptions {
    /// Maximum inter-patch bond dimension allowed on any cut.
    pub max_bond_dim: usize,
    /// Relative singular-value truncation tolerance (`0.0` keeps all non-negligible terms).
    pub svd_epsilon: f64,
    /// Optional resting amplitude memory cap in bytes across all super-site tensors.
    pub max_memory_bytes: Option<usize>,
}

impl Default for SuperSiteOptions {
    fn default() -> Self {
        Self {
            max_bond_dim: DEFAULT_MAX_BOND_DIM,
            svd_epsilon: DEFAULT_SVD_EPSILON,
            max_memory_bytes: Some(DEFAULT_MAX_MEMORY_BYTES),
        }
    }
}

impl SuperSiteOptions {
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = max_bond_dim;
        self
    }

    pub fn with_svd_epsilon(mut self, svd_epsilon: f64) -> Self {
        self.svd_epsilon = svd_epsilon;
        self
    }

    pub fn with_max_memory_bytes(mut self, max_memory_bytes: Option<usize>) -> Self {
        self.max_memory_bytes = max_memory_bytes;
        self
    }
}

/// Summary of bond dimensions, memory footprint, and truncation error.
#[derive(Debug, Clone, PartialEq)]
pub struct SuperSiteReport {
    pub num_qubits: usize,
    pub num_patches: usize,
    pub peak_bond_dim: usize,
    pub resting_bytes: usize,
    pub truncation_discarded: f64,
    /// Exact certified lower bound `max(0, 1 - 2 * truncation_discarded)` on state fidelity.
    pub fidelity_lower_bound: f64,
}

struct PatchSite {
    dim: usize,
    chi_l: usize,
    chi_r: usize,
    /// Row-major over `(l, r)`, each slice holding `dim` amplitudes.
    slices: Vec<Vec<Complex64>>,
}

impl PatchSite {
    fn zero_state(num_qubits: usize) -> Self {
        let dim = 1usize << num_qubits;
        let mut amp = vec![ZERO; dim];
        amp[0] = ONE;
        Self {
            dim,
            chi_l: 1,
            chi_r: 1,
            slices: vec![amp],
        }
    }

    #[inline]
    fn idx(&self, l: usize, r: usize) -> usize {
        l * self.chi_r + r
    }

    fn resting_bytes(&self) -> usize {
        self.chi_l * self.chi_r * self.dim * BYTES_PER_COMPLEX
    }
}

/// Coarse-grained MPS whose sites are dense `StatevectorBackend` patches.
pub struct SuperSiteState {
    options: SuperSiteOptions,
    patch_offsets: Vec<usize>,
    qubit_to_patch: Vec<(usize, usize)>,
    sites: Vec<PatchSite>,
    pending: Vec<Vec<Instruction>>,
    svd_ws: SvdWorkspace,
    peak_bond_dim: usize,
    truncation_discarded: f64,
    /// Device tensors standing in for `sites`, which stays empty while this is set.
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::GpuSites>,
}

impl std::fmt::Debug for SuperSiteState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SuperSiteState")
            .field("num_qubits", &self.num_qubits())
            .field("num_patches", &self.num_patches())
            .field("peak_bond_dim", &self.peak_bond_dim)
            .field("truncation_discarded", &self.truncation_discarded)
            .finish()
    }
}

impl SuperSiteState {
    /// Allocate a `|0...0>` super-site state partitioned into contiguous patches of
    /// `patch_sizes` qubits.
    pub fn new(patch_sizes: &[usize], options: SuperSiteOptions) -> Result<Self> {
        let mut state = Self::layout(patch_sizes, options)?;
        state.sites = patch_sizes
            .iter()
            .map(|&b| PatchSite::zero_state(b))
            .collect();
        Ok(state)
    }

    /// [`Self::new`] with the tensors on `ctx`'s device for the life of the state. Every patch
    /// needs at least two qubits.
    ///
    /// # Errors
    ///
    /// Fails on a device without INT8 tensor cores or when cuBLAS does not load, and later
    /// from [`Self::apply_circuit`] when a gate needs more VRAM than is free. Nothing falls
    /// back to the CPU.
    #[cfg(feature = "gpu")]
    pub fn new_with_gpu(
        patch_sizes: &[usize],
        options: SuperSiteOptions,
        ctx: std::sync::Arc<crate::gpu::GpuContext>,
    ) -> Result<Self> {
        let mut state = Self::layout(patch_sizes, options)?;
        state.gpu = Some(gpu::GpuSites::new(ctx, patch_sizes)?);
        Ok(state)
    }

    /// Validate the partition and options and build a state without tensors.
    fn layout(patch_sizes: &[usize], options: SuperSiteOptions) -> Result<Self> {
        if patch_sizes.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "SuperSiteState requires at least one patch".into(),
            });
        }
        if options.max_bond_dim == 0 {
            return Err(PrismError::InvalidParameter {
                message: "SuperSiteOptions::max_bond_dim must be at least 1".into(),
            });
        }
        if !options.svd_epsilon.is_finite() || options.svd_epsilon < 0.0 {
            return Err(PrismError::InvalidParameter {
                message: "SuperSiteOptions::svd_epsilon must be finite and non-negative".into(),
            });
        }

        let mut offsets = Vec::with_capacity(patch_sizes.len());
        let mut qubit_to_patch = Vec::new();
        let mut total_qubits = 0usize;
        let mut init_bytes = 0usize;

        for (p, &b) in patch_sizes.iter().enumerate() {
            if b == 0 || b > MAX_PATCH_QUBITS {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "patch {p} has {b} qubits; supported range is 1..={MAX_PATCH_QUBITS}"
                    ),
                });
            }
            offsets.push(total_qubits);
            for local in 0..b {
                qubit_to_patch.push((p, local));
            }
            total_qubits += b;
            init_bytes = init_bytes.saturating_add((1usize << b) * BYTES_PER_COMPLEX);
        }

        check_memory_cap(
            options.max_memory_bytes,
            init_bytes,
            "initial super-site state",
        )?;

        let pending = vec![Vec::new(); patch_sizes.len()];

        Ok(Self {
            options,
            patch_offsets: offsets,
            qubit_to_patch,
            sites: Vec::new(),
            pending,
            svd_ws: SvdWorkspace::default(),
            peak_bond_dim: 1,
            truncation_discarded: 0.0,
            #[cfg(feature = "gpu")]
            gpu: None,
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.qubit_to_patch.len()
    }

    pub fn num_patches(&self) -> usize {
        self.patch_offsets.len()
    }

    pub fn truncation_discarded(&self) -> f64 {
        self.truncation_discarded
    }

    pub fn fidelity_lower_bound(&self) -> f64 {
        (1.0 - 2.0 * self.truncation_discarded).max(0.0)
    }

    pub fn report(&self) -> SuperSiteReport {
        SuperSiteReport {
            num_qubits: self.num_qubits(),
            num_patches: self.num_patches(),
            peak_bond_dim: self.peak_bond_dim,
            resting_bytes: self.resting_bytes(),
            truncation_discarded: self.truncation_discarded,
            fidelity_lower_bound: self.fidelity_lower_bound(),
        }
    }

    fn resting_bytes(&self) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            return gpu.resting_bytes();
        }
        self.sites.iter().map(PatchSite::resting_bytes).sum()
    }

    fn site_bytes(&self, p: usize) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            return gpu.site_bytes(p);
        }
        self.sites[p].resting_bytes()
    }

    /// Execute a unitary circuit, fusing intra-patch runs and decomposing inter-patch
    /// two-qubit gates across super-site cuts.
    pub fn apply_circuit(&mut self, circuit: &Circuit) -> Result<()> {
        if circuit.num_qubits > self.num_qubits() {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "circuit uses {} qubits but super-site state has {}",
                    circuit.num_qubits,
                    self.num_qubits()
                ),
            });
        }

        for inst in &circuit.instructions {
            match inst {
                Instruction::Barrier { .. } => {}
                Instruction::Gate { gate, targets } => {
                    self.dispatch_gate(gate, targets)?;
                }
                Instruction::Measure { .. }
                | Instruction::Reset { .. }
                | Instruction::Conditional { .. }
                | Instruction::Region(_)
                | Instruction::Save { .. } => {
                    return Err(PrismError::BackendUnsupported {
                        backend: "supersite".into(),
                        operation: "only unitary gate instructions are supported".into(),
                    });
                }
            }
        }
        self.flush_all()
    }

    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        for &q in targets {
            if q >= self.num_qubits() {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "qubit {q} out of range for {}-qubit super-site state",
                        self.num_qubits()
                    ),
                });
            }
        }

        let (p0, _) = self.qubit_to_patch[targets[0]];
        if targets.iter().all(|&q| self.qubit_to_patch[q].0 == p0) {
            let offset = self.patch_offsets[p0];
            let local_targets: SmallVec<[usize; 4]> = targets.iter().map(|&q| q - offset).collect();
            let local_gate = remap_gate_for_patch(gate, offset);
            self.pending[p0].push(Instruction::Gate {
                gate: local_gate,
                targets: local_targets,
            });
            return Ok(());
        }

        if targets.len() != 2 {
            return Err(PrismError::BackendUnsupported {
                backend: "supersite".into(),
                operation: format!(
                    "cross-patch {}-qubit gate `{}` (decompose to two-qubit gates first)",
                    targets.len(),
                    gate.name()
                ),
            });
        }

        let mat_vec = gate
            .dense_matrix()
            .ok_or_else(|| PrismError::BackendUnsupported {
                backend: "supersite".into(),
                operation: format!("cross-patch gate `{}` has no dense 4x4 matrix", gate.name()),
            })?;
        if mat_vec.len() != 16 {
            return Err(PrismError::BackendUnsupported {
                backend: "supersite".into(),
                operation: format!("cross-patch gate `{}` is not 4x4", gate.name()),
            });
        }
        let mut mat = [[ZERO; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                mat[r][c] = mat_vec[r * 4 + c];
            }
        }

        let (pa, qa) = self.qubit_to_patch[targets[0]];
        let (pb, qb) = self.qubit_to_patch[targets[1]];
        let (p_lo, q_lo, p_hi, q_hi, ordered_mat) = if pa < pb {
            (pa, qa, pb, qb, mat)
        } else {
            (pb, qb, pa, qa, swap_qubit_order_4x4(&mat))
        };

        for p in p_lo..=p_hi {
            self.flush_patch(p)?;
        }
        self.apply_cross_patch_2q(p_lo, q_lo, p_hi, q_hi, &ordered_mat)
    }

    fn flush_all(&mut self) -> Result<()> {
        for p in 0..self.num_patches() {
            self.flush_patch(p)?;
        }
        Ok(())
    }

    fn flush_patch(&mut self, p: usize) -> Result<()> {
        if self.pending[p].is_empty() {
            return Ok(());
        }
        let next = self.patch_offsets.get(p + 1).copied();
        let b = next.unwrap_or(self.num_qubits()) - self.patch_offsets[p];
        let mut local_circuit = Circuit::new(b, 0);
        local_circuit.instructions = std::mem::take(&mut self.pending[p]);
        let fused = fuse_circuit(&local_circuit, true);
        let instrs = &fused.instructions;
        if instrs.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            return gpu.apply_patch(p, instrs);
        }

        let mut sv = StatevectorBackend::new(0);
        sv.init(b, 0)?;
        for slice in &mut self.sites[p].slices {
            std::mem::swap(&mut sv.state, slice);
            sv.pending_norm = 1.0;
            sv.apply_instructions(instrs)?;
            std::mem::swap(&mut sv.state, slice);
        }
        Ok(())
    }

    fn apply_cross_patch_2q(
        &mut self,
        p_lo: usize,
        q_lo: usize,
        p_hi: usize,
        q_hi: usize,
        mat: &[[Complex64; 4]; 4],
    ) -> Result<()> {
        let terms = operator_schmidt_2q(mat, &mut self.svd_ws);
        let rank = terms.len();
        if rank == 0 {
            return Ok(());
        }

        // Check projected transient memory before expanding bonds across p_lo..=p_hi.
        let mut projected = self.resting_bytes();
        for p in p_lo..=p_hi {
            let extra_factor = if p == p_lo || p == p_hi {
                rank.saturating_sub(1)
            } else {
                rank.saturating_mul(rank).saturating_sub(1)
            };
            projected = projected.saturating_add(self.site_bytes(p).saturating_mul(extra_factor));
        }
        check_memory_cap(
            self.options.max_memory_bytes,
            projected,
            "cross-patch two-qubit operator expansion",
        )?;

        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            let (keep, discarded) = gpu.apply_cross(
                (p_lo, q_lo),
                (p_hi, q_hi),
                &terms,
                &self.options,
                &mut self.svd_ws,
            )?;
            self.peak_bond_dim = self.peak_bond_dim.max(keep);
            self.truncation_discarded += discarded;
            return check_memory_cap(
                self.options.max_memory_bytes,
                self.resting_bytes(),
                "post-compression super-site state",
            );
        }

        // Expand left endpoint site p_lo: chi_r -> chi_r * rank.
        {
            let site = &mut self.sites[p_lo];
            let new_chi_r = site.chi_r * rank;
            let mut new_slices = Vec::with_capacity(site.chi_l * new_chi_r);
            for l in 0..site.chi_l {
                for r in 0..site.chi_r {
                    let base = &site.slices[site.idx(l, r)];
                    for (a_op, _) in &terms {
                        let mut v = base.clone();
                        apply_1q_in_place(&mut v, q_lo, a_op);
                        new_slices.push(v);
                    }
                }
            }
            site.chi_r = new_chi_r;
            site.slices = new_slices;
        }

        // Intermediate sites carry the operator index diagonally: (l, r) -> ((l, s), (r, s)).
        for p in (p_lo + 1)..p_hi {
            let site = &mut self.sites[p];
            let old_l = site.chi_l;
            let old_r = site.chi_r;
            let new_l = old_l * rank;
            let new_r = old_r * rank;
            let mut new_slices = vec![vec![ZERO; site.dim]; new_l * new_r];
            for l in 0..old_l {
                for r in 0..old_r {
                    let src = &site.slices[site.idx(l, r)];
                    for s in 0..rank {
                        let nl = l * rank + s;
                        let nr = r * rank + s;
                        new_slices[nl * new_r + nr].copy_from_slice(src);
                    }
                }
            }
            site.chi_l = new_l;
            site.chi_r = new_r;
            site.slices = new_slices;
        }

        // Expand right endpoint site p_hi: chi_l -> chi_l * rank.
        {
            let site = &mut self.sites[p_hi];
            let new_chi_l = site.chi_l * rank;
            let mut new_slices = Vec::with_capacity(new_chi_l * site.chi_r);
            for l in 0..site.chi_l {
                for (_, b_op) in &terms {
                    for r in 0..site.chi_r {
                        let mut v = site.slices[site.idx(l, r)].clone();
                        apply_1q_in_place(&mut v, q_hi, b_op);
                        new_slices.push(v);
                    }
                }
            }
            site.chi_l = new_chi_l;
            site.slices = new_slices;
        }

        // Canonical sweep left-to-right across 0..p_hi, then compress right-to-left on p_lo..p_hi.
        for cut in 0..p_hi {
            self.canonicalize_left(cut);
        }
        for cut in (p_lo..p_hi).rev() {
            self.compress_cut_from_right(cut);
        }

        check_memory_cap(
            self.options.max_memory_bytes,
            self.resting_bytes(),
            "post-compression super-site state",
        )
    }

    /// Put site `cut` into left-isometric form via TSQR and absorb `R` into site `cut + 1`.
    fn canonicalize_left(&mut self, cut: usize) {
        let (rows, cols, chi_l, dim) = {
            let left = &self.sites[cut];
            (left.chi_l * left.dim, left.chi_r, left.chi_l, left.dim)
        };
        let mut mat = vec![ZERO; rows * cols];
        for r in 0..cols {
            let col_base = r * rows;
            for l in 0..chi_l {
                let src = &self.sites[cut].slices[self.sites[cut].idx(l, r)];
                mat[col_base + l * dim..col_base + (l + 1) * dim].copy_from_slice(src);
            }
        }

        let qr = tsqr_tall_skinny(&mat, rows, cols);
        let rank = qr.rank.max(1);
        if qr.rank == 0 {
            return;
        }

        // Write orthonormal Q back to site `cut`.
        let mut new_left = Vec::with_capacity(chi_l * rank);
        for l in 0..chi_l {
            for k in 0..rank {
                let start = k * rows + l * dim;
                new_left.push(qr.q[start..start + dim].to_vec());
            }
        }
        self.sites[cut].chi_r = rank;
        self.sites[cut].slices = new_left;

        // Absorb R (`rank x cols`, row-major) into left bond of site `cut + 1`.
        self.absorb_left_matrix(cut + 1, &qr.r, rank, cols);
    }

    /// Compress bond `(cut, cut + 1)` assuming sites `0..cut` are left-isometric:
    /// right-QR site `cut + 1`, SVD the tiny `chi_raw x rank_r` center matrix, and truncate.
    fn compress_cut_from_right(&mut self, cut: usize) {
        let right_idx = cut + 1;
        let (dim_r, chi_mid, chi_rr) = {
            let right = &self.sites[right_idx];
            (right.dim, right.chi_l, right.chi_r)
        };
        let rows_r = dim_r * chi_rr;

        // Build column-major M_R (`(dim_r * chi_rr) x chi_mid`) whose columns are
        // conjugated rows of the right site so M_R = Q_R R_R gives B = R_R^T Q_R^T.
        let mut mr = vec![ZERO; rows_r * chi_mid];
        for m in 0..chi_mid {
            let col_base = m * rows_r;
            for rr in 0..chi_rr {
                let src = &self.sites[right_idx].slices[self.sites[right_idx].idx(m, rr)];
                let dst = &mut mr[col_base + rr * dim_r..col_base + (rr + 1) * dim_r];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s.conj();
                }
            }
        }

        let qr = tsqr_tall_skinny(&mr, rows_r, chi_mid);
        if qr.rank == 0 {
            return;
        }
        let rank_r = qr.rank;

        // Center matrix C = R_R^T (`chi_mid x rank_r`) stored column-major for SVD.
        // Recall qr.r is row-major `rank_r x chi_mid`, so C[m, k] = qr.r[k * chi_mid + m].conj().
        let mut center = vec![ZERO; chi_mid * rank_r];
        for k in 0..rank_r {
            for m in 0..chi_mid {
                center[k * chi_mid + m] = qr.r[k * chi_mid + m].conj();
            }
        }

        svd_with_workspace(&mut self.svd_ws, &center, chi_mid, rank_r);
        let s = &self.svd_ws.result.s;
        let Some((keep, discarded)) = truncate_spectrum(s, s.len(), &self.options) else {
            return;
        };

        self.truncation_discarded += discarded;
        self.peak_bond_dim = self.peak_bond_dim.max(keep);

        // Left update: absorb U[:, :keep] * diag(S[:keep]) (`chi_mid x keep`) into right bond of `cut`.
        let mut u_scaled = vec![ZERO; chi_mid * keep];
        for k in 0..keep {
            let sigma = s[k];
            for m in 0..chi_mid {
                u_scaled[m * keep + k] = self.svd_ws.result.u[k * chi_mid + m] * sigma;
            }
        }
        self.absorb_right_matrix(cut, &u_scaled, chi_mid, keep);

        // Right update: new right site is Vt[:keep, :] * Q_R^H (right-isometric).
        // Entry (k, rr, x) = sum_{j=0..rank_r} Vt[k, j] * Q_R[rr * dim_r + x, j].conj().
        let vt = &self.svd_ws.result.vt;
        let mut new_right = vec![vec![ZERO; dim_r]; keep * chi_rr];
        for k in 0..keep {
            for rr in 0..chi_rr {
                let dst = &mut new_right[k * chi_rr + rr];
                for j in 0..rank_r {
                    let coeff = vt[k * rank_r + j];
                    if coeff == ZERO {
                        continue;
                    }
                    let q_slice = &qr.q[j * rows_r + rr * dim_r..j * rows_r + (rr + 1) * dim_r];
                    axpy_conj(dst, q_slice, coeff);
                }
            }
        }
        self.sites[right_idx].chi_l = keep;
        self.sites[right_idx].slices = new_right;
    }

    /// Replace site `p` slices with `new[k, r] = sum_m mat[k * old_l + m] * old[m, r]`.
    fn absorb_left_matrix(&mut self, p: usize, mat: &[Complex64], new_l: usize, old_l: usize) {
        let site = &mut self.sites[p];
        let chi_r = site.chi_r;
        let dim = site.dim;
        let old = &site.slices;
        let mut next = vec![vec![ZERO; dim]; new_l * chi_r];

        let fill_slice = |idx: usize, dst: &mut Vec<Complex64>| {
            let k = idx / chi_r;
            let r = idx % chi_r;
            for m in 0..old_l {
                let c = mat[k * old_l + m];
                if c != ZERO {
                    axpy(dst, &old[m * chi_r + r], c);
                }
            }
        };

        #[cfg(feature = "parallel")]
        if new_l * chi_r >= 4 && dim >= 4096 {
            next.par_iter_mut()
                .enumerate()
                .for_each(|(idx, dst)| fill_slice(idx, dst));
        } else {
            for (idx, dst) in next.iter_mut().enumerate() {
                fill_slice(idx, dst);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (idx, dst) in next.iter_mut().enumerate() {
            fill_slice(idx, dst);
        }

        site.chi_l = new_l;
        site.slices = next;
    }

    /// Replace site `p` slices with `new[l, k] = sum_m old[l, m] * mat[m * new_r + k]`.
    fn absorb_right_matrix(&mut self, p: usize, mat: &[Complex64], old_r: usize, new_r: usize) {
        let site = &mut self.sites[p];
        let chi_l = site.chi_l;
        let dim = site.dim;
        let old = &site.slices;
        let mut next = vec![vec![ZERO; dim]; chi_l * new_r];

        let fill_slice = |idx: usize, dst: &mut Vec<Complex64>| {
            let l = idx / new_r;
            let k = idx % new_r;
            for m in 0..old_r {
                let c = mat[m * new_r + k];
                if c != ZERO {
                    axpy(dst, &old[l * old_r + m], c);
                }
            }
        };

        #[cfg(feature = "parallel")]
        if chi_l * new_r >= 4 && dim >= 4096 {
            next.par_iter_mut()
                .enumerate()
                .for_each(|(idx, dst)| fill_slice(idx, dst));
        } else {
            for (idx, dst) in next.iter_mut().enumerate() {
                fill_slice(idx, dst);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (idx, dst) in next.iter_mut().enumerate() {
            fill_slice(idx, dst);
        }

        site.chi_r = new_r;
        site.slices = next;
    }

    /// Exact expectation value `<psi|P|psi>` of a Pauli string by left-to-right transfer
    /// matrix contraction, without materializing the global statevector.
    pub fn pauli_expectation(&mut self, terms: &[PauliTerm]) -> Result<f64> {
        self.flush_all()?;
        let mut per_patch: Vec<Vec<(usize, PauliAxis)>> = vec![Vec::new(); self.num_patches()];
        for &term in terms {
            if term.qubit >= self.num_qubits() {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "Pauli term qubit {} out of range for {}-qubit super-site state",
                        term.qubit,
                        self.num_qubits()
                    ),
                });
            }
            let (p, local) = self.qubit_to_patch[term.qubit];
            per_patch[p].push((local, term.axis));
        }

        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            return gpu.expectation(&per_patch);
        }

        // Transfer matrix E[la, lb] (`chi_l x chi_l`), starting from [1].
        let mut env = vec![ONE];
        let mut env_dim = 1usize;

        for (p, local_terms) in per_patch.iter().enumerate() {
            let site = &self.sites[p];
            let chi_l = site.chi_l;
            let chi_r = site.chi_r;
            debug_assert_eq!(env_dim, chi_l);

            let mut op_slices = Vec::with_capacity(site.slices.len());
            for slice in &site.slices {
                if local_terms.is_empty() {
                    op_slices.push(slice.clone());
                } else {
                    let mut v = slice.clone();
                    for &(q, axis) in local_terms {
                        apply_pauli_in_place(&mut v, q, axis);
                    }
                    op_slices.push(v);
                }
            }

            // Contract E[la, lb] into left bond of ket: K[la, rb] = sum_lb E[la, lb] * op_slices[lb, rb].
            let mut next_env = vec![ZERO; chi_r * chi_r];
            for la in 0..chi_l {
                for lb in 0..chi_l {
                    let e = env[la * chi_l + lb];
                    if e == ZERO {
                        continue;
                    }
                    for ra in 0..chi_r {
                        let bra = &site.slices[site.idx(la, ra)];
                        for rb in 0..chi_r {
                            let ket = &op_slices[site.idx(lb, rb)];
                            next_env[ra * chi_r + rb] += e * inner_product(bra, ket);
                        }
                    }
                }
            }
            env = next_env;
            env_dim = chi_r;
        }

        debug_assert_eq!(env.len(), 1);
        Ok(env[0].re)
    }

    /// Contract all patches into a dense `2^N` statevector (guarded by the configured
    /// memory budget and process statevector limit).
    pub fn export_statevector(&mut self) -> Result<Vec<Complex64>> {
        self.flush_all()?;
        let n = self.num_qubits();
        let limits = ResolvedLimits::process_default();
        crate::backend::check_state_allocation(
            "supersite",
            n,
            limits.statevector_qubits,
            crate::LimitKnob::ExportQubits,
        )?;
        let out_bytes = (1usize << n).saturating_mul(BYTES_PER_COMPLEX);
        check_memory_cap(
            self.options.max_memory_bytes,
            out_bytes,
            "exporting full super-site statevector",
        )?;

        #[cfg(feature = "gpu")]
        let on_host = self.gpu.as_ref().map(gpu::GpuSites::to_host).transpose()?;
        #[cfg(feature = "gpu")]
        let sites = on_host.as_deref().unwrap_or(&self.sites);
        #[cfg(not(feature = "gpu"))]
        let sites = &self.sites;

        // Contract left-to-right; qubit 0 is bit 0 (little-endian convention matching StatevectorBackend).
        let mut acc_dim = sites[0].dim;
        let mut acc_chi = sites[0].chi_r;
        let mut acc: Vec<Vec<Complex64>> = (0..acc_chi)
            .map(|r| sites[0].slices[sites[0].idx(0, r)].clone())
            .collect();

        for p in 1..sites.len() {
            let site = &sites[p];
            let next_dim = acc_dim * site.dim;
            let next_chi = site.chi_r;
            let mut next = vec![vec![ZERO; next_dim]; next_chi];

            for (r, dst) in next.iter_mut().enumerate().take(next_chi) {
                for (m, left_vec) in acc.iter().enumerate().take(acc_chi) {
                    let right_vec = &site.slices[site.idx(m, r)];
                    for (hi, &rv) in right_vec.iter().enumerate() {
                        if rv == ZERO {
                            continue;
                        }
                        let base = hi * acc_dim;
                        axpy(&mut dst[base..base + acc_dim], left_vec, rv);
                    }
                }
            }

            acc = next;
            acc_dim = next_dim;
            acc_chi = next_chi;
        }

        debug_assert_eq!(acc.len(), 1);
        Ok(acc.pop().unwrap_or_default())
    }
}

/// Retained rank and discarded relative weight for descending singular values `s`, of which
/// at most the first `resolved` may be kept. `None` when the bond carries no weight.
fn truncate_spectrum(
    s: &[f64],
    resolved: usize,
    options: &SuperSiteOptions,
) -> Option<(usize, f64)> {
    let total_weight: f64 = s.iter().map(|&v| v * v).sum();
    if total_weight == 0.0 {
        return None;
    }
    let eps_sq = options.svd_epsilon * options.svd_epsilon;
    let mut keep = resolved.min(options.max_bond_dim).max(1);
    let mut tail_sq = 0.0f64;
    for &sv in &s[keep..] {
        tail_sq += sv * sv;
    }
    if eps_sq > 0.0 {
        while keep > 1 {
            let cand = s[keep - 1] * s[keep - 1];
            if (tail_sq + cand) / total_weight <= eps_sq {
                tail_sq += cand;
                keep -= 1;
            } else {
                break;
            }
        }
    }
    Some((keep, tail_sq / total_weight))
}

fn check_memory_cap(cap: Option<usize>, required: usize, operation: &str) -> Result<()> {
    if let Some(limit) = cap
        && required > limit
    {
        return Err(PrismError::ResourceLimit(Box::new(ResourceLimit {
            backend: "supersite".into(),
            operation: operation.into(),
            resource: ResourceKind::Elements,
            required: (required / BYTES_PER_COMPLEX) as u128,
            limit: (limit / BYTES_PER_COMPLEX) as u128,
            env_var: None,
            knob: None,
            limit_source: LimitSource::Request,
        })));
    }
    Ok(())
}

fn remap_gate_for_patch(gate: &Gate, offset: usize) -> Gate {
    if let Gate::QftBlock {
        start,
        num,
        inverse,
        swaps,
        big_endian,
    } = *gate
    {
        Gate::QftBlock {
            start: start - offset as u8,
            num,
            inverse,
            swaps,
            big_endian,
        }
    } else {
        gate.clone()
    }
}

#[inline]
fn apply_1q_in_place(state: &mut [Complex64], qubit: usize, mat: &[[Complex64; 2]; 2]) {
    let step = 1usize << qubit;
    let stride = step << 1;
    let [u00, u01] = mat[0];
    let [u10, u11] = mat[1];
    let mut base = 0;
    while base < state.len() {
        for i in base..base + step {
            let a0 = state[i];
            let a1 = state[i + step];
            state[i] = u00 * a0 + u01 * a1;
            state[i + step] = u10 * a0 + u11 * a1;
        }
        base += stride;
    }
}

#[inline]
fn apply_pauli_in_place(state: &mut [Complex64], qubit: usize, axis: PauliAxis) {
    let step = 1usize << qubit;
    let stride = step << 1;
    let mut base = 0;
    match axis {
        PauliAxis::X => {
            while base < state.len() {
                for i in base..base + step {
                    state.swap(i, i + step);
                }
                base += stride;
            }
        }
        PauliAxis::Y => {
            while base < state.len() {
                for i in base..base + step {
                    let a0 = state[i];
                    let a1 = state[i + step];
                    state[i] = Complex64::new(a1.im, -a1.re);
                    state[i + step] = Complex64::new(-a0.im, a0.re);
                }
                base += stride;
            }
        }
        PauliAxis::Z => {
            while base < state.len() {
                for i in base..base + step {
                    state[i + step] = -state[i + step];
                }
                base += stride;
            }
        }
    }
}

#[inline]
fn axpy(dst: &mut [Complex64], src: &[Complex64], coeff: Complex64) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += coeff * s;
    }
}

#[inline]
fn axpy_conj(dst: &mut [Complex64], src: &[Complex64], coeff: Complex64) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += coeff * s.conj();
    }
}

#[inline]
fn inner_product(bra: &[Complex64], ket: &[Complex64]) -> Complex64 {
    let mut acc = ZERO;
    for (&b, &k) in bra.iter().zip(ket.iter()) {
        acc += b.conj() * k;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn build_clustered_circuit(
        patch_sizes: &[usize],
        intra_depth: usize,
        cross_edges: &[(usize, usize)],
        seed: u64,
    ) -> Circuit {
        let total: usize = patch_sizes.iter().sum();
        let mut offsets = Vec::with_capacity(patch_sizes.len());
        let mut acc = 0;
        for &b in patch_sizes {
            offsets.push(acc);
            acc += b;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut c = Circuit::new(total, 0);

        let add_intra = |c: &mut Circuit, rng: &mut ChaCha8Rng, layers: usize| {
            for layer in 0..layers {
                for (p, &b) in patch_sizes.iter().enumerate() {
                    let off = offsets[p];
                    for q in 0..b {
                        c.add_gate(Gate::Rx(rng.random_range(-1.5..1.5)), &[off + q]);
                        c.add_gate(Gate::Rz(rng.random_range(-1.5..1.5)), &[off + q]);
                    }
                    let start = layer % 2;
                    let mut q = start;
                    while q + 1 < b {
                        c.add_gate(Gate::Cx, &[off + q, off + q + 1]);
                        c.add_gate(
                            Gate::Rzz(rng.random_range(-0.9..0.9)),
                            &[off + q, off + q + 1],
                        );
                        q += 2;
                    }
                }
            }
        };

        add_intra(&mut c, &mut rng, intra_depth / 2);
        for &(pa, pb) in cross_edges {
            let qa = offsets[pa] + rng.random_range(0..patch_sizes[pa]);
            let qb = offsets[pb] + rng.random_range(0..patch_sizes[pb]);
            c.add_gate(Gate::Cx, &[qa, qb]);
            c.add_gate(Gate::Rzz(rng.random_range(-0.8..0.8)), &[qb, qa]);
            add_intra(&mut c, &mut rng, 1);
        }
        add_intra(&mut c, &mut rng, intra_depth - intra_depth / 2);
        c
    }

    fn statevector_pauli_expectation(state: &[Complex64], terms: &[PauliTerm]) -> f64 {
        let mut ket = state.to_vec();
        for &term in terms {
            apply_pauli_in_place(&mut ket, term.qubit, term.axis);
        }
        inner_product(state, &ket).re
    }

    #[test]
    fn supersite_exact_parity_two_patches_16q() {
        let patches = [8, 8];
        let edges = [(0, 1), (1, 0), (0, 1)];
        let circuit = build_clustered_circuit(&patches, 6, &edges, 42);

        let mut sv = StatevectorBackend::new(42);
        sv.init(16, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();

        let opts = SuperSiteOptions::default()
            .with_max_bond_dim(64)
            .with_svd_epsilon(0.0);
        let mut ss = SuperSiteState::new(&patches, opts).unwrap();
        ss.apply_circuit(&circuit).unwrap();

        let exported = ss.export_statevector().unwrap();
        let max_err = sv
            .state
            .iter()
            .zip(exported.iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "max amplitude error {max_err:.3e}");

        let obs = [
            PauliTerm::x(0),
            PauliTerm::y(7),
            PauliTerm::z(8),
            PauliTerm::x(15),
        ];
        let ss_exp = ss.pauli_expectation(&obs).unwrap();
        let sv_exp = statevector_pauli_expectation(&sv.state, &obs);
        assert!(
            (ss_exp - sv_exp).abs() < 1e-12,
            "Pauli expectation mismatch: ss={ss_exp} sv={sv_exp}"
        );
    }

    #[test]
    fn supersite_exact_parity_three_patches_with_long_range_link() {
        let patches = [5, 5, 5];
        let edges = [(0, 1), (1, 2), (0, 2), (2, 0)];
        let circuit = build_clustered_circuit(&patches, 4, &edges, 0xDEAD_BEEF);

        let mut sv = StatevectorBackend::new(42);
        sv.init(15, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();

        let opts = SuperSiteOptions::default()
            .with_max_bond_dim(64)
            .with_svd_epsilon(0.0);
        let mut ss = SuperSiteState::new(&patches, opts).unwrap();
        ss.apply_circuit(&circuit).unwrap();

        let exported = ss.export_statevector().unwrap();
        let max_err = sv
            .state
            .iter()
            .zip(exported.iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "max amplitude error {max_err:.3e}");

        let obs = [PauliTerm::z(2), PauliTerm::x(7), PauliTerm::y(13)];
        let ss_exp = ss.pauli_expectation(&obs).unwrap();
        let sv_exp = statevector_pauli_expectation(&sv.state, &obs);
        assert!((ss_exp - sv_exp).abs() < 1e-12);
    }

    #[test]
    fn supersite_tsqr_preserves_ill_conditioned_spectrum() {
        // Steeply decaying singular values 10^-1 .. 10^-14 where Gram EVD floors at ~1e-8.
        let rows = 16384usize;
        let cols = 14usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut u_raw = vec![ZERO; rows * cols];
        for v in &mut u_raw {
            *v = Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0));
        }
        let u = tsqr_tall_skinny(&u_raw, rows, cols).q;

        let mut a = vec![ZERO; rows * cols];
        let mut expected_s = Vec::with_capacity(cols);
        for c in 0..cols {
            let sigma = 10f64.powi(-(c as i32 + 1));
            expected_s.push(sigma);
            for r in 0..rows {
                a[c * rows + r] = u[c * rows + r] * sigma;
            }
        }

        let qr = tsqr_tall_skinny(&a, rows, cols);
        let mut r_col = vec![ZERO; qr.rank * cols];
        for c in 0..cols {
            for r in 0..qr.rank {
                r_col[c * qr.rank + r] = qr.r[r * cols + c];
            }
        }
        let mut ws = SvdWorkspace::default();
        svd_with_workspace(&mut ws, &r_col, qr.rank, cols);

        for (k, (&got, &want)) in ws.result.s.iter().zip(expected_s.iter()).enumerate() {
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-2,
                "singular value {k}: got {got:.3e}, want {want:.3e}, rel {rel:.3e}"
            );
        }
    }

    #[test]
    fn supersite_truncation_bound_and_memory_cap() {
        let patches = [6, 6];
        let edges = [(0, 1); 6];
        let circuit = build_clustered_circuit(&patches, 4, &edges, 42);

        let mut sv = StatevectorBackend::new(42);
        sv.init(12, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();

        let opts = SuperSiteOptions::default()
            .with_max_bond_dim(4)
            .with_svd_epsilon(0.0);
        let mut ss = SuperSiteState::new(&patches, opts).unwrap();
        ss.apply_circuit(&circuit).unwrap();

        let report = ss.report();
        assert!(report.peak_bond_dim <= 4);
        assert!(report.truncation_discarded > 0.0);
        let approx = ss.export_statevector().unwrap();
        let norm_sq = inner_product(&approx, &approx).re;
        let fid = inner_product(&sv.state, &approx).norm_sqr() / norm_sq;
        assert!(
            fid + 1e-12 >= report.fidelity_lower_bound,
            "actual fidelity {fid} fell below lower bound {}",
            report.fidelity_lower_bound
        );

        let tight = SuperSiteOptions::default().with_max_memory_bytes(Some(1024));
        let err = SuperSiteState::new(&[10, 10], tight).unwrap_err();
        assert!(matches!(err, PrismError::ResourceLimit(_)));
    }
}
