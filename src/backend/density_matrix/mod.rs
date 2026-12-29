//! Exact density-matrix backend.
//!
//! # Memory layout
//!
//! `rho` for `n` qubits is a `4^n` buffer, row-major: index `(r << n) | c` holds
//! `<r|rho|c>`. That is a `2n`-qubit statevector with the ket in the high `n`
//! qubits and the bra in the low `n`, so gates reuse the statevector kernels:
//! `U` on the ket register gives `U rho`, and `conj(U)` on the bra register gives
//! `rho U^dagger`. At 16 bytes per entry the ceiling is about 14 qubits on a
//! 16 GiB host and 15 on 32 GiB. With [`DensityMatrixBackend::with_gpu`] the
//! buffer lives in VRAM, where an 11 GiB card holds 14 qubits (4 GiB at 14
//! plus a `2^n` diagonal scratch; 15 needs 16 GiB) and every sweep runs as a
//! kernel over the embedded buffer. Explicit dispatch only; `Auto` never picks it.
//!
//! # Gate support
//!
//! Unitary evolution, probabilities, measurement with collapse, reset,
//! classically conditioned gates, exact one- and two-qubit Kraus channels
//! (`apply_1q_kraus`, `apply_2q_kraus`, and the twirled closed form
//! `apply_2q_depolarizing`), and exact `Tr(rho P)` through
//! [`Backend::pauli_expectations`]. Fusion runs, gated on the `2n` buffer width.
//! `QftBlock` is remapped onto the ket register before the left product.
//! On the host, `MultiFused` past the parallel threshold and `Multi2q` run their
//! constituents and the bra conjugates as batches in the statevector kernels,
//! `Multi2q` in the longest runs that keep list order, whenever the batch takes
//! fewer buffer passes than one constituent at a time.
//! Diagonal gates skip the two-product route: their two factors combine into one
//! table, so `Rzz` and the diagonal batches each sweep the buffer once.
//!
//! # When to prefer this backend
//!
//! - Exact noise-channel evolution: one run yields the exact mixed state,
//!   where trajectory averaging converges as `1/sqrt(shots)`. Selecting it
//!   with a noise model attached routes every `Simulate` terminal except the two
//!   gradient terminals to that one evolution.
//! - Mixed-state diagnostics: purity and exact `Tr(rho P)` observables.
//! - Continuing from a stored mixture: [`Backend::init_from_density_matrix`]
//!   takes the buffer [`DensityMatrixBackend::density_matrix`] exports.
//!
//! # When NOT to use this backend
//!
//! - Pure-state circuits; a statevector covers twice the qubits in the same
//!   memory.
//! - Qubit counts past the `4^n` ceiling; trajectory sampling on a pure-state
//!   backend scales further.
//! - Noisy circuits with mid-circuit measurement or classical conditioning.
//!   The mixture holds every branch at once, so per-shot feedback cannot be
//!   replayed from it and the noisy terminals reject those shapes.
//! - Adjoint gradients under noise. The adjoint backpropagates against a pure
//!   state and a channel has no reverse evolution to walk; the parameter-shift
//!   terminal serves the noisy gradient from the mixture instead.

#[cfg(feature = "gpu")]
use std::sync::Arc;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::backend::simd;
use crate::backend::statevector::{StatevectorBackend, kernels};
use crate::backend::{Backend, NORM_CLAMP_MIN, reduced_density, schmidt};
use crate::circuit::{ClassicalCondition, Instruction};
use crate::error::Result;
use crate::gates::{DiagEntry, Gate, diag_entries_phase};
#[cfg(feature = "gpu")]
use crate::gpu::{GpuContext, GpuState, kernels::density as dk};
use crate::limits::{LimitKnob, ResolvedLimits};
#[cfg(test)]
use crate::observable::i_pow;
use crate::pauli::PauliTerm;

mod channels;
mod helpers;
mod kraus_nq;
mod native;
mod superop;
use superop::block_superoperator;
pub(crate) use superop::{DeferredSuperoperators, MIN_DEFERRED_QUBITS, PairChannel, past_llc};

#[cfg(feature = "parallel")]
use helpers::row_aligned_tile;
#[cfg(feature = "gpu")]
use helpers::{check_device_budget, launched};
use helpers::{
    conjugate_2x2, conjugate_4x4, conjugate_gate, diagonal_batch_entries, ket_register_gate,
    matrix_1q, ordered_runs, project_tile, reset_fold_pair,
};
/// Exact density-matrix simulator. See the module docs for the state layout.
pub struct DensityMatrixBackend {
    pub(super) num_qubits: usize,
    pub(super) classical_bits: Vec<bool>,
    pub(super) rng: ChaCha8Rng,
    pub(super) sv: StatevectorBackend,
    /// The doubled constituent lists of a batched `MultiFused` and `Multi2q`,
    /// and flat diagonal entries for `BatchPhase`/`BatchRzz`, kept between calls.
    pub(super) multi_1q_scratch: Vec<(usize, [[Complex64; 2]; 2])>,
    pub(super) multi_2q_scratch: Vec<(usize, usize, [[Complex64; 4]; 4])>,
    pub(super) diag_scratch: Vec<DiagEntry>,
    pub(super) limits: ResolvedLimits,
    #[cfg(feature = "gpu")]
    pub(super) gpu_context: Option<Arc<GpuContext>>,
}

impl DensityMatrixBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            sv: StatevectorBackend::with_limits(seed, limits),
            limits: *limits,
            multi_1q_scratch: Vec::new(),
            multi_2q_scratch: Vec::new(),
            diag_scratch: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu_context: None,
        }
    }

    /// Hold the mixture on the device bound to `context`.
    ///
    /// A device that cannot hold the `4^n` buffer is an error at
    /// [`Backend::init`], never a host fallback. A kernel launch that fails
    /// under one of the infallible channel entry points panics.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu_context = Some(context.clone());
        self.sv = self.sv.with_gpu(context);
        self
    }

    #[cfg(feature = "gpu")]
    pub(super) fn device(&mut self) -> Option<(Arc<GpuContext>, &mut GpuState)> {
        let gpu = self.sv.gpu_state_mut()?;
        let ctx = gpu.context().clone();
        Some((ctx, gpu))
    }

    /// The full `4^n` buffer, row-major as the module docs lay it out. Reads
    /// back from the device when the mixture is resident there.
    pub fn density_matrix(&self) -> Result<Vec<Complex64>> {
        self.sv.export_statevector()
    }

    /// Purity `Tr(rho^2)`, equal to `1` for a pure state and less otherwise.
    pub fn purity(&self) -> f64 {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.sv.gpu_state() {
            return launched(dk::norm_sqr(gpu.context(), gpu, self.num_qubits));
        }
        crate::backend::state_norm_sqr(&self.sv.state)
    }

    /// Overwrite this density matrix from `source`, reusing the `4^n` host or
    /// device buffer without Hermiticity or trace re-validation.
    pub(crate) fn copy_state_from(&mut self, source: &Self) -> Result<()> {
        self.num_qubits = source.num_qubits;
        self.classical_bits.clone_from(&source.classical_bits);
        #[cfg(feature = "gpu")]
        if source.sv.is_gpu_resident() {
            return self.sv.copy_gpu_state_from(&source.sv);
        }
        self.sv.copy_state_from(&source.sv);
        Ok(())
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn host_state_slice(&self) -> &[Complex64] {
        self.sv.state_vector()
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn copy_from_host_slice(&mut self, src: &[Complex64], num_qubits: usize) {
        self.num_qubits = num_qubits;
        self.sv.copy_from_host_slice(src, 2 * num_qubits, 1.0);
    }

    /// Apply a local Pauli measurement basis rotation layer (`X` -> `H`,
    /// `Y` -> `H Sdg`, `Z` -> identity) to the density matrix.
    pub(crate) fn apply_local_pauli_layer(
        &mut self,
        basis_x: &[u64],
        basis_z: &[u64],
    ) -> Result<()> {
        let n = self.num_qubits;
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let h_mat = [
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(inv_sqrt2, 0.0),
            ],
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(-inv_sqrt2, 0.0),
            ],
        ];
        let h_sdg_mat = [
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(0.0, -inv_sqrt2),
            ],
            [
                Complex64::new(inv_sqrt2, 0.0),
                Complex64::new(0.0, inv_sqrt2),
            ],
        ];
        for q in 0..n {
            let word = q / 64;
            let mask = 1u64 << (q % 64);
            match ((basis_x[word] & mask) != 0, (basis_z[word] & mask) != 0) {
                (true, false) => self.apply_1q_sandwich(q, &h_mat)?,
                (true, true) => self.apply_1q_sandwich(q, &h_sdg_mat)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Draw a single computational-basis outcome from the density matrix
    /// diagonal using an early-exit scan (zero allocation on host).
    pub(crate) fn sample_diagonal_single(&self, u: f64) -> Result<usize> {
        let target = u.clamp(0.0, 1.0 - f64::EPSILON);
        let d = 1usize << self.num_qubits;
        #[cfg(feature = "gpu")]
        if self.sv.is_gpu_resident() {
            let probs = self.probabilities()?;
            let mut cum = 0.0;
            for (k, &p) in probs.iter().enumerate() {
                cum += p;
                if cum >= target {
                    return Ok(k);
                }
            }
            return Ok(d.saturating_sub(1));
        }
        let mut cum = 0.0;
        for k in 0..d {
            cum += self.sv.state[k * d + k].re.max(0.0);
            if cum >= target {
                return Ok(k);
            }
        }
        Ok(d.saturating_sub(1))
    }

    /// The host cap, or with a device attached the VRAM budget in its place.
    fn check_capacity(&self, num_qubits: usize) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ctx) = &self.gpu_context {
            return check_device_budget(ctx, num_qubits);
        }
        crate::backend::check_state_allocation(
            "density_matrix",
            num_qubits,
            self.limits.density_matrix_qubits,
            LimitKnob::DensityMatrixQubits,
        )
    }

    #[inline]
    pub(super) fn dim(&self) -> usize {
        1usize << self.num_qubits
    }

    /// `rho_A[t * dim + t'] = sum_e rho[idx(t, e)][idx(t', e)]` over the
    /// `2^(n - k)` traced indices `e`, `buffer` being the `4^n` mixture in the
    /// module's layout. Once the buffer is the size of a statevector past the
    /// parallel threshold the work is split either as stripes of result rows,
    /// which repeat only the `k` bit insertions of each traced index, or as a
    /// fold over the traced index whose jobs each zero and merge a
    /// `dim * dim` accumulator; the stripe wins once the insertions cost less
    /// than that.
    fn partial_trace(&self, buffer: &[Complex64], subsystem: &[usize]) -> Vec<Complex64> {
        let d = self.dim();
        let k = subsystem.len();
        let dim = 1usize << k;
        let offsets = reduced_density::row_offsets(subsystem);
        let mut ascending = subsystem.to_vec();
        ascending.sort_unstable();
        let groups = d >> k;

        let accumulate_rows = |rows: &mut [Complex64], first: usize, base: usize| {
            for (r, out) in rows.chunks_exact_mut(dim).enumerate() {
                let row = (base | offsets[first + r]) * d + base;
                for (entry, &off) in out.iter_mut().zip(&offsets) {
                    *entry += buffer[row | off];
                }
            }
        };
        let zero = Complex64::new(0.0, 0.0);
        #[cfg(feature = "parallel")]
        if self.sv.num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use rayon::prelude::*;
            if groups * k < 2 * dim * dim {
                let rows = reduced_density::stripe_rows(dim);
                let mut rho = vec![zero; dim * dim];
                rho.par_chunks_mut(rows * dim)
                    .enumerate()
                    .for_each(|(stripe, out)| {
                        for e in 0..groups {
                            let base = reduced_density::traced_base(e, &ascending);
                            accumulate_rows(out, stripe * rows, base);
                        }
                    });
                return rho;
            }
            let fresh = || vec![zero; dim * dim];
            let add = |mut a: Vec<Complex64>, b: Vec<Complex64>| {
                for (x, y) in a.iter_mut().zip(&b) {
                    *x += y;
                }
                a
            };
            return (0..groups)
                .into_par_iter()
                .with_min_len(reduced_density::fold_min_len(groups, dim * dim))
                .fold(fresh, |mut acc, e| {
                    accumulate_rows(&mut acc, 0, reduced_density::traced_base(e, &ascending));
                    acc
                })
                .reduce(fresh, add);
        }
        let mut rho = vec![zero; dim * dim];
        for e in 0..groups {
            accumulate_rows(&mut rho, 0, reduced_density::traced_base(e, &ascending));
        }
        rho
    }

    fn conjugate_buffer(&mut self) -> Result<()> {
        #[cfg(test)]
        CONJUGATE_BUFFER_CALLS.with(|c| c.set(c.get() + 1));
        #[cfg(feature = "gpu")]
        {
            let n = self.num_qubits;
            if let Some((ctx, gpu)) = self.device() {
                return dk::conjugate(&ctx, gpu, n);
            }
        }
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            if self.sv.state.len() >= (1 << crate::platform::PARALLEL_THRESHOLD_QUBITS) {
                self.sv
                    .state
                    .par_iter_mut()
                    .for_each(|amp| *amp = amp.conj());
                return Ok(());
            }
        }
        for amp in self.sv.state.iter_mut() {
            *amp = amp.conj();
        }
        Ok(())
    }

    /// A two-qubit matrix on the embedded buffer, on whichever side holds it.
    fn fused_2q(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some((ctx, gpu)) = self.device() {
            return crate::gpu::kernels::dense::launch_apply_fused_2q(&ctx, gpu, q0, q1, mat);
        }
        self.sv.apply_fused_2q(q0, q1, mat);
        Ok(())
    }

    /// Apply a compiled one-qubit block superoperator in a single buffer pass.
    ///
    /// The `(row-bit, col-bit)` block of `qubit` is the two-qubit subspace
    /// `(qubit + n, qubit)` of the embedded `2n`-qubit statevector, so the
    /// statevector two-qubit kernel applies `S` directly. That kernel indexes
    /// its matrix as `2 * bit(q0) + bit(q1)`, matching the block index `2a + b`
    /// once the row bit is passed as `q0`.
    pub(super) fn apply_block_superoperator(
        &mut self,
        qubit: usize,
        s: &[[Complex64; 4]; 4],
    ) -> Result<()> {
        let n = self.num_qubits;
        self.fused_2q(qubit + n, qubit, s)
    }

    /// Evolve `rho -> U rho U^dagger` for the unitary `gate` on `targets`.
    ///
    /// `U` applies to the ket register (targets and payload indices offset by
    /// `n`, see [`ket_register_gate`]) for the left product `U rho`, and
    /// `conj(U)` to the bra register (indices unchanged) for the right product
    /// `rho U^dagger`. Variants with no native conjugate form fall back to
    /// conjugating the whole buffer around the gate, which costs two extra
    /// passes.
    ///
    /// One-qubit gates take [`DensityMatrixBackend::apply_1q_sandwich`], `Rzz`
    /// takes [`DensityMatrixBackend::apply_rzz_sandwich`], and the diagonal
    /// batches take [`DensityMatrixBackend::apply_diagonal_sandwich`]. All
    /// three fold both products into one pass rather than taking a conjugate
    /// form here.
    ///
    /// `Multi2q` takes [`DensityMatrixBackend::apply_multi_2q_sandwich`] on the
    /// host and one constituent at a time on the device. `MultiFused` entries
    /// are one per qubit and commute, so its list is order independent: past
    /// the parallel threshold on the host it takes
    /// [`DensityMatrixBackend::apply_multi_1q_sandwich`], and elsewhere the
    /// per-constituent one-qubit sandwich.
    pub(super) fn apply_unitary(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let n = self.num_qubits;

        if let Some(mat) = matrix_1q(gate) {
            return self.apply_1q_sandwich(targets[0], &mat);
        }

        match gate {
            Gate::MultiFused(data) => {
                if !self.sv.is_gpu_resident() && 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS
                {
                    return self.apply_multi_1q_sandwich(&data.gates, data.all_diagonal);
                }
                for (qubit, mat) in data.gates.iter() {
                    self.apply_1q_sandwich(*qubit, mat)?;
                }
                return Ok(());
            }
            Gate::Rzz(theta) => {
                return self.apply_rzz_sandwich(targets[0], targets[1], *theta);
            }
            Gate::Cx if !self.sv.is_gpu_resident() => {
                let (c, t) = (targets[0], targets[1]);
                if c != t && c < n && t < n {
                    self.apply_cx_sandwich(c, t);
                    return Ok(());
                }
            }
            Gate::Multi2q(data) => {
                if !self.sv.is_gpu_resident() {
                    self.apply_multi_2q_sandwich(&data.gates);
                    return Ok(());
                }
                for &(q0, q1, ref mat) in data.gates.iter() {
                    self.fused_2q(q0 + n, q1 + n, mat)?;
                }
                for &(q0, q1, ref mat) in data.gates.iter() {
                    self.fused_2q(q0, q1, &conjugate_4x4(mat))?;
                }
                return Ok(());
            }
            _ => {}
        }

        let mut diag_scratch = std::mem::take(&mut self.diag_scratch);
        let handled = diagonal_batch_entries(gate, targets, &mut diag_scratch)
            .map(|entries| self.apply_diagonal_sandwich(entries));
        self.diag_scratch = diag_scratch;
        if let Some(result) = handled {
            return result;
        }

        let ket_targets: SmallVec<[usize; 4]> = targets.iter().map(|&t| t + n).collect();
        self.sv.apply(&Instruction::Gate {
            gate: ket_register_gate(gate, n).into_owned(),
            targets: ket_targets,
        })?;

        let bra_targets: SmallVec<[usize; 4]> = targets.iter().copied().collect();
        if let Some(conjugate) = conjugate_gate(gate) {
            return self.sv.apply(&Instruction::Gate {
                gate: conjugate,
                targets: bra_targets,
            });
        }

        self.conjugate_buffer()?;
        self.sv.apply(&Instruction::Gate {
            gate: gate.clone(),
            targets: bra_targets,
        })?;
        self.conjugate_buffer()
    }

    /// Evolve `rho -> CX(c, t) rho CX(c, t)` in one in-place permutation pass.
    ///
    /// Swaps contiguous runs of length `2^min(c, t)` across the six disjoint
    /// two-cycles of the `(c_ket, t_ket, c_bra, t_bra)` block, leaving the
    /// `(c_ket = 0, c_bra = 0)` quarter untouched.
    fn apply_cx_sandwich(&mut self, c: usize, t: usize) {
        let n = self.num_qubits;
        let mut positions = [c, t, c + n, t + n];
        positions.sort_unstable();
        let stride = 1usize << positions[0];
        let num_runs = (1usize << (2 * n - 4)) / stride;

        let cm_k = 1usize << (c + n);
        let tm_k = 1usize << (t + n);
        let cm_b = 1usize << c;
        let tm_b = 1usize << t;
        let pairs: [(usize, usize); 6] = [
            (cm_k, cm_k | tm_k),
            (cm_k | tm_b, cm_k | tm_k | tm_b),
            (cm_b, cm_b | tm_b),
            (cm_b | tm_k, cm_b | tm_k | tm_b),
            (cm_k | cm_b, cm_k | cm_b | tm_k | tm_b),
            (cm_k | cm_b | tm_k, cm_k | cm_b | tm_b),
        ];

        #[cfg(feature = "parallel")]
        if 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::{MIN_PAR_ELEMS, SendPtr};
            use rayon::prelude::*;

            let ptr = SendPtr(self.sv.state.as_mut_ptr());
            let min_len = (MIN_PAR_ELEMS / (16 * stride)).max(1);
            (0..num_runs)
                .into_par_iter()
                .with_min_len(min_len)
                .for_each(move |run| {
                    let base = helpers::block_base(run * stride, &positions);
                    // SAFETY: `block_base(run * stride, &positions)` clears the four
                    // bits `{c, t, c+n, t+n}` and all bits below `positions[0]`, so
                    // the 12 `stride`-element spans indexed by `pairs` are pairwise
                    // disjoint, in bounds of `4^n`, and disjoint across all `run`.
                    unsafe {
                        let raw = ptr.as_f64_ptr() as *mut Complex64;
                        for &(a, b) in &pairs {
                            std::ptr::swap_nonoverlapping(
                                raw.add(base | a),
                                raw.add(base | b),
                                stride,
                            );
                        }
                    }
                });
            return;
        }

        let raw = self.sv.state.as_mut_ptr();
        for run in 0..num_runs {
            let base = helpers::block_base(run * stride, &positions);
            // SAFETY: same disjointness and bounds invariant as the parallel arm.
            unsafe {
                for &(a, b) in &pairs {
                    std::ptr::swap_nonoverlapping(raw.add(base | a), raw.add(base | b), stride);
                }
            }
        }
    }

    /// Evolve `rho -> U rho U^dagger` for a one-qubit `U`.
    ///
    /// Above the parallel threshold, and always on the device, the two products
    /// compile to one block superoperator and sweep the buffer once; below it
    /// the superoperator's dense 4x4 block loses to one blocked register pass,
    /// and a diagonal `U` keeps its two phase passes.
    fn apply_1q_sandwich(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        let n = self.num_qubits;
        if self.sv.is_gpu_resident() || 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            let s = block_superoperator(&[*matrix]);
            return self.apply_block_superoperator(qubit, &s);
        }
        if matrix[0][1].norm() >= 1e-14 || matrix[1][0].norm() >= 1e-14 {
            simd::apply_1q_sandwich_blocked(&mut self.sv.state, n, qubit, matrix);
            return Ok(());
        }
        self.sv.apply_1q_matrix(qubit + n, matrix)?;
        self.sv.apply_1q_matrix(qubit, &conjugate_2x2(matrix))
    }

    /// Evolve `rho -> U rho U^dagger` for a `Multi2q` batch `U`.
    ///
    /// The statevector kernel keeps list order only for a batch that fits one
    /// subcube or the in-place tile; past that its tiered pass reorders gates
    /// across tiers, and the `+n` shift onto the ket register pushes a list
    /// fusion built to fit past it. The ket constituents and their bra
    /// conjugates act on disjoint registers and commute, so the doubled list
    /// is cut into the longest runs [`kernels::multi_2q_ordered_prefix`]
    /// allows, each one tiled pass. A split that needs no fewer passes than one
    /// per ket constituent plus the bra half keeps that route instead.
    fn apply_multi_2q_sandwich(&mut self, gates: &[(usize, usize, [[Complex64; 4]; 4])]) {
        let n = self.num_qubits;
        self.multi_2q_scratch.clear();
        self.multi_2q_scratch
            .extend(gates.iter().map(|&(q0, q1, mat)| (q0 + n, q1 + n, mat)));
        self.multi_2q_scratch.extend(
            gates
                .iter()
                .map(|&(q0, q1, ref mat)| (q0, q1, conjugate_4x4(mat))),
        );
        let num_qubits = self.sv.num_qubits;
        let (ket, bra) = self.multi_2q_scratch.split_at(gates.len());
        let bra_ordered = kernels::multi_2q_ordered_prefix(bra, num_qubits) == bra.len();
        let per_constituent = ket.len() + if bra_ordered { 1 } else { bra.len() };
        if ordered_runs(&self.multi_2q_scratch, num_qubits).count() < per_constituent {
            for run in ordered_runs(&self.multi_2q_scratch, num_qubits) {
                self.sv.apply_multi_2q(run);
            }
            return;
        }
        for &(q0, q1, ref mat) in ket {
            self.sv.apply_fused_2q(q0, q1, mat);
        }
        if bra_ordered {
            self.sv.apply_multi_2q(bra);
        } else {
            for &(q0, q1, ref mat) in bra {
                self.sv.apply_fused_2q(q0, q1, mat);
            }
        }
    }

    /// Evolve `rho -> U rho U^dagger` for a `MultiFused` batch `U`.
    ///
    /// The constituents on the ket register and their conjugates on the bra
    /// register are `2k` one-qubit gates on distinct qubits, so the doubled list
    /// can run through the statevector `MultiFused` kernel as one batch.
    /// It does when [`kernels::multi_1q_sweeps`] counts fewer passes than the
    /// `k` one-qubit sandwiches; otherwise the sandwiches run. An all-diagonal
    /// batch of two or more takes [`DensityMatrixBackend::apply_diagonal_sandwich`],
    /// one sweep.
    fn apply_multi_1q_sandwich(
        &mut self,
        gates: &[(usize, [[Complex64; 2]; 2])],
        all_diagonal: bool,
    ) -> Result<()> {
        if all_diagonal && gates.len() > 1 {
            let mut scratch = std::mem::take(&mut self.diag_scratch);
            scratch.clear();
            scratch.extend(gates.iter().map(|&(qubit, m)| DiagEntry::Phase1q {
                qubit,
                d0: m[0][0],
                d1: m[1][1],
            }));
            let result = self.apply_diagonal_sandwich(&scratch);
            self.diag_scratch = scratch;
            return result;
        }
        if !all_diagonal {
            let n = self.num_qubits;
            self.multi_1q_scratch.clear();
            for &(qubit, ref mat) in gates {
                self.multi_1q_scratch.push((qubit + n, *mat));
                self.multi_1q_scratch.push((qubit, conjugate_2x2(mat)));
            }
            if kernels::multi_1q_sweeps(&self.multi_1q_scratch, self.sv.num_qubits) < gates.len() {
                self.sv.apply_multi_1q(&self.multi_1q_scratch);
                return Ok(());
            }
        }
        for (qubit, mat) in gates {
            self.apply_1q_sandwich(*qubit, mat)?;
        }
        Ok(())
    }

    /// Evolve `rho -> R rho R^dagger` for `R = Rzz(theta)` in one buffer pass.
    ///
    /// Both factors are diagonal, so the entry at `(r, c)` picks up
    /// `phase(p_r) * conj(phase(p_c))` where `p` is the parity of the target
    /// pair in that register and `phase` is the statevector kernel's
    /// `[exp(-i theta/2), exp(+i theta/2)]`. Conjugate phases cancel wherever
    /// the two registers agree on parity, which is half the sixteen entry
    /// classes, and the rest carry `exp(-i theta)` or its conjugate. The
    /// generic route's two register passes therefore collapse onto the single
    /// contiguous pass [`DensityMatrixBackend::kraus_2q_diagonal_sweep`]
    /// already runs for a diagonal channel.
    ///
    /// On the host from `min(q0, q1) = 3`, where one class covers runs of at
    /// least 128 bytes and so whole cache lines at any 16-byte alignment, the
    /// pass is [`DensityMatrixBackend::kraus_2q_diagonal_runs`] instead, which
    /// leaves the cancelled classes unread.
    fn apply_rzz_sandwich(&mut self, q0: usize, q1: usize, theta: f64) -> Result<()> {
        let diag = Self::rzz_sandwich_diagonal(theta);
        if q0.min(q1) >= 3 && !self.sv.is_gpu_resident() {
            self.kraus_2q_diagonal_runs(&diag, q0, q1);
            return Ok(());
        }
        self.kraus_2q_diagonal_sweep(&diag, q0, q1)
    }

    /// The table [`DensityMatrixBackend::apply_rzz_sandwich`] sweeps. The
    /// cancelled classes hold exactly 1, which a phase times its conjugate can
    /// miss by one rounding (`1 - 2^-53` at `theta = 0.3`).
    fn rzz_sandwich_diagonal(theta: f64) -> [Complex64; 16] {
        let phase = [
            Complex64::from_polar(1.0, -theta / 2.0),
            Complex64::from_polar(1.0, theta / 2.0),
        ];
        let mut diag = [Complex64::new(1.0, 0.0); 16];
        for tr in 0..4usize {
            for tc in 0..4usize {
                let pr = ((tr >> 1) ^ tr) & 1;
                let pc = ((tc >> 1) ^ tc) & 1;
                if pr != pc {
                    diag[4 * tr + tc] = phase[pr] * phase[pc].conj();
                }
            }
        }
        diag
    }

    /// Evolve `rho -> D rho D^dagger` for a diagonal batch `D` in one buffer
    /// pass.
    ///
    /// A diagonal `D` scales `<r|rho|c>` by `f(r) * conj(f(c))`, where `f` is
    /// the combined phase the payload puts on a basis index. The embedded
    /// layout splits the buffer index into exactly those two operands, `r` in
    /// the high `n` bits and `c` in the low `n`, so one table of `2^n` phases
    /// serves both registers and the sweep reads it twice per amplitude. The
    /// table costs `2^n` against the `4^n` buffer it saves three passes on: the
    /// generic route has no conjugate form for these variants and pays two
    /// register passes plus two buffer conjugations. Entries are diagonal, so
    /// their order does not matter and the tier reordering cannot arise.
    fn apply_diagonal_sandwich(&mut self, entries: &[DiagEntry]) -> Result<()> {
        let n = self.num_qubits;
        let d = self.dim();
        let ket: Vec<Complex64> = (0..d).map(|r| diag_entries_phase(r, entries)).collect();

        #[cfg(feature = "gpu")]
        if let Some((ctx, gpu)) = self.device() {
            return dk::diagonal_sandwich(&ctx, gpu, n, &ket);
        }

        let bra: Vec<Complex64> = ket.iter().map(|f| f.conj()).collect();

        #[cfg(feature = "parallel")]
        if 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ELEMS;
            use rayon::prelude::*;

            self.sv
                .state
                .par_iter_mut()
                .enumerate()
                .with_min_len(MIN_PAR_ELEMS)
                .for_each(|(idx, amp)| {
                    *amp *= ket[idx >> n] * bra[idx & (d - 1)];
                });
            return Ok(());
        }

        for (idx, amp) in self.sv.state.iter_mut().enumerate() {
            *amp *= ket[idx >> n] * bra[idx & (d - 1)];
        }
        Ok(())
    }

    /// `P(qubit = |1>) = Tr(P_1 rho)`, the sum of the diagonal `rho` entries
    /// whose row index has `qubit` set.
    fn prob_one(&self, qubit: usize) -> Result<f64> {
        let d = self.dim();
        let bit = 1usize << qubit;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.sv.gpu_state() {
            let diag = dk::diagonal(gpu.context(), gpu, self.num_qubits)?;
            let p1: f64 = diag
                .iter()
                .enumerate()
                .filter(|(r, _)| r & bit != 0)
                .map(|(_, p)| p)
                .sum();
            return Ok(p1.clamp(0.0, 1.0));
        }
        let mut p1 = 0.0;
        for r in 0..d {
            if r & bit != 0 {
                p1 += self.sv.state[r * d + r].re;
            }
        }
        Ok(p1.clamp(0.0, 1.0))
    }

    /// Sample and project qubit `qubit`, recording the outcome in
    /// `classical_bit`. Collapses `rho -> P_m rho P_m / p_m`, which in the
    /// embedded layout zeroes every entry whose row or column disagrees with
    /// the outcome on `qubit` and rescales the survivors to unit trace.
    fn apply_measure(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        let p1 = self.prob_one(qubit)?;
        let u: f64 = self.rng.random();
        let outcome = u < p1;
        self.classical_bits[classical_bit] = outcome;
        let p = if outcome { p1 } else { 1.0 - p1 };
        self.project(qubit, outcome, p)
    }

    /// Deterministic reset `rho -> |0><0| (x) tr_q rho`: fold the block with
    /// `qubit` set on both row and column into the block with it clear on both,
    /// then zero the three sibling entries that still touch `qubit`. The four
    /// entry classes are contiguous runs of the buffer, so the pass walks
    /// `2 * rmask` blocks rather than scattering per block base.
    fn apply_reset(&mut self, qubit: usize) -> Result<()> {
        let n = self.num_qubits;
        #[cfg(feature = "gpu")]
        if let Some((ctx, gpu)) = self.device() {
            return dk::reset(&ctx, gpu, n, qubit);
        }
        let rmask = 1usize << (qubit + n);
        let cmask = 1usize << qubit;
        let block_size = rmask << 1;

        #[cfg(feature = "parallel")]
        if 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::chunk_min_len;
            use rayon::prelude::*;

            if self.sv.state.len() / block_size >= 4 {
                self.sv
                    .state
                    .par_chunks_mut(block_size)
                    .with_min_len(chunk_min_len(block_size))
                    .for_each(|block| {
                        let (r0, r1) = block.split_at_mut(rmask);
                        reset_fold_pair(r0, r1, cmask);
                    });
                return Ok(());
            }

            let tile = row_aligned_tile(cmask, rmask);
            for block in self.sv.state.chunks_mut(block_size) {
                let (r0, r1) = block.split_at_mut(rmask);
                r0.par_chunks_mut(tile)
                    .zip(r1.par_chunks_mut(tile))
                    .for_each(|(t0, t1)| reset_fold_pair(t0, t1, cmask));
            }
            return Ok(());
        }

        for block in self.sv.state.chunks_mut(block_size) {
            let (r0, r1) = block.split_at_mut(rmask);
            reset_fold_pair(r0, r1, cmask);
        }
        Ok(())
    }

    /// Project `rho` onto the `outcome` subspace of `qubit` with outcome
    /// probability `p`, renormalizing the survivors to unit trace.
    fn project(&mut self, qubit: usize, outcome: bool, p: f64) -> Result<()> {
        let n = self.num_qubits;
        let rmask = 1usize << (qubit + n);
        let cmask = 1usize << qubit;
        let scale = Complex64::new(1.0 / p.clamp(NORM_CLAMP_MIN, 1.0), 0.0);

        #[cfg(feature = "gpu")]
        if let Some((ctx, gpu)) = self.device() {
            return dk::project(&ctx, gpu, n, qubit, outcome, scale.re);
        }

        #[cfg(feature = "parallel")]
        if 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::chunk_min_len;
            use rayon::prelude::*;

            let tile = row_aligned_tile(cmask, rmask);
            self.sv
                .state
                .par_chunks_mut(tile)
                .with_min_len(chunk_min_len(tile))
                .enumerate()
                .for_each(|(t, chunk)| {
                    project_tile(chunk, t * tile, rmask, cmask, outcome, scale);
                });
            return Ok(());
        }

        for (t, chunk) in self.sv.state.chunks_mut(rmask).enumerate() {
            project_tile(chunk, t * rmask, rmask, cmask, outcome, scale);
        }
        Ok(())
    }

    fn apply_conditional(
        &mut self,
        condition: &ClassicalCondition,
        gate: &Gate,
        targets: &[usize],
    ) -> Result<()> {
        if condition.evaluate(&self.classical_bits) {
            self.apply_unitary(gate, targets)?;
        }
        Ok(())
    }

    /// Apply `rho -> sum_k K_k rho K_k^dagger` on `qubit` in one buffer sweep,
    /// through a 4x4 superoperator compiled from the Kraus set and acting on
    /// each `(row-bit, col-bit)` block of `rho`.
    pub fn apply_1q_kraus(&mut self, qubit: usize, kraus: &[[[Complex64; 2]; 2]]) {
        self.apply_1q_kraus_impl(qubit, kraus);
    }

    /// Apply symmetric two-qubit depolarizing on `(q0, q1)`:
    /// `rho -> (1-p) rho + (p/15) sum_{P != I(x)I} P rho P`, summed over the 15
    /// non-identity two-qubit Paulis.
    ///
    /// # Panics
    ///
    /// If `q0` and `q1` are equal or outside the register, as
    /// [`DensityMatrixBackend::apply_2q_kraus`] does.
    pub fn apply_2q_depolarizing(&mut self, q0: usize, q1: usize, p: f64) {
        self.apply_2q_depolarizing_impl(q0, q1, p);
    }

    /// Apply a two-qubit Kraus channel `rho -> sum_k K_k rho K_k^dagger` on `(q0, q1)`.
    ///
    /// # Panics
    ///
    /// If `q0` and `q1` are equal or outside the register. A model built through
    /// [`NoiseModel`](crate::NoiseModel) is rejected before it reaches here.
    pub fn apply_2q_kraus(&mut self, q0: usize, q1: usize, kraus: &[[[Complex64; 4]; 4]]) {
        self.apply_2q_kraus_impl(q0, q1, kraus);
    }

    /// Exact `Tr(rho P)` for every joint Pauli reduced to `(xmask, zmask, num_y)`.
    pub fn expectations_pauli(&self, masks: &[(usize, usize, u32)]) -> Vec<f64> {
        self.expectations_pauli_impl(masks)
    }
}

impl crate::backend::sealed::Sealed for DensityMatrixBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            initial_state: true,
            initial_density_matrix: true,
            fused_gates: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }
}

impl Backend for DensityMatrixBackend {
    fn name(&self) -> &'static str {
        "density_matrix"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::DensityMatrix
    }

    fn schmidt_values(&mut self, _subsystem: &[usize]) -> Result<Vec<f64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "Schmidt values of a mixed state".to_string(),
        })
    }

    /// Declined: the fidelity of two mixtures is not an inner product, and a
    /// mixture holds no statevector for the dense route to export.
    fn overlap_sq(&self, _other: &dyn Backend) -> Result<f64> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "state overlap".to_string(),
        })
    }

    /// Partial trace of the `4^n` buffer, `2^(n + k)` reads. On the device,
    /// the reduction runs on GPU and transfers only the `4^k` output matrix
    /// across PCIe without hitting the full-register export cap.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.sv.gpu_state() {
            let mut rho = dk::partial_trace(gpu.context(), gpu, self.num_qubits, subsystem)?;
            reduced_density::normalize_trace(&mut rho, dim);
            return Ok(rho);
        }
        let mut rho = self.partial_trace(&self.sv.state, subsystem);
        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    fn placement(&self) -> crate::metadata::Placement {
        if self.sv.is_gpu_resident() {
            crate::metadata::Placement::Device
        } else {
            crate::metadata::Placement::Host
        }
    }

    /// With a device attached the host cap does not apply: the mixture is
    /// budgeted against free VRAM instead, before anything is allocated.
    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.check_capacity(num_qubits)?;
        self.num_qubits = num_qubits;
        self.classical_bits = vec![false; num_classical_bits];
        self.sv.init_unpinned(2 * num_qubits, 0)
    }

    /// The buffer becomes `rho` itself: moved in on the host, uploaded in one
    /// transfer when the mixture is device resident. The cap check of
    /// [`init`](Self::init) runs first, before the buffer is sized.
    fn init_from_density_matrix(
        &mut self,
        rho: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let num_qubits = crate::backend::validate_initial_density_matrix(&rho)?;
        self.check_capacity(num_qubits)?;
        self.num_qubits = num_qubits;
        self.classical_bits = vec![false; num_classical_bits];
        self.sv.init_from_state(rho, 0)
    }

    /// Starts from the pure mixture `|psi><psi|`, so the buffer is the `4^n`
    /// outer product of `amplitudes` with its own conjugate. The cap check in
    /// [`init`](Self::init) runs first, before that buffer is sized.
    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        crate::backend::validate_initial_amplitudes(&amplitudes)?;
        let num_qubits = amplitudes.len().trailing_zeros() as usize;
        self.init(num_qubits, num_classical_bits)?;

        #[cfg(feature = "gpu")]
        if let Some((ctx, gpu)) = self.device() {
            return dk::outer_product(&ctx, gpu, num_qubits, &amplitudes);
        }

        let d = amplitudes.len();
        for (row, &amp) in amplitudes.iter().enumerate() {
            let dst = &mut self.sv.state[row * d..(row + 1) * d];
            for (entry, &col) in dst.iter_mut().zip(amplitudes.iter()) {
                *entry = amp * col.conj();
            }
        }
        Ok(())
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        use crate::backend::statevector::schedule;
        #[cfg(feature = "gpu")]
        if self.sv.is_gpu_resident() {
            return self.apply_instructions_gpu_tiled(instructions);
        }
        if !schedule::enabled(2 * self.num_qubits) {
            for inst in instructions {
                self.apply(inst)?;
            }
            return Ok(());
        }
        let mut start = 0;
        for (i, inst) in instructions.iter().enumerate() {
            if !schedule::supported(inst) {
                self.sv
                    .apply_doubled_schedule(&instructions[start..i], self.num_qubits)?;
                self.apply(inst)?;
                start = i + 1;
            }
        }
        self.sv
            .apply_doubled_schedule(&instructions[start..], self.num_qubits)
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.apply_unitary(gate, targets),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => {
                Err(crate::backend::save_not_applied("DensityMatrix", label))
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => self.apply_measure(*qubit, *classical_bit),
            Instruction::Reset { qubit } => self.apply_reset(*qubit),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => self.apply_conditional(condition, gate, targets),
            Instruction::Region(region) => self.apply_region(region),
        }
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let d = crate::backend::statevector_probability_len(
            self.name(),
            self.num_qubits,
            &self.limits,
        )?;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.sv.gpu_state() {
            let mut diag = dk::diagonal(gpu.context(), gpu, self.num_qubits)?;
            for p in &mut diag {
                *p = p.max(0.0);
            }
            return Ok(diag);
        }
        let mut probs = vec![0.0f64; d];
        for (k, p) in probs.iter_mut().enumerate() {
            *p = self.sv.state[k * d + k].re.max(0.0);
        }
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// The mixture is a `2n`-qubit statevector, so every fusion floor is
    /// reached at half the circuit width the statevector needs.
    fn fusion_state_qubits(&self, num_qubits: usize) -> usize {
        2 * num_qubits
    }

    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        self.prob_one(qubit)
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.apply_reset(qubit)
    }

    /// `Tr(rho P_k)` per observable, the mixed-state reading of the trait's
    /// `<psi|P_k|psi>`. `rho` is trace-one by construction, so no
    /// normalization divide is needed.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let masks = observables
            .iter()
            .map(|observable| crate::observable::pauli_masks(observable, self.num_qubits))
            .collect::<Result<Vec<_>>>()?;
        Ok(self.expectations_pauli(&masks))
    }

    /// On the device the four entries come from the Pauli sums `T`, `Z`, `X`,
    /// and `Y` on `qubit`: the diagonal is `(T +- Z) / 2` and the off-diagonal
    /// pair is `(X +- Y) / 2`, where `Y` carries the row sign and no `i`.
    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let n = self.num_qubits;
        let d = self.dim();
        let bit = 1usize << qubit;
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.sv.gpu_state() {
            let b = bit as u64;
            let sums = dk::pauli_sums(gpu.context(), gpu, n, &[(0, 0), (0, b), (b, 0), (b, b)])?;
            let (t, z, x, y) = (sums[0], sums[1], sums[2], sums[3]);
            return Ok([
                [(t + z) * 0.5, (x + y) * 0.5],
                [(x - y) * 0.5, (t - z) * 0.5],
            ]);
        }
        let others = 1usize << (n - 1);
        let mut r00 = Complex64::new(0.0, 0.0);
        let mut r01 = Complex64::new(0.0, 0.0);
        let mut r10 = Complex64::new(0.0, 0.0);
        let mut r11 = Complex64::new(0.0, 0.0);
        for m in 0..others {
            let base = (m & (bit - 1)) | ((m >> qubit) << (qubit + 1));
            let i1 = base | bit;
            r00 += self.sv.state[base * d + base];
            r01 += self.sv.state[base * d + i1];
            r10 += self.sv.state[i1 * d + base];
            r11 += self.sv.state[i1 * d + i1];
        }
        Ok([[r00, r01], [r10, r11]])
    }

    fn reduced_density_matrix_2q(&mut self, q0: usize, q1: usize) -> Result<[[Complex64; 4]; 4]> {
        assert_ne!(q0, q1, "reduced_density_matrix_2q needs distinct qubits");
        schmidt::validate_qubit_set(&[q1, q0], self.num_qubits)?;
        #[cfg(feature = "gpu")]
        let mut flat = if let Some(gpu) = self.sv.gpu_state() {
            dk::partial_trace(gpu.context(), gpu, self.num_qubits, &[q1, q0])?
        } else {
            self.partial_trace(&self.sv.state, &[q1, q0])
        };
        #[cfg(not(feature = "gpu"))]
        let mut flat = self.partial_trace(&self.sv.state, &[q1, q0]);
        reduced_density::normalize_trace(&mut flat, 4);
        Ok(std::array::from_fn(|r| {
            std::array::from_fn(|c| flat[r * 4 + c])
        }))
    }

    /// Evolve `rho -> K rho K^dagger` for an arbitrary `K`, on the same kernel
    /// selection as the one-qubit branch of `apply_unitary`. Trajectories never
    /// route here, since `supports_noisy_per_shot` excludes the density matrix in
    /// favour of `apply_1q_kraus` on the mixture; this keeps the trait method
    /// allocation-free on every backend that holds a state.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        self.apply_1q_sandwich(qubit, matrix)
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static CONJUGATE_BUFFER_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests;
