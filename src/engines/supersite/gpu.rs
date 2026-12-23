//! Device-resident super-site tensors and the bond algebra that runs on them.

use std::sync::Arc;

use num_complex::Complex64;

use crate::backend::mps::{SvdWorkspace, svd_with_workspace};
use crate::circuit::Instruction;
use crate::engines::spectral_dm::apply_gate_to_buffer;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::gpu::kernels::spectral::{SpectralScratch, gram_g16_bytes};
use crate::gpu::kernels::supersite::{
    Blocks, SlabSource, expand, gram_dd, overlap, recombine, scale_cols,
};
use crate::gpu::{GpuBuffer, GpuContext, complex_as_interleaved_mut};
use crate::pauli::PauliAxis;

use super::dd::{Dd, GramFactor, Mat, RESOLUTION, equilibrate, snap_to_grid, solve_upper};
use super::tsqr::Op2x2;
use super::{BYTES_PER_COMPLEX, PatchSite, SuperSiteOptions, ZERO, truncate_spectrum};

const BACKEND: &str = "supersite-gpu";

/// Column norm of a basis change above which its rounding error, amplified by that norm,
/// leaves one pass short of `1e-13` orthonormality and a second pass runs.
const REORTHOGONALIZE_NORM: f64 = 64.0;

/// Spread of column scales past which a slab is rescaled on the device, since INT8
/// recombination rounds each row relative to its largest entry.
const GRADED_SPREAD: f64 = 16.0;

/// Room for the tables of one bond operation, apart from the Gram slices.
const KERNEL_SCRATCH_BYTES: usize = 256 << 20;

fn is_graded(scale: &[f64]) -> bool {
    let (lo, hi) = scale.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &s| {
        (lo.min(s), hi.max(s))
    });
    hi > GRADED_SPREAD * lo
}

fn reciprocals(scale: &[f64]) -> Vec<f64> {
    scale.iter().map(|s| s.recip()).collect()
}

/// Released slabs kept for reuse, plus the kernel scratch every bond operation shares.
#[derive(Default)]
pub(super) struct Workspace {
    free: Vec<GpuBuffer<f64>>,
    scratch: SpectralScratch,
}

impl Workspace {
    /// A slab of at least `amps` amplitudes with unspecified contents.
    fn acquire(&mut self, ctx: &GpuContext, amps: usize) -> Result<GpuBuffer<f64>> {
        let len = 2 * amps;
        let fit = (0..self.free.len())
            .filter(|&i| (len..=4 * len).contains(&self.free[i].len()))
            .min_by_key(|&i| self.free[i].len());
        if let Some(i) = fit {
            return Ok(self.free.swap_remove(i));
        }
        match GpuBuffer::alloc_zeros(ctx.device(), len) {
            Err(PrismError::ResourceLimit(_)) if !self.free.is_empty() => {
                self.free.clear();
                ctx.synchronize()?;
                GpuBuffer::alloc_zeros(ctx.device(), len)
            }
            other => other,
        }
    }

    fn release(&mut self, buf: GpuBuffer<f64>) {
        self.free.push(buf);
    }

    fn gram(&mut self, ctx: &GpuContext, a: &GpuBuffer<f64>, shape: Blocks) -> Result<Mat> {
        let mut quads = std::mem::take(&mut self.scratch.host_f64);
        let res = gram_dd(ctx, a, shape, &mut self.scratch, &mut quads);
        let g = res.map(|()| Mat::from_quads(shape.cols, &quads));
        self.scratch.host_f64 = quads;
        g
    }

    /// Replace the slab `a` by `a * x`, rounding `x` to the values the device multiplies by.
    fn change_basis(
        &mut self,
        ctx: &GpuContext,
        a: &mut GpuBuffer<f64>,
        shape: Blocks,
        x: &mut Mat,
    ) -> Result<()> {
        let coeff = snap_to_grid(x);
        let mut out = self.acquire(ctx, shape.blocks * shape.rows * x.cols)?;
        recombine(ctx, a, shape, &coeff, x.cols, &mut out, &mut self.scratch)?;
        self.release(std::mem::replace(a, out));
        Ok(())
    }

    /// One Cholesky QR pass. Returns `R` and the largest column norm of the basis change.
    fn qr_pass(
        &mut self,
        ctx: &GpuContext,
        a: &mut GpuBuffer<f64>,
        shape: Blocks,
    ) -> Result<(Mat, f64)> {
        let mut g = self.gram(ctx, a, shape)?;
        let scale = equilibrate(&mut g);
        let inv_scale = reciprocals(&scale);
        let factor = GramFactor::new(g);
        let exact = factor.inverse();
        let growth = exact.max_col_norm();
        let mut x = exact.clone();
        if is_graded(&scale) {
            scale_cols(ctx, a, shape, &scale, &mut self.scratch)?;
            self.change_basis(ctx, a, shape, &mut x)?;
        } else {
            x.scale_rows(&scale);
            self.change_basis(ctx, a, shape, &mut x)?;
            x.scale_rows(&inv_scale);
        }
        let on_pivots = exact.select_rows(&factor.pivots).mul(&factor.y);
        let mut r = solve_upper(&x.select_rows(&factor.pivots), &on_pivots);
        r.scale_cols(&inv_scale);
        Ok((r, growth))
    }

    /// Factor the slab `A = Q R` in place: `a` ends up holding the `rank` orthonormal columns
    /// of `Q`, and the `rank x cols` factor `R` is returned.
    ///
    /// Cholesky QR on Gram matrices accumulated in double-double. With columns scaled near
    /// unit norm, directions weaker than [`RESOLUTION`] are dropped; a double Gram matrix
    /// would lose them from `1e-8` down. `R` comes from the inverse of the rounded basis
    /// change the device applied, which keeps `A - Q R` at rounding level whatever the
    /// conditioning.
    pub(super) fn orthonormalize(
        &mut self,
        ctx: &GpuContext,
        a: &mut GpuBuffer<f64>,
        shape: Blocks,
    ) -> Result<Mat> {
        let (r, growth) = self.qr_pass(ctx, a, shape)?;
        if growth <= REORTHOGONALIZE_NORM {
            return Ok(r);
        }
        let q = Blocks {
            cols: r.rows,
            ..shape
        };
        let (second, _) = self.qr_pass(ctx, a, q)?;
        Ok(second.mul(&r))
    }
}

struct GpuSite {
    /// `Complex64` amplitudes indexed `[l][r][x]`, `x` fastest; may be longer than the tensor.
    amps: GpuBuffer<f64>,
    num_qubits: usize,
    chi_l: usize,
    chi_r: usize,
}

impl GpuSite {
    fn dim(&self) -> usize {
        1 << self.num_qubits
    }

    fn slabs(&self) -> usize {
        self.chi_l * self.chi_r
    }

    fn bytes(&self) -> usize {
        self.slabs() * self.dim() * BYTES_PER_COMPLEX
    }

    /// The tensor as a matrix whose columns run over the right bond.
    fn by_right(&self) -> Blocks {
        Blocks {
            blocks: self.chi_l,
            rows: self.dim(),
            cols: self.chi_r,
        }
    }

    /// The tensor as a matrix whose columns run over the left bond.
    fn by_left(&self) -> Blocks {
        Blocks {
            blocks: 1,
            rows: self.chi_r * self.dim(),
            cols: self.chi_l,
        }
    }
}

/// Super-site tensors on the device, held in mixed-canonical gauge: every site left of
/// `center` is orthonormal over its right bond and every site right of it over its left bond,
/// up to the departure [`GpuSites::compress`] leaves in weak columns.
pub(super) struct GpuSites {
    // Device allocations declared before `ctx` so they drop while the CUDA context is live.
    sites: Vec<GpuSite>,
    ws: Workspace,
    center: usize,
    /// Set while a gate is rewriting tensors, and left set when it fails partway: the
    /// gauge that [`Self::expectation`] relies on no longer holds.
    broken: bool,
    ctx: Arc<GpuContext>,
}

impl GpuSites {
    pub(super) fn new(ctx: Arc<GpuContext>, patch_sizes: &[usize]) -> Result<Self> {
        if !ctx.device().supports_ozaki_int8() || !crate::gpu::cublas_available() {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND.into(),
                operation: "bond compression needs cuBLAS and an INT8 tensor-core device".into(),
            });
        }
        if let Some(p) = patch_sizes.iter().position(|&b| b < 2) {
            return Err(PrismError::InvalidParameter {
                message: format!("patch {p} has fewer than the 2 qubits the GPU engine needs"),
            });
        }
        let bytes = patch_sizes
            .iter()
            .map(|&b| BYTES_PER_COMPLEX << b)
            .sum::<usize>();
        ctx.require_device_bytes(BACKEND, "initial super-site state".into(), Some(bytes))?;
        let sites = patch_sizes
            .iter()
            .map(|&b| {
                let mut amps = GpuBuffer::alloc_zeros(ctx.device(), 2 << b)?;
                amps.copy_prefix_from_host(ctx.device(), &[1.0])?;
                Ok(GpuSite {
                    amps,
                    num_qubits: b,
                    chi_l: 1,
                    chi_r: 1,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            sites,
            ws: Workspace::default(),
            center: 0,
            broken: false,
            ctx,
        })
    }

    fn require_intact(&self) -> Result<()> {
        if self.broken {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND.into(),
                operation: "using a state after a device failure inside a gate".into(),
            });
        }
        Ok(())
    }

    pub(super) fn resting_bytes(&self) -> usize {
        self.sites.iter().map(GpuSite::bytes).sum()
    }

    pub(super) fn site_bytes(&self, p: usize) -> usize {
        self.sites[p].bytes()
    }

    pub(super) fn apply_patch(&mut self, p: usize, instructions: &[Instruction]) -> Result<()> {
        self.require_intact()?;
        self.broken = true;
        let site = &mut self.sites[p];
        let slabs = site.slabs();
        for inst in instructions {
            if let Instruction::Gate { gate, targets } = inst {
                apply_gate_to_buffer(
                    &self.ctx,
                    &mut site.amps,
                    &mut self.ws.scratch,
                    site.num_qubits,
                    slabs,
                    gate,
                    targets,
                )?;
            }
        }
        self.broken = false;
        Ok(())
    }

    /// Apply `sum_s A_s (x) B_s` across sites `lo < hi` and recompress the bonds between them.
    /// Returns the largest bond kept and the relative weight discarded.
    pub(super) fn apply_cross(
        &mut self,
        (lo, q_lo): (usize, usize),
        (hi, q_hi): (usize, usize),
        terms: &[(Op2x2, Op2x2)],
        options: &SuperSiteOptions,
        svd_ws: &mut SvdWorkspace,
    ) -> Result<(usize, f64)> {
        self.require_intact()?;
        self.require_expansion(lo, hi, terms.len())?;
        self.broken = true;
        while self.center < lo {
            self.move_center_right()?;
        }
        while self.center > hi {
            self.move_center_left()?;
        }

        let rank = terms.len();
        let (a_ops, b_ops): (Vec<Op2x2>, Vec<Op2x2>) = terms.iter().copied().unzip();
        let apply = |slab, op| SlabSource::Apply { slab, op };
        for p in lo..=hi {
            let (chi_l, chi_r) = (self.sites[p].chi_l, self.sites[p].chi_r);
            let mut map = Vec::new();
            if p == lo {
                for slab in 0..chi_l * chi_r {
                    map.extend((0..rank).map(|s| apply(slab, s)));
                }
                self.expand_site(p, q_lo, chi_l, chi_r * rank, &map, &a_ops)?;
            } else if p == hi {
                for l in 0..chi_l {
                    for s in 0..rank {
                        map.extend((0..chi_r).map(|r| apply(l * chi_r + r, s)));
                    }
                }
                self.expand_site(p, q_hi, chi_l * rank, chi_r, &map, &b_ops)?;
            } else {
                for l in 0..chi_l {
                    for s in 0..rank {
                        for r in 0..chi_r {
                            map.extend((0..rank).map(|t| {
                                if s == t {
                                    SlabSource::Copy(l * chi_r + r)
                                } else {
                                    SlabSource::Zero
                                }
                            }));
                        }
                    }
                }
                self.expand_site(p, 0, chi_l * rank, chi_r * rank, &map, &[])?;
            }
        }

        // The expanded sites left of the last cut lose their gauge; restore it moving right.
        self.center = lo;
        while self.center + 1 < hi {
            self.move_center_right()?;
        }
        let mut peak = 0;
        let mut discarded = 0.0;
        for cut in (lo..hi).rev() {
            let (keep, dropped) = self.compress(cut, options, svd_ws)?;
            peak = peak.max(keep);
            discarded += dropped;
        }
        self.center = lo;
        self.broken = false;
        Ok((peak, discarded))
    }

    /// Refuse a gate whose expanded slabs, one recombination output, and kernel scratch
    /// exceed free device memory, before any tensor changes.
    fn require_expansion(&mut self, lo: usize, hi: usize, rank: usize) -> Result<()> {
        let mut total = 0usize;
        let mut widest = 0usize;
        for p in lo..=hi {
            let factor = if p == lo || p == hi {
                rank
            } else {
                rank * rank
            };
            let bytes = self.sites[p].bytes().saturating_mul(factor);
            total = total.saturating_add(bytes);
            widest = widest.max(bytes);
        }
        let gram = (self.sites.iter().enumerate())
            .map(|(p, site)| {
                let chi_l = site.chi_l * if lo < p && p <= hi { rank } else { 1 };
                let chi_r = site.chi_r * if lo <= p && p < hi { rank } else { 1 };
                gram_g16_bytes(site.dim() * chi_r, chi_l)
                    .max(gram_g16_bytes(site.dim() * chi_l, chi_r))
            })
            .max()
            .unwrap_or(0);
        let needed = total
            .saturating_add(widest)
            .saturating_add(KERNEL_SCRATCH_BYTES)
            .saturating_add(gram);
        let pooled: usize = self
            .ws
            .free
            .iter()
            .map(|b| b.len() * size_of::<f64>())
            .sum();
        let operation = || "cross-patch two-qubit operator expansion".to_string();
        if self
            .ctx
            .require_device_bytes(BACKEND, operation(), Some(needed.saturating_sub(pooled)))
            .is_ok()
        {
            return Ok(());
        }
        self.ws.free.clear();
        self.ctx.synchronize()?;
        self.ctx
            .require_device_bytes(BACKEND, operation(), Some(needed))
    }

    fn expand_site(
        &mut self,
        p: usize,
        qubit: usize,
        chi_l: usize,
        chi_r: usize,
        map: &[SlabSource],
        ops: &[Op2x2],
    ) -> Result<()> {
        let site = &mut self.sites[p];
        debug_assert_eq!(map.len(), chi_l * chi_r);
        let mut out = self.ws.acquire(&self.ctx, map.len() * site.dim())?;
        expand(
            &self.ctx,
            &site.amps,
            &mut out,
            site.num_qubits,
            qubit,
            map,
            ops,
            &mut self.ws.scratch,
        )?;
        self.ws.release(std::mem::replace(&mut site.amps, out));
        site.chi_l = chi_l;
        site.chi_r = chi_r;
        Ok(())
    }

    /// Orthonormalize the center over its right bond and absorb the factor into its neighbor.
    fn move_center_right(&mut self) -> Result<()> {
        let c = self.center;
        let (left, right) = self.sites.split_at_mut(c + 1);
        let (site, next) = (&mut left[c], &mut right[0]);
        let shape = site.by_right();
        let r = self.ws.orthonormalize(&self.ctx, &mut site.amps, shape)?;
        site.chi_r = r.rows;
        let shape = next.by_left();
        self.ws
            .change_basis(&self.ctx, &mut next.amps, shape, &mut r.transpose())?;
        next.chi_l = r.rows;
        self.center = c + 1;
        Ok(())
    }

    /// Mirror of [`Self::move_center_right`].
    fn move_center_left(&mut self) -> Result<()> {
        let c = self.center;
        let (left, right) = self.sites.split_at_mut(c);
        let (prev, site) = (&mut left[c - 1], &mut right[0]);
        let shape = site.by_left();
        let r = self.ws.orthonormalize(&self.ctx, &mut site.amps, shape)?;
        site.chi_l = r.rows;
        let shape = prev.by_right();
        self.ws
            .change_basis(&self.ctx, &mut prev.amps, shape, &mut r.transpose())?;
        prev.chi_r = r.rows;
        self.center = c - 1;
        Ok(())
    }

    /// Compress bond `(cut, cut + 1)` when everything outside the pair is in gauge, leaving
    /// site `cut + 1` orthonormal over the bond and the weight in site `cut`.
    ///
    /// With `L = Q_l Y_l` and `R = Q_r Y_r` over the shared bond and `Y_l Y_r^T = U S V^H`,
    /// the new tensors are `L Y_r^T V` and `R Y_l^T conj(U) S^-1`. Neither needs `Q`. Column
    /// `k` of the second departs from orthonormal by about `1e-16 / s_k`, and column `k` of
    /// the first carries `s_k`, so the state and its weights stay at rounding level.
    fn compress(
        &mut self,
        cut: usize,
        options: &SuperSiteOptions,
        svd_ws: &mut SvdWorkspace,
    ) -> Result<(usize, f64)> {
        let (left, right) = self.sites.split_at_mut(cut + 1);
        let (lo, hi) = (&mut left[cut], &mut right[0]);
        let n = lo.chi_r;
        debug_assert_eq!(n, hi.chi_l);

        let mut factor = |amps: &GpuBuffer<f64>, shape: Blocks| -> Result<(Mat, Vec<f64>)> {
            let mut g = self.ws.gram(&self.ctx, amps, shape)?;
            let scale = equilibrate(&mut g);
            let mut y = GramFactor::new(g).y;
            y.scale_cols(&reciprocals(&scale));
            Ok((y, scale))
        };
        let (y_l, _) = factor(&lo.amps, lo.by_right())?;
        let (y_r, hi_scale) = factor(&hi.amps, hi.by_left())?;
        let (y_lt, y_rt) = (y_l.transpose(), y_r.transpose());

        let center = y_l.mul(&y_rt).to_c64();
        let (rows, cols) = (y_l.rows, y_r.rows);
        svd_with_workspace(svd_ws, &center, rows, cols);
        let svd = &svd_ws.result;
        let resolved = svd
            .s
            .iter()
            .take_while(|&&s| s > RESOLUTION * svd.s[0])
            .count();
        let Some((keep, discarded)) = truncate_spectrum(&svd.s, resolved, options) else {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND.into(),
                operation: "compressing a super-site bond of zero weight".into(),
            });
        };

        let mut conj_u = Mat::zeros(rows, keep);
        let mut v = Mat::zeros(cols, keep);
        for k in 0..keep {
            for r in 0..rows {
                conj_u.set(r, k, svd.u[k * rows + r].conj().into());
            }
            for c in 0..cols {
                v.set(c, k, svd.vt[k * cols + c].conj().into());
            }
        }
        let mut hi_basis = y_lt.mul(&conj_u);
        for k in 0..keep {
            let inv = Dd::from(svd.s[k].recip());
            for r in 0..n {
                hi_basis.set(r, k, hi_basis.at(r, k).scale(inv));
            }
        }
        let mut lo_basis = y_rt.mul(&v);

        if is_graded(&hi_scale) {
            hi_basis.scale_rows(&reciprocals(&hi_scale));
            let shape = hi.by_left();
            scale_cols(
                &self.ctx,
                &mut hi.amps,
                shape,
                &hi_scale,
                &mut self.ws.scratch,
            )?;
        }
        let shape = hi.by_left();
        self.ws
            .change_basis(&self.ctx, &mut hi.amps, shape, &mut hi_basis)?;
        hi.chi_l = keep;
        let shape = lo.by_right();
        self.ws
            .change_basis(&self.ctx, &mut lo.amps, shape, &mut lo_basis)?;
        lo.chi_r = lo_basis.cols;
        Ok((keep, discarded))
    }

    /// `<psi|P|psi>` for one Pauli factor list per patch, contracting only from the leftmost
    /// to the rightmost of the acted patches and the gauge center.
    pub(super) fn expectation(&mut self, per_patch: &[Vec<(usize, PauliAxis)>]) -> Result<f64> {
        self.require_intact()?;
        let acted = |p: &usize| !per_patch[*p].is_empty();
        let first = (0..per_patch.len()).find(acted).unwrap_or(self.center);
        let last = (0..per_patch.len()).rfind(acted).unwrap_or(self.center);
        let mut env: Option<Vec<Complex64>> = None;
        let mut trace = ZERO;
        let start = first.min(self.center);
        let len = last.max(self.center) + 1 - start;
        let acted_sites = self.sites.iter().zip(per_patch).skip(start).take(len);
        for (site, paulis) in acted_sites {
            let len = site.slabs() * site.dim();
            let mut ket = self.ws.acquire(&self.ctx, len)?;
            let scratch = &mut self.ws.scratch;
            match &env {
                None => ket.copy_prefix_from_device(self.ctx.device(), &site.amps, 2 * len)?,
                Some(e) => {
                    let chi = site.chi_l;
                    let coeff: Vec<Complex64> = (0..chi * chi)
                        .map(|i| e[(i % chi) * chi + i / chi])
                        .collect();
                    let shape = site.by_left();
                    recombine(&self.ctx, &site.amps, shape, &coeff, chi, &mut ket, scratch)?;
                }
            }
            for &(q, axis) in paulis {
                let gate = match axis {
                    PauliAxis::X => Gate::X,
                    PauliAxis::Y => Gate::Y,
                    PauliAxis::Z => Gate::Z,
                };
                apply_gate_to_buffer(
                    &self.ctx,
                    &mut ket,
                    scratch,
                    site.num_qubits,
                    site.slabs(),
                    &gate,
                    &[q],
                )?;
            }
            let next = overlap(&self.ctx, &site.amps, &ket, site.by_right(), scratch)?;
            trace = (0..site.chi_r).map(|r| next[r * site.chi_r + r]).sum();
            env = Some(next);
            self.ws.release(ket);
        }
        Ok(trace.re)
    }

    /// Copy every tensor to host slices in the CPU engine's layout.
    pub(super) fn to_host(&self) -> Result<Vec<PatchSite>> {
        self.require_intact()?;
        self.sites
            .iter()
            .map(|site| {
                let dim = site.dim();
                let mut flat = vec![ZERO; site.slabs() * dim];
                site.amps.copy_prefix_to_host(
                    self.ctx.device(),
                    complex_as_interleaved_mut(&mut flat),
                )?;
                Ok(PatchSite {
                    dim,
                    chi_l: site.chi_l,
                    chi_r: site.chi_r,
                    slices: flat.chunks_exact(dim).map(<[Complex64]>::to_vec).collect(),
                })
            })
            .collect()
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
