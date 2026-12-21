//! Dense inversion-free Hastings canonical parallel TEBD for general (non-symmetry)
//! circuits on [`MpsBackend`].
//!
//! Groups contiguous runs of single-qubit and adjacent two-qubit unitary gates into
//! mutually disjoint layers (absorbing preceding single-qubit gates into adjacent 4x4
//! matrices) and evaluates each layer's two-site contractions and SVDs in parallel
//! across Rayon workers while maintaining exact left/right isometries without
//! inverting bond singular values.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::gates::pauli_rot_2q_matrix;
use super::linalg::swap_gate_qubits;
use super::measure::require_weight;
use super::svd::{
    SvdWorkspace, ThinQr, discards_resolvable_weight, fill_isometry_site_data,
    fill_scaled_u_site_data, fill_scaled_vt_data, fill_vt_site_data, scratch_slice,
    svd_with_workspace_seq, truncated_svd_rank,
};
#[cfg(feature = "parallel")]
use super::svd::{absorb_upper_right_seq, try_gram_evd_factor_seq};
use super::{GAUGE_RANK, MpsBackend, ONE, SiteTensor, ZERO};
use crate::backend::gemm::{gemm_col_adj_row_seq, gemm_nh_seq, gemm_nn_seq};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::{Gate, kron_2x2};
use crate::limits::ResolvedLimits;

/// Minimum chain width for automatic dense parallel TEBD activation.
#[cfg(feature = "parallel")]
const MIN_TEBD_QUBITS: usize = 10;
/// Minimum bond cap for automatic dense parallel TEBD activation.
#[cfg(feature = "parallel")]
const MIN_TEBD_CAP: usize = 8;
/// Minimum disjoint pairs in at least one layer for automatic TEBD activation.
#[cfg(feature = "parallel")]
const MIN_TEBD_MAX_LAYER_BONDS: usize = 5;
/// Minimum parallel layers (with at least 4 bonds) when starting from a low-bond chain.
#[cfg(feature = "parallel")]
const MIN_TEBD_LAYERS_COLD: usize = 6;
/// Minimum parallel layers (with at least 4 bonds) when the chain already has bond >= 8.
#[cfg(feature = "parallel")]
const MIN_TEBD_LAYERS_WARM: usize = 2;
/// Minimum qubit count to run dense parallel TEBD on the global Rayon pool rather than
/// the narrow P-core pool (matches `u1::MIN_GLOBAL_POOL_U1_QUBITS`).
#[cfg(feature = "parallel")]
const MIN_GLOBAL_POOL_TEBD_QUBITS: usize = 16;
/// Minimum estimated per-layer SVD work before dispatching a layer across Rayon workers.
#[cfg(feature = "parallel")]
const MIN_PAR_LAYER_FLOPS: usize = 32_768;
/// Cumulative relative discarded weight between periodic exact recanonicalizations.
const RECANON_DISCARD_THRESHOLD: f64 = 5e-3;
/// Minimum bond norm floor below which Hastings TEBD recanonicalizes immediately.
const RECANON_NORM_FLOOR: f64 = 1e-4;
/// Minimum `lambda_min / lambda_max` ratio admitted by the `O(chi^2)` `Lambda^{-1}`
/// update fast path before falling back to inversion-free Hastings GEMMs.
const LAMBDA_INV_COND_FLOOR: f64 = 1e-4;

#[inline]
fn lambda_is_conditioned(lam: &[f64]) -> bool {
    if lam.is_empty() {
        return false;
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = 0.0f64;
    for &v in lam {
        if !v.is_finite() || v <= 0.0 {
            return false;
        }
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    max_v > 1e-100 && min_v >= LAMBDA_INV_COND_FLOOR * max_v
}

const ID_2X2: [[Complex64; 2]; 2] = [[ONE, ZERO], [ZERO, ONE]];

#[inline]
fn matmul_2x2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

#[inline]
fn matmul_4x4(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = [[ZERO; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

/// One layer of mutually disjoint adjacent two-qubit gates `(left_site, gate_4x4)`
/// with `left_site` oriented as the first qubit of `gate_4x4`.
pub(super) struct TebdLayer {
    pub(super) bonds: Vec<(usize, [[Complex64; 4]; 4])>,
}

/// Extracted TEBD schedule covering `instructions[..consumed]`.
pub(super) struct DenseTebdPlan {
    pub(super) consumed: usize,
    pub(super) layers: Vec<TebdLayer>,
    pub(super) trailing_1q: Vec<(usize, [[Complex64; 2]; 2])>,
}

/// Persistent per-worker scratch reused across layers during a dense TEBD run.
#[derive(Default)]
struct DenseWorkerScratch {
    svd: SvdWorkspace,
    qr: ThinQr,
    theta_buf: Vec<Complex64>,
    x_row: Vec<Complex64>,
    y_row: Vec<Complex64>,
    theta_col: Vec<Complex64>,
    inv_lam: Vec<f64>,
}

/// Reusable per-bond output buffers swapped with `DenseHastingsMps` tensors after each
/// layer so steady-state bond updates allocate nothing.
#[derive(Default)]
struct BondUpdateBuffers {
    left_k: Vec<Complex64>,
    right_k: Vec<Complex64>,
    left_k1: Vec<Complex64>,
    right_k1: Vec<Complex64>,
    lambda_mid: Vec<f64>,
}

/// Scalar metadata produced by one parallel Hastings two-site update.
#[derive(Clone, Copy, Default)]
struct BondUpdateMeta {
    left_site: usize,
    bl: usize,
    br: usize,
    chi_new: usize,
    rel_d: f64,
    angle: f64,
    bond_norm: f64,
    zero_norm: bool,
    dropped_resolvable: bool,
    used_gram_evd: bool,
}

#[derive(Default)]
struct BondUpdateSlot {
    bufs: BondUpdateBuffers,
    meta: BondUpdateMeta,
}

/// Truncation and norm metrics returned by one TEBD layer.
struct DenseLayerReport {
    peak_bond: usize,
    sum_rel_d: f64,
    sum_angle: f64,
    min_bond_norm: f64,
    dropped_resolvable: bool,
    used_gram_evd: bool,
}

/// Dense inversion-free Hastings canonical MPS (`0`-based bond indexing).
///
/// Site `k` sits between left bond `k` and right bond `k + 1`:
/// - `left[k]` holds `A[k] = Lambda[k] * Gamma[k]` (left isometry for `k < n - 1`)
/// - `right[k]` holds `B[k] = Gamma[k] * Lambda[k + 1]` (right isometry for `k > 0`)
/// - `lambda[0] = [1.0]`, `lambda[n] = [1.0]`
/// - `norm_scale` tracks the scalar norm factored out during exact recanonicalization
///   so the materialized dense chain retains its exact unnormalized weight.
struct DenseHastingsMps {
    n: usize,
    left: Vec<SiteTensor>,
    right: Vec<SiteTensor>,
    lambda: Vec<Vec<f64>>,
    norm_scale: f64,
    slots: Vec<std::sync::Mutex<BondUpdateSlot>>,
    bond_flops: Vec<(usize, usize)>,
    bond_ws: Vec<u128>,
}

/// Apply 4x4 gate `g` to contracted row-major two-site tensor `theta` of shape
/// `(bl, 4, br)`, writing row-major `(bl * 2) x (2 * br)` into `out`.
#[inline]
fn apply_gate_4x4_row_major(
    out: &mut [Complex64],
    theta: &[Complex64],
    g: &[[Complex64; 4]; 4],
    bl: usize,
    br: usize,
) {
    let chunk = 4 * br;
    let g0 = g[0];
    let g1 = g[1];
    let g2 = g[2];
    let g3 = g[3];
    for alpha in 0..bl {
        let base = alpha * chunk;
        let t00 = &theta[base..base + br];
        let t01 = &theta[base + br..base + 2 * br];
        let t10 = &theta[base + 2 * br..base + 3 * br];
        let t11 = &theta[base + 3 * br..base + 4 * br];
        let (o0, rest) = out[base..base + chunk].split_at_mut(br);
        let (o1, rest) = rest.split_at_mut(br);
        let (o2, o3) = rest.split_at_mut(br);
        for beta in 0..br {
            let z00 = t00[beta];
            let z01 = t01[beta];
            let z10 = t10[beta];
            let z11 = t11[beta];
            o0[beta] = g0[0] * z00 + g0[1] * z01 + g0[2] * z10 + g0[3] * z11;
            o1[beta] = g1[0] * z00 + g1[1] * z01 + g1[2] * z10 + g1[3] * z11;
            o2[beta] = g2[0] * z00 + g2[1] * z01 + g2[2] * z10 + g2[3] * z11;
            o3[beta] = g3[0] * z00 + g3[1] * z01 + g3[2] * z10 + g3[3] * z11;
        }
    }
}

/// Evaluate one two-site Hastings update on `(k, k + 1)` using only worker-local
/// scratch, reusable output buffers, and sequential BLAS/Gram-EVD/SVD kernels.
#[allow(clippy::too_many_arguments)]
fn run_dense_bond_update(
    n_sites: usize,
    k: usize,
    gate: &[[Complex64; 4]; 4],
    left: &[SiteTensor],
    right: &[SiteTensor],
    lambda: &[Vec<f64>],
    max_bond_dim: usize,
    svd_epsilon: f64,
    ws: &mut DenseWorkerScratch,
    bufs: &mut BondUpdateBuffers,
) -> BondUpdateMeta {
    let bl = left[k].bond_left;
    let bm = left[k].bond_right;
    let br = right[k + 1].bond_right;
    let rows = bl * 2;
    let cols = 2 * br;
    let total = rows * cols;

    // 1. X = G * (B[k] * B[k + 1]) in row-major `(bl * 2) x (2 * br)`.
    {
        let theta = scratch_slice(&mut ws.theta_buf, total);
        gemm_nn_seq(theta, &right[k].data, &right[k + 1].data, rows, bm, cols);
        let x_row = scratch_slice(&mut ws.x_row, total);
        apply_gate_4x4_row_major(x_row, &ws.theta_buf[..total], gate, bl, br);
    }

    // 2. Theta = Lambda[k] * X in column-major `(rows, cols)` for thin factorization.
    {
        let lam_k = &lambda[k];
        let x_row = &ws.x_row[..total];
        let theta_col = scratch_slice(&mut ws.theta_col, total);
        const TILE: usize = 16;
        for r0 in (0..rows).step_by(TILE) {
            let r_end = (r0 + TILE).min(rows);
            for c0 in (0..cols).step_by(TILE) {
                let c_end = (c0 + TILE).min(cols);
                for r in r0..r_end {
                    let lam = lam_k[r >> 1];
                    let src_row = &x_row[r * cols..r * cols + cols];
                    for c in c0..c_end {
                        theta_col[c * rows + r] = src_row[c] * lam;
                    }
                }
            }
        }
    }

    // 3. Sequential one-sided Gram EVD when conditioned, else thin SVD on the worker thread.
    #[cfg(feature = "parallel")]
    let (chi_new, used_gram_evd) = if let Some(chi) = try_gram_evd_factor_seq(
        &mut ws.svd,
        &ws.theta_col[..total],
        rows,
        cols,
        svd_epsilon,
        max_bond_dim,
    ) {
        (chi, true)
    } else {
        svd_with_workspace_seq(&mut ws.svd, &ws.theta_col[..total], rows, cols);
        (
            truncated_svd_rank(&ws.svd.result.s, svd_epsilon, max_bond_dim),
            false,
        )
    };
    #[cfg(not(feature = "parallel"))]
    let (chi_new, used_gram_evd) = {
        svd_with_workspace_seq(&mut ws.svd, &ws.theta_col[..total], rows, cols);
        (
            truncated_svd_rank(&ws.svd.result.s, svd_epsilon, max_bond_dim),
            false,
        )
    };

    let s = &ws.svd.result.s;
    let kept_sq: f64 = s[..chi_new].iter().map(|&v| v * v).sum();
    let disc_sq: f64 = if chi_new < s.len() {
        s[chi_new..].iter().map(|&v| v * v).sum()
    } else {
        0.0
    };
    let total_sq = kept_sq + disc_sq;
    let zero_norm = total_sq <= 0.0;
    let (rel_d, angle) = if chi_new < s.len() && total_sq > 0.0 {
        let d = disc_sq / total_sq;
        (d, d.clamp(0.0, 1.0).sqrt().asin())
    } else {
        (0.0, 0.0)
    };
    let bond_norm = kept_sq.sqrt();
    let dropped_resolvable =
        discards_resolvable_weight(s, chi_new) || (chi_new < s.len() && chi_new == max_bond_dim);

    // 4. Extract left[k] = U[:, 0..chi_new] and right[k + 1] = Vt[0..chi_new, :].
    fill_isometry_site_data(
        &mut bufs.left_k,
        &ws.svd.result.u,
        ws.svd.result.u_rows,
        bl,
        chi_new,
    );
    fill_vt_site_data(&mut bufs.right_k1, &ws.svd.result, chi_new, 2, br);

    // 5. Extract right[k]: U * S at left boundary, Lambda[k]^{-1} * U * S when conditioned,
    //    or exact Hastings X * V fallback.
    if k == 0 {
        fill_scaled_u_site_data(&mut bufs.right_k, &ws.svd.result, bl, chi_new);
    } else if lambda_is_conditioned(&lambda[k]) {
        bufs.right_k.resize(rows * chi_new, ZERO);
        let inv_lam = scratch_slice(&mut ws.inv_lam, bl);
        for (dst, &v) in inv_lam.iter_mut().zip(&lambda[k]) {
            *dst = 1.0 / v;
        }
        let u = &ws.svd.result.u;
        let u_rows = ws.svd.result.u_rows;
        let s = &ws.svd.result.s;
        for r in 0..rows {
            let inv = inv_lam[r >> 1];
            let dst_row = &mut bufs.right_k[r * chi_new..(r + 1) * chi_new];
            for (c, dst) in dst_row.iter_mut().enumerate() {
                *dst = u[c * u_rows + r] * (s[c] * inv);
            }
        }
    } else {
        bufs.right_k.resize(rows * chi_new, ZERO);
        gemm_nh_seq(
            &mut bufs.right_k[..rows * chi_new],
            &ws.x_row[..total],
            &ws.svd.result.vt[..chi_new * cols],
            rows,
            cols,
            chi_new,
        );
    }

    // 6. Extract left[k + 1]: S * Vt at right boundary, S * Vt * Lambda[k + 2]^{-1} when
    //    conditioned, or exact Hastings U^H * Y fallback.
    if k + 1 == n_sites - 1 {
        fill_scaled_vt_data(&mut bufs.left_k1, &ws.svd.result, chi_new, 2, br);
    } else if lambda_is_conditioned(&lambda[k + 2]) {
        bufs.left_k1.resize(chi_new * cols, ZERO);
        let inv_lam = scratch_slice(&mut ws.inv_lam, br);
        for (dst, &v) in inv_lam.iter_mut().zip(&lambda[k + 2]) {
            *dst = 1.0 / v;
        }
        let vt = &ws.svd.result.vt;
        let s = &ws.svd.result.s;
        for c in 0..chi_new {
            let sc = s[c];
            let src_row = &vt[c * cols..(c + 1) * cols];
            let dst_row = &mut bufs.left_k1[c * cols..(c + 1) * cols];
            for phys in 0..2 {
                let off = phys * br;
                for beta in 0..br {
                    dst_row[off + beta] = src_row[off + beta] * (sc * inv_lam[beta]);
                }
            }
        }
    } else {
        let theta = scratch_slice(&mut ws.theta_buf, total);
        gemm_nn_seq(theta, &left[k].data, &left[k + 1].data, rows, bm, cols);
        let y_row = scratch_slice(&mut ws.y_row, total);
        apply_gate_4x4_row_major(y_row, &ws.theta_buf[..total], gate, bl, br);
        bufs.left_k1.resize(chi_new * cols, ZERO);
        gemm_col_adj_row_seq(
            &mut bufs.left_k1[..chi_new * cols],
            &ws.svd.result.u[..chi_new * rows],
            &ws.y_row[..total],
            rows,
            chi_new,
            cols,
        );
    }

    bufs.lambda_mid.clear();
    bufs.lambda_mid
        .extend_from_slice(&ws.svd.result.s[..chi_new]);

    BondUpdateMeta {
        left_site: k,
        bl,
        br,
        chi_new,
        rel_d,
        angle,
        bond_norm,
        zero_norm,
        dropped_resolvable,
        used_gram_evd,
    }
}

impl DenseHastingsMps {
    /// Convert a dense `SiteTensor` chain into exact Hastings canonical form.
    /// Product states (`all bonds == 1`) convert directly in O(n) without QR/SVD.
    fn from_dense_sites(sites: Vec<SiteTensor>, ws: &mut DenseWorkerScratch) -> Result<Self> {
        let n = sites.len();
        debug_assert!(n >= 2);
        let is_product = sites.iter().all(|s| s.bond_left == 1 && s.bond_right == 1);
        if is_product {
            let mut left = sites;
            let mut norm_scale = 1.0f64;
            for site in &mut left {
                let nsq = site.data[0].norm_sqr() + site.data[1].norm_sqr();
                require_weight([nsq, 0.0])?;
                let norm = nsq.sqrt();
                if (norm - 1.0).abs() > 1e-15 {
                    let inv = 1.0 / norm;
                    site.data[0] *= inv;
                    site.data[1] *= inv;
                    norm_scale *= norm;
                }
            }
            let right = left.clone();
            let lambda = vec![vec![1.0]; n + 1];
            return Ok(Self {
                n,
                left,
                right,
                lambda,
                norm_scale,
                slots: Vec::new(),
                bond_flops: Vec::new(),
                bond_ws: Vec::new(),
            });
        }

        let mut mps = Self {
            n,
            left: sites,
            right: Vec::new(),
            lambda: vec![vec![1.0]; n + 1],
            norm_scale: 1.0,
            slots: Vec::new(),
            bond_flops: Vec::new(),
            bond_ws: Vec::new(),
        };
        mps.recanonicalize_exact(ws)?;
        Ok(mps)
    }

    /// Restore exact left/right isometries and `Lambda[k] B[k] = A[k] Lambda[k+1]`
    /// coupling without inverting `Lambda`.
    fn recanonicalize_exact(&mut self, ws: &mut DenseWorkerScratch) -> Result<()> {
        let n = self.n;
        if n <= 1 {
            return Ok(());
        }

        // Pass 1: left-to-right thin QR across `0..n - 1`.
        let mut cur_left = std::mem::take(&mut self.left);
        let mut q_sites: Vec<SiteTensor> = Vec::with_capacity(n - 1);

        for k in 0..n - 1 {
            let bl = cur_left[k].bond_left;
            let br = cur_left[k].bond_right;
            let rows = bl * 2;
            let cols = br;
            #[cfg(feature = "parallel")]
            let used_chol = ws
                .qr
                .try_cholesky_qr_right_seq(&cur_left[k].data, rows, cols);
            #[cfg(not(feature = "parallel"))]
            let used_chol = false;

            if used_chol {
                #[cfg(feature = "parallel")]
                {
                    let mut q_data = Vec::with_capacity(rows * cols);
                    q_data.extend_from_slice(&ws.qr.q[..rows * cols]);
                    q_sites.push(SiteTensor {
                        bond_left: bl,
                        bond_right: cols,
                        data: q_data,
                    });

                    let next_br = cur_left[k + 1].bond_right;
                    let next_cols = 2 * next_br;
                    let mut next_data = vec![ZERO; cols * next_cols];
                    absorb_upper_right_seq(
                        &mut next_data,
                        &ws.qr.r[..cols * cols],
                        &cur_left[k + 1].data,
                        cols,
                        next_cols,
                    );
                    cur_left[k + 1] = SiteTensor {
                        bond_left: cols,
                        bond_right: next_br,
                        data: next_data,
                    };
                }
            } else {
                let mat = scratch_slice(&mut ws.theta_col, rows * cols);
                let src = &cur_left[k].data;
                for r in 0..rows {
                    let row_off = r * cols;
                    for c in 0..cols {
                        mat[c * rows + r] = src[row_off + c];
                    }
                }
                ws.qr
                    .factorize_seq(&ws.theta_col[..rows * cols], rows, cols);
                let rank = ws.qr.rank;

                let mut q_data = Vec::with_capacity(rows * rank);
                fill_isometry_site_data(&mut q_data, &ws.qr.q, rows, bl, rank);
                q_sites.push(SiteTensor {
                    bond_left: bl,
                    bond_right: rank,
                    data: q_data,
                });

                let next_br = cur_left[k + 1].bond_right;
                let next_cols = 2 * next_br;
                let mut next_data = vec![ZERO; rank * next_cols];
                gemm_nn_seq(
                    &mut next_data,
                    &ws.qr.r[..rank * cols],
                    &cur_left[k + 1].data,
                    rank,
                    cols,
                    next_cols,
                );
                cur_left[k + 1] = SiteTensor {
                    bond_left: rank,
                    bond_right: next_br,
                    data: next_data,
                };
            }
        }

        // Normalize center tensor at `n - 1` and record the scalar norm factor.
        let mut center = cur_left.pop().expect("chain has at least two sites");
        let norm_sq: f64 = center.data.iter().map(Complex64::norm_sqr).sum();
        require_weight([norm_sq, 0.0])?;
        let norm = norm_sq.sqrt();
        let inv_norm = 1.0 / norm;
        for z in &mut center.data {
            *z *= inv_norm;
        }
        self.norm_scale *= norm;

        // Pass 2: right-to-left thin SVD (`k = n - 1` down to `1`), building both
        // `right[k]` and `left[k]` without inverting `Lambda`.
        let mut new_left: Vec<SiteTensor> = (0..n)
            .map(|_| SiteTensor {
                bond_left: 0,
                bond_right: 0,
                data: Vec::new(),
            })
            .collect();
        let mut new_right: Vec<SiteTensor> = (0..n)
            .map(|_| SiteTensor {
                bond_left: 0,
                bond_right: 0,
                data: Vec::new(),
            })
            .collect();
        let mut new_lambda: Vec<Vec<f64>> = vec![Vec::new(); n + 1];
        new_lambda[0] = vec![1.0];
        new_lambda[n] = vec![1.0];

        let mut u_col: Vec<Complex64> = Vec::new();
        let mut u_rows = 0usize;
        let mut u_cols = 0usize;

        for k in (1..n).rev() {
            if k == n - 1 {
                let d_l = center.bond_left;
                let cols = 2 * center.bond_right;
                let mat = scratch_slice(&mut ws.theta_col, d_l * cols);
                for r in 0..d_l {
                    let row_off = r * cols;
                    for c in 0..cols {
                        mat[c * d_l + r] = center.data[row_off + c];
                    }
                }
                svd_with_workspace_seq(&mut ws.svd, &ws.theta_col[..d_l * cols], d_l, cols);
                let r = ws
                    .svd
                    .result
                    .s
                    .iter()
                    .take_while(|&&sv| sv > 0.0)
                    .count()
                    .max(1);
                new_lambda[k] = ws.svd.result.s[..r].to_vec();

                let mut r_data = Vec::with_capacity(r * cols);
                fill_vt_site_data(&mut r_data, &ws.svd.result, r, 2, center.bond_right);
                let mut l_data = Vec::with_capacity(r * cols);
                fill_scaled_vt_data(&mut l_data, &ws.svd.result, r, 2, center.bond_right);

                new_right[k] = SiteTensor {
                    bond_left: r,
                    bond_right: center.bond_right,
                    data: r_data,
                };
                new_left[k] = SiteTensor {
                    bond_left: r,
                    bond_right: center.bond_right,
                    data: l_data,
                };
                u_col = ws.svd.result.u[..d_l * r].to_vec();
                u_rows = d_l;
                u_cols = r;
            } else {
                let qk = &q_sites[k];
                let bl = qk.bond_left;
                let br = qk.bond_right;
                debug_assert_eq!(br, u_rows);

                let u_row = scratch_slice(&mut ws.x_row, u_rows * u_cols);
                for r in 0..u_rows {
                    for c in 0..u_cols {
                        u_row[r * u_cols + c] = u_col[c * u_rows + r];
                    }
                }
                let m_len = bl * 2 * u_cols;
                let m_data = scratch_slice(&mut ws.y_row, m_len);
                gemm_nn_seq(
                    m_data,
                    &qk.data,
                    &ws.x_row[..u_rows * u_cols],
                    bl * 2,
                    br,
                    u_cols,
                );

                let cols = 2 * u_cols;
                let c_col = scratch_slice(&mut ws.theta_col, bl * cols);
                let lam_r = &new_lambda[k + 1];
                let m_slice = &ws.y_row[..m_len];
                for a in 0..bl {
                    let base = a * cols;
                    for phys in 0..2 {
                        let m_off = base + phys * u_cols;
                        for b in 0..u_cols {
                            let c_idx = phys * u_cols + b;
                            c_col[c_idx * bl + a] = m_slice[m_off + b] * lam_r[b];
                        }
                    }
                }

                svd_with_workspace_seq(&mut ws.svd, &ws.theta_col[..bl * cols], bl, cols);
                let r = ws
                    .svd
                    .result
                    .s
                    .iter()
                    .take_while(|&&sv| sv > 0.0)
                    .count()
                    .max(1);
                new_lambda[k] = ws.svd.result.s[..r].to_vec();

                let mut r_data = Vec::with_capacity(r * cols);
                fill_vt_site_data(&mut r_data, &ws.svd.result, r, 2, u_cols);
                let mut l_data = vec![ZERO; r * cols];
                gemm_col_adj_row_seq(
                    &mut l_data,
                    &ws.svd.result.u[..bl * r],
                    &ws.y_row[..m_len],
                    bl,
                    r,
                    cols,
                );

                new_right[k] = SiteTensor {
                    bond_left: r,
                    bond_right: u_cols,
                    data: r_data,
                };
                new_left[k] = SiteTensor {
                    bond_left: r,
                    bond_right: u_cols,
                    data: l_data,
                };
                u_col = ws.svd.result.u[..bl * r].to_vec();
                u_rows = bl;
                u_cols = r;
            }
        }

        // Site 0: left[0] = Q_0 * U_1, right[0] = left[0] * Lambda[1].
        let q0 = &q_sites[0];
        debug_assert_eq!(q0.bond_right, u_rows);
        let u_row = scratch_slice(&mut ws.x_row, u_rows * u_cols);
        for r in 0..u_rows {
            for c in 0..u_cols {
                u_row[r * u_cols + c] = u_col[c * u_rows + r];
            }
        }
        let mut l0_data = vec![ZERO; 2 * u_cols];
        gemm_nn_seq(
            &mut l0_data,
            &q0.data,
            &ws.x_row[..u_rows * u_cols],
            2,
            q0.bond_right,
            u_cols,
        );
        let mut r0_data = l0_data.clone();
        let lam1 = &new_lambda[1];
        for row in r0_data.chunks_exact_mut(u_cols) {
            for (val, &s) in row.iter_mut().zip(lam1) {
                *val *= s;
            }
        }
        new_left[0] = SiteTensor {
            bond_left: 1,
            bond_right: u_cols,
            data: l0_data,
        };
        new_right[0] = SiteTensor {
            bond_left: 1,
            bond_right: u_cols,
            data: r0_data,
        };

        self.left = new_left;
        self.right = new_right;
        self.lambda = new_lambda;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_layer(
        &mut self,
        layer: &TebdLayer,
        max_bond_dim: usize,
        svd_epsilon: f64,
        workspace_cap: u128,
        limits: &ResolvedLimits,
        workspaces: &mut [DenseWorkerScratch],
    ) -> Result<DenseLayerReport> {
        let num_pairs = layer.bonds.len();
        if num_pairs == 0 {
            return Ok(DenseLayerReport {
                peak_bond: 1,
                sum_rel_d: 0.0,
                sum_angle: 0.0,
                min_bond_norm: f64::INFINITY,
                dropped_resolvable: false,
                used_gram_evd: false,
            });
        }

        // Check workspace budget and compute LPT scheduling weights.
        self.bond_flops.clear();
        self.bond_ws.clear();
        let mut total_flops = 0usize;
        for (pair_idx, &(k, _)) in layer.bonds.iter().enumerate() {
            let bl = self.left[k].bond_left;
            let br = self.right[k + 1].bond_right;
            let rows = bl * 2;
            let cols = 2 * br;
            let flops = rows.saturating_mul(cols).saturating_mul(rows.min(cols));
            total_flops = total_flops.saturating_add(flops);
            self.bond_flops.push((pair_idx, flops));
            self.bond_ws.push(24u128 * (bl as u128) * (br as u128));
        }

        let active_workers = workspaces.len().min(num_pairs).max(1);
        self.bond_ws.sort_unstable_by(|a, b| b.cmp(a));
        let peak_ws: u128 = self
            .bond_ws
            .iter()
            .take(active_workers)
            .copied()
            .fold(0u128, u128::saturating_add);
        if peak_ws > workspace_cap {
            return Err(crate::backend::workspace_allocation_error(
                "mps",
                "two-qubit gate application",
                peak_ws,
                limits,
            ));
        }

        if self.slots.len() < num_pairs {
            self.slots.resize_with(num_pairs, || {
                std::sync::Mutex::new(BondUpdateSlot::default())
            });
        }

        let n_sites = self.n;

        #[cfg(feature = "parallel")]
        if active_workers > 1 && num_pairs > 1 && total_flops >= MIN_PAR_LAYER_FLOPS {
            self.bond_flops
                .sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
            let next = AtomicUsize::new(0);
            let left_ref: &[SiteTensor] = &self.left;
            let right_ref: &[SiteTensor] = &self.right;
            let lambda_ref: &[Vec<f64>] = &self.lambda;
            let slots_ref: &[std::sync::Mutex<BondUpdateSlot>] = &self.slots[..num_pairs];
            let bond_flops_ref: &[(usize, usize)] = &self.bond_flops;
            workspaces[..active_workers].par_iter_mut().for_each(|ws| {
                loop {
                    let pos = next.fetch_add(1, Ordering::Relaxed);
                    if pos >= num_pairs {
                        break;
                    }
                    let pair_idx = bond_flops_ref[pos].0;
                    let (k, ref gate) = layer.bonds[pair_idx];
                    let mut slot = slots_ref[pair_idx].lock().unwrap();
                    let meta = run_dense_bond_update(
                        n_sites,
                        k,
                        gate,
                        left_ref,
                        right_ref,
                        lambda_ref,
                        max_bond_dim,
                        svd_epsilon,
                        ws,
                        &mut slot.bufs,
                    );
                    slot.meta = meta;
                }
            });
        } else {
            let ws = &mut workspaces[0];
            for (pair_idx, &(k, ref gate)) in layer.bonds.iter().enumerate() {
                let slot = self.slots[pair_idx].get_mut().unwrap();
                slot.meta = run_dense_bond_update(
                    n_sites,
                    k,
                    gate,
                    &self.left,
                    &self.right,
                    &self.lambda,
                    max_bond_dim,
                    svd_epsilon,
                    ws,
                    &mut slot.bufs,
                );
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            let _ = total_flops;
            let ws = &mut workspaces[0];
            for (pair_idx, &(k, ref gate)) in layer.bonds.iter().enumerate() {
                let slot = self.slots[pair_idx].get_mut().unwrap();
                slot.meta = run_dense_bond_update(
                    n_sites,
                    k,
                    gate,
                    &self.left,
                    &self.right,
                    &self.lambda,
                    max_bond_dim,
                    svd_epsilon,
                    ws,
                    &mut slot.bufs,
                );
            }
        }

        // Deterministic commit and reduction in layer index order, swapping recycled buffers.
        let mut peak_bond = 1usize;
        let mut sum_rel_d = 0.0f64;
        let mut sum_angle = 0.0f64;
        let mut min_bond_norm = f64::INFINITY;
        let mut dropped_resolvable = false;
        let mut used_gram_evd = false;

        for slot_mutex in &mut self.slots[..num_pairs] {
            let slot = slot_mutex.get_mut().unwrap();
            let meta = slot.meta;
            if meta.zero_norm {
                require_weight([0.0, 0.0])?;
            }
            let k = meta.left_site;
            let chi = meta.chi_new;
            std::mem::swap(&mut self.left[k].data, &mut slot.bufs.left_k);
            self.left[k].bond_left = meta.bl;
            self.left[k].bond_right = chi;
            std::mem::swap(&mut self.right[k].data, &mut slot.bufs.right_k);
            self.right[k].bond_left = meta.bl;
            self.right[k].bond_right = chi;
            std::mem::swap(&mut self.left[k + 1].data, &mut slot.bufs.left_k1);
            self.left[k + 1].bond_left = chi;
            self.left[k + 1].bond_right = meta.br;
            std::mem::swap(&mut self.right[k + 1].data, &mut slot.bufs.right_k1);
            self.right[k + 1].bond_left = chi;
            self.right[k + 1].bond_right = meta.br;
            std::mem::swap(&mut self.lambda[k + 1], &mut slot.bufs.lambda_mid);

            peak_bond = peak_bond.max(chi);
            sum_rel_d += meta.rel_d;
            sum_angle += meta.angle;
            min_bond_norm = min_bond_norm.min(meta.bond_norm);
            dropped_resolvable |= meta.dropped_resolvable;
            used_gram_evd |= meta.used_gram_evd;
        }

        Ok(DenseLayerReport {
            peak_bond,
            sum_rel_d,
            sum_angle,
            min_bond_norm,
            dropped_resolvable,
            used_gram_evd,
        })
    }
}

/// Return `Some(adjacent_2q_count)` when `instruction` consists exclusively of
/// single-qubit and adjacent two-qubit unitary gates under `logical_to_site`.
#[cfg(feature = "parallel")]
fn instruction_tebd_2q_count(
    instruction: &Instruction,
    logical_to_site: &[usize],
) -> Option<usize> {
    let Instruction::Gate { gate, targets } = instruction else {
        return None;
    };
    let adj = |q0: usize, q1: usize| logical_to_site[q0].abs_diff(logical_to_site[q1]) == 1;
    match gate {
        Gate::Id
        | Gate::X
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
        | Gate::Fused(_)
        | Gate::MultiFused(_) => Some(0),
        Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => {
            adj(targets[0], targets[1]).then_some(1)
        }
        Gate::BatchRzz(data) => data
            .edges
            .iter()
            .all(|&(q0, q1, _)| adj(q0, q1))
            .then_some(data.edges.len()),
        Gate::Multi2q(data) => data
            .gates
            .iter()
            .all(|&(q0, q1, _)| adj(q0, q1))
            .then_some(data.gates.len()),
        Gate::DiagonalBatch(data) => {
            let mut two_q = 0usize;
            for entry in &data.entries {
                if entry.as_1q_matrix().is_some() {
                    continue;
                }
                if let Some((q0, q1, _)) = entry.as_2q_matrix() {
                    if !adj(q0, q1) {
                        return None;
                    }
                    two_q += 1;
                } else {
                    return None;
                }
            }
            Some(two_q)
        }
        Gate::PauliRot(data) => match data.axes().len() {
            0 | 1 => Some(0),
            2 => adj(targets[0], targets[1]).then_some(1),
            _ => None,
        },
        Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::QftBlock { .. }
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => None,
    }
}

/// Check whether `instruction` consists exclusively of single-qubit and adjacent
/// two-qubit unitary gates under `logical_to_site`.
fn instruction_is_tebd_eligible(instruction: &Instruction, logical_to_site: &[usize]) -> bool {
    let Instruction::Gate { gate, targets } = instruction else {
        return false;
    };
    let adj = |q0: usize, q1: usize| logical_to_site[q0].abs_diff(logical_to_site[q1]) == 1;
    match gate {
        Gate::Id
        | Gate::X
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
        | Gate::Fused(_)
        | Gate::MultiFused(_) => true,
        Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => {
            adj(targets[0], targets[1])
        }
        Gate::BatchRzz(data) => data.edges.iter().all(|&(q0, q1, _)| adj(q0, q1)),
        Gate::Multi2q(data) => data.gates.iter().all(|&(q0, q1, _)| adj(q0, q1)),
        Gate::DiagonalBatch(data) => data.entries.iter().all(|entry| {
            if entry.as_1q_matrix().is_some() {
                true
            } else if let Some((q0, q1, _)) = entry.as_2q_matrix() {
                adj(q0, q1)
            } else {
                false
            }
        }),
        Gate::PauliRot(data) => match data.axes().len() {
            0 | 1 => true,
            2 => adj(targets[0], targets[1]),
            _ => false,
        },
        Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::QftBlock { .. }
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => false,
    }
}

/// Pack a leading contiguous run of 1q and adjacent 2q instructions into ASAP
/// disjoint-bond layers, folding 1q gates into the 4x4 matrix of the next 2q gate
/// on each site.
pub(super) fn extract_dense_tebd_plan(
    instructions: &[Instruction],
    logical_to_site: &[usize],
) -> DenseTebdPlan {
    let n = logical_to_site.len();
    let mut pending_1q: Vec<Option<[[Complex64; 2]; 2]>> = vec![None; n];
    let mut site_layer: Vec<usize> = vec![0; n];
    let mut layers: Vec<TebdLayer> = Vec::new();
    let mut consumed = 0usize;

    let push_1q =
        |site: usize, u: [[Complex64; 2]; 2], pending_1q: &mut [Option<[[Complex64; 2]; 2]>]| {
            pending_1q[site] = Some(match pending_1q[site] {
                None => u,
                Some(prev) => matmul_2x2(&u, &prev),
            });
        };

    let push_2q = |p0: usize,
                   p1: usize,
                   gate_mat: [[Complex64; 4]; 4],
                   pending_1q: &mut [Option<[[Complex64; 2]; 2]>],
                   site_layer: &mut [usize],
                   layers: &mut Vec<TebdLayer>| {
        let left = p0.min(p1);
        let right = left + 1;
        let mut mat = if p0 < p1 {
            gate_mat
        } else {
            swap_gate_qubits(&gate_mat)
        };
        let ul = pending_1q[left].take();
        let ur = pending_1q[right].take();
        if ul.is_some() || ur.is_some() {
            let pre = kron_2x2(&ul.unwrap_or(ID_2X2), &ur.unwrap_or(ID_2X2));
            mat = matmul_4x4(&mat, &pre);
        }
        let layer_idx = site_layer[left].max(site_layer[right]);
        if layer_idx == layers.len() {
            layers.push(TebdLayer { bonds: Vec::new() });
        }
        layers[layer_idx].bonds.push((left, mat));
        site_layer[left] = layer_idx + 1;
        site_layer[right] = layer_idx + 1;
    };

    for inst in instructions {
        if !instruction_is_tebd_eligible(inst, logical_to_site) {
            break;
        }
        let Instruction::Gate { gate, targets } = inst else {
            break;
        };
        match gate {
            Gate::Id => {}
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
                push_1q(
                    logical_to_site[targets[0]],
                    gate.matrix_2x2(),
                    &mut pending_1q,
                );
            }
            Gate::MultiFused(data) => {
                for &(target, ref mat) in &data.gates {
                    push_1q(logical_to_site[target], *mat, &mut pending_1q);
                }
            }
            Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => {
                push_2q(
                    logical_to_site[targets[0]],
                    logical_to_site[targets[1]],
                    gate.matrix_4x4(),
                    &mut pending_1q,
                    &mut site_layer,
                    &mut layers,
                );
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in &data.edges {
                    push_2q(
                        logical_to_site[q0],
                        logical_to_site[q1],
                        Gate::Rzz(theta).matrix_4x4(),
                        &mut pending_1q,
                        &mut site_layer,
                        &mut layers,
                    );
                }
            }
            Gate::Multi2q(data) => {
                for &(q0, q1, ref mat) in &data.gates {
                    push_2q(
                        logical_to_site[q0],
                        logical_to_site[q1],
                        *mat,
                        &mut pending_1q,
                        &mut site_layer,
                        &mut layers,
                    );
                }
            }
            Gate::DiagonalBatch(data) => {
                for entry in &data.entries {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        push_1q(logical_to_site[q], mat, &mut pending_1q);
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        push_2q(
                            logical_to_site[q0],
                            logical_to_site[q1],
                            mat,
                            &mut pending_1q,
                            &mut site_layer,
                            &mut layers,
                        );
                    }
                }
            }
            Gate::PauliRot(data) => match data.axes().len() {
                0 => {}
                1 => {
                    let g1 = match data.axes()[0] {
                        crate::pauli::PauliAxis::X => Gate::Rx(data.theta()),
                        crate::pauli::PauliAxis::Y => Gate::Ry(data.theta()),
                        crate::pauli::PauliAxis::Z => Gate::Rz(data.theta()),
                    };
                    push_1q(
                        logical_to_site[targets[0]],
                        g1.matrix_2x2(),
                        &mut pending_1q,
                    );
                }
                2 => {
                    let mat = pauli_rot_2q_matrix(data.theta(), data.axes()[0], data.axes()[1]);
                    push_2q(
                        logical_to_site[targets[0]],
                        logical_to_site[targets[1]],
                        mat,
                        &mut pending_1q,
                        &mut site_layer,
                        &mut layers,
                    );
                }
                _ => unreachable!("checked by instruction_is_tebd_eligible"),
            },
            Gate::Mcu(_)
            | Gate::BatchPhase(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => unreachable!("checked by instruction_is_tebd_eligible"),
        }
        consumed += 1;
    }

    let trailing_1q: Vec<(usize, [[Complex64; 2]; 2])> = pending_1q
        .into_iter()
        .enumerate()
        .filter_map(|(site, opt)| opt.map(|mat| (site, mat)))
        .collect();

    DenseTebdPlan {
        consumed,
        layers,
        trailing_1q,
    }
}

impl MpsBackend {
    /// Execute a slice of instructions on the dense MPS backend, using parallel
    /// Hastings TEBD on qualifying multi-layer adjacent segments and falling back
    /// to [`Self::apply_by_center`] on everything else.
    #[cfg(feature = "parallel")]
    pub(super) fn apply_instructions_dense(&mut self, instructions: &[Instruction]) -> Result<()> {
        if crate::backend::serial_kernels()
            || self.num_qubits < MIN_TEBD_QUBITS
            || self.max_bond_dim < MIN_TEBD_CAP
            || rayon::current_num_threads() <= 1
        {
            return crate::backend::hybrid::on_narrow_pool(true, || {
                self.apply_by_center(instructions)
            });
        }

        let mut remaining = instructions;
        while !remaining.is_empty() {
            let warm = self.current_max_bond_dim() >= 8;
            let min_layers = if warm {
                MIN_TEBD_LAYERS_WARM
            } else {
                MIN_TEBD_LAYERS_COLD
            };
            let min_2q_for_tebd = MIN_TEBD_MAX_LAYER_BONDS + (min_layers - 1) * 4;

            // Advance past any ineligible instructions or short eligible runs
            // that cannot possibly meet the layer threshold, batching them into
            // a single `apply_by_center` call without allocating a TEBD plan.
            let mut fallback_end = 0usize;
            while fallback_end < remaining.len() {
                if instruction_tebd_2q_count(&remaining[fallback_end], &self.logical_to_site)
                    .is_none()
                {
                    fallback_end += 1;
                    continue;
                }
                let seg_start = fallback_end;
                let mut seg_end = seg_start;
                let mut seg_2q = 0usize;
                while seg_end < remaining.len() {
                    if let Some(c) =
                        instruction_tebd_2q_count(&remaining[seg_end], &self.logical_to_site)
                    {
                        seg_2q += c;
                        seg_end += 1;
                    } else {
                        break;
                    }
                }
                if seg_2q >= min_2q_for_tebd {
                    break;
                }
                fallback_end = seg_end;
            }

            if fallback_end > 0 {
                crate::backend::hybrid::on_narrow_pool(true, || {
                    self.apply_by_center(&remaining[..fallback_end])
                })?;
                remaining = &remaining[fallback_end..];
                continue;
            }

            let plan = extract_dense_tebd_plan(remaining, &self.logical_to_site);
            let max_layer_bonds = plan.layers.iter().map(|l| l.bonds.len()).max().unwrap_or(0);
            let parallel_layers = plan.layers.iter().filter(|l| l.bonds.len() >= 4).count();

            if max_layer_bonds >= MIN_TEBD_MAX_LAYER_BONDS && parallel_layers >= min_layers {
                let use_narrow = self.num_qubits < MIN_GLOBAL_POOL_TEBD_QUBITS;
                crate::backend::hybrid::on_narrow_pool(use_narrow, || {
                    self.execute_dense_tebd_plan(&plan)
                })?;
            } else {
                crate::backend::hybrid::on_narrow_pool(true, || {
                    self.apply_by_center(&remaining[..plan.consumed])
                })?;
            }
            remaining = &remaining[plan.consumed..];
        }
        Ok(())
    }

    /// Execute an extracted `DenseTebdPlan` through inversion-free Hastings canonical TEBD.
    pub(super) fn execute_dense_tebd_plan(&mut self, plan: &DenseTebdPlan) -> Result<()> {
        self.mark_mutated();
        if plan.layers.is_empty() {
            for &(site, ref mat) in &plan.trailing_1q {
                self.apply_single_qubit_gate(site, mat);
            }
            return Ok(());
        }

        #[cfg(feature = "parallel")]
        let num_workers = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "parallel"))]
        let num_workers = 1usize;
        let mut workspaces: Vec<DenseWorkerScratch> = (0..num_workers)
            .map(|_| DenseWorkerScratch::default())
            .collect();

        let sites = std::mem::take(&mut self.sites);
        let mut mps = DenseHastingsMps::from_dense_sites(sites, &mut workspaces[0])?;

        let had_center = self.center.is_some();
        let num_layers = plan.layers.len();
        let mut cum_d_since_recanon = 0.0f64;
        let mut any_resolvable_drop = false;
        let mut gram_evd_since_recanon = false;

        for (layer_idx, layer) in plan.layers.iter().enumerate() {
            let report = match mps.apply_layer(
                layer,
                self.max_bond_dim,
                self.svd_epsilon,
                self.workspace_cap,
                &self.limits,
                &mut workspaces,
            ) {
                Ok(report) => report,
                Err(err) => {
                    self.sites = mps.right;
                    self.center = None;
                    return Err(err);
                }
            };
            self.bond_high_water = self.bond_high_water.max(report.peak_bond);
            any_resolvable_drop |= report.dropped_resolvable;
            gram_evd_since_recanon |= report.used_gram_evd;
            if report.sum_rel_d > 0.0 || report.sum_angle > 0.0 {
                self.truncation_discarded += report.sum_rel_d;
                self.truncation_angle += report.sum_angle;
                cum_d_since_recanon += report.sum_rel_d;
                if let Err(err) = self.check_min_fidelity() {
                    self.sites = mps.right;
                    self.center = None;
                    return Err(err);
                }
            }
            if (cum_d_since_recanon >= RECANON_DISCARD_THRESHOLD
                || report.min_bond_norm < RECANON_NORM_FLOOR)
                && layer_idx + 1 < num_layers
            {
                if let Err(err) = mps.recanonicalize_exact(&mut workspaces[0]) {
                    self.sites = mps.right;
                    self.center = None;
                    return Err(err);
                }
                cum_d_since_recanon = 0.0;
                gram_evd_since_recanon = false;
            }
        }

        let wants_center = had_center
            || (self.cuts_can_lose_weight()
                && (any_resolvable_drop
                    || (self.svd_epsilon > 0.0 && self.bond_high_water >= GAUGE_RANK)));

        if (mps.norm_scale - 1.0).abs() > 1e-15 {
            for z in &mut mps.right[0].data {
                *z *= mps.norm_scale;
            }
        }

        self.sites = mps.right;
        if wants_center {
            if cum_d_since_recanon > 0.0 || gram_evd_since_recanon {
                self.right_canonicalize_to_zero();
            } else {
                self.center = Some(0);
            }
        } else if cum_d_since_recanon == 0.0 && !gram_evd_since_recanon {
            self.center = Some(0);
        } else {
            self.center = None;
        }

        for &(site, ref mat) in &plan.trailing_1q {
            self.apply_single_qubit_gate(site, mat);
        }
        Ok(())
    }
}
