//! Local tensor linear algebra for the tensor-network belief propagation backend.

use num_complex::Complex64;

use crate::backend::NORM_CLAMP_MIN;
use crate::backend::gemm::{gemm_nn, gemm_tn};
use crate::sim::unified_pauli::PauliAxis;

pub(super) const ZERO: Complex64 = Complex64::new(0.0, 0.0);
pub(super) const ONE: Complex64 = Complex64::new(1.0, 0.0);

const EIGEN_PAIR_TOL: f64 = 1e-15;
const MAX_EIGEN_SWEEPS: usize = 60;

/// Contract `mat` (`dim x dim`, row-major) onto the middle axis of `src`
/// (`outer x dim x inner`), writing `dst[o, j, i] = sum_k src[o, k, i] * mat[k, j]`.
pub(super) fn apply_leg_matrix(
    dst: &mut [Complex64],
    src: &[Complex64],
    outer: usize,
    dim: usize,
    inner: usize,
    mat: &[Complex64],
) {
    debug_assert_eq!(src.len(), outer * dim * inner);
    debug_assert_eq!(dst.len(), outer * dim * inner);
    debug_assert_eq!(mat.len(), dim * dim);
    if dim == 1 {
        let scale = mat[0];
        if (scale - ONE).norm_sqr() < 1e-30 {
            dst.copy_from_slice(src);
        } else {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * scale;
            }
        }
        return;
    }
    if inner == 1 {
        gemm_nn(dst, src, mat, outer, dim, dim);
        return;
    }
    let block = dim * inner;
    for (dst_blk, src_blk) in dst.chunks_exact_mut(block).zip(src.chunks_exact(block)) {
        gemm_tn::<false>(dst_blk, mat, src_blk, dim, dim, inner);
    }
}

/// Permute bond axis `leg` of a site tensor `[2, dims[0], ..., dims[deg-1]]` to the
/// trailing position `[2, D_ext, dims[leg]]`.
pub(super) fn move_leg_to_last(
    dst: &mut [Complex64],
    src: &[Complex64],
    dims: &[usize],
    leg: usize,
) {
    let deg = dims.len();
    debug_assert!(leg < deg);
    if leg + 1 == deg {
        dst.copy_from_slice(src);
        return;
    }
    let outer_bonds: usize = dims[..leg].iter().product();
    let d = dims[leg];
    let inner: usize = dims[leg + 1..].iter().product();
    let outer = 2 * outer_bonds;
    let src_stride = d * inner;
    let dst_stride = inner * d;
    for o in 0..outer {
        let src_o = &src[o * src_stride..(o + 1) * src_stride];
        let dst_o = &mut dst[o * dst_stride..(o + 1) * dst_stride];
        for k in 0..d {
            let src_k = &src_o[k * inner..(k + 1) * inner];
            for (i, &val) in src_k.iter().enumerate() {
                dst_o[i * d + k] = val;
            }
        }
    }
}

/// Inverse of [`move_leg_to_last`]: move the trailing axis `dims[leg]` back to `leg`.
pub(super) fn move_last_to_leg(
    dst: &mut [Complex64],
    src: &[Complex64],
    dims: &[usize],
    leg: usize,
) {
    let deg = dims.len();
    debug_assert!(leg < deg);
    if leg + 1 == deg {
        dst.copy_from_slice(src);
        return;
    }
    let outer_bonds: usize = dims[..leg].iter().product();
    let d = dims[leg];
    let inner: usize = dims[leg + 1..].iter().product();
    let outer = 2 * outer_bonds;
    let stride = d * inner;
    for o in 0..outer {
        let src_o = &src[o * stride..(o + 1) * stride];
        let dst_o = &mut dst[o * stride..(o + 1) * stride];
        for k in 0..d {
            let dst_k = &mut dst_o[k * inner..(k + 1) * inner];
            for (i, out) in dst_k.iter_mut().enumerate() {
                *out = src_o[i * d + k];
            }
        }
    }
}

/// Permute two distinct bond legs `(leg_a, leg_b)` of `[2, dims...]` to the trailing
/// positions `[2, D_ext, dims[leg_a], dims[leg_b]]`.
pub(super) fn move_two_legs_to_last(
    dst: &mut [Complex64],
    src: &[Complex64],
    dims: &[usize],
    leg_a: usize,
    leg_b: usize,
) {
    debug_assert_ne!(leg_a, leg_b);
    let deg = dims.len();
    let total_bonds: usize = dims.iter().product();
    let d_a = dims[leg_a];
    let d_b = dims[leg_b];
    let mut strides: smallvec::SmallVec<[usize; 8]> = smallvec::smallvec![1usize; deg];
    for i in (0..deg).rev() {
        if i + 1 < deg {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
    }
    let ext_legs: smallvec::SmallVec<[usize; 6]> =
        (0..deg).filter(|&j| j != leg_a && j != leg_b).collect();
    let ext_dims: smallvec::SmallVec<[usize; 6]> = ext_legs.iter().map(|&j| dims[j]).collect();
    let d_ext: usize = ext_dims.iter().product();
    let s_a = strides[leg_a];
    let s_b = strides[leg_b];

    let mut ext_coords: smallvec::SmallVec<[usize; 8]> =
        smallvec::smallvec![0usize; ext_legs.len()];
    for s in 0..2 {
        let src_s = &src[s * total_bonds..(s + 1) * total_bonds];
        let dst_s = &mut dst[s * total_bonds..(s + 1) * total_bonds];
        ext_coords.fill(0);
        for ext_idx in 0..d_ext {
            let mut base = 0usize;
            for (pos, &leg) in ext_legs.iter().enumerate() {
                base += ext_coords[pos] * strides[leg];
            }
            let dst_base = ext_idx * (d_a * d_b);
            for a in 0..d_a {
                let src_a = base + a * s_a;
                let dst_a = dst_base + a * d_b;
                for b in 0..d_b {
                    dst_s[dst_a + b] = src_s[src_a + b * s_b];
                }
            }
            for pos in (0..ext_legs.len()).rev() {
                ext_coords[pos] += 1;
                if ext_coords[pos] < ext_dims[pos] {
                    break;
                }
                ext_coords[pos] = 0;
            }
        }
    }
}

/// Symmetrize `mat` (`dim x dim`, row-major) into a Hermitian matrix and normalize its
/// trace to 1. Falls back to `I / dim` when the trace collapses to numerical zero.
pub(super) fn symmetrize_and_normalize_trace(mat: &mut [Complex64], dim: usize) {
    debug_assert_eq!(mat.len(), dim * dim);
    let mut trace = 0.0f64;
    for i in 0..dim {
        let d = mat[i * dim + i].re.max(0.0);
        mat[i * dim + i] = Complex64::new(d, 0.0);
        trace += d;
        for j in (i + 1)..dim {
            let avg = (mat[i * dim + j] + mat[j * dim + i].conj()) * 0.5;
            mat[i * dim + j] = avg;
            mat[j * dim + i] = avg.conj();
        }
    }
    if trace > NORM_CLAMP_MIN && trace.is_finite() {
        let inv = 1.0 / trace;
        for entry in mat.iter_mut() {
            *entry *= inv;
        }
    } else {
        mat.fill(ZERO);
        let inv = 1.0 / dim as f64;
        for i in 0..dim {
            mat[i * dim + i] = Complex64::new(inv, 0.0);
        }
    }
}

/// Frobenius distance `||a - b||_F` between two matrices of equal length.
pub(super) fn frobenius_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Compute regularized Hermitian PSD square root `R` and its exact inverse `R_inv`
/// (`R * R_inv = I`) for a `dim x dim` Hermitian PSD message matrix.
///
/// Eigenvalues below `reg * lambda_max` are clamped before taking the square root so
/// `R * R_inv = I` holds to machine precision while nullspace directions are damped by
/// `sqrt(reg)` during two-site SVD truncation.
pub(super) fn hermitian_psd_sqrt_and_inv(
    mat: &[Complex64],
    dim: usize,
    reg: f64,
) -> (Vec<Complex64>, Vec<Complex64>) {
    debug_assert_eq!(mat.len(), dim * dim);
    if dim == 1 {
        let val = mat[0].re.max(NORM_CLAMP_MIN).sqrt();
        return (
            vec![Complex64::new(val, 0.0)],
            vec![Complex64::new(1.0 / val, 0.0)],
        );
    }

    // Symmetrized copy for Jacobi diagonalization: A = Q diag(d) Q^H.
    let mut a = vec![ZERO; dim * dim];
    for i in 0..dim {
        a[i * dim + i] = Complex64::new(mat[i * dim + i].re, 0.0);
        for j in (i + 1)..dim {
            let avg = (mat[i * dim + j] + mat[j * dim + i].conj()) * 0.5;
            a[i * dim + j] = avg;
            a[j * dim + i] = avg.conj();
        }
    }
    let mut q = vec![ZERO; dim * dim];
    for i in 0..dim {
        q[i * dim + i] = ONE;
    }

    for _ in 0..MAX_EIGEN_SWEEPS {
        let mut rotated = false;
        let max_diag = (0..dim)
            .map(|i| a[i * dim + i].re.abs())
            .fold(0.0f64, f64::max);
        if max_diag == 0.0 {
            break;
        }
        for p in 0..dim {
            for r in (p + 1)..dim {
                let apr = a[p * dim + r];
                let apr_abs = apr.norm();
                let app = a[p * dim + p].re;
                let arr = a[r * dim + r].re;
                if apr_abs <= EIGEN_PAIR_TOL * (app * arr).abs().sqrt()
                    || apr_abs <= EIGEN_PAIR_TOL * max_diag
                {
                    continue;
                }
                rotated = true;
                let phase = apr / apr_abs;
                let phase_conj = phase.conj();
                let tau = (arr - app) / (2.0 * apr_abs);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let s_pos = phase_conj * s;
                let s_neg = phase * s;

                // Update A <- J^H A J on rows and columns p, r.
                for k in 0..dim {
                    if k != p && k != r {
                        let akp = a[k * dim + p];
                        let akr = a[k * dim + r];
                        let new_kp = akp * c - akr * s_pos;
                        let new_kr = akp * s_neg + akr * c;
                        a[k * dim + p] = new_kp;
                        a[p * dim + k] = new_kp.conj();
                        a[k * dim + r] = new_kr;
                        a[r * dim + k] = new_kr.conj();
                    }
                }
                let new_pp = app - t * apr_abs;
                let new_rr = arr + t * apr_abs;
                a[p * dim + p] = Complex64::new(new_pp, 0.0);
                a[r * dim + r] = Complex64::new(new_rr, 0.0);
                a[p * dim + r] = ZERO;
                a[r * dim + p] = ZERO;

                // Accumulate eigenvectors Q <- Q J.
                for k in 0..dim {
                    let qkp = q[k * dim + p];
                    let qkr = q[k * dim + r];
                    q[k * dim + p] = qkp * c - qkr * s_pos;
                    q[k * dim + r] = qkp * s_neg + qkr * c;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let d_max = (0..dim).map(|i| a[i * dim + i].re).fold(0.0f64, f64::max);
    if d_max <= NORM_CLAMP_MIN || !d_max.is_finite() {
        let mut id = vec![ZERO; dim * dim];
        for i in 0..dim {
            id[i * dim + i] = ONE;
        }
        return (id.clone(), id);
    }

    let floor = (reg * d_max).max(NORM_CLAMP_MIN);
    let mut sqrt_d = Vec::with_capacity(dim);
    let mut inv_sqrt_d = Vec::with_capacity(dim);
    for i in 0..dim {
        let w = a[i * dim + i].re.max(floor).sqrt();
        sqrt_d.push(w);
        inv_sqrt_d.push(1.0 / w);
    }

    let mut r_mat = vec![ZERO; dim * dim];
    let mut r_inv = vec![ZERO; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut sum_r = ZERO;
            let mut sum_inv = ZERO;
            for k in 0..dim {
                let prod = q[i * dim + k] * q[j * dim + k].conj();
                sum_r += prod * sqrt_d[k];
                sum_inv += prod * inv_sqrt_d[k];
            }
            r_mat[i * dim + j] = sum_r;
            r_inv[i * dim + j] = sum_inv;
        }
    }
    (r_mat, r_inv)
}

/// Principal square root of a 2x2 unitary matrix `u` (`v * v == u`, `v^H v == I`).
pub(super) fn unitary_2x2_sqrt(u: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    let tr = u[0][0] + u[1][1];
    let det = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let disc = (tr * tr - det * 4.0).sqrt();
    let l1 = (tr + disc) * 0.5;
    let l2 = (tr - disc) * 0.5;
    let s1 = l1.sqrt();
    let s2 = l2.sqrt();
    if (l1 - l2).norm() < 1e-12 {
        return [[s1, ZERO], [ZERO, s1]];
    }
    let inv = 1.0 / (l1 - l2);
    let a = (s1 - s2) * inv;
    let b = (l1 * s2 - l2 * s1) * inv;
    [
        [a * u[0][0] + b, a * u[0][1]],
        [a * u[1][0], a * u[1][1] + b],
    ]
}

/// 2x2 matrix of a single-qubit Pauli operator.
#[inline]
pub(super) fn pauli_matrix(axis: PauliAxis) -> [[Complex64; 2]; 2] {
    match axis {
        PauliAxis::X => [[ZERO, ONE], [ONE, ZERO]],
        PauliAxis::Y => [
            [ZERO, Complex64::new(0.0, -1.0)],
            [Complex64::new(0.0, 1.0), ZERO],
        ],
        PauliAxis::Z => [[ONE, ZERO], [ZERO, Complex64::new(-1.0, 0.0)]],
    }
}
