//! Products, adjoints and shape predicates on dense 2x2 and 4x4 matrices.

use super::{Gate, IDENTITY_EPS};
use num_complex::Complex64;

/// Controlled `mat` as a 4x4 with the control on the high bit of the basis index.
#[inline]
pub(crate) fn cu_matrix_4x4(mat: &[[Complex64; 2]; 2]) -> [[Complex64; 4]; 4] {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    [
        [o, z, z, z],
        [z, o, z, z],
        [z, z, mat[0][0], mat[0][1]],
        [z, z, mat[1][0], mat[1][1]],
    ]
}

/// Row-major `2^m` by `2^m` matrix of a gate applying `mat` to the target when all
/// `num_controls` controls are set, with `m = num_controls + 1`: the controls on the high
/// bits of the basis index and the target on bit 0.
pub(crate) fn mcu_matrix(num_controls: usize, mat: &[[Complex64; 2]; 2]) -> Vec<Complex64> {
    let m = num_controls + 1;
    let dim = 1usize << m;
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let mut full = vec![zero; dim * dim];
    for i in 0..dim - 2 {
        full[i * dim + i] = one;
    }
    let corner = (dim - 2) * dim + dim - 2;
    full[corner..corner + 2].copy_from_slice(&mat[0]);
    full[corner + dim..corner + dim + 2].copy_from_slice(&mat[1]);
    full
}

/// Kronecker product of two 2×2 matrices: A ⊗ B → 4×4.
///
/// Result indices: `(i*2+j, k*2+l) = A[i][k] * B[j][l]`
/// where i,k index A (targets\[0\]) and j,l index B (targets\[1\]).
#[inline]
pub(crate) fn kron_2x2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 4]; 4] {
    let mut result = [[Complex64::new(0.0, 0.0); 4]; 4];
    for i in 0..2 {
        for k in 0..2 {
            let aik = a[i][k];
            for j in 0..2 {
                for l in 0..2 {
                    result[i * 2 + j][k * 2 + l] = aik * b[j][l];
                }
            }
        }
    }
    result
}

#[inline]
pub(crate) fn mat_mul_4x4(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let zero = Complex64::new(0.0, 0.0);
    let mut result = [[zero; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut sum = zero;
            for k in 0..4 {
                sum += a[i][k] * b[k][j];
            }
            result[i][j] = sum;
        }
    }
    result
}

/// `mat` with its two qubits exchanged, `SWAP * mat * SWAP`.
#[inline]
pub(crate) fn swap_qubit_order_4x4(mat: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let swap = Gate::Swap.matrix_4x4();
    mat_mul_4x4(&swap, &mat_mul_4x4(mat, &swap))
}

pub(crate) fn adjoint_4x4(m: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut result = [[Complex64::new(0.0, 0.0); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            result[i][j] = m[j][i].conj();
        }
    }
    result
}

pub(crate) fn adjoint_2x2(m: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [
        [m[0][0].conj(), m[1][0].conj()],
        [m[0][1].conj(), m[1][1].conj()],
    ]
}

#[inline]
pub(crate) fn mat_mul_2x2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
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

/// Whether a 2x2 matrix is diagonal (both off-diagonal norms below `IDENTITY_EPS`).
#[inline]
pub(crate) fn is_diagonal_2x2(mat: &[[Complex64; 2]; 2]) -> bool {
    mat[0][1].norm() < IDENTITY_EPS && mat[1][0].norm() < IDENTITY_EPS
}

/// Whether a 2x2 matrix is antidiagonal (both diagonal norms below `IDENTITY_EPS`).
#[inline]
pub(crate) fn is_antidiagonal_2x2(mat: &[[Complex64; 2]; 2]) -> bool {
    mat[0][0].norm() < IDENTITY_EPS && mat[1][1].norm() < IDENTITY_EPS
}

/// Whether a 4x4 matrix is diagonal (all off-diagonal norms below `IDENTITY_EPS`).
#[inline]
pub(crate) fn is_diagonal_4x4(mat: &[[Complex64; 4]; 4]) -> bool {
    for (r, row) in mat.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            if r != c && value.norm() >= IDENTITY_EPS {
                return false;
            }
        }
    }
    true
}

/// Tolerance below which imaginary matrix entries are treated as real.
pub(crate) const REAL_EPS: f64 = 1e-13;

/// Tighter tolerance for eliding identities or specializing real diagonal or
/// antidiagonal ops so small real rotations near `REAL_EPS` are not dropped.
pub(crate) const SPECIALIZE_EPS: f64 = 1e-15;

#[inline]
pub(crate) fn c_to_real(z: Complex64) -> Option<f64> {
    (z.im.abs() <= REAL_EPS).then_some(z.re)
}

pub(crate) fn mat2_to_real(m: &[[Complex64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
    Some([
        [c_to_real(m[0][0])?, c_to_real(m[0][1])?],
        [c_to_real(m[1][0])?, c_to_real(m[1][1])?],
    ])
}

pub(crate) fn mat4_to_real(m: &[[Complex64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut out = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = c_to_real(m[r][c])?;
        }
    }
    Some(out)
}

pub(super) fn matrices_equal(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2], eps: f64) -> bool {
    (0..2).all(|i| (0..2).all(|j| (a[i][j] - b[i][j]).norm() <= eps))
}

pub(super) fn matrices_equal_4x4(
    a: &[[Complex64; 4]; 4],
    b: &[[Complex64; 4]; 4],
    eps: f64,
) -> bool {
    (0..4).all(|i| (0..4).all(|j| (a[i][j] - b[i][j]).norm() <= eps))
}

#[cfg(any(target_arch = "x86_64", feature = "gpu"))]
/// Zero-entry tolerance for classifying structured 4x4 gate matrices (`|z| <= 1e-14`).
const STRUCT_ZERO_NORM_SQR: f64 = 1e-28;

#[cfg(any(target_arch = "x86_64", feature = "gpu"))]
/// Pairing of the two 2x2 nonzero blocks in a block-diagonal 4x4 matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Block2x2Pairing {
    /// Blocks on `{0, 1}` and `{2, 3}` (e.g. `(I ⊗ U) * CX`, `Cu(hi, lo)`).
    Low,
    /// Blocks on `{0, 2}` and `{1, 3}` (e.g. `(U ⊗ I) * CX_rev`, `Cu(lo, hi)`).
    High,
    /// Blocks on `{0, 3}` and `{1, 2}` (e.g. `fSim`, `XX+YY`, excitation gates).
    Fsim,
}

#[cfg(any(target_arch = "x86_64", feature = "gpu"))]
/// Structural classification of a 4x4 two-qubit gate matrix shared by CPU and GPU kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Matrix4Structure {
    Diagonal([Complex64; 4]),
    Monomial {
        src: [u8; 4],
        scale: [Complex64; 4],
    },
    Block2x2 {
        pairing: Block2x2Pairing,
        b0: [[Complex64; 2]; 2],
        b1: [[Complex64; 2]; 2],
    },
    Dense,
}

#[cfg(any(target_arch = "x86_64", feature = "gpu"))]
/// Classify `m` into its narrowest exact structural form (`|entry| <= 1e-14` treated as zero).
pub(crate) fn classify_4x4_structure(m: &[[Complex64; 4]; 4]) -> Matrix4Structure {
    let is_zero = |z: Complex64| z.norm_sqr() <= STRUCT_ZERO_NORM_SQR;
    let mut src = [0u8; 4];
    let mut scale = [Complex64::new(0.0, 0.0); 4];
    let mut used = 0u8;
    let mut monomial = true;
    for (r, row) in m.iter().enumerate() {
        let mut found: Option<(usize, Complex64)> = None;
        for (c, &v) in row.iter().enumerate() {
            if !is_zero(v) {
                if found.is_some() {
                    monomial = false;
                    break;
                }
                found = Some((c, v));
            }
        }
        if !monomial {
            break;
        }
        let Some((c, v)) = found else {
            monomial = false;
            break;
        };
        if used & (1 << c) != 0 {
            monomial = false;
            break;
        }
        used |= 1 << c;
        src[r] = c as u8;
        scale[r] = v;
    }
    if monomial {
        if src == [0, 1, 2, 3] {
            return Matrix4Structure::Diagonal(scale);
        }
        return Matrix4Structure::Monomial { src, scale };
    }
    let check_pairing = |p0: (usize, usize), _p1: (usize, usize)| -> bool {
        for (r, row) in m.iter().enumerate() {
            let r_in_0 = r == p0.0 || r == p0.1;
            for (c, &v) in row.iter().enumerate() {
                let c_in_0 = c == p0.0 || c == p0.1;
                if r_in_0 != c_in_0 && !is_zero(v) {
                    return false;
                }
            }
        }
        true
    };
    let extract = |p0: (usize, usize), p1: (usize, usize)| {
        (
            [
                [m[p0.0][p0.0], m[p0.0][p0.1]],
                [m[p0.1][p0.0], m[p0.1][p0.1]],
            ],
            [
                [m[p1.0][p1.0], m[p1.0][p1.1]],
                [m[p1.1][p1.0], m[p1.1][p1.1]],
            ],
        )
    };
    if check_pairing((0, 1), (2, 3)) {
        let (b0, b1) = extract((0, 1), (2, 3));
        return Matrix4Structure::Block2x2 {
            pairing: Block2x2Pairing::Low,
            b0,
            b1,
        };
    }
    if check_pairing((0, 2), (1, 3)) {
        let (b0, b1) = extract((0, 2), (1, 3));
        return Matrix4Structure::Block2x2 {
            pairing: Block2x2Pairing::High,
            b0,
            b1,
        };
    }
    if check_pairing((0, 3), (1, 2)) {
        let (b0, b1) = extract((0, 3), (1, 2));
        return Matrix4Structure::Block2x2 {
            pairing: Block2x2Pairing::Fsim,
            b0,
            b1,
        };
    }
    Matrix4Structure::Dense
}
