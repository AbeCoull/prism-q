//! Parlett-Reid complete-pivoting Pfaffian, skew-symmetric inversion,
//! and log-scaled complex arithmetic.

use num_complex::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const ZERO_PIVOT_THRESH: f64 = 1e-300;
pub(crate) const INV_MIN_PIVOT_RATIO: f64 = 1e-11;

/// Overflow- and underflow-free complex scalar stored as `(log |z|, z / |z|)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogComplex {
    pub log_abs: f64,
    pub phase: Complex64,
    pub is_zero: bool,
}

impl LogComplex {
    #[inline]
    pub const fn zero() -> Self {
        Self {
            log_abs: f64::NEG_INFINITY,
            phase: ZERO,
            is_zero: true,
        }
    }

    #[inline]
    pub const fn one() -> Self {
        Self {
            log_abs: 0.0,
            phase: ONE,
            is_zero: false,
        }
    }

    #[inline]
    pub fn from_complex(z: Complex64) -> Self {
        let r = z.norm();
        if r == 0.0 || !r.is_finite() {
            Self::zero()
        } else {
            Self {
                log_abs: r.ln(),
                phase: z / r,
                is_zero: false,
            }
        }
    }

    #[inline]
    pub fn from_log_polar(log_abs: f64, phase: Complex64) -> Self {
        if !log_abs.is_finite() || phase.norm_sqr() == 0.0 {
            Self::zero()
        } else {
            let p_norm = phase.norm();
            Self {
                log_abs,
                phase: phase / p_norm,
                is_zero: false,
            }
        }
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        if self.is_zero || rhs.is_zero {
            Self::zero()
        } else {
            let p = self.phase * rhs.phase;
            let pn = p.norm();
            if pn == 0.0 {
                Self::zero()
            } else {
                Self {
                    log_abs: self.log_abs + rhs.log_abs,
                    phase: p / pn,
                    is_zero: false,
                }
            }
        }
    }

    #[inline]
    pub fn mul_sign(self, sign: f64) -> Self {
        if self.is_zero {
            self
        } else if sign < 0.0 {
            Self {
                log_abs: self.log_abs,
                phase: -self.phase,
                is_zero: false,
            }
        } else {
            self
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        if self.is_zero {
            self
        } else {
            Self {
                log_abs: self.log_abs,
                phase: self.phase.conj(),
                is_zero: false,
            }
        }
    }

    #[inline]
    pub fn to_complex(self) -> Complex64 {
        if self.is_zero || self.log_abs < -740.0 {
            ZERO
        } else {
            self.phase * self.log_abs.exp()
        }
    }
}

/// Reusable `faer` dynamic stack buffer wrapper that supports `Debug + Clone + Default`
/// while preserving zero-allocation scratch reuse on each thread.
#[cfg(feature = "parallel")]
#[derive(Default)]
pub struct FaerMem {
    cap_bytes: usize,
    buf: Option<faer::dyn_stack::MemBuffer>,
}

#[cfg(feature = "parallel")]
impl Clone for FaerMem {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[cfg(feature = "parallel")]
impl std::fmt::Debug for FaerMem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaerMem")
            .field("cap_bytes", &self.cap_bytes)
            .finish()
    }
}

#[cfg(feature = "parallel")]
impl FaerMem {
    #[inline]
    pub fn ensure(&mut self, req: faer::dyn_stack::StackReq) -> &mut faer::dyn_stack::MemStack {
        let need = req.size_bytes();
        if self.buf.is_none() || self.cap_bytes < need {
            self.buf = Some(faer::dyn_stack::MemBuffer::new(req));
            self.cap_bytes = need;
        }
        faer::dyn_stack::MemStack::new(self.buf.as_mut().unwrap())
    }
}

/// Reusable per-thread workspace eliminating hot-loop heap allocations during
/// Pfaffian, inversion, overlap, and Woodbury computations.
#[derive(Debug, Clone, Default)]
pub struct PfaffianScratch {
    pub mat: Vec<Complex64>,
    pub row_i: Vec<Complex64>,
    pub row_ip1: Vec<Complex64>,
    pub b0: Vec<Complex64>,
    pub b1: Vec<Complex64>,
    pub pivots: Vec<(usize, usize)>,
    pub diag_t: Vec<Complex64>,
    pub tmp_col0: Vec<Complex64>,
    pub tmp_col1: Vec<Complex64>,
    pub u_indices: Vec<usize>,
    pub d_indices: Vec<usize>,
    pub v_buf: Vec<Complex64>,
    pub wv_buf: Vec<Complex64>,
    pub v2_buf: Vec<Complex64>,
    pub wv2_buf: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_buf1: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_buf2: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_buf3: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_buf4: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_buf5: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_buf6: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_aux1: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_aux2: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_aux3: Vec<Complex64>,
    #[cfg(feature = "parallel")]
    pub faer_perm_fwd: Vec<usize>,
    #[cfg(feature = "parallel")]
    pub faer_perm_bwd: Vec<usize>,
    #[cfg(feature = "parallel")]
    pub faer_mem: FaerMem,
}

impl PfaffianScratch {
    pub fn with_capacity(max_m: usize) -> Self {
        let mut s = Self::default();
        s.ensure_size(max_m);
        s
    }

    pub fn ensure_size(&mut self, m: usize) {
        let m2 = m * m;
        if self.mat.len() < m2 {
            self.mat.resize(m2, ZERO);
        }
        if self.row_i.len() < m {
            self.row_i.resize(m, ZERO);
            self.row_ip1.resize(m, ZERO);
            self.tmp_col0.resize(m, ZERO);
            self.tmp_col1.resize(m, ZERO);
            self.v_buf.resize(m, ZERO);
            self.wv_buf.resize(m, ZERO);
            self.v2_buf.resize(m, ZERO);
            self.wv2_buf.resize(m, ZERO);
        }
        let half = m / 2;
        if self.pivots.len() < half {
            self.pivots.resize(half, (0, 0));
            self.diag_t.resize(half, ZERO);
        }
        // Upper triangle multipliers: sum_{k=0}^{half-1} (m - 2k - 2) <= m^2 / 4.
        let b_cap = m2 / 4 + m;
        if self.b0.len() < b_cap {
            self.b0.resize(b_cap, ZERO);
            self.b1.resize(b_cap, ZERO);
        }
    }

    /// Lazily allocate `faer` inversion scratch buffers ONLY when sequential `faer`
    /// block-Schur or full LU inversion is invoked (keeps `PfaffianScratch` lightweight
    /// for Pfaffian-only and 4x4-lemma callers).
    #[cfg(feature = "parallel")]
    pub fn ensure_faer(&mut self, m: usize) {
        let m2 = m * m;
        if self.faer_buf1.len() < m2 {
            self.faer_buf1.resize(m2, ZERO);
            self.faer_buf2.resize(m2, ZERO);
        }
        let half = m / 2 + 1;
        let u2 = half * half;
        if self.faer_buf3.len() < u2 {
            self.faer_buf3.resize(u2, ZERO);
            self.faer_buf4.resize(u2, ZERO);
            self.faer_buf5.resize(u2, ZERO);
            self.faer_buf6.resize(u2, ZERO);
        }
        if self.faer_perm_fwd.len() < m {
            self.faer_perm_fwd.resize(m, 0);
            self.faer_perm_bwd.resize(m, 0);
        }
    }
}

/// Swap rows/columns `a` and `b` (`a < b`) in the strict upper triangle of an
/// `m x m` skew-symmetric matrix, touching only indices `>= start`.
#[inline]
fn swap_skew_upper_from(mat: &mut [Complex64], m: usize, start: usize, a: usize, b: usize) {
    debug_assert!(start <= a && a < b && b < m);
    // Rows r in start..a: swap (r, a) and (r, b).
    for r in start..a {
        let row_off = r * m;
        mat.swap(row_off + a, row_off + b);
    }
    // Entry (a, b): negate.
    mat[a * m + b] = -mat[a * m + b];
    // Indices r in (a+1)..b: (a, r) <-> -(r, b) and (r, b) <-> -(a, r).
    let row_a = a * m;
    for r in (a + 1)..b {
        let old_ar = mat[row_a + r];
        let old_rb = mat[r * m + b];
        mat[row_a + r] = -old_rb;
        mat[r * m + b] = -old_ar;
    }
    // Columns c in (b+1)..m: swap (a, c) and (b, c).
    let row_b = b * m;
    for c in (b + 1)..m {
        mat.swap(row_a + c, row_b + c);
    }
}

/// Swap rows/columns `a` and `b` (`a < b`) in a full skew-symmetric `m x m` matrix.
#[inline]
fn swap_skew_full(mat: &mut [Complex64], m: usize, a: usize, b: usize) {
    debug_assert!(a < b && b < m);
    let row_a = a * m;
    let row_b = b * m;
    for c in 0..m {
        mat.swap(row_a + c, row_b + c);
    }
    for r in 0..m {
        let off = r * m;
        mat.swap(off + a, off + b);
    }
}

/// Wimmer's Parlett-Reid partial-pivoting Pfaffian on the strict upper triangle
/// of `mat` (destroyed in place). Cost: `(1/6) m^3` complex FMAs + `O(m^2)` pivot
/// search, zero heap allocs.
pub fn pfaffian_parlett_reid_in_place(
    mat: &mut [Complex64],
    m: usize,
    scratch: &mut PfaffianScratch,
) -> LogComplex {
    if m == 0 {
        return LogComplex::one();
    }
    if m % 2 == 1 {
        return LogComplex::zero();
    }
    if m == 2 {
        return LogComplex::from_complex(mat[1]);
    }
    scratch.ensure_size(m);

    let mut log_abs = 0.0f64;
    let mut phase = ONE;
    let mut sign = 1.0f64;

    let mut i = 0usize;
    while i < m {
        // Wimmer's partial pivoting: scan row i only (O(m) instead of O(m^2)!).
        let row_i_off = i * m;
        let row_i_slice = &mat[row_i_off..row_i_off + m];
        let mut max_n2 = 0.0f64;
        let mut piv_q = i + 1;
        for (c, &val) in row_i_slice.iter().enumerate().skip(i + 1) {
            let n2 = val.norm_sqr();
            if n2 > max_n2 {
                max_n2 = n2;
                piv_q = c;
            }
        }

        if max_n2 <= ZERO_PIVOT_THRESH * ZERO_PIVOT_THRESH || !max_n2.is_finite() {
            return LogComplex::zero();
        }

        if piv_q != i + 1 {
            swap_skew_upper_from(mat, m, i, i + 1, piv_q);
            sign = -sign;
        }

        let t = mat[row_i_off + (i + 1)];
        let t_abs = t.norm();
        if t_abs <= ZERO_PIVOT_THRESH || !t_abs.is_finite() {
            return LogComplex::zero();
        }
        log_abs += t_abs.ln();
        phase *= t / t_abs;
        let p_norm = phase.norm();
        if p_norm > 0.0 {
            phase /= p_norm;
        }

        let tail = i + 2;
        if tail < m {
            let inv_t = ONE / t;
            let row_ip1_off = (i + 1) * m;
            for j in tail..m {
                scratch.row_i[j] = mat[row_i_off + j] * inv_t;
                scratch.row_ip1[j] = mat[row_ip1_off + j];
            }

            // Upper-triangle rank-2 Schur update:
            // A'[j, k] = A[j, k] + (A[i+1, j] * A[i, k] - A[i, j] * A[i+1, k]) / t.
            let ri = &scratch.row_i;
            let rip1 = &scratch.row_ip1;
            for j in tail..(m - 1) {
                let a_ip1_j = rip1[j];
                let a_i_j_over_t = ri[j];
                if a_ip1_j == ZERO && a_i_j_over_t == ZERO {
                    continue;
                }
                let row_j = &mut mat[j * m..j * m + m];
                for k in (j + 1)..m {
                    row_j[k] += a_ip1_j * ri[k] - a_i_j_over_t * rip1[k];
                }
            }
        }

        i += 2;
    }

    LogComplex {
        log_abs,
        phase: if sign < 0.0 { -phase } else { phase },
        is_zero: false,
    }
}

/// Compute both `Pf(A)` (in log-modulus + unit-phase form) and the exact
/// skew-symmetric inverse `W = A^{-1}` via complete-pivoting Parlett-Reid
/// forward elimination plus backward congruence inversion.
///
/// `mat` is an `m x m` skew-symmetric matrix (only the strict upper triangle is
/// read, and `mat` is overwritten in place). If `A` is singular or has a pivot
/// ratio below `INV_MIN_PIVOT_RATIO`, returns `(pf, false)` and leaves `inv_out`
/// unspecified. Otherwise fills `inv_out` (length `m * m`, full skew-symmetric)
/// and returns `(pf, true)`.
pub fn pfaffian_and_inverse_in_place(
    mat: &mut [Complex64],
    m: usize,
    scratch: &mut PfaffianScratch,
    inv_out: &mut [Complex64],
) -> (LogComplex, bool) {
    if m == 0 {
        return (LogComplex::one(), true);
    }
    if m % 2 == 1 {
        return (LogComplex::zero(), false);
    }
    if m == 2 {
        let t = mat[1];
        let pf = LogComplex::from_complex(t);
        if pf.is_zero || t.norm() < 1e-14 {
            return (pf, false);
        }
        let inv_t = ONE / t;
        inv_out[0] = ZERO;
        inv_out[1] = -inv_t;
        inv_out[2] = inv_t;
        inv_out[3] = ZERO;
        return (pf, true);
    }
    scratch.ensure_size(m);

    let mut log_abs = 0.0f64;
    let mut phase = ONE;
    let mut sign = 1.0f64;
    let mut max_pivot = 0.0f64;
    let mut min_pivot = f64::INFINITY;

    let half = m / 2;
    let mut b_offsets = [0usize; 512];
    let mut b_offsets_vec: Vec<usize> = Vec::new();
    let use_stack = half <= 512;
    if !use_stack {
        b_offsets_vec.resize(half, 0);
    }
    let mut b_cursor = 0usize;

    for step in 0..half {
        let i = 2 * step;
        let mut max_n2 = 0.0f64;
        let mut piv_p = i;
        let mut piv_q = i + 1;
        for r in i..(m - 1) {
            let row = &mat[r * m..r * m + m];
            for (c, &val) in row.iter().enumerate().skip(r + 1) {
                let n2 = val.norm_sqr();
                if n2 > max_n2 {
                    max_n2 = n2;
                    piv_p = r;
                    piv_q = c;
                }
            }
        }

        if max_n2 <= ZERO_PIVOT_THRESH * ZERO_PIVOT_THRESH || !max_n2.is_finite() {
            return (LogComplex::zero(), false);
        }

        if piv_p != i {
            swap_skew_upper_from(mat, m, i, i, piv_p);
            sign = -sign;
        }
        if piv_q != i + 1 {
            swap_skew_upper_from(mat, m, i, i + 1, piv_q);
            sign = -sign;
        }
        scratch.pivots[step] = (piv_p, piv_q);

        let t = mat[i * m + (i + 1)];
        let t_abs = t.norm();
        if t_abs <= ZERO_PIVOT_THRESH || !t_abs.is_finite() {
            return (LogComplex::zero(), false);
        }
        if t_abs > max_pivot {
            max_pivot = t_abs;
        }
        if t_abs < min_pivot {
            min_pivot = t_abs;
        }
        scratch.diag_t[step] = t;
        log_abs += t_abs.ln();
        phase *= t / t_abs;
        let p_norm = phase.norm();
        if p_norm > 0.0 {
            phase /= p_norm;
        }

        let tail = i + 2;
        if use_stack {
            b_offsets[step] = b_cursor;
        } else {
            b_offsets_vec[step] = b_cursor;
        }
        if tail < m {
            let inv_t = ONE / t;
            let row_i_off = i * m;
            let row_ip1_off = (i + 1) * m;
            let len = m - tail;
            for k in 0..len {
                let j = tail + k;
                let a_ij = mat[row_i_off + j];
                let a_ip1_j = mat[row_ip1_off + j];
                // B_step[k, 0] = +A[i+1, j] / t, B_step[k, 1] = -A[i, j] / t.
                scratch.b0[b_cursor + k] = a_ip1_j * inv_t;
                scratch.b1[b_cursor + k] = -a_ij * inv_t;
                scratch.row_i[j] = a_ij * inv_t;
                scratch.row_ip1[j] = a_ip1_j;
            }
            b_cursor += len;

            let ri = &scratch.row_i;
            let rip1 = &scratch.row_ip1;
            for j in tail..(m - 1) {
                let a_ip1_j = rip1[j];
                let a_i_j_over_t = ri[j];
                if a_ip1_j == ZERO && a_i_j_over_t == ZERO {
                    continue;
                }
                let row_j = &mut mat[j * m..j * m + m];
                for k in (j + 1)..m {
                    row_j[k] += a_ip1_j * ri[k] - a_i_j_over_t * rip1[k];
                }
            }
        }
    }

    let pf = LogComplex {
        log_abs,
        phase: if sign < 0.0 { -phase } else { phase },
        is_zero: false,
    };

    if min_pivot < INV_MIN_PIVOT_RATIO * max_pivot.max(1.0) {
        return (pf, false);
    }

    // Backward congruence inversion: X = P_0^T E_0^T ... T^{-1} ... E_0 P_0.
    inv_out[..m * m].fill(ZERO);

    for step in (0..half).rev() {
        let i = 2 * step;
        let tail = i + 2;
        let inv_t = ONE / scratch.diag_t[step];
        let mut x01 = -inv_t;

        if tail < m {
            let b_off = if use_stack {
                b_offsets[step]
            } else {
                b_offsets_vec[step]
            };
            let len = m - tail;
            let b0 = &scratch.b0[b_off..b_off + len];
            let b1 = &scratch.b1[b_off..b_off + len];

            // Compute tmp_col0 = X_{JJ} b0 and tmp_col1 = X_{JJ} b1.
            for r in 0..len {
                let row = &inv_out[(tail + r) * m + tail..(tail + r) * m + m];
                let mut s0 = ZERO;
                let mut s1 = ZERO;
                for c in 0..len {
                    let x_rc = row[c];
                    s0 += x_rc * b0[c];
                    s1 += x_rc * b1[c];
                }
                scratch.tmp_col0[r] = s0;
                scratch.tmp_col1[r] = s1;
            }

            // (1, 1) block update: (B^T X_{JJ} B)_{0, 1} = b0^T (X_{JJ} b1).
            for (&b0_r, &c1_r) in b0.iter().zip(&scratch.tmp_col1[..len]) {
                x01 += b0_r * c1_r;
            }

            // Write (2, 1) block = [tmp_col0, tmp_col1] and (1, 2) block = -transpose.
            let row_i_off = i * m;
            let row_ip1_off = (i + 1) * m;
            for r in 0..len {
                let j = tail + r;
                let c0 = scratch.tmp_col0[r];
                let c1 = scratch.tmp_col1[r];
                inv_out[j * m + i] = c0;
                inv_out[j * m + (i + 1)] = c1;
                inv_out[row_i_off + j] = -c0;
                inv_out[row_ip1_off + j] = -c1;
            }
        }

        inv_out[i * m + i] = ZERO;
        inv_out[i * m + (i + 1)] = x01;
        inv_out[(i + 1) * m + i] = -x01;
        inv_out[(i + 1) * m + (i + 1)] = ZERO;

        // Undo pivots in reverse order: first q <-> i+1, then p <-> i.
        let (piv_p, piv_q) = scratch.pivots[step];
        if piv_q != i + 1 {
            swap_skew_full(inv_out, m, i + 1, piv_q);
        }
        if piv_p != i {
            swap_skew_full(inv_out, m, i, piv_p);
        }
    }

    (pf, true)
}

/// Exact 4x4 Pfaffian from the 6 strict-upper entries of a skew-symmetric matrix:
/// `a01*a23 - a02*a13 + a03*a12`.
#[inline]
pub fn pfaffian_4x4(
    a01: Complex64,
    a02: Complex64,
    a03: Complex64,
    a12: Complex64,
    a13: Complex64,
    a23: Complex64,
) -> Complex64 {
    a01 * a23 - a02 * a13 + a03 * a12
}
