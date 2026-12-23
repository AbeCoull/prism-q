//! Double-double complex arithmetic and the small dense factorizations that turn an exact
//! Gram matrix into an orthonormalizing basis change.

use std::ops::{Add, Mul, Neg, Sub};

use num_complex::Complex64;

/// Unevaluated sum `hi + lo` carrying about 106 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Dd {
    pub(super) hi: f64,
    pub(super) lo: f64,
}

#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    Dd {
        hi,
        lo: b - (hi - a),
    }
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    let v = hi - a;
    Dd {
        hi,
        lo: (a - (hi - v)) + (b - v),
    }
}

#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    let t = 134_217_729.0 * a;
    let hi = t - (t - a);
    (hi, a - hi)
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> Dd {
    let hi = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    Dd {
        hi,
        lo: ((ah * bh - hi) + ah * bl + al * bh) + al * bl,
    }
}

impl From<f64> for Dd {
    #[inline(always)]
    fn from(hi: f64) -> Self {
        Self { hi, lo: 0.0 }
    }
}

impl Add for Dd {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        let s = two_sum(self.hi, o.hi);
        let t = two_sum(self.lo, o.lo);
        let r = quick_two_sum(s.hi, s.lo + t.hi);
        quick_two_sum(r.hi, r.lo + t.lo)
    }
}

impl Neg for Dd {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for Dd {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self + -o
    }
}

impl Mul for Dd {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let p = two_prod(self.hi, o.hi);
        quick_two_sum(p.hi, p.lo + (self.hi * o.lo + self.lo * o.hi))
    }
}

impl Dd {
    /// `1 / sqrt(self)` for a positive value.
    fn recip_sqrt(self) -> Self {
        let x = Self::from(1.0 / self.hi.sqrt());
        let step = |x: Self| {
            let r = Self::from(1.0) - self * x * x;
            x + x * r * Self::from(0.5)
        };
        step(step(x))
    }
}

/// Complex [`Dd`] pair.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Cdd {
    pub(super) re: Dd,
    pub(super) im: Dd,
}

impl From<Complex64> for Cdd {
    #[inline(always)]
    fn from(z: Complex64) -> Self {
        Self {
            re: z.re.into(),
            im: z.im.into(),
        }
    }
}

impl Cdd {
    #[inline(always)]
    pub(super) fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Multiply by a power of two.
    #[inline(always)]
    fn scale_exact(&mut self, f: f64) {
        for d in [&mut self.re, &mut self.im] {
            d.hi *= f;
            d.lo *= f;
        }
    }

    #[inline(always)]
    pub(super) fn scale(self, s: Dd) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline(always)]
    pub(super) fn to_c64(self) -> Complex64 {
        Complex64::new(self.re.hi, self.im.hi)
    }
}

impl Add for Cdd {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}

impl Sub for Cdd {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}

impl Mul for Cdd {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

/// Column-major dense matrix of [`Cdd`].
#[derive(Clone, Debug)]
pub(super) struct Mat {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) data: Vec<Cdd>,
}

impl Mat {
    pub(super) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![Cdd::default(); rows * cols],
        }
    }

    /// Read the `(re_hi, re_lo, im_hi, im_lo)` quadruples of an `n x n` Gram matrix.
    pub(super) fn from_quads(n: usize, quads: &[f64]) -> Self {
        let data = quads
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| Cdd {
                re: Dd { hi: q[0], lo: q[1] },
                im: Dd { hi: q[2], lo: q[3] },
            })
            .collect();
        Self {
            rows: n,
            cols: n,
            data,
        }
    }

    #[inline(always)]
    pub(super) fn at(&self, r: usize, c: usize) -> Cdd {
        self.data[c * self.rows + r]
    }

    #[inline(always)]
    pub(super) fn set(&mut self, r: usize, c: usize, v: Cdd) {
        self.data[c * self.rows + r] = v;
    }

    pub(super) fn mul(&self, o: &Self) -> Self {
        debug_assert_eq!(self.cols, o.rows);
        let mut out = Self::zeros(self.rows, o.cols);
        for c in 0..o.cols {
            let dst = &mut out.data[c * self.rows..(c + 1) * self.rows];
            for k in 0..self.cols {
                let f = o.at(k, c);
                if f == Cdd::default() {
                    continue;
                }
                for (d, &a) in dst.iter_mut().zip(&self.data[k * self.rows..]) {
                    *d = *d + a * f;
                }
            }
        }
        out
    }

    pub(super) fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for c in 0..self.cols {
            for r in 0..self.rows {
                out.set(c, r, self.at(r, c));
            }
        }
        out
    }

    pub(super) fn select_rows(&self, rows: &[usize]) -> Self {
        let mut out = Self::zeros(rows.len(), self.cols);
        for c in 0..self.cols {
            for (r, &p) in rows.iter().enumerate() {
                out.set(r, c, self.at(p, c));
            }
        }
        out
    }

    pub(super) fn to_c64(&self) -> Vec<Complex64> {
        self.data.iter().map(|z| z.to_c64()).collect()
    }

    /// Multiply row `r` by `scale[r]`, each a power of two.
    pub(super) fn scale_rows(&mut self, scale: &[f64]) {
        for col in self.data.chunks_exact_mut(self.rows) {
            for (z, &f) in col.iter_mut().zip(scale) {
                z.scale_exact(f);
            }
        }
    }

    /// Multiply column `c` by `scale[c]`, each a power of two.
    pub(super) fn scale_cols(&mut self, scale: &[f64]) {
        for (col, &f) in self.data.chunks_exact_mut(self.rows).zip(scale) {
            for z in col {
                z.scale_exact(f);
            }
        }
    }

    /// Largest column 2-norm, to double precision.
    pub(super) fn max_col_norm(&self) -> f64 {
        self.data
            .chunks_exact(self.rows.max(1))
            .map(|col| {
                col.iter()
                    .map(|z| z.to_c64().norm_sqr())
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0, f64::max)
    }
}

/// Relative size below which a column residual or singular value is rounding noise: above the
/// `1.2e-15` floor of a double-double Schur complement at 32 columns.
pub(super) const RESOLUTION: f64 = 4e-15;

/// Pivoted Cholesky `G = Y^H Y` of a Gram matrix, with `Y` of full row rank.
pub(super) struct GramFactor {
    /// Columns chosen as pivots, in elimination order.
    pub(super) pivots: Vec<usize>,
    /// `rank x n` factor in the original column order.
    pub(super) y: Mat,
    /// Inverse diagonal of `y` over the pivot columns.
    inv_diag: Vec<Dd>,
}

impl GramFactor {
    /// Factor a Gram matrix whose nonzero diagonal entries are within a small factor of one
    /// (see [`equilibrate`]).
    pub(super) fn new(mut g: Mat) -> Self {
        let n = g.cols;
        let mut pivots = Vec::with_capacity(n);
        let mut inv_diag = Vec::with_capacity(n);
        let mut done = vec![false; n];
        let mut rows: Vec<Vec<Cdd>> = Vec::with_capacity(n);
        for _ in 0..n {
            let Some(p) = (0..n)
                .filter(|&c| !done[c])
                .max_by(|&a, &b| g.at(a, a).re.hi.total_cmp(&g.at(b, b).re.hi))
            else {
                break;
            };
            let d = g.at(p, p).re;
            if d.hi <= RESOLUTION * RESOLUTION {
                break;
            }
            let inv = d.recip_sqrt();
            let mut row = vec![Cdd::default(); n];
            for c in 0..n {
                if !done[c] {
                    row[c] = g.at(p, c).scale(inv);
                }
            }
            done[p] = true;
            for c in 0..n {
                if done[c] {
                    continue;
                }
                let f = row[c];
                for r in 0..n {
                    if !done[r] {
                        let v = g.at(r, c) - row[r].conj() * f;
                        g.set(r, c, v);
                    }
                }
            }
            pivots.push(p);
            inv_diag.push(inv);
            rows.push(row);
        }
        let rank = pivots.len();
        let mut y = Mat::zeros(rank, n);
        for (r, row) in rows.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                y.set(r, c, v);
            }
        }
        Self {
            pivots,
            y,
            inv_diag,
        }
    }

    pub(super) fn rank(&self) -> usize {
        self.pivots.len()
    }

    /// `n x rank` matrix `X` supported on the pivot rows with `Y X = I`.
    pub(super) fn inverse(&self) -> Mat {
        let mut x = Mat::zeros(self.y.cols, self.rank());
        for j in 0..self.rank() {
            for i in (0..=j).rev() {
                let mut acc = if i == j {
                    Complex64::new(1.0, 0.0).into()
                } else {
                    Cdd::default()
                };
                for k in i + 1..=j {
                    acc = acc - self.y.at(i, self.pivots[k]) * x.at(self.pivots[k], j);
                }
                x.set(self.pivots[i], j, acc.scale(self.inv_diag[i]));
            }
        }
        x
    }
}

/// Powers of two that bring each column of `g` near unit norm (`1.0` for a zero column),
/// applied to `g` in place.
pub(super) fn equilibrate(g: &mut Mat) -> Vec<f64> {
    let scale: Vec<f64> = (0..g.cols)
        .map(|c| {
            let d = g.at(c, c).re.hi;
            if d > 0.0 {
                (-0.5 * d.log2()).round().exp2()
            } else {
                1.0
            }
        })
        .collect();
    g.scale_rows(&scale);
    g.scale_cols(&scale);
    scale
}

/// Round `x` to the grid the device recombination uses (53 bits below each column's largest
/// component) and overwrite `x` with the rounded value.
pub(super) fn snap_to_grid(x: &mut Mat) -> Vec<Complex64> {
    let rows = x.rows;
    let mut out = x.to_c64();
    for col in out.chunks_exact_mut(rows.max(1)) {
        let max = col
            .iter()
            .map(|z| z.re.abs().max(z.im.abs()))
            .fold(0.0, f64::max);
        if max == 0.0 {
            continue;
        }
        let ulp = f64::from_bits(max.to_bits() & 0x7FF0_0000_0000_0000) * f64::EPSILON;
        for z in col {
            z.re = (z.re / ulp).round() * ulp;
            z.im = (z.im / ulp).round() * ulp;
        }
    }
    for (d, &z) in x.data.iter_mut().zip(&out) {
        *d = z.into();
    }
    out
}

/// Solve `T Z = B` for upper-triangular `T` whose row `i` diagonal sits in column `i`.
pub(super) fn solve_upper(t: &Mat, b: &Mat) -> Mat {
    let n = t.cols;
    let inv: Vec<Cdd> = (0..n)
        .map(|i| {
            let d = t.at(i, i);
            let m = d.re * d.re + d.im * d.im;
            let r = m.recip_sqrt();
            d.conj().scale(r * r)
        })
        .collect();
    let mut z = b.clone();
    for c in 0..b.cols {
        for i in (0..n).rev() {
            let v = z.at(i, c) * inv[i];
            z.set(i, c, v);
            for r in 0..i {
                let w = z.at(r, c) - t.at(r, i) * v;
                z.set(r, c, w);
            }
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hilbert Gram matrix, whose smallest pivot is far below what a double factorization
    /// resolves at this size.
    fn hilbert(n: usize) -> Mat {
        let mut g = Mat::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                let d = Dd::from((r + c + 1) as f64);
                let root = d.recip_sqrt();
                g.set(
                    r,
                    c,
                    Cdd {
                        re: root * root,
                        im: Dd::default(),
                    },
                );
            }
        }
        g
    }

    fn max_gap(a: &Mat, b: &Mat) -> f64 {
        a.data
            .iter()
            .zip(&b.data)
            .map(|(&x, &y)| (x - y).to_c64().norm())
            .fold(0.0, f64::max)
    }

    fn identity(n: usize) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m.set(i, i, Complex64::new(1.0, 0.0).into());
        }
        m
    }

    #[test]
    fn cholesky_reaches_past_double_precision() {
        let n = 14;
        let mut g = hilbert(n);
        let scale = equilibrate(&mut g);
        assert!(scale.iter().all(|s| s.log2().fract() == 0.0));
        let factor = GramFactor::new(g.clone());
        assert_eq!(factor.rank(), n);

        let mut yh = factor.y.transpose();
        yh.data.iter_mut().for_each(|z| *z = z.conj());
        assert!(max_gap(&yh.mul(&factor.y), &g) < 1e-30);
        assert!(max_gap(&factor.y.mul(&factor.inverse()), &identity(n)) < 1e-20);
    }

    #[test]
    fn upper_solve_inverts_a_rounded_factor() {
        let mut g = hilbert(8);
        equilibrate(&mut g);
        let factor = GramFactor::new(g);
        let mut x = factor.inverse();
        snap_to_grid(&mut x);
        let t = x.select_rows(&factor.pivots);
        assert!(max_gap(&t.mul(&solve_upper(&t, &identity(8))), &identity(8)) < 1e-20);
    }
}
